from __future__ import annotations

import torch
from torch import Tensor, nn

from starrygl.batch import Batch
from starrygl.utils.index import compact_lookup_rows
from starrygl.view import GraphBlock

from ._graph_ops import EdgeScore, edge_rows, edge_scores, is_edge_task, is_node_task, state_delta_values
from .base import ModelOutput, StarryModel, StateDelta


class DiffusionGraphConv(nn.Module):
    """DCRNN-style diffusion convolution over a materialized GraphBlock.

    The input is in src layout and the output is in dst layout. For partitioned
    execution this is the exact boundary we need: all neighbor hidden states
    must already be materialized in `x_src` before this local operator runs.
    """

    def __init__(self, in_dim: int, out_dim: int, diffusion_steps: int, *, bias: bool = True) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.diffusion_steps = max(1, int(diffusion_steps))
        self.base_weight = nn.Parameter(torch.empty(self.in_dim, self.out_dim))
        propagation_steps = max(0, self.diffusion_steps - 1)
        self.forward_weight = nn.Parameter(torch.empty(propagation_steps, self.in_dim, self.out_dim))
        self.reverse_weight = nn.Parameter(torch.empty(propagation_steps, self.in_dim, self.out_dim))
        self.bias = nn.Parameter(torch.empty(self.out_dim)) if bool(bias) else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.base_weight)
        if int(self.forward_weight.numel()) > 0:
            nn.init.xavier_uniform_(self.forward_weight)
        if int(self.reverse_weight.numel()) > 0:
            nn.init.xavier_uniform_(self.reverse_weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, block: GraphBlock, x_src: Tensor) -> Tensor:
        num_dst = int(block.num_dst or block.dst_nodes.numel())
        if int(x_src.shape[0]) < num_dst:
            raise ValueError("DCRNN diffusion requires src layout to include dst rows first")
        out = x_src[:num_dst] @ self.base_weight
        out = out + _diffusion_direction(block, x_src, num_dst=num_dst, weights=self.forward_weight, reverse=False)
        if _has_reverse_direction(block):
            out = out + _diffusion_direction(block, x_src, num_dst=num_dst, weights=self.reverse_weight, reverse=True)
        if self.bias is not None:
            out = out + self.bias
        return out


class DCRNNLocalCell(nn.Module):
    reads_neighbor_state = True
    state_key = "neighbor_recurrent"

    def __init__(self, hidden_dim: int, *, num_layers: int, diffusion_steps: int, bias: bool = True) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = max(1, int(num_layers))
        self.diffusion_steps = max(1, int(diffusion_steps))
        gate_dim = int(hidden_dim) * 2
        self.gate_convs = nn.ModuleList(
            DiffusionGraphConv(gate_dim, int(hidden_dim) * 2, self.diffusion_steps, bias=bias)
            for _ in range(self.num_layers)
        )
        self.candidate_convs = nn.ModuleList(
            DiffusionGraphConv(gate_dim, int(hidden_dim), self.diffusion_steps, bias=bias)
            for _ in range(self.num_layers)
        )

    def materialize(self, blocks, src):
        z = src["x"]
        h_src = src["h_prev"]
        final_block = blocks[-1]
        for layer_id, block in enumerate(blocks):
            idx = min(layer_id, self.num_layers - 1)
            zr_input = torch.cat((z, h_src), dim=-1)
            update, reset = self.gate_convs[idx](block, zr_input).chunk(2, dim=-1)
            update = update.sigmoid()
            reset = reset.sigmoid()
            candidate_input = torch.cat((z, _apply_dst_gate(h_src, reset)), dim=-1)
            candidate = self.candidate_convs[idx](block, candidate_input).tanh()
            z = update * h_src[: int(update.shape[0])] + (1.0 - update) * candidate
            h_src = z
            final_block = block
        return {"z": z, "state_like": z}, final_block

    def local_forward(self, block: GraphBlock, src, dst):
        del block, dst
        return src["z"]


class DCRNNModel(StarryModel):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int = 1,
        diffusion_steps: int = 2,
        node_output_dim: int | None = None,
        persist_state: bool = False,
        state_freshness: str = "exact",
        max_state_delay: int = 0,
        neighbor_state_delay: int | None = None,
        replay_snapshot_window: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = max(1, int(num_layers))
        self.diffusion_steps = max(1, int(diffusion_steps))
        self.persist_state = bool(persist_state)
        self.replay_snapshot_window = bool(replay_snapshot_window)
        self.state_freshness = str(state_freshness)
        self.max_state_delay = max(0, int(max_state_delay))
        if neighbor_state_delay is None:
            self.neighbor_state_delay = self.max_state_delay if self.state_freshness == "bounded_stale" else 0
        else:
            self.neighbor_state_delay = max(0, int(neighbor_state_delay))
        self.input = nn.Linear(int(in_dim), int(hidden_dim))
        self.cell = DCRNNLocalCell(
            int(hidden_dim),
            num_layers=self.num_layers,
            diffusion_steps=self.diffusion_steps,
        )
        self.gate_convs = self.cell.gate_convs
        self.candidate_convs = self.cell.candidate_convs
        self.output = nn.Linear(int(hidden_dim), int(out_dim))
        self.node_head = nn.Linear(int(hidden_dim), int(node_output_dim)) if node_output_dim is not None else None
        self.edge_score = EdgeScore(int(hidden_dim))

    def encode(self, batch: Batch) -> ModelOutput:
        from starrygl.executor.runtime.window_scan import run_coupled_window_scan

        scan = run_coupled_window_scan(
            batch,
            input_project=self.input,
            cell=self.cell,
            persist_state=self.persist_state,
            neighbor_state_delay=self.neighbor_state_delay,
        )
        h = scan.embeddings
        logits = None
        if is_node_task(batch):
            logits = self.node_head(h) if self.node_head is not None else self.output(h)
        return ModelOutput(
            embeddings=h,
            logits=logits,
            state_embeddings=h,
            aux=edge_scores(batch, scan.final_block, h, self.edge_score) if is_edge_task(batch) else {},
        )

    def state_update(self, batch: Batch, output: ModelOutput) -> StateDelta | None:
        if not self.persist_state:
            return None
        if output.state_embeddings is None:
            return None
        values = state_delta_values(batch, output.state_embeddings)
        if values is None:
            return None
        node_ids, state = values
        timestamps = _state_delta_timestamps(batch, node_ids, state)
        metadata = {"state_scope": "neighbor_recurrent", "state_layout": "dst"}
        if self.num_layers > 1:
            metadata["state_layers"] = self.num_layers
            metadata["state_layer_storage"] = "final"
        return StateDelta(kind="neighbor_recurrent", node_ids=node_ids, values=state, timestamps=timestamps, metadata=metadata)


def _state_delta_timestamps(batch: Batch, node_ids: Tensor, values: Tensor) -> Tensor | None:
    target = batch.targets.get("task") if isinstance(batch.targets, dict) else None
    target_ids = getattr(target, "target_ids", None)
    target_ts = getattr(target, "target_ts", None)
    if isinstance(target_ids, Tensor) and isinstance(target_ts, Tensor) and int(target_ids.numel()) == int(target_ts.numel()):
        if int(target_ids.numel()) == int(node_ids.numel()) and torch.equal(target_ids.to(device=node_ids.device).long(), node_ids.long()):
            return target_ts.to(device=values.device, dtype=torch.float32).reshape(-1)
        return _lookup_node_timestamps(target_ids, target_ts, node_ids, values)
    runtime = batch.meta.get("runtime") if isinstance(batch.meta, dict) else None
    if isinstance(runtime, dict):
        snapshot_id = runtime.get("target_snapshot_id", runtime.get("snapshot_id"))
        if isinstance(snapshot_id, Tensor) and int(snapshot_id.numel()) == 1:
            return snapshot_id.to(device=values.device, dtype=torch.float32).reshape(1).expand(int(node_ids.numel())).clone()
    return None


def _lookup_node_timestamps(base_ids: Tensor, base_ts: Tensor, node_ids: Tensor, values: Tensor) -> Tensor | None:
    if int(node_ids.numel()) == 0 or int(base_ids.numel()) == 0:
        return values.new_empty((0,))
    pos = compact_lookup_rows(base_ids.detach(), node_ids.detach())
    if bool(torch.any(pos < 0).item()):
        return None
    return base_ts.detach().to(device=values.device, dtype=torch.float32).index_select(0, pos.to(device=values.device))

def _diffusion_direction(block: GraphBlock, x_src: Tensor, *, num_dst: int, weights: Tensor, reverse: bool) -> Tensor:
    src, dst = _direction_edges(block, device=x_src.device, reverse=reverse)
    out = x_src.new_zeros((num_dst, int(weights.shape[-1])))
    if int(weights.shape[0]) == 1 and int(weights.shape[-1]) < int(x_src.shape[-1]):
        transformed = x_src @ weights[0]
        return _row_normalized_message(block, transformed, src=src, dst=dst, num_dst=num_dst, reverse=reverse)
    tx0 = x_src
    if int(weights.shape[0]) > 0:
        tx1 = _row_normalized_message(block, tx0, src=src, dst=dst, num_dst=num_dst, reverse=reverse)
        out = out + tx1 @ weights[0]
    prev = tx0[:num_dst]
    current = tx1 if int(weights.shape[0]) > 0 else tx0[:num_dst]
    for step in range(1, int(weights.shape[0])):
        propagated = _row_normalized_message(block, current, src=src, dst=dst, num_dst=num_dst, reverse=reverse)
        tx2 = 2.0 * propagated - prev
        out = out + tx2 @ weights[step]
        prev, current = current, tx2
    return out


def _direction_edges(block: GraphBlock, *, device: torch.device, reverse: bool) -> tuple[Tensor, Tensor]:
    if reverse and "reverse_row" in block.cache and "reverse_col" in block.cache:
        return block.cache["reverse_row"].to(device=device).long(), block.cache["reverse_col"].to(device=device).long()
    return edge_rows(block, device=device)


def _has_reverse_direction(block: GraphBlock) -> bool:
    return "reverse_row" in block.cache and "reverse_col" in block.cache


def _row_normalized_message(block: GraphBlock, x_src: Tensor, *, src: Tensor, dst: Tensor, num_dst: int, reverse: bool = False) -> Tensor:
    if int(src.numel()) == 0:
        return x_src.new_zeros((num_dst, int(x_src.shape[1])))
    norm_key = "reverse_dcrnn_norm" if reverse else "dcrnn_norm"
    norm = block.edata.get(norm_key)
    if norm is None:
        norm = block.edata.get("reverse_gcn_norm" if reverse else "gcn_norm")
    if isinstance(norm, Tensor) and int(norm.numel()) == int(src.numel()):
        sparse_out = _sparse_tensor_message(block, x_src, src=src, dst=dst, num_dst=num_dst, norm=norm, reverse=reverse)
        if sparse_out is not None:
            return sparse_out
        dgl_out = _dgl_weighted_message(block, x_src, src=src, dst=dst, num_dst=num_dst, norm=norm, reverse=reverse)
        if dgl_out is not None:
            return dgl_out
        msg = x_src.index_select(0, src) * norm.to(device=x_src.device, dtype=x_src.dtype).reshape(-1, 1)
    else:
        msg = x_src.index_select(0, src)
        deg = torch.bincount(dst, minlength=num_dst).to(device=x_src.device, dtype=x_src.dtype).clamp_min_(1).reshape(-1, 1)
        msg = msg / deg.index_select(0, dst).reshape(-1, 1)
    return _scatter_add_message(block, msg, dst, dim_size=num_dst)


def _scatter_add_message(block: GraphBlock, msg: Tensor, dst: Tensor, *, dim_size: int) -> Tensor:
    if bool(block.cache.get("use_torch_scatter_dcrnn_message", False)):
        try:
            from torch_scatter import scatter_add

            return scatter_add(msg, dst, dim=0, dim_size=int(dim_size))
        except Exception:
            pass
    out = msg.new_zeros((int(dim_size), int(msg.shape[1])))
    out.index_add_(0, dst, msg)
    return out


def _sparse_tensor_message(
    block: GraphBlock,
    x_src: Tensor,
    *,
    src: Tensor,
    dst: Tensor,
    num_dst: int,
    norm: Tensor,
    reverse: bool,
) -> Tensor | None:
    if not bool(block.cache.get("use_sparse_tensor_dcrnn_message", False)):
        return None
    try:
        from torch_sparse import SparseTensor, matmul
    except Exception:
        return None
    key = (
        f"sparse_dcrnn:{'rev' if reverse else 'fwd'}:"
        f"{x_src.device}:{x_src.dtype}:{int(src.numel())}:{int(num_dst)}:{int(x_src.shape[0])}"
    )
    adj = block.cache.get(key)
    if adj is None:
        try:
            adj = SparseTensor(
                row=dst.long(),
                col=src.long(),
                value=norm.to(device=x_src.device, dtype=x_src.dtype).reshape(-1),
                sparse_sizes=(int(num_dst), int(x_src.shape[0])),
                is_sorted=False,
            )
            block.cache[key] = adj
        except Exception:
            return None
    try:
        return matmul(adj, x_src)
    except Exception:
        return None


def _dgl_weighted_message(
    block: GraphBlock,
    x_src: Tensor,
    *,
    src: Tensor,
    dst: Tensor,
    num_dst: int,
    norm: Tensor,
    reverse: bool,
) -> Tensor | None:
    if not bool(block.cache.get("use_dgl_dcrnn_message", False)):
        return None
    if not x_src.is_cuda:
        return None
    try:
        import dgl
    except Exception:
        return None
    x_nodes = x_src[:num_dst] if bool(reverse) else x_src
    graph = _dgl_graph_for_message(block, src=src, dst=dst, num_nodes=int(x_nodes.shape[0]), reverse=reverse)
    if graph is None:
        return None
    try:
        edge_weight = norm.to(device=x_src.device, dtype=x_src.dtype).reshape(-1, 1)
        out = dgl.ops.u_mul_e_sum(graph, x_nodes, edge_weight)
        return out[:num_dst]
    except Exception:
        return None


def _dgl_graph_for_message(
    block: GraphBlock,
    *,
    src: Tensor,
    dst: Tensor,
    num_nodes: int,
    reverse: bool,
):
    key = f"dgl_dcrnn:{'rev' if reverse else 'fwd'}:{src.device}:{int(src.numel())}:{int(num_nodes)}"
    graph = block.cache.get(key)
    if graph is not None:
        return graph
    try:
        import dgl

        graph = dgl.graph(
            (src.long(), dst.long()),
            num_nodes=int(num_nodes),
            device=src.device,
        )
        block.cache[key] = graph
        return graph
    except Exception:
        return None


def _apply_dst_gate(h_src: Tensor, gate_dst: Tensor) -> Tensor:
    if int(h_src.shape[0]) == int(gate_dst.shape[0]):
        return h_src * gate_dst
    dst_count = int(gate_dst.shape[0])
    return torch.cat((h_src[:dst_count] * gate_dst, h_src[dst_count:]), dim=0)


__all__ = ["DCRNNLocalCell", "DCRNNModel", "DiffusionGraphConv"]
