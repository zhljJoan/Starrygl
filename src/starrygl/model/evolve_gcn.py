from __future__ import annotations

import torch
from torch import Tensor, nn

from starrygl.batch import Batch
from starrygl.view import GraphBlock

from ._graph_ops import (
    EdgeScore,
    _dgl_gcn_aggregate,
    _edge_gcn_norm,
    _self_gcn_norm,
    _sparse_gcn_aggregate,
    edge_rows,
    edge_scores,
    feature_for_window,
    is_edge_task,
    is_node_task,
    window_blocks,
)
from .base import ModelOutput, StarryModel, StateDelta


class MatGRUCell(nn.Module):
    """Matrix GRU used by the FlareDTDG EvolveGCN implementation."""

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        gate_dim = int(in_dim) + int(hidden_dim)
        self.update = nn.Linear(gate_dim, int(hidden_dim))
        self.reset = nn.Linear(gate_dim, int(hidden_dim))
        self.candidate = nn.Linear(gate_dim, int(hidden_dim))

    def forward(self, previous: Tensor, context: Tensor) -> Tensor:
        expanded = context.reshape(1, -1).expand(int(previous.shape[0]), -1)
        joined = torch.cat((expanded, previous), dim=1)
        update = torch.sigmoid(self.update(joined))
        reset = torch.sigmoid(self.reset(joined))
        candidate = torch.tanh(self.candidate(torch.cat((expanded, reset * previous), dim=1)))
        return update * previous + (1.0 - update) * candidate


class EvolveGCNOConv(nn.Module):
    """Normalized graph operator with an externally evolved weight matrix."""

    def __init__(self, *, add_self_loops: bool = False, normalize: bool = True) -> None:
        super().__init__()
        self.add_self_loops = bool(add_self_loops)
        self.normalize = bool(normalize)

    def forward(self, block: GraphBlock, x_src: Tensor, weight: Tensor) -> Tensor:
        if x_src.dim() != 2 or weight.dim() != 2 or int(x_src.shape[1]) != int(weight.shape[0]):
            raise ValueError("EvolveGCN graph features and weight matrix dimensions do not match")
        src, dst = edge_rows(block, device=x_src.device)
        num_dst = int(block.num_dst or block.dst_nodes.numel())
        norm = None
        if self.normalize and int(src.numel()) > 0:
            norm = _edge_gcn_norm(
                block,
                src=src,
                dst=dst,
                x_src=x_src,
                num_dst=num_dst,
                add_self_loops=self.add_self_loops,
            )
        aggregated = None
        if int(src.numel()) > 0:
            aggregated = _dgl_gcn_aggregate(
                block,
                x_src,
                src=src,
                dst=dst,
                norm=norm,
                num_dst=num_dst,
            )
            if aggregated is None:
                aggregated = _sparse_gcn_aggregate(
                    block,
                    x_src,
                    src=src,
                    dst=dst,
                    norm=norm,
                    num_dst=num_dst,
                )
            if aggregated is None:
                messages = x_src.index_select(0, src)
                if norm is not None:
                    messages = messages * norm.reshape(-1, 1)
                aggregated = x_src.new_zeros((num_dst, int(x_src.shape[1])))
                aggregated.index_add_(0, dst, messages)
        if aggregated is None:
            aggregated = x_src.new_zeros((num_dst, int(x_src.shape[1])))
        if self.add_self_loops and int(x_src.shape[0]) >= num_dst:
            self_messages = x_src[:num_dst]
            if self.normalize:
                self_messages = self_messages * _self_gcn_norm(
                    block,
                    x_src=x_src,
                    num_dst=num_dst,
                ).reshape(-1, 1)
            aggregated = aggregated + self_messages
        return aggregated @ weight


class EvolveGCNModel(StarryModel):
    """Layerwise EvolveGCN with globally consistent snapshot contexts.

    Weight evolution is separated from spatial graph propagation: all window
    contexts are reduced first, MatGRU evolves the small model state, and only
    the supervised snapshot graph is propagated. This removes the previous-H
    dependency that prevents Flare-style layerwise execution.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        num_layers: int = 1,
        node_output_dim: int | None = None,
        persist_state: bool = True,
        pool_mode: str = "mean",
        input_transform: str = "none",
        add_self_loops: bool = False,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        if int(num_layers) != 1:
            raise ValueError("EvolveGCN currently supports one spatial layer, matching FlareDTDG")
        mode = str(pool_mode).strip().lower()
        if mode not in {"mean", "max"}:
            raise ValueError("EvolveGCN pool_mode must be 'mean' or 'max'")
        transform = str(input_transform).strip().lower()
        if transform not in {"none", "log1p"}:
            raise ValueError("EvolveGCN input_transform must be 'none' or 'log1p'")
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = 1
        self.persist_state = bool(persist_state)
        self.pool_mode = mode
        self.input_transform = transform
        self.initial_weight = nn.Parameter(torch.empty(self.in_dim, self.hidden_dim))
        self.mat_gru = MatGRUCell(self.in_dim, self.hidden_dim)
        self.pool_proj = nn.Linear(self.in_dim, self.in_dim)
        self.conv_layer = EvolveGCNOConv(add_self_loops=add_self_loops, normalize=normalize)
        self.output = nn.Linear(self.hidden_dim, int(out_dim))
        self.node_head = nn.Linear(self.hidden_dim, int(node_output_dim)) if node_output_dim is not None else None
        self.edge_score = EdgeScore(self.hidden_dim)
        self.reset_parameters()

    @property
    def state_dim(self) -> int:
        return self.in_dim * self.hidden_dim

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.initial_weight)

    def encode(self, batch: Batch) -> ModelOutput:
        blocks = window_blocks(batch)
        features = tuple(
            self._transform_input(feature_for_window(batch, "x", window_id).float())
            for window_id in range(len(blocks))
        )
        from starrygl.executor.runtime.layerwise import global_snapshot_contexts

        comm = blocks[0].cache.get("comm")
        contexts = global_snapshot_contexts(
            blocks,
            features,
            reduction=self.pool_mode,
            comm=comm,
        )
        contexts = self.pool_proj(contexts.to(device=self.initial_weight.device, dtype=self.initial_weight.dtype))
        weight = _model_weight(batch, self.initial_weight, self.state_dim, persist_state=self.persist_state)
        for context in contexts.unbind(0):
            weight = self.mat_gru(weight, context)

        final_block = blocks[-1]
        final_features = features[-1].to(device=weight.device, dtype=weight.dtype)
        embeddings = self.conv_layer(final_block, final_features, weight)
        logits = None
        if is_node_task(batch):
            logits = self.node_head(embeddings) if self.node_head is not None else self.output(embeddings)
        return ModelOutput(
            embeddings=embeddings,
            logits=logits,
            state_embeddings=weight.reshape(1, self.state_dim),
            aux=edge_scores(batch, final_block, embeddings, self.edge_score) if is_edge_task(batch) else {},
        )

    def _transform_input(self, value: Tensor) -> Tensor:
        if self.input_transform == "log1p":
            if bool(torch.any(value < 0).item()):
                raise ValueError("EvolveGCN log1p input_transform requires non-negative features")
            return torch.log1p(value)
        return value

    def state_update(self, batch: Batch, output: ModelOutput) -> StateDelta | None:
        del batch
        if not self.persist_state or output.state_embeddings is None:
            return None
        return StateDelta(
            kind="model_recurrent",
            node_ids=torch.zeros(1, dtype=torch.long, device=output.state_embeddings.device),
            values=output.state_embeddings.detach().reshape(1, self.state_dim),
            metadata={
                "local_owner_only": True,
                "state_layout": "model_weight",
                "weight_shape": (self.in_dim, self.hidden_dim),
                "globally_replicated": True,
            },
        )


def _model_weight(
    batch: Batch,
    initial_weight: Tensor,
    state_dim: int,
    *,
    persist_state: bool,
) -> Tensor:
    if not persist_state:
        return initial_weight
    value = batch.state.get("model_recurrent")
    version = batch.state.get("model_recurrent_version")
    if isinstance(version, Tensor) and int(version.numel()) > 0 and not bool(torch.any(version > 0).item()):
        return initial_weight
    if isinstance(value, Tensor):
        if int(value.numel()) != int(state_dim):
            raise ValueError(
                "model_recurrent state has the wrong size: "
                f"expected {int(state_dim)}, got {int(value.numel())}"
            )
        return value.to(device=initial_weight.device, dtype=initial_weight.dtype).reshape_as(initial_weight)
    return initial_weight


__all__ = ["EvolveGCNOConv", "EvolveGCNModel", "MatGRUCell"]
