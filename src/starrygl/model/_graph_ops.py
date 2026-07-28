from __future__ import annotations

import os
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from starrygl.batch import Batch
from starrygl.task import EndpointCollectRoute, TaskTarget
from starrygl.utils.index import compact_lookup_rows
from starrygl.view import GraphBlock


class MeanGraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, *, include_self: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(int(in_dim), int(out_dim))
        self.self_linear = nn.Linear(int(in_dim), int(out_dim), bias=False) if include_self else None

    def forward(self, block: GraphBlock, x_src: Tensor) -> Tensor:
        src, dst = edge_rows(block, device=x_src.device)
        out_dim = self.linear.out_features
        num_dst = int(block.num_dst or block.dst_nodes.numel())
        if int(src.numel()) == 0:
            out = x_src.new_zeros((num_dst, out_dim))
            deg = x_src.new_zeros((num_dst, 1))
        else:
            msg = self.linear(x_src.index_select(0, src))
            out = x_src.new_zeros((num_dst, out_dim))
            out.index_add_(0, dst, msg)
            deg = torch.bincount(dst, minlength=num_dst).to(dtype=x_src.dtype, device=x_src.device).clamp_min_(1).reshape(-1, 1)
            out = out / deg
        if self.self_linear is not None and int(x_src.shape[0]) >= num_dst:
            out = out + self.self_linear(x_src[:num_dst])
        return out


class GCNConv(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        bias: bool = True,
        add_self_loops: bool = True,
        improved: bool = False,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.add_self_loops = bool(add_self_loops)
        self.improved = bool(improved)
        self.normalize = bool(normalize)
        self.weight = nn.Parameter(torch.empty(self.in_dim, self.out_dim))
        self.bias = nn.Parameter(torch.empty(self.out_dim)) if bool(bias) else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, block: GraphBlock, x_src: Tensor) -> Tensor:
        src, dst = edge_rows(block, device=x_src.device)
        num_dst = int(block.num_dst or block.dst_nodes.numel())
        _debug_check_graph_rows(block, x_src, src=src, dst=dst, where="GCNConv")
        if self.out_dim > self.in_dim:
            agg = None
            if int(src.numel()) > 0:
                norm = None
                if self.normalize:
                    norm = _edge_gcn_norm(
                        block,
                        src=src,
                        dst=dst,
                        x_src=x_src,
                        num_dst=num_dst,
                        add_self_loops=self.add_self_loops,
                    )
                agg = _dgl_gcn_aggregate(block, x_src, src=src, dst=dst, norm=norm, num_dst=num_dst)
                if agg is None:
                    agg = _sparse_gcn_aggregate(block, x_src, src=src, dst=dst, norm=norm, num_dst=num_dst)
                if agg is None:
                    msg = x_src.index_select(0, src)
                    if norm is not None:
                        msg = msg * norm.reshape(-1, 1)
                    agg = x_src.new_zeros((num_dst, self.in_dim))
                    agg.index_add_(0, dst, msg)
            if agg is None:
                agg = x_src.new_zeros((num_dst, self.in_dim))
            if self.add_self_loops and int(x_src.shape[0]) >= num_dst:
                self_msg = x_src[:num_dst]
                if self.normalize:
                    self_norm = _self_gcn_norm(block, x_src=x_src, num_dst=num_dst)
                    weight = 2.0 if self.improved else 1.0
                    self_msg = self_msg * (self_norm.reshape(-1, 1) * weight)
                agg = agg + self_msg
            out = agg @ self.weight
            if self.bias is not None:
                out = out + self.bias
            return out

        xw = x_src @ self.weight
        out = None
        if int(src.numel()) > 0:
            norm = None
            if self.normalize:
                norm = _edge_gcn_norm(
                    block,
                    src=src,
                    dst=dst,
                    x_src=x_src,
                    num_dst=num_dst,
                    add_self_loops=self.add_self_loops,
                )
            out = _dgl_gcn_aggregate(block, xw, src=src, dst=dst, norm=norm, num_dst=num_dst)
            if out is None:
                out = _sparse_gcn_aggregate(block, xw, src=src, dst=dst, norm=norm, num_dst=num_dst)
            if out is None:
                msg = xw.index_select(0, src)
                if norm is not None:
                    msg = msg * norm.reshape(-1, 1)
                out = xw.new_zeros((num_dst, self.out_dim))
                out.index_add_(0, dst, msg)
        if out is None:
            out = xw.new_zeros((num_dst, self.out_dim))
        if self.add_self_loops and int(xw.shape[0]) >= num_dst:
            self_msg = xw[:num_dst]
            if self.normalize:
                self_norm = _self_gcn_norm(block, x_src=x_src, num_dst=num_dst)
                weight = 2.0 if self.improved else 1.0
                self_msg = self_msg * (self_norm.reshape(-1, 1) * weight)
            out = out + self_msg
        if self.bias is not None:
            out = out + self.bias
        return out


class GCN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        num_layers: int = 2,
        bias: bool = True,
        add_self_loops: bool = True,
        improved: bool = False,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_layers = max(1, int(num_layers))
        self.convs = nn.ModuleList(
            GCNConv(
                self.in_dim if layer == 0 else self.out_dim,
                self.out_dim,
                bias=bias,
                add_self_loops=add_self_loops,
                improved=improved,
                normalize=normalize,
            )
            for layer in range(self.num_layers)
        )

    def forward_layer(self, layer: int, block: GraphBlock, x_src: Tensor) -> Tensor:
        layer = int(layer)
        x = F.relu(x_src) if layer > 0 else x_src
        return self.convs[layer](block, x)

    def forward(
        self,
        blocks: Sequence[GraphBlock],
        x_src: Tensor,
        *,
        materialize_between_layers: Callable[[GraphBlock, Tensor, int], Tensor] | None = None,
    ) -> Tensor:
        if not blocks:
            raise ValueError("GCN requires at least one graph block")
        x = x_src
        for layer, conv in enumerate(self.convs):
            if layer > 0:
                x = F.relu(x)
            block = blocks[min(layer, len(blocks) - 1)]
            x = conv(block, x)
            if materialize_between_layers is not None and layer + 1 < len(self.convs):
                x = materialize_between_layers(block, x, layer)
        return x


class EdgeScore(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(int(dim) * 2, 1)

    def forward(self, left: Tensor, right: Tensor) -> Tensor:
        return self.score(torch.cat((left, right), dim=-1)).squeeze(-1)


def first_block(batch: Batch) -> GraphBlock:
    if batch.mfgs is not None:
        return batch.mfgs[-1][-1]
    if batch.graph is not None:
        return batch.graph
    if batch.blocks is not None:
        return batch.blocks[-1]
    raise ValueError("batch has no graph block")


def window_blocks(batch: Batch) -> tuple[GraphBlock, ...]:
    if batch.mfgs is not None:
        return tuple(window[-1] for window in batch.mfgs)
    return (first_block(batch),)


def feature_for_window(batch: Batch, key: str, window_id: int, fallback_key: str = "feat") -> Tensor:
    values = batch.features.get(key)
    if values is None:
        values = batch.features.get(fallback_key)
    if values is None:
        raise KeyError(key)
    if isinstance(values, (tuple, list)):
        return values[int(window_id)]
    if isinstance(values, Tensor) and values.dim() >= 3:
        return values[int(window_id)]
    return values


def target(batch: Batch) -> Any | None:
    value = batch.targets.get("task") if isinstance(batch.targets, Mapping) else None
    return value if hasattr(value, "target_kind") and hasattr(value, "target_ids") else None


def is_edge_task(batch: Batch) -> bool:
    tgt = target(batch)
    return bool(tgt is not None and getattr(tgt, "target_kind", None) == "edge")


def is_node_task(batch: Batch) -> bool:
    tgt = target(batch)
    return bool(tgt is not None and getattr(tgt, "target_kind", None) == "node")


def target_rows(batch: Batch, output_rows: int) -> tuple[Tensor, Tensor]:
    tgt = target(batch)
    if tgt is None:
        rows = torch.arange(int(output_rows), dtype=torch.long)
        return rows, rows
    if getattr(tgt, "target_kind", None) == "edge":
        block = first_block(batch)
        count = int(min(output_rows, block.dst_nodes.numel()))
        rows = torch.arange(count, dtype=torch.long, device=block.dst_nodes.device)
        return rows, block.dst_nodes.long()[:count]
    route = tgt.target_route
    if route is not None and route.target_rows is not None:
        rows = route.target_rows.long()
        return rows, tgt.target_ids.long()
    rows = torch.arange(int(min(output_rows, tgt.target_ids.numel())), dtype=torch.long, device=tgt.target_ids.device)
    return rows, tgt.target_ids.long()[: int(rows.numel())]


def edge_scores(batch: Batch, block: GraphBlock, embeddings: Tensor, scorer: EdgeScore) -> dict[str, Tensor]:
    tgt = target(batch)
    if tgt is None or tgt.pos_src is None or tgt.pos_dst is None:
        return {}
    endpoints = edge_endpoint_embeddings(batch, block, embeddings)
    if endpoints is not None:
        out = {
            "pos_score": scorer(endpoints["pos_src"], endpoints["pos_dst"]),
        }
        if "neg_dst" in endpoints:
            neg_src = endpoints.get(
                "neg_src",
                endpoints["pos_src"].repeat_interleave(
                    max(1, int(endpoints["neg_dst"].shape[0]) // max(1, int(endpoints["pos_src"].shape[0]))),
                    dim=0,
                ),
            )
            out["neg_score"] = scorer(neg_src, endpoints["neg_dst"])
        return out
    pos_src_rows, pos_dst_rows = _positive_rows(tgt, block, embeddings.device)
    out = {
        "pos_score": scorer(embeddings.index_select(0, pos_src_rows), embeddings.index_select(0, pos_dst_rows)),
    }
    if tgt.neg_dst is not None:
        neg_src = tgt.neg_src if tgt.neg_src is not None else tgt.pos_src.repeat_interleave(max(1, int(tgt.neg_dst.numel()) // max(1, int(tgt.pos_src.numel()))))
        route = tgt.target_route
        neg_src_rows = (
            route.neg_src_rows.to(device=embeddings.device).long()
            if route is not None and route.neg_src_rows is not None and tgt.neg_src is not None
            else _repeat_positive_rows_for_negatives(route, tgt, embeddings.device)
            if tgt.neg_src is None
            else _node_rows(block, neg_src.to(device=embeddings.device), embeddings.device)
        )
        neg_dst_rows = (
            route.neg_dst_rows.to(device=embeddings.device).long()
            if route is not None and route.neg_dst_rows is not None
            else _node_rows(block, tgt.neg_dst.to(device=embeddings.device), embeddings.device)
        )
        out["neg_score"] = scorer(embeddings.index_select(0, neg_src_rows), embeddings.index_select(0, neg_dst_rows))
    return out


def edge_endpoint_embeddings(batch: Batch, block: GraphBlock, embeddings: Tensor) -> dict[str, Tensor] | None:
    tgt = target(batch)
    if tgt is None or tgt.pos_src is None or tgt.pos_dst is None:
        return None
    route = tgt.target_route
    collect = None if route is None else route.endpoint_collect
    if collect is not None:
        materialized = _materialize_endpoint_collect(block, embeddings, collect)
        if materialized is not None:
            return materialized
    pos_src_rows, pos_dst_rows = _positive_rows(tgt, block, embeddings.device)
    _debug_check_endpoint_rows("pos_src", pos_src_rows, embeddings)
    _debug_check_endpoint_rows("pos_dst", pos_dst_rows, embeddings)
    out = {
        "pos_src": embeddings.index_select(0, pos_src_rows),
        "pos_dst": embeddings.index_select(0, pos_dst_rows),
    }
    if tgt.neg_dst is not None:
        neg_src = tgt.neg_src if tgt.neg_src is not None else tgt.pos_src.repeat_interleave(max(1, int(tgt.neg_dst.numel()) // max(1, int(tgt.pos_src.numel()))))
        neg_src_rows = (
            route.neg_src_rows.to(device=embeddings.device).long()
            if route is not None and route.neg_src_rows is not None and tgt.neg_src is not None
            else _repeat_positive_rows_for_negatives(route, tgt, embeddings.device)
            if tgt.neg_src is None
            else _node_rows(block, neg_src.to(device=embeddings.device), embeddings.device)
        )
        neg_dst_rows = (
            route.neg_dst_rows.to(device=embeddings.device).long()
            if route is not None and route.neg_dst_rows is not None
            else _node_rows(block, tgt.neg_dst.to(device=embeddings.device), embeddings.device)
        )
        _debug_check_endpoint_rows("neg_src", neg_src_rows, embeddings)
        _debug_check_endpoint_rows("neg_dst", neg_dst_rows, embeddings)
        if tgt.neg_src is not None:
            out["neg_src"] = embeddings.index_select(0, neg_src_rows)
        out["neg_dst"] = embeddings.index_select(0, neg_dst_rows)
    return out


def _repeat_positive_rows_for_negatives(route: Any, target: TaskTarget, device: torch.device) -> Tensor:
    if route is not None and route.pos_src_rows is not None and target.neg_dst is not None and target.pos_src is not None:
        rows = route.pos_src_rows.to(device=device).long()
        repeats = max(1, int(target.neg_dst.numel()) // max(1, int(target.pos_src.numel())))
        return rows.repeat_interleave(repeats)[: int(target.neg_dst.numel())]
    if target.pos_src is None or target.neg_dst is None:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.empty(int(target.neg_dst.numel()), dtype=torch.long, device=device).fill_(-1)


def _materialize_endpoint_collect(block: GraphBlock, embeddings: Tensor, collect: EndpointCollectRoute) -> dict[str, Tensor] | None:
    num_endpoints = int(collect.num_endpoints)
    if num_endpoints <= 0:
        if collect.node_dist_index is not None:
            _collect_remote_endpoint_embeddings(block, embeddings, collect)
        empty = embeddings.new_empty((0, *embeddings.shape[1:]))
        return {
            name: empty
            for name in collect.groups
        }
    out = embeddings.new_zeros((num_endpoints, *embeddings.shape[1:]))
    filled = torch.zeros(num_endpoints, dtype=torch.bool, device=embeddings.device)
    if collect.local_endpoint_rows is not None and collect.local_embedding_rows is not None and int(collect.local_endpoint_rows.numel()) > 0:
        endpoint_rows = collect.local_endpoint_rows.to(device=embeddings.device).long()
        out.index_copy_(
            0,
            endpoint_rows,
            embeddings.index_select(0, collect.local_embedding_rows.to(device=embeddings.device).long()),
        )
        filled.index_fill_(0, endpoint_rows, True)
    if collect.node_dist_index is not None:
        remote = _collect_remote_endpoint_embeddings(block, embeddings, collect)
        if remote is not None:
            remote_rows, remote_values = remote
            if int(remote_rows.numel()) > 0:
                out.index_copy_(0, remote_rows.to(device=remote_values.device).long(), remote_values)
                filled.index_fill_(0, remote_rows.to(device=filled.device).long(), True)
    if collect.route is not None and collect.recv_endpoint_rows is not None:
        comm = block.cache.get("comm")
        if comm is None:
            raise RuntimeError("endpoint_collect requires a CommScheduler in block.cache['comm']")
        from starrygl.executor.runtime.comm import Route, autograd_push

        route = collect.route if isinstance(collect.route, Route) else Route(
            send_sizes=tuple(int(v) for v in collect.route.get("send_sizes", ())),
            recv_sizes=tuple(int(v) for v in collect.route.get("recv_sizes", ())),
            send_index=collect.route.get("send_index"),
            recv_index=collect.route.get("recv_index"),
        )
        recv = autograd_push(route.to(device=embeddings.device), embeddings, group=comm.group)
        if int(recv.numel()) > 0:
            recv_rows = collect.recv_endpoint_rows.to(device=recv.device).long()
            out.index_copy_(0, recv_rows, recv)
            filled.index_fill_(0, recv_rows.to(device=filled.device), True)
    if not bool(torch.all(filled).item()):
        missing = int((~filled).sum().item())
        local_count = int(collect.local_endpoint_rows.numel()) if collect.local_endpoint_rows is not None else 0
        remote_count = int(collect.remote_endpoint_rows.numel()) if collect.remote_endpoint_rows is not None else 0
        raise RuntimeError(
            "endpoint_collect route is missing remote endpoint embeddings: "
            f"num_endpoints={num_endpoints}, filled={int(filled.sum().item())}, "
            f"missing={missing}, local={local_count}, remote={remote_count}"
        )
    return {
        name: out[int(begin) : int(end)]
        for name, (begin, end) in collect.groups.items()
    }


def _debug_check_endpoint_rows(name: str, rows: Tensor | None, embeddings: Tensor) -> None:
    if os.environ.get("STARRYGL_DEBUG_ENDPOINT_ROWS") != "1" or rows is None or int(rows.numel()) == 0:
        return
    rows = rows.long()
    low = int(rows.min().item())
    high = int(rows.max().item())
    limit = int(embeddings.shape[0])
    if low < 0 or high >= limit:
        raise RuntimeError(
            f"invalid endpoint rows for {name}: min={low}, max={high}, "
            f"embedding_rows={limit}, count={int(rows.numel())}"
        )


def _collect_remote_endpoint_embeddings(block: GraphBlock, embeddings: Tensor, collect: EndpointCollectRoute) -> tuple[Tensor, Tensor] | None:
    remote_nodes = collect.remote_endpoint_nodes
    remote_rows = collect.remote_endpoint_rows
    if remote_nodes is None or remote_rows is None:
        remote_nodes = torch.empty(0, dtype=torch.long)
        remote_rows = torch.empty(0, dtype=torch.long)
    comm = block.cache.get("comm")
    if comm is None:
        if int(remote_nodes.numel()) == 0:
            return None
        raise RuntimeError("remote endpoint_collect requires a CommScheduler in block.cache['comm']")
    from starrygl.executor.runtime.comm import Route, _all_to_all_counts

    world_size = int(comm.world_size)
    if world_size <= 1:
        return None if int(remote_nodes.numel()) == 0 else _local_remote_endpoint_error()
    node_dist_index = collect.node_dist_index
    if node_dist_index is None:
        return None
    remote_nodes = remote_nodes.long().to(device=embeddings.device, non_blocking=True)
    remote_rows = remote_rows.long().to(device=embeddings.device, non_blocking=True)
    owners = _dist_part(node_dist_index.to(device=embeddings.device).long().index_select(0, remote_nodes)) if int(remote_nodes.numel()) else remote_nodes.new_empty((0,))
    order = torch.argsort(owners, stable=True) if int(owners.numel()) else remote_nodes.new_empty((0,))
    ordered_owners = owners.index_select(0, order) if int(owners.numel()) else owners
    send_counts = torch.bincount(ordered_owners.long().cpu(), minlength=world_size).to(dtype=torch.long)
    recv_counts = _all_to_all_counts(send_counts, group=comm.group)
    request_route = Route(
        send_sizes=tuple(int(v) for v in send_counts.tolist()),
        recv_sizes=tuple(int(v) for v in recv_counts.tolist()),
        send_index=order,
    )
    recv_nodes = comm.finish_push(comm.launch_push(request_route, remote_nodes, name="endpoint_request:nodes"))
    response = _embedding_rows_for_output_nodes(block, embeddings, recv_nodes.long())
    response_route = Route(
        send_sizes=tuple(int(v) for v in recv_counts.tolist()),
        recv_sizes=tuple(int(v) for v in send_counts.tolist()),
        send_index=None,
    )
    recv_values = comm.finish_push(comm.launch_push(response_route, response.contiguous(), name="endpoint_response:embeddings"))
    return remote_rows.index_select(0, order).to(device=recv_values.device), recv_values


def _embedding_rows_for_output_nodes(block: GraphBlock, embeddings: Tensor, nodes: Tensor) -> Tensor:
    if int(nodes.numel()) == 0:
        return embeddings.new_empty((0, *embeddings.shape[1:]))
    rows = _dst_only_rows(block, nodes.to(device=embeddings.device).long(), embeddings.device)
    if bool(torch.any(rows < 0).item()):
        raise RuntimeError("requested endpoint embedding is not present in local output layout")
    return embeddings.index_select(0, rows)


def _dst_only_rows(block: GraphBlock, node_ids: Tensor, device: torch.device) -> Tensor:
    ids = node_ids.long()
    nodes = block.dst_nodes.to(device=device).long()
    if int(ids.numel()) == 0:
        return ids.new_empty((0,))
    return compact_lookup_rows(nodes, ids)


def _dist_part(value: Tensor) -> Tensor:
    return value.long() >> 48


def _debug_check_graph_rows(block: GraphBlock, x_src: Tensor, *, src: Tensor, dst: Tensor, where: str) -> None:
    if os.environ.get("STARRYGL_DEBUG_GRAPH_ROWS") != "1":
        return
    if int(src.numel()) > 0 and int(src.max().item()) >= int(x_src.shape[0]):
        raise RuntimeError(
            f"{where} source row exceeds x_src rows: "
            f"src_max={int(src.max().item())}, x_rows={int(x_src.shape[0])}, "
            f"num_src={int(block.num_src or block.src_nodes.numel())}, "
            f"num_dst={int(block.num_dst or block.dst_nodes.numel())}, "
            f"snapshot_id={block.cache.get('snapshot_id')}, "
            f"chunk_limited={block.cache.get('chunk_limited')}"
        )
    if int(dst.numel()) > 0 and int(dst.max().item()) >= int(block.num_dst or block.dst_nodes.numel()):
        raise RuntimeError(
            f"{where} dst row exceeds num_dst: "
            f"dst_max={int(dst.max().item())}, num_dst={int(block.num_dst or block.dst_nodes.numel())}, "
            f"snapshot_id={block.cache.get('snapshot_id')}, "
            f"chunk_limited={block.cache.get('chunk_limited')}"
        )


def _local_remote_endpoint_error():
    raise RuntimeError("remote endpoint nodes are not supported without distributed collectives")


def state_delta_values(batch: Batch, embeddings: Tensor) -> tuple[Tensor, Tensor] | None:
    rows, node_ids = target_rows(batch, int(embeddings.shape[0]))
    if int(rows.numel()) == 0:
        return None
    rows = rows.to(device=embeddings.device)
    return node_ids.to(device=embeddings.device), embeddings.detach().index_select(0, rows)


def event_state_values(batch: Batch, block: GraphBlock, embeddings: Tensor) -> tuple[Tensor, Tensor] | None:
    tgt = target(batch)
    if tgt is None or tgt.pos_src is None or tgt.pos_dst is None:
        return None
    nodes = torch.unique(torch.cat((tgt.pos_src.long(), tgt.pos_dst.long()), dim=0), sorted=True)
    if int(nodes.numel()) == 0:
        return None
    rows = _node_rows(block, nodes.to(device=embeddings.device), embeddings.device)
    return nodes.to(device=embeddings.device), embeddings.detach().index_select(0, rows)


def edge_rows(block: GraphBlock, *, device: torch.device) -> tuple[Tensor, Tensor]:
    if block.row is not None and block.col is not None:
        return block.row.to(device=device).long(), block.col.to(device=device).long()
    cache_key = f"edge_rows:{str(device)}"
    cached = block.cache.get(cache_key)
    if isinstance(cached, tuple) and len(cached) == 2:
        return cached[0], cached[1]
    if block.indptr is None or block.indices is None:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    indptr = block.indptr.to(device=device).long()
    indices = block.indices.to(device=device).long()
    counts = indptr[1:] - indptr[:-1]
    primary = torch.repeat_interleave(torch.arange(int(counts.numel()), dtype=torch.long, device=device), counts)
    if block.is_csc:
        out = (indices, primary)
    else:
        out = (primary, indices)
    block.cache[cache_key] = out
    return out


def _edge_gcn_norm(
    block: GraphBlock,
    *,
    src: Tensor,
    dst: Tensor,
    x_src: Tensor,
    num_dst: int,
    add_self_loops: bool,
) -> Tensor:
    norm = block.edata.get("gcn_norm")
    if isinstance(norm, Tensor) and int(norm.numel()) == int(src.numel()):
        return norm.to(device=x_src.device, dtype=x_src.dtype)
    weight = block.edata.get("w")
    if isinstance(weight, Tensor) and int(weight.numel()) == int(src.numel()):
        edge_weight = weight.to(device=x_src.device, dtype=x_src.dtype).reshape(-1)
    else:
        edge_weight = x_src.new_ones(int(src.numel()))
    src_degree = x_src.new_zeros(int(x_src.shape[0]))
    dst_degree = x_src.new_zeros(int(num_dst))
    src_degree.index_add_(0, src, edge_weight)
    dst_degree.index_add_(0, dst, edge_weight)
    if bool(add_self_loops) and int(x_src.shape[0]) >= int(num_dst):
        src_degree[:num_dst] += 1.0
        dst_degree += 1.0
    out = edge_weight * torch.rsqrt(src_degree.index_select(0, src) * dst_degree.index_select(0, dst))
    return out.nan_to_num_(0.0)


def _self_gcn_norm(block: GraphBlock, *, x_src: Tensor, num_dst: int) -> Tensor:
    norm = block.edata.get("self_gcn_norm")
    if isinstance(norm, Tensor) and int(norm.numel()) == int(num_dst):
        return norm.to(device=x_src.device, dtype=x_src.dtype)
    src, dst = edge_rows(block, device=x_src.device)
    weight = block.edata.get("w")
    if isinstance(weight, Tensor) and int(weight.numel()) == int(src.numel()):
        edge_weight = weight.to(device=x_src.device, dtype=x_src.dtype).reshape(-1)
    else:
        edge_weight = x_src.new_ones(int(src.numel()))
    src_degree = x_src.new_ones(int(x_src.shape[0]))
    dst_degree = x_src.new_ones(int(num_dst))
    if int(src.numel()) > 0:
        src_degree.index_add_(0, src, edge_weight)
        dst_degree.index_add_(0, dst, edge_weight)
    return torch.rsqrt(src_degree[:num_dst] * dst_degree).nan_to_num_(0.0)


def _sparse_gcn_aggregate(
    block: GraphBlock,
    x_src: Tensor,
    *,
    src: Tensor,
    dst: Tensor,
    norm: Tensor | None,
    num_dst: int,
) -> Tensor | None:
    if not bool(block.cache.get("use_sparse_tensor_gcn", False)):
        return None
    try:
        from torch_sparse import SparseTensor, matmul
    except Exception:
        return None
    key = f"sparse_gcn:{x_src.device}:{x_src.dtype}:{int(src.numel())}:{int(num_dst)}:{int(x_src.shape[0])}"
    adj = block.cache.get(key)
    if adj is None:
        value = (
            norm.to(device=x_src.device, dtype=x_src.dtype)
            if isinstance(norm, Tensor)
            else torch.ones(int(src.numel()), dtype=x_src.dtype, device=x_src.device)
        )
        adj = SparseTensor(
            row=dst.to(device=x_src.device).long(),
            col=src.to(device=x_src.device).long(),
            value=value,
            sparse_sizes=(int(num_dst), int(x_src.shape[0])),
        )
        block.cache[key] = adj
    return matmul(adj, x_src)


def _dgl_gcn_aggregate(
    block: GraphBlock,
    x_src: Tensor,
    *,
    src: Tensor,
    dst: Tensor,
    norm: Tensor | None,
    num_dst: int,
) -> Tensor | None:
    if not bool(block.cache.get("use_dgl_gcn", False)):
        return None
    try:
        import dgl
    except Exception:
        return None
    key = f"dgl_gcn:{x_src.device}:{int(src.numel())}:{int(num_dst)}:{int(x_src.shape[0])}"
    graph = block.cache.get(key)
    if graph is None:
        graph = dgl.graph(
            (src.to(device=x_src.device).long(), dst.to(device=x_src.device).long()),
            num_nodes=max(int(x_src.shape[0]), int(num_dst)),
            device=x_src.device,
        )
        block.cache[key] = graph
    if isinstance(norm, Tensor):
        out = dgl.ops.u_mul_e_sum(
            graph,
            x_src,
            norm.to(device=x_src.device, dtype=x_src.dtype).reshape(-1),
        )
    else:
        out = dgl.ops.copy_u_sum(graph, x_src)
    return out[:num_dst]


NormalizedGraphConv = GCNConv
NormalizedGCN = GCN


def _positive_rows(tgt: TaskTarget, block: GraphBlock, device: torch.device) -> tuple[Tensor, Tensor]:
    route = tgt.target_route
    if route is not None and route.pos_src_rows is not None and route.pos_dst_rows is not None:
        return route.pos_src_rows.to(device=device).long(), route.pos_dst_rows.to(device=device).long()
    return _node_rows(block, tgt.pos_src.to(device=device), device), _node_rows(block, tgt.pos_dst.to(device=device), device)


def _node_rows(block: GraphBlock, node_ids: Tensor, device: torch.device) -> Tensor:
    ids = node_ids.long()
    nodes = block.dst_nodes if int(block.dst_nodes.numel()) else block.src_nodes
    nodes = nodes.to(device=device).long()
    if int(nodes.numel()) == 0:
        return ids.new_empty((0,))
    out = compact_lookup_rows(nodes, ids)
    if bool(torch.any(out < 0).item()) and not torch.equal(block.src_nodes.to(device=device), nodes):
        nodes = block.src_nodes.to(device=device).long()
        out = compact_lookup_rows(nodes, ids)
    if bool(torch.any(out < 0).item()):
        raise KeyError("target node is not materialized in graph block")
    return out


__all__ = [
    "EdgeScore",
    "GCN",
    "GCNConv",
    "MeanGraphConv",
    "NormalizedGCN",
    "NormalizedGraphConv",
    "edge_scores",
    "event_state_values",
    "feature_for_window",
    "first_block",
    "is_edge_task",
    "is_node_task",
    "state_delta_values",
    "target_rows",
    "window_blocks",
]
