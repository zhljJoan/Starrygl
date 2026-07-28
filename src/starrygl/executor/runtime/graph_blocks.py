from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from starrygl.utils.index import compact_lookup_rows
from starrygl.view import GraphBlock


def empty_sample_block(root_nodes: Tensor) -> GraphBlock:
    empty = root_nodes.new_empty((0,))
    roots = root_nodes.long()
    return GraphBlock(
        src_nodes=roots,
        dst_nodes=roots,
        edge_ids=empty,
        format="csc",
        indptr=torch.zeros(int(roots.numel()) + 1, dtype=torch.long, device=roots.device),
        indices=empty,
        row=empty,
        col=empty,
        num_src=int(roots.numel()),
        num_dst=int(roots.numel()),
        exec_mode="LOCAL_SAMPLE",
    )


def normalize_mfg_blocks(blocks: Sequence[GraphBlock]) -> tuple[GraphBlock, ...]:
    return drop_trailing_empty_blocks(ordered_mfg_blocks(tuple(blocks)))


def ordered_mfg_blocks(blocks: tuple[GraphBlock, ...]) -> tuple[GraphBlock, ...]:
    if len(blocks) <= 1 or mfg_chain_matches(blocks):
        return blocks
    reversed_blocks = tuple(reversed(blocks))
    if mfg_chain_matches(reversed_blocks):
        return reversed_blocks
    return blocks


def mfg_chain_matches(blocks: tuple[GraphBlock, ...]) -> bool:
    return all(torch.equal(blocks[i].dst_nodes.long(), blocks[i + 1].src_nodes.long()) for i in range(len(blocks) - 1))


def drop_trailing_empty_blocks(blocks: tuple[GraphBlock, ...]) -> tuple[GraphBlock, ...]:
    keep = len(blocks)
    while keep > 1:
        block = blocks[keep - 1]
        if int(block.dst_nodes.numel()) != 0 or int(block.edge_ids.numel()) != 0:
            break
        keep -= 1
    return blocks[:keep]


def native_feature_block(blocks: Sequence[GraphBlock]) -> GraphBlock:
    return blocks[0]


def native_target_block(blocks: Sequence[GraphBlock]) -> GraphBlock:
    return blocks[-1]


def sampled_feature_graph(blocks: Sequence[GraphBlock]) -> GraphBlock:
    if len(blocks) <= 1:
        return native_feature_block(blocks)
    pieces = [block.src_nodes.long() for block in blocks if int(block.src_nodes.numel()) > 0]
    if not pieces:
        return native_feature_block(blocks)
    nodes = torch.unique(torch.cat(pieces, dim=0), sorted=True)
    empty = nodes.new_empty((0,))
    return GraphBlock(
        src_nodes=nodes,
        dst_nodes=nodes,
        edge_ids=empty,
        format="native",
        row=empty,
        col=empty,
        edge_index=torch.empty((2, 0), dtype=torch.long, device=nodes.device),
        num_src=int(nodes.numel()),
        num_dst=int(nodes.numel()),
        exec_mode="LOCAL_SAMPLE_FEATURE_TABLE",
    )


def sampled_edge_ids(blocks: Sequence[GraphBlock]) -> Tensor:
    values = [block.edge_ids.long() for block in blocks if int(block.edge_ids.numel())]
    if not values:
        return torch.empty(0, dtype=torch.long)
    return torch.unique(torch.cat(values, dim=0), sorted=True)


def unique_mfg_edge_ids(mfgs: Sequence[Sequence[GraphBlock]]) -> Tensor | None:
    pieces = []
    for window in mfgs:
        for block in window:
            edge_ids = getattr(block, "edge_ids", None)
            if isinstance(edge_ids, Tensor) and int(edge_ids.numel()) > 0:
                pieces.append(edge_ids.long())
    if not pieces:
        return None
    return torch.unique(torch.cat(pieces, dim=0), sorted=True)


def event_rows_to_graph_block(view: Mapping[str, Any], edge_rows: Tensor, extra_nodes: Tensor | None = None) -> GraphBlock:
    src = view["src"].index_select(0, edge_rows).long()
    dst = view["dst"].index_select(0, edge_rows).long()
    edge_ids = view["edge_ids"].index_select(0, edge_rows).long()
    node_pieces = [src, dst]
    if extra_nodes is not None and int(extra_nodes.numel()) > 0:
        node_pieces.append(extra_nodes.long())
    nodes = torch.unique(torch.cat(node_pieces, dim=0), sorted=True) if node_pieces else torch.empty(0, dtype=torch.long)
    local_src, local_dst = local_edge_index(nodes, src, dst)
    edata = {}
    if "ts" in view:
        edata["ts"] = view["ts"].index_select(0, edge_rows)
    return GraphBlock(
        src_nodes=nodes,
        dst_nodes=nodes,
        edge_ids=edge_ids,
        format="coo",
        row=local_src,
        col=local_dst,
        edge_index=(
            torch.stack((local_src, local_dst), dim=0)
            if int(local_src.numel())
            else torch.empty((2, 0), dtype=torch.long, device=nodes.device)
        ),
        num_src=int(nodes.numel()),
        num_dst=int(nodes.numel()),
        edata=edata,
        exec_mode="LOCAL_EVENT",
    )


def root_nodes_to_graph_block(root_nodes: Tensor, root_ts: Tensor | None = None) -> GraphBlock:
    nodes = torch.unique(root_nodes.long(), sorted=True) if int(root_nodes.numel()) else root_nodes.new_empty((0,))
    empty = nodes.new_empty((0,))
    srcdata = {}
    if root_ts is not None and int(root_nodes.numel()) > 0:
        unique_nodes, inverse = torch.unique(root_nodes.long(), sorted=True, return_inverse=True)
        pos = torch.arange(int(root_nodes.numel()), dtype=torch.long, device=root_nodes.device)
        latest = torch.full((int(unique_nodes.numel()),), -1, dtype=torch.long, device=root_nodes.device)
        latest.scatter_reduce_(0, inverse, pos, reduce="amax", include_self=True)
        srcdata["ts"] = root_ts.to(device=root_nodes.device).reshape(-1).index_select(0, latest.to(device=root_nodes.device))
        nodes = unique_nodes
    return GraphBlock(
        src_nodes=nodes,
        dst_nodes=nodes,
        edge_ids=empty,
        format="coo",
        row=empty,
        col=empty,
        edge_index=torch.empty((2, 0), dtype=torch.long, device=nodes.device),
        num_src=int(nodes.numel()),
        num_dst=int(nodes.numel()),
        srcdata=srcdata,
        edata={},
        exec_mode="LOCAL_EVENT",
    )


def snapshot_row_to_graph_block(
    row: Mapping[str, Any],
    *,
    attach_reverse: bool = True,
    precompute_edge_rows: bool = False,
    use_sparse_gcn: bool = False,
    use_dgl_gcn: bool = False,
) -> GraphBlock:
    edge_row = edge_col = None
    if bool(precompute_edge_rows) and "indptr" in row and "indices" in row:
        counts = row["indptr"].long()[1:] - row["indptr"].long()[:-1]
        edge_col = torch.repeat_interleave(
            torch.arange(int(counts.numel()), dtype=torch.long, device=row["indices"].device),
            counts,
        )
        edge_row = row["indices"].long()
    block = GraphBlock(
        src_nodes=row["src_nodes"].long(),
        dst_nodes=row["dst_nodes"].long(),
        edge_ids=row["edge_ids"].long(),
        format="csc",
        indptr=row["indptr"].long(),
        indices=row["indices"].long(),
        row=edge_row,
        col=edge_col,
        num_src=int(row["src_nodes"].numel()),
        num_dst=int(row["dst_nodes"].numel()),
        edata={"ts": row["ts"]} if "ts" in row else {},
        route=row.get("route"),
        exec_mode="DISTRIBUTED_FULL" if store_world_size(row) > 1 else "LOCAL_FULL",
    )
    if "edge_gcn_norm" in row:
        block.edata["gcn_norm"] = row["edge_gcn_norm"].float()
    if "self_gcn_norm" in row:
        block.edata["self_gcn_norm"] = row["self_gcn_norm"].float()
    block.cache["snapshot_id"] = int(row.get("snapshot_id", 0))
    block.cache["chunk_limited"] = bool(row.get("chunk_limited", False))
    if "edge_feature_ids" in row:
        block.cache["edge_feature_ids"] = row["edge_feature_ids"].long()
    if "src_feature_row" in row:
        block.cache["src_feature_row"] = row["src_feature_row"].long()
    if bool(use_sparse_gcn):
        block.cache["use_sparse_tensor_gcn"] = True
    if bool(use_dgl_gcn):
        block.cache["use_dgl_gcn"] = True
    src_state_rows = row.get("src_feature_row")
    block.cache["src_state_rows"] = (
        src_state_rows.long()
        if isinstance(src_state_rows, Tensor) and int(src_state_rows.numel()) == int(block.num_src or 0)
        else row["src_nodes"].long()
    )
    dst_state_rows = row.get("dst_feature_row")
    block.cache["dst_state_rows"] = (
        dst_state_rows.long()
        if isinstance(dst_state_rows, Tensor) and int(dst_state_rows.numel()) == int(block.num_dst or 0)
        else row["dst_nodes"].long()
    )
    if bool(attach_reverse):
        attach_reverse_direction(block)
    return block


def snapshot_graph_block(
    row: Mapping[str, Any],
    *,
    attach_reverse: bool,
    precompute_edge_rows: bool = False,
    use_sparse_gcn: bool = False,
    use_dgl_gcn: bool = False,
) -> GraphBlock:
    return snapshot_row_to_graph_block(
        row,
        attach_reverse=bool(attach_reverse),
        precompute_edge_rows=bool(precompute_edge_rows),
        use_sparse_gcn=bool(use_sparse_gcn),
        use_dgl_gcn=bool(use_dgl_gcn),
    )


def move_graph_block(block: GraphBlock, device: torch.device) -> GraphBlock:
    return GraphBlock(
        src_nodes=block.src_nodes.to(device=device),
        dst_nodes=block.dst_nodes.to(device=device),
        edge_ids=block.edge_ids.to(device=device),
        format=block.format,
        indptr=None if block.indptr is None else block.indptr.to(device=device),
        indices=None if block.indices is None else block.indices.to(device=device),
        row=None if block.row is None else block.row.to(device=device),
        col=None if block.col is None else block.col.to(device=device),
        edge_index=None if block.edge_index is None else block.edge_index.to(device=device),
        num_src=block.num_src,
        num_dst=block.num_dst,
        srcdata=_move_mapping_tensors(block.srcdata, device),
        dstdata=_move_mapping_tensors(block.dstdata, device),
        edata=_move_mapping_tensors(block.edata, device),
        cache={
            key: value.to(device=device) if isinstance(value, Tensor) and move_cache_tensor(key) else value
            for key, value in block.cache.items()
        },
        route=block.route,
        exec_mode=block.exec_mode,
    )


def attach_reverse_direction(block: GraphBlock) -> None:
    if block.indptr is None or block.indices is None:
        return
    num_dst = int(block.num_dst or block.dst_nodes.numel())
    if num_dst <= 0 or int(block.indices.numel()) == 0:
        empty = block.indices.new_empty((0,))
        block.cache["reverse_row"] = empty
        block.cache["reverse_col"] = empty
        return
    counts = block.indptr[1:] - block.indptr[:-1]
    forward_dst = torch.repeat_interleave(torch.arange(num_dst, dtype=torch.long, device=block.indices.device), counts)
    forward_src = block.indices.long()
    keep = forward_src < num_dst
    if bool(torch.any(keep).item()):
        keep_index = torch.nonzero(keep, as_tuple=True)[0]
        reverse_row = forward_dst.index_select(0, keep_index).long()
        reverse_col = forward_src.index_select(0, keep_index).long()
        block.cache["reverse_row"] = reverse_row
        block.cache["reverse_col"] = reverse_col
        deg = torch.bincount(reverse_col.cpu(), minlength=num_dst).clamp_min_(1).to(dtype=torch.float32)
        block.edata["reverse_gcn_norm"] = deg.index_select(0, reverse_col.cpu()).reciprocal()
    else:
        empty = block.indices.new_empty((0,))
        block.cache["reverse_row"] = empty
        block.cache["reverse_col"] = empty
        block.edata["reverse_gcn_norm"] = torch.empty(0, dtype=torch.float32)


def local_edge_index(nodes: Tensor, src: Tensor, dst: Tensor) -> tuple[Tensor, Tensor]:
    if int(nodes.numel()) == 0:
        empty = torch.empty(0, dtype=torch.long, device=nodes.device)
        return empty, empty
    return compact_lookup_rows(nodes, src), compact_lookup_rows(nodes, dst)


def store_world_size(row: Mapping[str, Any]) -> int:
    route = row.get("route")
    if isinstance(route, Mapping) and "send_sizes" in route:
        return len(route["send_sizes"])
    return 1


def move_cache_tensor(key: object) -> bool:
    name = str(key)
    return not (name.startswith("node_row_map:") or name == "node_dist_index")


def _move_mapping_tensors(values: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device=device) if isinstance(value, Tensor) else value
        for key, value in values.items()
    }


__all__ = [
    "attach_reverse_direction",
    "drop_trailing_empty_blocks",
    "empty_sample_block",
    "event_rows_to_graph_block",
    "local_edge_index",
    "mfg_chain_matches",
    "move_cache_tensor",
    "move_graph_block",
    "native_feature_block",
    "native_target_block",
    "normalize_mfg_blocks",
    "ordered_mfg_blocks",
    "root_nodes_to_graph_block",
    "sampled_edge_ids",
    "sampled_feature_graph",
    "snapshot_graph_block",
    "snapshot_row_to_graph_block",
    "store_world_size",
    "unique_mfg_edge_ids",
]
