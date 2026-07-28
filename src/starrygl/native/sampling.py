from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from starrygl.batch import Batch, BatchMeta
from starrygl.view import GraphBlock


class NativeSamplingUnavailable(RuntimeError):
    pass


_NATIVE_UTILS_MODULE: Any | None = None
_NATIVE_UTILS_LOAD_FAILED = False


@dataclass
class NativeTemporalSampler:
    native_sampler: Any
    output: str = "compact"
    materialize_col: bool = True
    edge_id_map: Tensor | None = None
    deduplicate_edges: bool = True
    deduplicate_nodes: bool = False
    approximate_node_compaction: bool = False
    native_deduplicates_nodes: bool = False
    profile_stats: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_graph(
        cls,
        graph: Mapping[str, Any],
        *,
        fanouts: Sequence[int],
        num_layers: int | None = None,
        workers: int = 1,
        policy: str = "recent",
        local_part: int = 0,
        edge_part: Tensor | None = None,
        node_part: Tensor | None = None,
        node_is_hot: Tensor | None = None,
        probability: float = 1.0,
        graph_name: str = "starrygl_events",
        output: str = "compact",
        add_reverse_edges: bool = False,
        materialize_col: bool = True,
        deduplicate_edges: bool = True,
        deduplicate_nodes: bool = False,
        approximate_node_compaction: bool = False,
        seed: int | None = None,
    ) -> "NativeTemporalSampler":
        if bool(deduplicate_nodes) and not bool(approximate_node_compaction):
            raise ValueError(
                "deduplicate_nodes compacts sampled rows by node id and can merge "
                "different timestamps for the same node. Pass "
                "approximate_node_compaction=True only for models that explicitly "
                "accept node-id-level sampled MFG approximation."
            )
        src = torch.as_tensor(graph["src"], dtype=torch.long).cpu().contiguous()
        dst = torch.as_tensor(graph["dst"], dtype=torch.long).cpu().contiguous()
        edge_id_map = torch.as_tensor(graph.get("edge_ids", torch.arange(int(src.numel()))), dtype=torch.long).cpu().contiguous()
        edge_ids = torch.arange(int(src.numel()), dtype=torch.long)
        ts = graph.get("timestamps", graph.get("ts"))
        timestamps = None if ts is None else torch.as_tensor(ts, dtype=torch.long).cpu().contiguous()
        num_nodes = int(graph.get("num_nodes", _infer_num_nodes(src, dst)))
        if add_reverse_edges and int(src.numel()):
            src, dst = torch.cat((src, dst), dim=0).contiguous(), torch.cat((dst, src), dim=0).contiguous()
            edge_ids = torch.cat((edge_ids, edge_ids), dim=0).contiguous()
            edge_id_map = torch.cat((edge_id_map, edge_id_map), dim=0).contiguous()
            timestamps = None if timestamps is None else torch.cat((timestamps, timestamps), dim=0).contiguous()
            edge_part = None if edge_part is None else torch.cat((edge_part, edge_part), dim=0).contiguous()

        mod = _load_native_sampler_module()
        temporal_graph = mod.get_neighbors(
            str(graph_name),
            src,
            dst,
            int(num_nodes),
            0,
            edge_ids,
            None,
            None,
            None if timestamps is None else timestamps,
        )
        sampler = mod.ParallelSampler(
            temporal_graph,
            int(num_nodes),
            int(src.numel()),
            int(workers),
            [int(fanout) for fanout in fanouts],
            int(len(fanouts) if num_layers is None else num_layers),
            _normalize_native_policy(policy),
            int(local_part),
            _int_part(edge_part, int(src.numel())),
            _int_part(node_part, int(num_nodes)),
            _uint8_mask(node_is_hot, int(num_nodes)),
            float(probability),
        )
        if seed is not None:
            set_seed = getattr(sampler, "set_seed", None)
            if callable(set_seed):
                set_seed(int(seed))
        native_deduplicates_nodes = False
        set_compact_node_ids = getattr(sampler, "set_compact_node_ids", None)
        if bool(approximate_node_compaction) and callable(set_compact_node_ids):
            set_compact_node_ids(bool(deduplicate_nodes))
            native_deduplicates_nodes = bool(deduplicate_nodes)
        return cls(
            native_sampler=sampler,
            output=str(output),
            materialize_col=bool(materialize_col),
            edge_id_map=edge_id_map,
            deduplicate_edges=bool(deduplicate_edges) and not native_deduplicates_nodes,
            deduplicate_nodes=bool(deduplicate_nodes) and not native_deduplicates_nodes,
            approximate_node_compaction=bool(approximate_node_compaction),
            native_deduplicates_nodes=native_deduplicates_nodes,
        )

    def sample_blocks(self, root_nodes: Tensor, root_ts: Tensor | None = None) -> tuple[GraphBlock, ...]:
        roots = root_nodes.long().cpu().contiguous()
        timestamps = None if root_ts is None else root_ts.to(dtype=torch.long).cpu().contiguous()
        counter_before = _native_profile_counter_values(self.native_sampler)
        total_start = time.perf_counter()
        start = total_start
        self.native_sampler.neighbor_sample_from_nodes(roots, timestamps, None)
        neighbor_seconds = time.perf_counter() - start
        start = time.perf_counter()
        output = self._sampling_output(roots, timestamps)
        output_seconds = time.perf_counter() - start
        start = time.perf_counter()
        blocks = blocks_from_native_sampling_output(
            output,
            materialize_col=self.materialize_col,
            edge_id_map=self.edge_id_map,
            deduplicate_edges=self.deduplicate_edges,
            deduplicate_nodes=self.deduplicate_nodes,
        )
        block_build_seconds = time.perf_counter() - start
        total_seconds = time.perf_counter() - total_start
        sampled_edges = sum(int(block.edge_ids.numel()) for block in blocks)
        counter_after = _native_profile_counter_values(self.native_sampler)
        counter_delta = {
            name: float(value) - float(counter_before.get(name, 0.0))
            for name, value in counter_after.items()
        }
        last = {
            "native_root_count": float(roots.numel()),
            "native_root_ts_count": 0.0 if timestamps is None else float(timestamps.numel()),
            "native_neighbor_sample_seconds": float(neighbor_seconds),
            "native_sampling_output_seconds": float(output_seconds),
            "native_block_build_seconds": float(block_build_seconds),
            "native_sample_total_seconds": float(total_seconds),
            "native_sample_blocks": float(len(blocks)),
            "native_sample_edges": float(sampled_edges),
            "sampler_materialize_col_enabled": 1.0 if self.materialize_col else 0.0,
        }
        for name, value in counter_delta.items():
            if value == 0:
                continue
            last[f"native_counter_{name}"] = float(value)
        self.profile_stats.update({f"last_{key}": value for key, value in last.items()})
        for key, value in last.items():
            self.profile_stats[key] = self.profile_stats.get(key, 0.0) + float(value)
        self.profile_stats["sampler_blocks"] = self.profile_stats.get("sampler_blocks", 0.0) + float(len(blocks))
        self.profile_stats["sampler_edges"] = self.profile_stats.get("sampler_edges", 0.0) + float(sampled_edges)
        return blocks

    def _sampling_output(self, root_nodes: Tensor, root_ts: Tensor | None) -> Any:
        if self.output == "parallel" and hasattr(self.native_sampler, "get_sampling_output_parallel"):
            return self.native_sampler.get_sampling_output_parallel(root_nodes, root_ts)
        if self.output in {"compact", "compact_raw_edges"} and hasattr(self.native_sampler, "get_sampling_output_compact"):
            set_raw_edges = getattr(self.native_sampler, "set_compact_raw_edge_ids", None)
            if callable(set_raw_edges):
                set_raw_edges(self.output == "compact_raw_edges")
            return self.native_sampler.get_sampling_output_compact(root_nodes, root_ts)
        if hasattr(self.native_sampler, "get_sampling_output"):
            return self.native_sampler.get_sampling_output(root_nodes, root_ts)
        raise NativeSamplingUnavailable("native sampler does not expose a sampling output method")

    def reset_profile_stats(self) -> None:
        self.profile_stats.clear()
        for name in _native_profile_counter_names(self.native_sampler):
            try:
                setattr(self.native_sampler, name, 0.0)
            except Exception:
                pass

    def pop_profile_stats(self) -> dict[str, float]:
        out = {key: float(value) for key, value in self.profile_stats.items()}
        self.profile_stats.clear()
        for name in _native_profile_counter_names(self.native_sampler):
            try:
                out[name] = float(getattr(self.native_sampler, name))
            except Exception:
                continue
        out.setdefault("sampler_materialize_col_enabled", 0.0)
        return out


def blocks_from_native_sampling_output(
    output: Any,
    *,
    materialize_col: bool = True,
    edge_id_map: Tensor | None = None,
    deduplicate_edges: bool = True,
    deduplicate_nodes: bool = False,
) -> tuple[GraphBlock, ...]:
    node_gids = _optional_tensor_field(output, "node_gids")
    node_ts = _optional_tensor_field(output, "node_ts")
    edge_gids = _optional_tensor_field(output, "edge_gids")
    return tuple(
        graph_block_from_native_mfg(
            mfg,
            node_gids=node_gids,
            node_ts=node_ts,
            edge_gids=edge_gids,
            edge_id_map=edge_id_map,
            materialize_col=materialize_col,
            deduplicate_edges=deduplicate_edges,
            deduplicate_nodes=deduplicate_nodes,
        )
        for mfg in output.mfgs
    )


def batch_from_native_sampling_output(
    output: Any,
    *,
    features: Mapping[str, Any] | None = None,
    targets: Mapping[str, Any] | None = None,
    meta: BatchMeta | None = None,
    materialize_col: bool = False,
    edge_id_map: Tensor | None = None,
    deduplicate_edges: bool = True,
    deduplicate_nodes: bool = False,
) -> Batch:
    blocks = blocks_from_native_sampling_output(
        output,
        materialize_col=materialize_col,
        edge_id_map=edge_id_map,
        deduplicate_edges=deduplicate_edges,
        deduplicate_nodes=deduplicate_nodes,
    )
    meta_values = dict(meta.values) if meta is not None else {}
    for name in ("hydration_node_ids", "hydration_src_rows"):
        value = _optional_tensor_field(output, name)
        if value is not None:
            meta_values[name] = value.long()
    batch_meta = BatchMeta(
        rank=None if meta is None else meta.rank,
        epoch=None if meta is None else meta.epoch,
        step=None if meta is None else meta.step,
        values=meta_values,
    )
    return Batch(
        mode="sampled",  # type: ignore[arg-type]
        features={} if features is None else features,
        targets={} if targets is None else targets,
        blocks=blocks,
        num_layers=len(blocks),
        meta=batch_meta,
    )


def graph_block_from_native_mfg(
    mfg: Any,
    *,
    node_gids: Tensor | None = None,
    node_ts: Tensor | None = None,
    edge_gids: Tensor | None = None,
    edge_id_map: Tensor | None = None,
    materialize_col: bool = True,
    deduplicate_edges: bool = True,
    deduplicate_nodes: bool = False,
) -> GraphBlock:
    dst_lids = _tensor_field(mfg, "dst_lids")
    src_lids = _tensor_field(mfg, "src_lids")
    indptr = _tensor_field(mfg, "csc_indptr")
    indices = _tensor_field(mfg, "csc_indices")
    edge_lids = _tensor_field(mfg, "edge_lids")
    delta_t = _optional_tensor_field(mfg, "delta_t")
    raw_src_nodes = int(src_lids.numel())
    raw_dst_nodes = int(dst_lids.numel())
    num_dst = int(dst_lids.numel())
    col = None
    if materialize_col:
        counts = indptr[1:] - indptr[:-1]
        col = torch.repeat_interleave(torch.arange(num_dst, dtype=torch.long, device=indptr.device), counts)
    raw_edges = int(edge_lids.numel())
    if bool(deduplicate_edges) and raw_edges > 1:
        native_dedup = _native_deduplicate_csc_edges(indptr, edge_lids)
        if native_dedup is not None:
            keep_index, new_indptr = native_dedup
            keep_index = keep_index.to(device=edge_lids.device)
            if int(keep_index.numel()) != raw_edges:
                indices = indices.index_select(0, keep_index)
                edge_lids = edge_lids.index_select(0, keep_index)
                if col is not None:
                    col = col.index_select(0, keep_index)
                if delta_t is not None:
                    delta_t = delta_t.index_select(0, keep_index)
                indptr = new_indptr.to(device=indptr.device)
                if col is None and bool(materialize_col):
                    counts = indptr[1:] - indptr[:-1]
                    col = torch.repeat_interleave(torch.arange(num_dst, dtype=torch.long, device=indptr.device), counts)
        else:
            if col is None:
                counts = indptr[1:] - indptr[:-1]
                col = torch.repeat_interleave(torch.arange(num_dst, dtype=torch.long, device=indptr.device), counts)
            keep = _first_occurrence_mask(_dedup_key(col.long(), edge_lids.long()))
            if int(keep.sum().item()) != raw_edges:
                keep_index = keep.nonzero(as_tuple=True)[0]
                indices = indices.index_select(0, keep_index)
                edge_lids = edge_lids.index_select(0, keep_index)
                col = col.index_select(0, keep_index)
                if delta_t is not None:
                    delta_t = delta_t.index_select(0, keep_index)
                counts = torch.bincount(col.long(), minlength=num_dst)
                indptr = torch.empty(num_dst + 1, dtype=torch.long, device=counts.device)
                indptr[0] = 0
                indptr[1:] = torch.cumsum(counts, dim=0)
    src_nodes = _gather_if_index(node_gids, src_lids).long()
    dst_nodes = _gather_if_index(node_gids, dst_lids).long()
    src_ts = _gather_if_index(node_ts, src_lids) if node_ts is not None else None
    dst_ts = _gather_if_index(node_ts, dst_lids) if node_ts is not None else None
    if bool(deduplicate_nodes) and int(src_nodes.numel()) > 1:
        if col is None:
            counts = indptr[1:] - indptr[:-1]
            col = torch.repeat_interleave(torch.arange(num_dst, dtype=torch.long, device=indptr.device), counts)
        compact = _compact_csc_nodes(
            src_lids=src_lids,
            dst_lids=dst_lids,
            src_nodes=src_nodes,
            dst_nodes=dst_nodes,
            src_ts=src_ts,
            dst_ts=dst_ts,
            indptr=indptr,
            indices=indices,
            col=col,
            edge_lids=edge_lids,
            delta_t=delta_t,
            materialize_col=materialize_col,
        )
        src_nodes = compact["src_nodes"]
        dst_nodes = compact["dst_nodes"]
        src_ts = compact["src_ts"]
        dst_ts = compact["dst_ts"]
        indptr = compact["indptr"]
        indices = compact["indices"]
        col = compact["col"]
        edge_lids = compact["edge_lids"]
        delta_t = compact["delta_t"]
        num_dst = int(dst_nodes.numel())
        if bool(deduplicate_edges):
            indptr, indices, col, edge_lids, delta_t = _deduplicate_csc_edges(
                indptr=indptr,
                indices=indices,
                col=col,
                edge_lids=edge_lids,
                delta_t=delta_t,
                num_dst=num_dst,
                materialize_col=materialize_col,
            )
    edge_ids = _gather_if_index(edge_gids, edge_lids)
    if edge_id_map is not None and int(edge_ids.numel()) > 0:
        edge_ids = edge_id_map.index_select(0, edge_ids.cpu().long()).to(device=edge_ids.device)
    srcdata: dict[str, Tensor] = {}
    dstdata: dict[str, Tensor] = {}
    if node_ts is not None:
        srcdata["ts"] = src_ts
        dstdata["ts"] = dst_ts
    edata: dict[str, Tensor] = {}
    if delta_t is not None:
        edata["delta_t"] = delta_t
    deduped_edges = int(edge_lids.numel())
    return GraphBlock(
        src_nodes=src_nodes.long(),
        dst_nodes=dst_nodes.long(),
        edge_ids=edge_ids.long(),
        format="csc",
        indptr=indptr.long(),
        indices=indices.long(),
        row=indices.long(),
        col=col,
        num_src=int(src_nodes.numel()),
        num_dst=num_dst,
        srcdata=srcdata,
        dstdata=dstdata,
        edata=edata,
        cache={
            "raw_edge_count": raw_edges,
            "deduped_edge_count": deduped_edges,
            "raw_src_node_count": raw_src_nodes,
            "deduped_src_node_count": int(src_nodes.numel()),
            "raw_dst_node_count": raw_dst_nodes,
            "deduped_dst_node_count": int(dst_nodes.numel()),
            "src_node_ts_compacted": node_ts is not None and not bool(deduplicate_nodes),
            "dst_node_ts_compacted": node_ts is not None and not bool(deduplicate_nodes),
        },
        exec_mode="LOCAL_SAMPLE",
    )


def _first_occurrence_mask(values: Tensor) -> Tensor:
    pos = torch.arange(int(values.numel()), dtype=torch.long, device=values.device)
    unique, inverse = torch.unique(values, sorted=False, return_inverse=True)
    del unique
    first = torch.full((int(inverse.max().item()) + 1,), int(values.numel()), dtype=torch.long, device=values.device)
    first.scatter_reduce_(0, inverse, pos, reduce="amin", include_self=True)
    return first.index_select(0, inverse) == pos


def _dedup_key(col: Tensor, edge_lids: Tensor) -> Tensor:
    if int(edge_lids.numel()) == 0:
        return edge_lids.long()
    width = int(edge_lids.max().item()) + 1
    return col.long() * max(1, width) + edge_lids.long()


def _compact_csc_nodes(
    *,
    src_lids: Tensor,
    dst_lids: Tensor,
    src_nodes: Tensor,
    dst_nodes: Tensor,
    src_ts: Tensor | None,
    dst_ts: Tensor | None,
    indptr: Tensor,
    indices: Tensor,
    col: Tensor,
    edge_lids: Tensor,
    delta_t: Tensor | None,
    materialize_col: bool,
) -> dict[str, Tensor | None]:
    del src_lids, dst_lids
    dst_keep = _first_occurrence_mask(dst_nodes.long()) if int(dst_nodes.numel()) else torch.empty(0, dtype=torch.bool, device=dst_nodes.device)
    compact_dst_nodes = dst_nodes.index_select(0, dst_keep.nonzero(as_tuple=True)[0]) if int(dst_nodes.numel()) else dst_nodes
    compact_dst_ts = None if dst_ts is None else dst_ts.index_select(0, dst_keep.nonzero(as_tuple=True)[0])

    src_first = _first_occurrence_mask(src_nodes.long()) if int(src_nodes.numel()) else torch.empty(0, dtype=torch.bool, device=src_nodes.device)
    src_not_dst = ~_isin_int(src_nodes.long(), compact_dst_nodes.long()) if int(src_nodes.numel()) else src_first
    src_keep = src_first & src_not_dst
    src_keep_pos = src_keep.nonzero(as_tuple=True)[0]
    compact_src_nodes = torch.cat((compact_dst_nodes, src_nodes.index_select(0, src_keep_pos)), dim=0)
    if src_ts is None:
        compact_src_ts = None
    else:
        compact_src_ts = torch.cat((compact_dst_ts, src_ts.index_select(0, src_keep_pos)), dim=0) if compact_dst_ts is not None else src_ts.index_select(0, src_keep_pos)

    old_src_keys = src_nodes.index_select(0, indices.long()) if int(indices.numel()) else src_nodes.new_empty((0,))
    new_indices = _map_keys_to_rows(compact_src_nodes.long(), old_src_keys.long()) if int(old_src_keys.numel()) else indices.new_empty((0,))
    old_dst_keys = dst_nodes.index_select(0, col.long()) if int(col.numel()) else dst_nodes.new_empty((0,))
    new_col = _map_keys_to_rows(compact_dst_nodes.long(), old_dst_keys.long()) if int(old_dst_keys.numel()) else col.new_empty((0,))
    if int(new_col.numel()) > 1:
        order = torch.argsort(new_col, stable=True)
        new_col = new_col.index_select(0, order)
        new_indices = new_indices.index_select(0, order)
        edge_lids = edge_lids.index_select(0, order)
        if delta_t is not None:
            delta_t = delta_t.index_select(0, order)
    counts = torch.bincount(new_col.long(), minlength=int(compact_dst_nodes.numel())) if int(new_col.numel()) else torch.zeros(int(compact_dst_nodes.numel()), dtype=torch.long, device=indptr.device)
    new_indptr = torch.empty(int(compact_dst_nodes.numel()) + 1, dtype=torch.long, device=indptr.device)
    new_indptr[0] = 0
    new_indptr[1:] = torch.cumsum(counts, dim=0)
    return {
        "src_nodes": compact_src_nodes,
        "dst_nodes": compact_dst_nodes,
        "src_ts": compact_src_ts,
        "dst_ts": compact_dst_ts,
        "indptr": new_indptr,
        "indices": new_indices,
        "col": new_col if bool(materialize_col) else None,
        "edge_lids": edge_lids,
        "delta_t": delta_t,
    }


def _deduplicate_csc_edges(
    *,
    indptr: Tensor,
    indices: Tensor,
    col: Tensor | None,
    edge_lids: Tensor,
    delta_t: Tensor | None,
    num_dst: int,
    materialize_col: bool,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor, Tensor | None]:
    if int(edge_lids.numel()) <= 1:
        return indptr, indices, col, edge_lids, delta_t
    native_dedup = _native_deduplicate_csc_edges(indptr, edge_lids)
    if native_dedup is not None:
        keep_index, new_indptr = native_dedup
        if int(keep_index.numel()) == int(edge_lids.numel()):
            return indptr, indices, col if bool(materialize_col) else None, edge_lids, delta_t
        keep_index = keep_index.to(device=edge_lids.device)
        indices = indices.index_select(0, keep_index)
        edge_lids = edge_lids.index_select(0, keep_index)
        if col is not None:
            col = col.index_select(0, keep_index)
        elif bool(materialize_col):
            counts = new_indptr.to(device=indptr.device)[1:] - new_indptr.to(device=indptr.device)[:-1]
            col = torch.repeat_interleave(torch.arange(int(num_dst), dtype=torch.long, device=indptr.device), counts)
        if delta_t is not None:
            delta_t = delta_t.index_select(0, keep_index)
        return new_indptr.to(device=indptr.device), indices, col if bool(materialize_col) else None, edge_lids, delta_t
    if col is None:
        counts = indptr[1:] - indptr[:-1]
        col = torch.repeat_interleave(torch.arange(int(num_dst), dtype=torch.long, device=indptr.device), counts)
    keep = _first_occurrence_mask(_dedup_key(col.long(), edge_lids.long()))
    if int(keep.sum().item()) == int(edge_lids.numel()):
        return indptr, indices, col if bool(materialize_col) else None, edge_lids, delta_t
    keep_index = keep.nonzero(as_tuple=True)[0]
    indices = indices.index_select(0, keep_index)
    edge_lids = edge_lids.index_select(0, keep_index)
    col = col.index_select(0, keep_index)
    if delta_t is not None:
        delta_t = delta_t.index_select(0, keep_index)
    counts = torch.bincount(col.long(), minlength=int(num_dst))
    indptr = torch.empty(int(num_dst) + 1, dtype=torch.long, device=counts.device)
    indptr[0] = 0
    indptr[1:] = torch.cumsum(counts, dim=0)
    return indptr, indices, col if bool(materialize_col) else None, edge_lids, delta_t


def _native_deduplicate_csc_edges(indptr: Tensor, edge_lids: Tensor) -> tuple[Tensor, Tensor] | None:
    if indptr.device.type != "cpu" or edge_lids.device.type != "cpu":
        return None
    mod = _load_native_utils_module()
    if mod is None or not hasattr(mod, "deduplicate_csc_edges"):
        return None
    try:
        keep_index, new_indptr = mod.deduplicate_csc_edges(indptr.long().contiguous(), edge_lids.long().contiguous())
    except Exception:
        return None
    return keep_index.long(), new_indptr.long()


def _isin_int(values: Tensor, candidates: Tensor) -> Tensor:
    if int(values.numel()) == 0 or int(candidates.numel()) == 0:
        return torch.zeros_like(values, dtype=torch.bool)
    if _can_dense_map(values, candidates):
        size = int(torch.maximum(values.max(), candidates.max()).item()) + 1
        table = torch.zeros(size, dtype=torch.bool, device=values.device)
        table[candidates.long()] = True
        return table.index_select(0, values.long())
    candidates_sorted = torch.sort(candidates.long()).values
    pos = torch.searchsorted(candidates_sorted, values.long())
    valid = pos < int(candidates_sorted.numel())
    pos = pos.clamp_max(max(0, int(candidates_sorted.numel()) - 1))
    return valid & (candidates_sorted.index_select(0, pos) == values.long())


def _map_keys_to_rows(keys: Tensor, query: Tensor) -> Tensor:
    if int(query.numel()) == 0:
        return query.new_empty((0,))
    if _can_dense_map(keys, query):
        size = int(torch.maximum(keys.max(), query.max()).item()) + 1
        row = torch.full((size,), -1, dtype=torch.long, device=keys.device)
        row[keys.long()] = torch.arange(int(keys.numel()), dtype=torch.long, device=keys.device)
        out = row.index_select(0, query.long())
        if bool(torch.any(out < 0).item()):
            raise KeyError("sampled node key is not present in compacted node table")
        return out
    order = torch.argsort(keys.long(), stable=True)
    sorted_keys = keys.long().index_select(0, order)
    pos = torch.searchsorted(sorted_keys, query.long())
    if bool(torch.any(pos >= int(sorted_keys.numel())).item()):
        raise KeyError("sampled node key is not present in compacted node table")
    rows = order.index_select(0, pos)
    if bool(torch.any(sorted_keys.index_select(0, pos) != query.long()).item()):
        raise KeyError("sampled node key is not present in compacted node table")
    return rows.long()


def _can_dense_map(left: Tensor, right: Tensor, *, max_size: int = 20_000_000) -> bool:
    if left.device != right.device or left.device.type != "cpu":
        return False
    if int(left.numel()) == 0 or int(right.numel()) == 0:
        return False
    min_key = int(torch.minimum(left.min(), right.min()).item())
    if min_key < 0:
        return False
    max_key = int(torch.maximum(left.max(), right.max()).item())
    return max_key < int(max_size)


def _tensor_field(obj: Any, name: str) -> Tensor:
    value = getattr(obj, name)
    if callable(value):
        value = value()
    tensor = torch.as_tensor(value)
    return tensor if name == "delta_t" else tensor.long()


def _optional_tensor_field(obj: Any, name: str) -> Tensor | None:
    if not hasattr(obj, name):
        return None
    value = getattr(obj, name)
    if callable(value):
        value = value()
    tensor = torch.as_tensor(value)
    if int(tensor.numel()) == 0:
        return None
    return tensor


def _gather_if_index(values: Tensor | None, index: Tensor) -> Tensor:
    if values is None or int(values.numel()) == 0 or int(index.numel()) == 0:
        return index.long()
    return values.to(device=index.device).index_select(0, index.long())


def _int_part(value: Tensor | None, size: int) -> Tensor:
    if value is None:
        return torch.zeros(int(size), dtype=torch.int32)
    return value.to(dtype=torch.int32).cpu().contiguous()


def _uint8_mask(value: Tensor | None, size: int) -> Tensor:
    if value is None:
        return torch.empty(0, dtype=torch.uint8)
    mask = value.to(dtype=torch.uint8).cpu().contiguous()
    if int(mask.numel()) == int(size):
        return mask
    return torch.empty(0, dtype=torch.uint8)


def _infer_num_nodes(src: Tensor, dst: Tensor) -> int:
    if int(src.numel()) == 0 and int(dst.numel()) == 0:
        return 0
    return int(torch.cat((src, dst), dim=0).max().item()) + 1


def _normalize_native_policy(policy: str) -> str:
    value = str(policy).strip().lower()
    aliases = {
        "latest": "recent",
        "random": "uniform",
        "boundary_recent": "boundary_recent_uniform",
        "boundary_recent_sample": "boundary_recent_uniform",
        "boundary_uniform": "boundery_uniform",
        "boundary_uniform_sampling": "boundery_uniform",
        "boundary_decay": "boundary_recent_decay",
        "boundary_decay_sampling": "boundary_recent_decay",
        "boundery_recent": "boundery_recent_uniform",
        "boundery_recent_sample": "boundery_recent_uniform",
        "boundery_uniform": "boundery_uniform",
        "boundery_uniform_sampling": "boundery_uniform",
        "boundery_decay": "boundery_recent_decay",
        "boundery_decay_sampling": "boundery_recent_decay",
    }
    value = aliases.get(value, value)
    if value.startswith("boundary_"):
        return "boundery_" + value[len("boundary_"):]
    return value


def _native_profile_counter_names(native_sampler: Any) -> tuple[str, ...]:
    names = []
    for name in dir(native_sampler):
        if name.startswith("_"):
            continue
        if not (
            name.endswith("_seconds")
            or name.endswith("_rows")
            or name.endswith("_edges")
            or name.endswith("_nodes")
            or name.startswith("compact_")
            or name.startswith("sampler_")
            or name in {"neighbor_sample_from_nodes_seconds", "get_sampling_output_seconds"}
        ):
            continue
        try:
            value = getattr(native_sampler, name)
        except Exception:
            continue
        if isinstance(value, (int, float)):
            names.append(str(name))
    return tuple(sorted(set(names)))


def _native_profile_counter_values(native_sampler: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in _native_profile_counter_names(native_sampler):
        try:
            value = getattr(native_sampler, name)
        except Exception:
            continue
        if isinstance(value, (int, float)):
            out[str(name)] = float(value)
    return out


def _load_native_sampler_module():
    try:
        import starrygl.native.lib.libstarrygl_sampler as mod

        return mod
    except Exception as exc:
        raise NativeSamplingUnavailable("native sampler extension is unavailable") from exc


def _load_native_utils_module():
    global _NATIVE_UTILS_MODULE, _NATIVE_UTILS_LOAD_FAILED
    if _NATIVE_UTILS_MODULE is not None:
        return _NATIVE_UTILS_MODULE
    if _NATIVE_UTILS_LOAD_FAILED:
        return None
    try:
        import starrygl.native.lib.native_utils as mod

        _NATIVE_UTILS_MODULE = mod
        return mod
    except Exception:
        _NATIVE_UTILS_LOAD_FAILED = True
        return None


__all__ = [
    "NativeSamplingUnavailable",
    "NativeTemporalSampler",
    "batch_from_native_sampling_output",
    "blocks_from_native_sampling_output",
    "graph_block_from_native_mfg",
]
