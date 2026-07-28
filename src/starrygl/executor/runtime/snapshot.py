from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Literal, Mapping, Sequence

import torch
from torch import Tensor

from starrygl.batch import Batch, BatchMeta, BatchWindow, WindowContext
from starrygl.store import StoreBundle
from starrygl.task import EndpointCollectRoute, NegativeSamplePool, TargetRoute, TaskTarget, sampling_roots_from_target
from starrygl.utils.index import compact_lookup_rows
from starrygl.view import GraphBlock

from starrygl.executor.runtime.exchange import PendingEdgeFeatureFetch, PendingNodeFeatureFetch, launch_edge_feature_fetch, launch_node_feature_fetch, materialize_node_features
from starrygl.executor.runtime.comm import CommScheduler
from starrygl.executor.runtime.graph_blocks import (
    attach_reverse_direction,
    move_graph_block,
    sampled_edge_ids as graph_block_sampled_edge_ids,
    snapshot_graph_block,
    snapshot_row_to_graph_block,
    store_world_size,
)
from starrygl.executor.runtime.materialize import materialized_batch, with_dependency_sources
from starrygl.executor.runtime.targets import (
    node_sampling_root_target,
    snapshot_edge_target as build_snapshot_edge_target,
    snapshot_negative_dst_pool as build_snapshot_negative_dst_pool,
    snapshot_node_target,
    snapshot_runtime_target,
)
from .plan import RuntimeBatchPlan
from starrygl.executor.runtime.sampling import build_native_event_sampler, native_feature_block, native_target_block, sample_native_blocks


SnapshotPolicy = Literal["full_snapshot", "chunk_decay", "neighbor_sample"]
SnapshotWindowPlan = RuntimeBatchPlan


@dataclass(frozen=True)
class _SnapshotEntry:
    row: Mapping[str, Any]
    graph: GraphBlock
    features: Mapping[str, Tensor]
    chunk_limit: int
    requires_node_exchange: bool = False
    pending_node_features: PendingNodeFeatureFetch | None = None
    feature_launch_deferred: bool = False


@dataclass
class _SnapshotGraphBlob:
    """Per-epoch packed snapshot row used to serve chunk prefixes.

    The blob is an internal materialization cache. It keeps the model-facing
    contract unchanged: callers still receive normal GraphBlock/features in
    Batch.mfgs and Batch.features.
    """

    sid: int
    row: Mapping[str, Any]
    full_entry: _SnapshotEntry | None = None
    prefix_entries: dict[int, _SnapshotEntry] = field(default_factory=dict)
    range_entries: dict[tuple[int, int, int], _SnapshotEntry] = field(default_factory=dict)


def build_snapshot_window_plans(
    store: StoreBundle,
    *,
    split: str = "train",
    policy: SnapshotPolicy = "full_snapshot",
    chunk_decay: Sequence[int] | Tensor | None = None,
    num_full_snapshots: int = 1,
    task_name: str | None = None,
) -> list[RuntimeBatchPlan]:
    snapshot_ids = _split_snapshot_ids(store.graph.time_ptr_2, store.graph.split_time_ptr_2.get(split))
    snapshot_ids = _supervised_snapshot_ids(store, snapshot_ids)
    task_name = str(task_name or "").strip().lower()
    if task_name == "edge_prediction":
        return _edge_prediction_snapshot_window_plans(
            split=split,
            policy=policy,
            snapshot_ids=snapshot_ids,
            chunk_decay=chunk_decay,
            num_full_snapshots=num_full_snapshots,
        )
    if policy in {"full_snapshot", "neighbor_sample"}:
        full_count = max(1, int(num_full_snapshots))
        return [
            RuntimeBatchPlan(
                split=split,
                window_id=step,
                input_kind="snapshot",
                storage_view="snapshot_csc_view",
                materialize_policy=policy,
                target_id=int(snapshot_id),
                window_ids=snapshot_ids[max(0, step - full_count + 1) : step + 1].clone(),
                chunk_limits=torch.full((int(step - max(0, step - full_count + 1) + 1),), -1, dtype=torch.long),
            )
            for step, snapshot_id in enumerate(snapshot_ids.tolist())
        ]
    if policy != "chunk_decay":
        raise ValueError(f"unsupported snapshot policy: {policy}")

    decay = _chunk_decay_tensor(chunk_decay)
    full_count = max(1, int(num_full_snapshots))
    plans = []
    for step, target in enumerate(snapshot_ids.tolist()):
        full_begin = max(0, step - full_count + 1)
        decay_begin = max(0, full_begin - int(decay.numel()))
        window_ids = snapshot_ids[decay_begin : step + 1].clone()
        decay_count = int(full_begin - decay_begin)
        full_limits = torch.full((int(step + 1 - full_begin),), -1, dtype=torch.long)
        if decay_count:
            decay_limits = torch.flip(decay, dims=(0,))[-decay_count:].clone()
            limits = torch.cat((decay_limits, full_limits), dim=0)
        else:
            limits = full_limits
        plans.append(
            RuntimeBatchPlan(
                split=split,
                window_id=step,
                input_kind="snapshot",
                storage_view="snapshot_csc_view",
                materialize_policy=policy,
                target_id=int(target),
                window_ids=window_ids,
                chunk_limits=limits,
            )
        )
    return plans


def _edge_prediction_snapshot_window_plans(
    *,
    split: str,
    policy: SnapshotPolicy,
    snapshot_ids: Tensor,
    chunk_decay: Sequence[int] | Tensor | None,
    num_full_snapshots: int,
) -> list[RuntimeBatchPlan]:
    if policy in {"full_snapshot", "neighbor_sample"}:
        full_count = max(1, int(num_full_snapshots))
        plans = []
        for step in range(1, int(snapshot_ids.numel())):
            begin = max(0, step - full_count)
            window_ids = snapshot_ids[begin:step].clone()
            plans.append(
                RuntimeBatchPlan(
                    split=split,
                    window_id=step - 1,
                    input_kind="snapshot",
                    storage_view="snapshot_csc_view",
                    materialize_policy=policy,
                    target_id=int(snapshot_ids[step].item()),
                    window_ids=window_ids,
                    chunk_limits=torch.full((int(window_ids.numel()),), -1, dtype=torch.long),
                )
            )
        return plans
    if policy != "chunk_decay":
        raise ValueError(f"unsupported snapshot policy: {policy}")
    decay = _chunk_decay_tensor(chunk_decay)
    full_count = max(1, int(num_full_snapshots))
    plans = []
    for step in range(1, int(snapshot_ids.numel())):
        history_end = step
        full_begin = max(0, history_end - full_count)
        decay_begin = max(0, full_begin - int(decay.numel()))
        window_ids = snapshot_ids[decay_begin:history_end].clone()
        decay_count = int(full_begin - decay_begin)
        full_limits = torch.full((int(history_end - full_begin),), -1, dtype=torch.long)
        if decay_count:
            decay_limits = torch.flip(decay, dims=(0,))[-decay_count:].clone()
            limits = torch.cat((decay_limits, full_limits), dim=0)
        else:
            limits = full_limits
        plans.append(
            RuntimeBatchPlan(
                split=split,
                window_id=step - 1,
                input_kind="snapshot",
                storage_view="snapshot_csc_view",
                materialize_policy=policy,
                target_id=int(snapshot_ids[step].item()),
                window_ids=window_ids,
                chunk_limits=limits,
            )
        )
    return plans


def iter_snapshot_windows(
    store: StoreBundle,
    *,
    split: str = "train",
    policy: SnapshotPolicy = "full_snapshot",
    chunk_decay: Sequence[int] | Tensor | None = None,
    num_full_snapshots: int = 1,
    num_layers: int = 1,
    fanouts: Sequence[int] | Tensor | None = None,
    sampler_options: Mapping[str, Any] | None = None,
    num_negatives: int = 0,
    generator: object | None = None,
    comm: CommScheduler | None = None,
) -> Iterator[BatchWindow]:
    slices = _snapshot_slices_by_id(store.graph.snapshot_csc_view)
    native_sampler = (
        build_native_event_sampler(
            store,
            store.graph.event_view,
            fanouts=fanouts,
            num_layers=num_layers,
            options=sampler_options,
        )
        if policy == "neighbor_sample"
        else None
    )
    rolling_cache_enabled = (
        policy != "neighbor_sample"
        and bool((sampler_options or {}).get("rolling_snapshot_cache", True))
        and not bool((sampler_options or {}).get("defer_node_feature_finish", False))
    )
    entry_cache: dict[tuple[int, int], _SnapshotEntry] = {}
    blob_cache: dict[int, _SnapshotGraphBlob] = {}
    task_name = str((sampler_options or {}).get("_task_name", "")).strip().lower()
    for plan in build_snapshot_window_plans(
        store,
        split=split,
        policy=policy,
        chunk_decay=chunk_decay,
        num_full_snapshots=num_full_snapshots,
        task_name=task_name,
    ):
        plan = _apply_full_snapshot_chunk_limit(plan, sampler_options)
        if rolling_cache_enabled:
            batch = _materialize_rolling_snapshot_window_batch(
                store,
                slices,
                plan=plan,
                entry_cache=entry_cache,
                blob_cache=blob_cache,
                num_layers=num_layers,
                sampler_options=sampler_options,
                num_negatives=num_negatives,
                generator=generator,
                comm=comm,
            )
            _evict_snapshot_entry_cache(entry_cache, plan)
            _evict_snapshot_blob_cache(blob_cache, plan)
        else:
            batch = materialize_snapshot_window_batch(
                store,
                slices,
                plan=plan,
                num_layers=num_layers,
                native_sampler=native_sampler,
                sampler_options=sampler_options,
                num_negatives=num_negatives,
                generator=generator,
                comm=comm,
            )
        if batch is not None:
            yield BatchWindow(
                elements=(batch,),
                context=WindowContext(split=split, window_id=int(plan.window_id)),
                meta=BatchMeta(
                    rank=store.graph.rank,
                    step=int(plan.window_id),
                    values=_plan_meta(plan),
                ),
        )


def _apply_full_snapshot_chunk_limit(
    plan: RuntimeBatchPlan,
    sampler_options: Mapping[str, Any] | None,
) -> RuntimeBatchPlan:
    value = (sampler_options or {}).get("full_snapshot_chunk_limit")
    if value is None:
        return plan
    limit = int(value)
    if limit < 0:
        return plan
    chunk_limits = plan.chunk_limits_or_full().clone().long()
    full = chunk_limits < 0
    if not bool(torch.any(full).item()):
        return plan
    chunk_limits[full] = int(limit)
    return replace(plan, chunk_limits=chunk_limits)


def materialize_snapshot_window_batch(
    store: StoreBundle,
    slices: Mapping[int, Mapping[str, Any]],
    *,
    plan: RuntimeBatchPlan,
    num_layers: int = 1,
    native_sampler: Any | None = None,
    sampler_options: Mapping[str, Any] | None = None,
    num_negatives: int = 0,
    generator: object | None = None,
    comm: CommScheduler | None = None,
) -> Batch | None:
    chunk_order = _chunk_order_tensor(sampler_options)
    chunk_range = _chunk_range_tuple(sampler_options)
    blob_cache = (sampler_options or {}).get("_snapshot_blob_cache")
    use_blob_range = chunk_range is not None and isinstance(blob_cache, dict) and plan.materialize_policy != "neighbor_sample"
    rows = []
    if use_blob_range:
        for snapshot_id, chunk_limit in zip(plan.window_ids.tolist(), plan.chunk_limits_or_full().tolist()):
            sid = int(snapshot_id)
            if sid not in slices:
                continue
            blob = _snapshot_graph_blob(
                blob_cache,
                sid=sid,
                row=slices[sid],
                chunk_order=chunk_order,
                device=(sampler_options or {}).get("_materialize_device"),
                cache_row_on_device=bool((sampler_options or {}).get("snapshot_row_cache_on_device", True)),
            )
            row = _snapshot_blob_range_row(blob, chunk_limit=int(chunk_limit), chunk_range=chunk_range)
            rows.append((row, int(chunk_limit)))
    else:
        rows = [
            (
                _apply_chunk_range_to_snapshot_row(
                    _apply_chunk_limit_to_snapshot_row(
                        slices[int(snapshot_id)],
                        int(chunk_limit),
                        chunk_order=chunk_order,
                    ),
                    chunk_range=chunk_range,
                    chunk_order=chunk_order,
                ),
                int(chunk_limit),
            )
            for snapshot_id, chunk_limit in zip(plan.window_ids.tolist(), plan.chunk_limits_or_full().tolist())
            if int(snapshot_id) in slices
        ]
    if not rows:
        return None

    if plan.materialize_policy == "neighbor_sample":
        if native_sampler is None:
            raise ValueError("neighbor_sample requires a native sampler")
        mfgs = []
        features_by_window = []
        pending_node_features: list[dict[str, Any]] = []
        requires_node_exchange = False
        for window_id, (row, _) in enumerate(rows):
            root_target = node_sampling_root_target(
                target_ids=row["dst_nodes"].long(),
                target_ts=_snapshot_target_ts(row, int(row["dst_nodes"].numel())),
                node_ids=row["dst_nodes"].long(),
            )
            roots = sampling_roots_from_target(root_target)
            blocks = sample_native_blocks(native_sampler, root_nodes=roots.node_ids, root_ts=roots.ts)
            mfgs.append(tuple(blocks))
            features, needs_exchange, pending = _read_block_features(
                store,
                native_feature_block(blocks),
                comm=comm,
                defer_finish=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
            )
            features_by_window.append(features)
            if pending is not None:
                pending_node_features.append({"window": int(window_id), "pending": pending})
            requires_node_exchange = requires_node_exchange or needs_exchange
        mfgs = tuple(mfgs)
        graphs = [native_target_block(blocks) for blocks in mfgs]
    else:
        if use_blob_range:
            entries = []
            for row, chunk_limit in rows:
                sid = int(row.get("snapshot_id", 0))
                cache_key = (int(chunk_limit), int(chunk_range[0]), int(chunk_range[1]))
                entry = None
                blob = blob_cache.get(sid)
                entry = blob.range_entries.get(cache_key) if isinstance(blob, _SnapshotGraphBlob) else None
                if entry is None:
                    entry = _materialize_snapshot_entry(
                        store,
                        row,
                        chunk_limit=chunk_limit,
                        chunk_order=None,
                        comm=comm,
                        defer_finish=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
                        defer_launch=bool((sampler_options or {}).get("defer_snapshot_feature_launch", False)),
                        device=None,
                        attach_reverse=bool((sampler_options or {}).get("snapshot_reverse_direction", True)),
                        precompute_edge_rows=bool((sampler_options or {}).get("snapshot_precompute_edge_rows", False)),
                        use_sparse_gcn=bool((sampler_options or {}).get("snapshot_sparse_gcn", False)),
                        use_dgl_gcn=bool((sampler_options or {}).get("snapshot_dgl_gcn", False)),
                    )
                    if (
                        entry.pending_node_features is None
                        and not entry.feature_launch_deferred
                        and isinstance(blob, _SnapshotGraphBlob)
                    ):
                        blob.range_entries[cache_key] = entry
                else:
                    _attach_comm_to_blocks((entry.graph,), comm)
                entries.append(entry)
        else:
            entries = [
                _materialize_snapshot_entry(
                    store,
                    row,
                    chunk_limit=chunk_limit,
                    chunk_order=chunk_order,
                    comm=comm,
                    defer_finish=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
                    defer_launch=bool((sampler_options or {}).get("defer_snapshot_feature_launch", False)),
                    device=(sampler_options or {}).get("_materialize_device"),
                )
                for row, chunk_limit in rows
            ]
        return _batch_from_snapshot_entries(
            store,
            plan=plan,
            entries=entries,
            num_layers=num_layers,
            num_negatives=num_negatives,
            generator=generator,
            sampler_options=sampler_options,
        )

    entries = [
        _SnapshotEntry(
            row=row,
            graph=graph,
            features=features,
            chunk_limit=chunk_limit,
            requires_node_exchange=bool(requires_node_exchange),
            pending_node_features=None,
        )
        for (row, chunk_limit), graph, features in zip(rows, graphs, features_by_window)
    ]
    return _batch_from_snapshot_entries(
        store,
        plan=plan,
        entries=entries,
        num_layers=num_layers,
        pending_node_features=pending_node_features,
        requires_node_exchange=requires_node_exchange,
        num_negatives=num_negatives,
        generator=generator,
        sampler_options=sampler_options,
    )


def _materialize_rolling_snapshot_window_batch(
    store: StoreBundle,
    slices: Mapping[int, Mapping[str, Any]],
    *,
    plan: RuntimeBatchPlan,
    entry_cache: dict[tuple[int, int], _SnapshotEntry],
    blob_cache: dict[int, _SnapshotGraphBlob],
    num_layers: int = 1,
    sampler_options: Mapping[str, Any] | None = None,
    num_negatives: int = 0,
    generator: object | None = None,
    comm: CommScheduler | None = None,
) -> Batch | None:
    entries: list[_SnapshotEntry] = []
    chunk_order = _chunk_order_tensor(sampler_options)
    device = (sampler_options or {}).get("_materialize_device")
    attach_reverse = bool((sampler_options or {}).get("snapshot_reverse_direction", True))
    precompute_edge_rows = bool((sampler_options or {}).get("snapshot_precompute_edge_rows", False))
    use_sparse_gcn = bool((sampler_options or {}).get("snapshot_sparse_gcn", False))
    use_dgl_gcn = bool((sampler_options or {}).get("snapshot_dgl_gcn", False))
    for snapshot_id, chunk_limit in zip(plan.window_ids.tolist(), plan.chunk_limits_or_full().tolist()):
        sid = int(snapshot_id)
        limit = int(chunk_limit)
        if sid not in slices:
            continue
        cache_key = (sid, limit)
        entry = entry_cache.get(cache_key) if limit < 0 else None
        if entry is None:
            if limit >= 0:
                blob = _snapshot_graph_blob(
                    blob_cache,
                    sid=sid,
                    row=slices[sid],
                    chunk_order=chunk_order,
                    device=device,
                    cache_row_on_device=bool((sampler_options or {}).get("snapshot_row_cache_on_device", True)),
                )
                entry = _snapshot_blob_entry(
                    blob,
                    store=store,
                    chunk_limit=limit,
                    comm=comm,
                    defer_finish=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
                    defer_launch=bool((sampler_options or {}).get("defer_snapshot_feature_launch", False)),
                    device=device,
                    attach_reverse=attach_reverse,
                    precompute_edge_rows=precompute_edge_rows,
                    use_sparse_gcn=use_sparse_gcn,
                    use_dgl_gcn=use_dgl_gcn,
                )
            else:
                full_entry = _get_persistent_snapshot_entry(store, sid=sid, device=device)
                if full_entry is None:
                    full_entry = entry_cache.get((sid, -1))
                if full_entry is not None:
                    _attach_comm_to_blocks((full_entry.graph,), comm)
                    entry = full_entry
                else:
                    entry = _materialize_snapshot_entry(
                        store,
                        slices[sid],
                        chunk_limit=limit,
                        chunk_order=chunk_order,
                        comm=comm,
                        defer_finish=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
                        defer_launch=bool((sampler_options or {}).get("defer_snapshot_feature_launch", False)),
                        device=device,
                        attach_reverse=attach_reverse,
                        precompute_edge_rows=precompute_edge_rows,
                        use_sparse_gcn=use_sparse_gcn,
                        use_dgl_gcn=use_dgl_gcn,
                    )
            if entry is None:
                entry = _materialize_snapshot_entry(
                    store,
                    slices[sid],
                    chunk_limit=limit,
                    chunk_order=chunk_order,
                    comm=comm,
                    defer_finish=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
                    defer_launch=bool((sampler_options or {}).get("defer_snapshot_feature_launch", False)),
                    device=device,
                    attach_reverse=attach_reverse,
                    precompute_edge_rows=precompute_edge_rows,
                    use_sparse_gcn=use_sparse_gcn,
                    use_dgl_gcn=use_dgl_gcn,
                )
            if entry.pending_node_features is None and not entry.feature_launch_deferred and limit < 0:
                entry_cache[cache_key] = entry
                _put_persistent_snapshot_entry(store, sid=sid, device=device, entry=entry)
        else:
            _attach_comm_to_blocks((entry.graph,), comm)
        entries.append(entry)
    if not entries:
        return None
    return _batch_from_snapshot_entries(
        store,
        plan=plan,
        entries=entries,
        num_layers=num_layers,
        num_negatives=num_negatives,
        generator=generator,
        sampler_options=sampler_options,
    )


def _materialize_snapshot_entry(
    store: StoreBundle,
    row: Mapping[str, Any],
    *,
    chunk_limit: int,
    chunk_order: Tensor | None = None,
    comm: CommScheduler | None = None,
    defer_finish: bool = False,
    defer_launch: bool = False,
    device: str | torch.device | None = None,
    attach_reverse: bool = True,
    precompute_edge_rows: bool = False,
    use_sparse_gcn: bool = False,
    use_dgl_gcn: bool = False,
) -> _SnapshotEntry:
    limited = _apply_chunk_limit_to_snapshot_row(row, int(chunk_limit), chunk_order=chunk_order)
    graph = _snapshot_graph_block(
        limited,
        attach_reverse=attach_reverse,
        precompute_edge_rows=precompute_edge_rows,
        use_sparse_gcn=use_sparse_gcn,
        use_dgl_gcn=use_dgl_gcn,
    )
    _attach_node_dist_index(graph, store)
    _attach_comm_to_blocks((graph,), comm)
    if bool(defer_launch):
        features: dict[str, Tensor] = {}
        requires_node_exchange = False
        pending = None
    else:
        features, requires_node_exchange, pending = _read_snapshot_features(
            store,
            limited,
            comm=comm,
            defer_finish=bool(defer_finish),
        )
    if device is not None:
        target = torch.device(device)
        graph = _move_snapshot_graph_block(graph, target)
        features = _move_snapshot_features(features, target)
    return _SnapshotEntry(
        row=limited,
        graph=graph,
        features=features,
        chunk_limit=int(chunk_limit),
        requires_node_exchange=bool(requires_node_exchange),
        pending_node_features=pending,
        feature_launch_deferred=bool(defer_launch),
    )


def _snapshot_graph_blob(
    cache: dict[int, _SnapshotGraphBlob],
    *,
    sid: int,
    row: Mapping[str, Any],
    chunk_order: Tensor | None,
    device: str | torch.device | None,
    cache_row_on_device: bool,
) -> _SnapshotGraphBlob:
    blob = cache.get(int(sid))
    if blob is not None:
        return blob
    packed = _reorder_snapshot_row_for_chunk_prefix(row, chunk_order=chunk_order)
    if device is not None and bool(cache_row_on_device):
        packed = _move_snapshot_row(packed, torch.device(device))
    blob = _SnapshotGraphBlob(sid=int(sid), row=packed)
    cache[int(sid)] = blob
    return blob


def _snapshot_blob_entry(
    blob: _SnapshotGraphBlob,
    *,
    store: StoreBundle,
    chunk_limit: int,
    comm: CommScheduler | None,
    defer_finish: bool,
    defer_launch: bool,
    device: str | torch.device | None,
    attach_reverse: bool,
    precompute_edge_rows: bool,
    use_sparse_gcn: bool,
    use_dgl_gcn: bool,
) -> _SnapshotEntry:
    limit = int(chunk_limit)
    cached = blob.prefix_entries.get(limit)
    if cached is not None:
        _attach_comm_to_blocks((cached.graph,), comm)
        return cached
    if limit >= 0:
        limited = _apply_chunk_limit_to_snapshot_row(blob.row, limit, chunk_order=None)
        entry = _materialize_snapshot_entry(
            store,
            limited,
            chunk_limit=-1,
            chunk_order=None,
            comm=comm,
            defer_finish=bool(defer_finish),
            defer_launch=bool(defer_launch),
            device=device,
            attach_reverse=attach_reverse,
            precompute_edge_rows=precompute_edge_rows,
            use_sparse_gcn=use_sparse_gcn,
            use_dgl_gcn=use_dgl_gcn,
        )
        entry = _SnapshotEntry(
            row=entry.row,
            graph=entry.graph,
            features=entry.features,
            chunk_limit=limit,
            requires_node_exchange=entry.requires_node_exchange,
            pending_node_features=entry.pending_node_features,
            feature_launch_deferred=entry.feature_launch_deferred,
        )
        if entry.pending_node_features is None and not entry.feature_launch_deferred:
            blob.prefix_entries[limit] = entry
        return entry
    if blob.full_entry is None:
        full_entry = _materialize_snapshot_entry(
            store,
            blob.row,
            chunk_limit=-1,
            chunk_order=None,
            comm=comm,
            defer_finish=bool(defer_finish),
            defer_launch=bool(defer_launch),
            device=device,
            attach_reverse=attach_reverse,
            precompute_edge_rows=precompute_edge_rows,
            use_sparse_gcn=use_sparse_gcn,
            use_dgl_gcn=use_dgl_gcn,
        )
        if full_entry.feature_launch_deferred:
            return full_entry
        blob.full_entry = full_entry
    _attach_comm_to_blocks((blob.full_entry.graph,), comm)
    entry = _truncate_snapshot_entry(
        blob.full_entry,
        chunk_limit=limit,
        chunk_order=None,
        comm=comm,
        device=device,
    )
    if entry.pending_node_features is None and not entry.feature_launch_deferred:
        blob.prefix_entries[limit] = entry
    return entry


def _snapshot_blob_range_row(
    blob: _SnapshotGraphBlob,
    *,
    chunk_limit: int,
    chunk_range: tuple[int, int] | None,
) -> Mapping[str, Any]:
    chunk_ptr = blob.row.get("_chunk_rank_indptr")
    if chunk_range is not None and isinstance(chunk_ptr, Tensor):
        ptr = chunk_ptr.long()
        max_chunk = max(0, int(ptr.numel()) - 1)
        begin, end = chunk_range
        begin = max(0, min(int(begin), max_chunk))
        end = max(begin, min(int(end), max_chunk))
        limit = int(chunk_limit)
        if limit >= 0:
            end = min(end, max(0, min(limit, max_chunk)))
            begin = min(begin, end)
        left = int(ptr[begin].item())
        right = int(ptr[end].item())
        return _slice_csc_row(blob.row, torch.arange(left, right, dtype=torch.long, device=ptr.device))
    base = _apply_chunk_limit_to_snapshot_row(blob.row, int(chunk_limit), chunk_order=None)
    if chunk_range is None:
        return base
    begin, end = chunk_range
    chunk_ptr = base.get("_chunk_rank_indptr")
    if isinstance(chunk_ptr, Tensor):
        ptr = chunk_ptr.long()
        left = int(ptr[min(int(begin), int(ptr.numel()) - 1)].item())
        right = int(ptr[min(int(end), int(ptr.numel()) - 1)].item())
        return _slice_csc_row(base, torch.arange(left, right, dtype=torch.long, device=ptr.device))
    return _apply_chunk_range_to_snapshot_row(base, chunk_range=chunk_range, chunk_order=None)


def _truncate_snapshot_entry(
    entry: _SnapshotEntry,
    *,
    chunk_limit: int,
    chunk_order: Tensor | None = None,
    comm: CommScheduler | None = None,
    device: str | torch.device | None = None,
) -> _SnapshotEntry:
    limited = _apply_chunk_limit_to_snapshot_row(entry.row, int(chunk_limit), chunk_order=chunk_order)
    graph = _snapshot_graph_block(
        limited,
        attach_reverse="reverse_row" in entry.graph.cache,
        precompute_edge_rows=entry.graph.row is not None and entry.graph.col is not None,
        use_sparse_gcn=bool(entry.graph.cache.get("use_sparse_tensor_gcn", False)),
        use_dgl_gcn=bool(entry.graph.cache.get("use_dgl_gcn", False)),
    )
    if "node_dist_index" in entry.graph.cache:
        graph.cache["node_dist_index"] = entry.graph.cache["node_dist_index"]
    _attach_comm_to_blocks((graph,), comm)
    features = _slice_snapshot_entry_features(entry.features, entry.row, limited)
    if device is not None:
        target = torch.device(device)
        graph = _move_snapshot_graph_block(graph, target)
        features = _move_snapshot_features(features, target)
    return _SnapshotEntry(
        row=limited,
        graph=graph,
        features=features,
        chunk_limit=int(chunk_limit),
        requires_node_exchange=bool(entry.requires_node_exchange),
        pending_node_features=None,
        feature_launch_deferred=bool(entry.feature_launch_deferred),
    )


def _persistent_snapshot_cache(store: StoreBundle) -> dict[tuple[int, str], _SnapshotEntry]:
    cache = store.graph.runtime_cache.setdefault("snapshot_full_entries", {})
    return cache


def _snapshot_cache_device_key(device: str | torch.device | None) -> str:
    if device is None:
        return "cpu"
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None and torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    return str(resolved)


def _get_persistent_snapshot_entry(
    store: StoreBundle,
    *,
    sid: int,
    device: str | torch.device | None,
) -> _SnapshotEntry | None:
    return _persistent_snapshot_cache(store).get((int(sid), _snapshot_cache_device_key(device)))


def _put_persistent_snapshot_entry(
    store: StoreBundle,
    *,
    sid: int,
    device: str | torch.device | None,
    entry: _SnapshotEntry,
) -> None:
    _persistent_snapshot_cache(store)[(int(sid), _snapshot_cache_device_key(device))] = entry


def _slice_snapshot_entry_features(
    features: Mapping[str, Tensor],
    old_row: Mapping[str, Any],
    new_row: Mapping[str, Any],
) -> dict[str, Tensor]:
    src_parent = new_row.get("_src_parent_row")
    edge_parent = new_row.get("_edge_parent_row")
    old_src_count = int(old_row["src_nodes"].numel())
    old_edge_count = int(old_row["edge_ids"].numel())
    out: dict[str, Tensor] = {}
    for key, value in features.items():
        if not isinstance(value, Tensor) or value.dim() == 0:
            out[key] = value
            continue
        if key.startswith("edge") and isinstance(edge_parent, Tensor) and int(value.shape[0]) == old_edge_count:
            out[key] = value.index_select(0, edge_parent.long().to(device=value.device))
        elif isinstance(src_parent, Tensor) and int(value.shape[0]) == old_src_count:
            out[key] = value.index_select(0, src_parent.long().to(device=value.device))
        elif isinstance(edge_parent, Tensor) and int(value.shape[0]) == old_edge_count:
            out[key] = value.index_select(0, edge_parent.long().to(device=value.device))
        else:
            out[key] = value
    return out


def _move_snapshot_features(features: Mapping[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {
        key: value.to(device=device)
        if isinstance(value, Tensor)
        else value
        for key, value in features.items()
    }


def _move_snapshot_row(row: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device=device) if isinstance(value, Tensor) else value
        for key, value in row.items()
    }


_move_snapshot_graph_block = move_graph_block


def _batch_from_snapshot_entries(
    store: StoreBundle,
    *,
    plan: RuntimeBatchPlan,
    entries: Sequence[_SnapshotEntry],
    num_layers: int = 1,
    pending_node_features: Sequence[Mapping[str, Any]] | None = None,
    requires_node_exchange: bool | None = None,
    num_negatives: int = 0,
    generator: object | None = None,
    sampler_options: Mapping[str, Any] | None = None,
) -> Batch:
    rows = [entry.row for entry in entries]
    graphs = [entry.graph for entry in entries]
    mfgs = tuple((entry.graph,) for entry in entries)
    features_by_window = [entry.features for entry in entries]
    chunk_limits = torch.tensor([int(entry.chunk_limit) for entry in entries], dtype=torch.long)
    input_row = rows[-1]
    dst_nodes = input_row["dst_nodes"].long()
    task_name = str((sampler_options or {}).get("_task_name", "")).strip().lower()
    skip_target = bool((sampler_options or {}).get("_skip_snapshot_target", False))
    target_row = _target_snapshot_row(store, int(plan.target_id)) if task_name == "edge_prediction" and not skip_target else input_row
    if skip_target:
        task_target = None
    elif task_name == "edge_prediction":
        task_target = _snapshot_edge_target(
            store,
            target_row,
            graph=graphs[-1],
            split=plan.split,
            num_negatives=num_negatives,
            generator=generator,
            sampler_options=sampler_options,
        )
    else:
        target_ts = _snapshot_target_ts(target_row, int(dst_nodes.numel()))
        task_target = snapshot_node_target(
            target_ids=dst_nodes,
            target_ts=target_ts,
            target_owner=_local_owner(store, dst_nodes),
            label=_node_label_at(store, dst_nodes, snapshot_id=int(target_row["snapshot_id"])),
            negative_pool=NegativeSamplePool(mode="dst", local_node_ids=dst_nodes.long()),
            target_rows=_local_node_rows(dst_nodes.long(), dst_nodes),
            node_ids=dst_nodes,
        )
    pending = list(pending_node_features or ())
    if not pending:
        pending = [
            {"window": int(window_id), "pending": entry.pending_node_features}
            for window_id, entry in enumerate(entries)
            if entry.pending_node_features is not None
        ]
    needs_exchange = (
        bool(requires_node_exchange)
        if requires_node_exchange is not None
        else any(bool(entry.requires_node_exchange) for entry in entries)
    )
    meta_values: dict[str, Any] = {
        "policy": plan.policy,
        "runtime_plan": plan,
        "requires_node_exchange": bool(needs_exchange),
        "mfg_shape": (len(mfgs), len(mfgs[-1])),
    }
    if pending:
        meta_values["_pending_node_feature_fetches"] = tuple(pending)
    if any(bool(entry.feature_launch_deferred) for entry in entries):
        meta_values["_deferred_snapshot_feature_launch"] = True
    targets: dict[str, Any] = {
        "runtime": snapshot_runtime_target(
            snapshot_id=int(input_row["snapshot_id"]),
            chunk_limit=chunk_limits[-1],
            edge_ids=target_row["edge_ids"].long() if task_name == "edge_prediction" and not skip_target else input_row["edge_ids"].long(),
            sampled_edge_ids=_sampled_edge_ids(mfgs[-1]),
            dst_nodes=dst_nodes,
            ts=target_row.get("ts", torch.empty(0, dtype=torch.float32)) if task_name == "edge_prediction" and not skip_target else input_row.get("ts", torch.empty(0, dtype=torch.float32)),
            window_snapshot_ids=torch.tensor([int(row["snapshot_id"]) for row in rows], dtype=torch.long),
            window_chunk_limits=chunk_limits,
            target_snapshot_id=torch.tensor(int(plan.target_id), dtype=torch.long),
        ),
    }
    if task_target is not None:
        targets["task"] = task_target
    batch_features = _window_feature_mapping(features_by_window)
    return materialized_batch(
        mode="snapshot",
        features=batch_features,
        targets=targets,
        mfgs=mfgs,
        graph=graphs[-1],
        num_layers=int(num_layers),
        window=WindowContext(split=plan.split, window_id=plan.window_id),
        rank=store.graph.rank,
        step=plan.window_id,
        meta_values=meta_values,
        requires_node_exchange=bool(needs_exchange),
        pending_node_features=tuple(pending) if pending else None,
        deferred_feature_launch=any(bool(entry.feature_launch_deferred) for entry in entries),
    )


def _snapshot_edge_target(
    store: StoreBundle,
    row: Mapping[str, Any],
    *,
    graph: GraphBlock,
    split: str,
    num_negatives: int,
    generator: object | None,
    sampler_options: Mapping[str, Any] | None = None,
) -> TaskTarget:
    options = sampler_options or {}
    target_graph = snapshot_row_to_graph_block(row)
    edge_ids = target_graph.edge_ids.long()
    pos_src, pos_dst = _snapshot_edge_endpoints(target_graph)
    target_ts = row.get("ts")
    if isinstance(target_ts, Tensor) and int(target_ts.numel()) != int(edge_ids.numel()):
        target_ts = target_ts[: int(edge_ids.numel())]
    base = build_snapshot_edge_target(
        target_ids=edge_ids,
        target_ts=target_ts if isinstance(target_ts, Tensor) else None,
        target_owner=_local_owner(store, edge_ids),
        label=_edge_label(store, edge_ids),
        pos_src=pos_src,
        pos_dst=pos_dst,
        negative_pool=_snapshot_negative_dst_pool(store, graph=graph, split=split, options=options),
        num_negatives=int(num_negatives),
        generator=generator if isinstance(generator, torch.Generator) else None,
    )
    return build_snapshot_edge_target(
        target_ids=base.target_ids,
        target_ts=base.target_ts,
        target_owner=base.target_owner if base.target_owner is not None else _local_owner(store, edge_ids),
        label=base.label,
        pos_src=base.pos_src if base.pos_src is not None else pos_src,
        pos_dst=base.pos_dst if base.pos_dst is not None else pos_dst,
        neg_src=base.neg_src,
        neg_dst=base.neg_dst,
        neg_loss_weight=base.neg_loss_weight,
        negative_pool=base.negative_pool,
        target_route=_snapshot_edge_target_route(graph, base),
    )


def _snapshot_negative_dst_pool(
    store: StoreBundle,
    *,
    graph: GraphBlock,
    split: str,
    options: Mapping[str, Any],
) -> NegativeSamplePool:
    local = graph.dst_nodes.long()
    global_ = _snapshot_global_dst_pool(store)
    return build_snapshot_negative_dst_pool(
        local_dst_ids=local,
        global_dst_ids=global_,
        split=split,
        options=options,
    )


def _snapshot_global_dst_pool(store: StoreBundle) -> Tensor:
    cached = store.graph.runtime_cache.get("snapshot_global_dst_pool")
    if isinstance(cached, Tensor):
        return cached
    if store.graph.num_nodes > 0:
        pool = torch.arange(int(store.graph.num_nodes), dtype=torch.long)
    elif store.features.node_ids is not None and int(store.features.node_ids.numel()) > 0:
        pool = store.features.node_ids.long().cpu()
    else:
        values = [
            row["dst_nodes"].long().cpu()
            for row in store.graph.snapshot_csc_view.get("slices", [])
            if "dst_nodes" in row and int(row["dst_nodes"].numel()) > 0
        ]
        pool = torch.unique(torch.cat(values), sorted=True) if values else torch.empty(0, dtype=torch.long)
    store.graph.runtime_cache["snapshot_global_dst_pool"] = pool
    return pool


def _negative_mix_prob(local_prob: float, global_prob: float) -> tuple[float, float]:
    local = max(0.0, float(local_prob))
    global_ = max(0.0, float(global_prob))
    total = local + global_
    if total <= 0.0:
        return 1.0, 0.0
    return local / total, global_ / total


def _snapshot_edge_endpoints(graph: GraphBlock) -> tuple[Tensor, Tensor]:
    if graph.row is not None and graph.col is not None:
        src_row = graph.row.long()
        dst_row = graph.col.long()
    elif graph.indptr is not None and graph.indices is not None:
        counts = graph.indptr.long()[1:] - graph.indptr.long()[:-1]
        dst_row = torch.repeat_interleave(torch.arange(int(counts.numel()), dtype=torch.long, device=graph.indices.device), counts)
        src_row = graph.indices.long()
    else:
        empty = graph.edge_ids.new_empty((0,))
        return empty, empty
    return graph.src_nodes.long().index_select(0, src_row), graph.dst_nodes.long().index_select(0, dst_row)


def _snapshot_edge_target_route(graph: GraphBlock, target: TaskTarget) -> TargetRoute:
    pieces = [target.pos_src.long(), target.pos_dst.long()]
    groups = {
        "pos_src": (0, int(target.pos_src.numel())),
        "pos_dst": (int(target.pos_src.numel()), int(target.pos_src.numel()) + int(target.pos_dst.numel())),
    }
    cursor = int(target.pos_src.numel()) + int(target.pos_dst.numel())
    if target.neg_src is not None:
        pieces.append(target.neg_src.long())
        groups["neg_src"] = (cursor, cursor + int(target.neg_src.numel()))
        cursor += int(target.neg_src.numel())
    if target.neg_dst is not None:
        pieces.append(target.neg_dst.long())
        groups["neg_dst"] = (cursor, cursor + int(target.neg_dst.numel()))
    endpoints = torch.cat(pieces, dim=0) if pieces else graph.dst_nodes.new_empty((0,))
    endpoint_rows = _local_node_rows(graph.dst_nodes.long(), endpoints.long())
    local_endpoint_rows = torch.nonzero(endpoint_rows >= 0, as_tuple=True)[0].long()
    local_embedding_rows = endpoint_rows.index_select(0, local_endpoint_rows) if int(local_endpoint_rows.numel()) else endpoint_rows.new_empty((0,))
    remote_endpoint_rows = torch.nonzero(endpoint_rows < 0, as_tuple=True)[0].long()
    remote_endpoint_nodes = endpoints.index_select(0, remote_endpoint_rows) if int(remote_endpoint_rows.numel()) else endpoints.new_empty((0,))
    node_dist_index = graph.cache.get("node_dist_index")
    return TargetRoute(
        edge_rows=torch.arange(int(target.target_ids.numel()), dtype=torch.long, device=target.target_ids.device),
        endpoint_collect=EndpointCollectRoute(
            num_endpoints=int(endpoints.numel()),
            groups=groups,
            local_endpoint_rows=local_endpoint_rows,
            local_embedding_rows=local_embedding_rows.long(),
            remote_endpoint_nodes=remote_endpoint_nodes.long(),
            remote_endpoint_rows=remote_endpoint_rows.long(),
            node_dist_index=node_dist_index,
        ),
    )


def _target_snapshot_row(store: StoreBundle, snapshot_id: int) -> Mapping[str, Any]:
    for row in store.graph.snapshot_csc_view.get("slices", []):
        if int(row["snapshot_id"]) == int(snapshot_id):
            return row
    empty = torch.empty(0, dtype=torch.long)
    return {
        "snapshot_id": int(snapshot_id),
        "src_nodes": empty,
        "dst_nodes": empty,
        "edge_ids": empty,
        "ts": torch.empty(0, dtype=torch.float32),
        "indptr": torch.zeros(1, dtype=torch.long),
        "indices": empty,
    }


def _evict_snapshot_entry_cache(entry_cache: dict[tuple[int, int], _SnapshotEntry], plan: RuntimeBatchPlan) -> None:
    if not entry_cache or int(plan.window_ids.numel()) == 0:
        return
    min_active = int(plan.window_ids.long().min().item())
    for key in [key for key in entry_cache if int(key[0]) < min_active]:
        del entry_cache[key]


def _evict_snapshot_blob_cache(blob_cache: dict[int, _SnapshotGraphBlob], plan: RuntimeBatchPlan) -> None:
    if not blob_cache or int(plan.window_ids.numel()) == 0:
        return
    min_active = int(plan.window_ids.long().min().item())
    for sid in [sid for sid in blob_cache if int(sid) < min_active]:
        del blob_cache[sid]


def materialize_snapshot_batch(
    store: StoreBundle,
    row: Mapping[str, Any],
    *,
    plan: RuntimeBatchPlan | None = None,
    chunk_limit: int = -1,
    num_layers: int = 1,
    comm: CommScheduler | None = None,
) -> Batch:
    graph = snapshot_row_to_graph_block(row)
    _attach_node_dist_index(graph, store)
    _attach_comm_to_blocks((graph,), comm)
    features, requires_node_exchange, _ = _read_snapshot_features(store, row, comm=comm)
    dst_nodes = row["dst_nodes"].long()
    target_ts = _snapshot_target_ts(row, int(dst_nodes.numel()))
    runtime_target = snapshot_runtime_target(
        snapshot_id=int(row["snapshot_id"]),
        chunk_limit=torch.tensor(int(chunk_limit), dtype=torch.long),
        edge_ids=row["edge_ids"].long(),
        dst_nodes=dst_nodes,
        ts=row.get("ts"),
        window_snapshot_ids=None if plan is None else plan.window_ids,
        window_chunk_limits=None if plan is None else plan.chunk_limits_or_full(),
        target_snapshot_id=None if plan is None else torch.tensor(int(plan.target_id), dtype=torch.long),
    )
    batch_targets = {
        "task": snapshot_node_target(
            target_ids=dst_nodes,
            target_ts=target_ts,
            target_owner=_local_owner(store, dst_nodes),
            label=_node_label_at(store, dst_nodes, snapshot_id=int(row["snapshot_id"])),
            negative_pool=NegativeSamplePool(mode="dst", local_node_ids=row["src_nodes"].long()),
            target_rows=torch.arange(int(dst_nodes.numel()), dtype=torch.long),
            node_ids=dst_nodes,
        ),
        "runtime": runtime_target,
    }
    return materialized_batch(
        mode="snapshot",
        features=features,
        targets=batch_targets,
        graph=graph,
        num_layers=int(num_layers),
        window=WindowContext(
            split=plan.split if plan is not None else "train",
            window_id=plan.window_id if plan is not None else int(row["snapshot_id"]),
        ),
        rank=store.graph.rank,
        step=plan.window_id if plan is not None else int(row["snapshot_id"]),
        meta_values={
            "policy": plan.policy if plan is not None else "full_snapshot",
            "runtime_plan": plan,
            "requires_node_exchange": bool(requires_node_exchange),
        },
        requires_node_exchange=bool(requires_node_exchange),
        pending_node_features=pending_node_features,
    )


_snapshot_graph_block = snapshot_graph_block
_attach_reverse_direction = attach_reverse_direction


def _attach_comm_to_blocks(blocks: Sequence[GraphBlock], comm: CommScheduler | None) -> None:
    if comm is None:
        return
    for block in blocks:
        block.cache["comm"] = comm


def _attach_node_dist_index(block: GraphBlock, store: StoreBundle) -> None:
    index = store.graph.partition.get("node_dist_index") if store.graph.prepare is not None else None
    if isinstance(index, Tensor):
        block.cache["node_dist_index"] = index.long()


def _chunk_order_tensor(sampler_options: Mapping[str, Any] | None) -> Tensor | None:
    value = (sampler_options or {}).get("chunk_order")
    if isinstance(value, Tensor):
        return value.long().flatten()
    return None


def _chunk_range_tuple(sampler_options: Mapping[str, Any] | None) -> tuple[int, int] | None:
    value = (sampler_options or {}).get("_snapshot_chunk_range")
    if value is None:
        return None
    begin, end = value
    begin = max(0, int(begin))
    end = max(begin, int(end))
    return begin, end


def _apply_chunk_range_to_snapshot_row(
    row: Mapping[str, Any],
    *,
    chunk_range: tuple[int, int] | None,
    chunk_order: Tensor | None = None,
) -> Mapping[str, Any]:
    if chunk_range is None:
        return row
    begin, end = chunk_range
    if end <= begin:
        return _slice_csc_row(row, row["dst_nodes"].new_empty((0,)))
    if _chunk_range_covers_row(row, begin=begin, end=end, chunk_order=chunk_order):
        return row
    ordered = _reorder_snapshot_row_for_chunk_prefix(row, chunk_order=chunk_order)
    chunk_ptr = ordered.get("_chunk_rank_indptr")
    if isinstance(chunk_ptr, Tensor):
        ptr = chunk_ptr.long()
        if begin == 0 and end >= int(ptr.numel()) - 1:
            return ordered
        left = int(ptr[min(begin, int(ptr.numel()) - 1)].item())
        right = int(ptr[min(end, int(ptr.numel()) - 1)].item())
        return _slice_csc_row(ordered, torch.arange(left, right, dtype=torch.long, device=ptr.device))
    dst_nodes = ordered["dst_nodes"].long()
    node_chunk = ordered.get("node_chunk")
    if node_chunk is None or int(dst_nodes.numel()) == 0:
        return ordered if begin == 0 else _slice_csc_row(ordered, dst_nodes.new_empty((0,)))
    dst_chunk = node_chunk.long()[: int(dst_nodes.numel())]
    rank = _chunk_rank(ordered, dst_chunk, chunk_order=None)
    keep = torch.nonzero((rank >= int(begin)) & (rank < int(end)), as_tuple=True)[0].long()
    return _slice_csc_row(ordered, keep)


def _chunk_range_covers_row(
    row: Mapping[str, Any],
    *,
    begin: int,
    end: int,
    chunk_order: Tensor | None,
) -> bool:
    if int(begin) != 0:
        return False
    if isinstance(chunk_order, Tensor) and int(chunk_order.numel()) > 0:
        return int(end) >= int(chunk_order.numel())
    dst_nodes = row.get("dst_nodes")
    node_chunk = row.get("node_chunk")
    if not isinstance(dst_nodes, Tensor) or not isinstance(node_chunk, Tensor):
        return False
    dst_count = int(dst_nodes.numel())
    if dst_count <= 0:
        return True
    chunks = node_chunk.long()[:dst_count]
    if int(chunks.numel()) == 0:
        return True
    base_value = row.get("_chunk_base")
    if isinstance(base_value, Tensor):
        base = int(base_value.item())
    elif base_value is not None:
        base = int(base_value)
    else:
        base = int(chunks.min().item())
    return int(end) >= int(chunks.max().item() - base + 1)


def _apply_chunk_limit_to_snapshot_row(
    row: Mapping[str, Any],
    chunk_limit: int,
    *,
    chunk_order: Tensor | None = None,
) -> Mapping[str, Any]:
    limit = int(chunk_limit)
    if limit < 0:
        return row
    chunk_ptr = row.get("_chunk_rank_indptr")
    if isinstance(chunk_ptr, Tensor):
        if limit >= int(chunk_ptr.numel()) - 1:
            return row
        end = int(chunk_ptr.long()[max(0, limit)].item())
        return _slice_csc_prefix(row, end)
    dst_nodes = row["dst_nodes"].long()
    node_chunk = row.get("node_chunk")
    if node_chunk is None or int(dst_nodes.numel()) == 0:
        return row
    dst_chunk = node_chunk.long()[: int(dst_nodes.numel())]
    chunk_rank = _chunk_rank(row, dst_chunk, chunk_order=chunk_order)
    keep_dst = torch.nonzero(chunk_rank < limit, as_tuple=True)[0].long()
    return _slice_csc_row(row, keep_dst)


def _reorder_snapshot_row_for_chunk_prefix(
    row: Mapping[str, Any],
    *,
    chunk_order: Tensor | None,
) -> Mapping[str, Any]:
    dst_nodes = row["dst_nodes"].long()
    src_nodes = row["src_nodes"].long()
    node_chunk = row.get("node_chunk")
    dst_count = int(row["indptr"].long().numel()) - 1
    if node_chunk is None or dst_count <= 1:
        out = dict(row)
        out.pop("route", None)
        out["_chunk_rank_indptr"] = torch.tensor([0, dst_count], dtype=torch.long, device=dst_nodes.device)
        return out
    device = dst_nodes.device
    dst_chunk = node_chunk.long()[:dst_count]
    dst_perm, chunk_counts = _chunk_ordered_dst_perm(row, dst_chunk, chunk_order=chunk_order)
    chunk_count = int(chunk_counts.numel())
    chunk_ptr = torch.empty(int(chunk_counts.numel()) + 1, dtype=torch.long, device=device)
    chunk_ptr[0] = 0
    chunk_ptr[1:] = torch.cumsum(chunk_counts, dim=0)

    old_to_new_dst = torch.empty(dst_count, dtype=torch.long, device=device)
    old_to_new_dst[dst_perm] = torch.arange(dst_count, dtype=torch.long, device=device)
    indptr = row["indptr"].long()
    indices = row["indices"].long()
    counts = indptr[1:] - indptr[:-1]
    old_dst_rows = torch.repeat_interleave(torch.arange(dst_count, dtype=torch.long, device=device), counts)
    edge_order = torch.argsort(old_to_new_dst.index_select(0, old_dst_rows), stable=True)
    old_src = indices.index_select(0, edge_order)
    new_src = old_src.clone()
    in_dst = old_src < dst_count
    if bool(torch.any(in_dst).item()):
        new_src[in_dst] = old_to_new_dst.index_select(0, old_src[in_dst])
    new_indptr = torch.empty(dst_count + 1, dtype=torch.long, device=device)
    new_indptr[0] = 0
    new_indptr[1:] = torch.cumsum(counts.index_select(0, dst_perm), dim=0)

    out = dict(row)
    out.pop("route", None)
    out["src_nodes"] = torch.cat((dst_nodes.index_select(0, dst_perm), src_nodes[dst_count:]), dim=0)
    out["dst_nodes"] = dst_nodes.index_select(0, dst_perm)
    out["edge_ids"] = row["edge_ids"].long().index_select(0, edge_order)
    out["indptr"] = new_indptr
    out["indices"] = new_src
    if "ts" in row:
        out["ts"] = row["ts"].index_select(0, edge_order)
    if "node_chunk" in row:
        chunks = row["node_chunk"].long()
        out["node_chunk"] = torch.cat((chunks[:dst_count].index_select(0, dst_perm), chunks[dst_count:]), dim=0)
    if "src_feature_row" in row:
        feature_row = row["src_feature_row"].long()
        out["src_feature_row"] = torch.cat((feature_row[:dst_count].index_select(0, dst_perm), feature_row[dst_count:]), dim=0)
    if "edge_feature_row" in row:
        out["edge_feature_row"] = row["edge_feature_row"].long().index_select(0, edge_order)
    if "edge_feature_ids" in row:
        out["edge_feature_ids"] = row["edge_feature_ids"].long().index_select(0, edge_order)
    if "edge_gcn_norm" in row:
        out["edge_gcn_norm"] = row["edge_gcn_norm"].float().index_select(0, edge_order)
    if "self_gcn_norm" in row:
        out["self_gcn_norm"] = row["self_gcn_norm"].float().index_select(0, dst_perm)
    out["_src_parent_row"] = torch.arange(int(src_nodes.numel()), dtype=torch.long, device=device)
    out["_dst_parent_row"] = dst_perm.long()
    out["_edge_parent_row"] = edge_order.long()
    out["_chunk_rank_indptr"] = chunk_ptr
    out["_chunk_base"] = 0
    return out


def _chunk_ordered_dst_perm(
    row: Mapping[str, Any],
    dst_chunk: Tensor,
    *,
    chunk_order: Tensor | None,
) -> tuple[Tensor, Tensor]:
    cached = row.get("_chunk_bucket_order")
    cached_ptr = row.get("_chunk_bucket_indptr")
    if not isinstance(cached, Tensor) or not isinstance(cached_ptr, Tensor):
        local_chunk = _chunk_rank(row, dst_chunk, chunk_order=None)
        order = torch.argsort(local_chunk, stable=True)
        sorted_chunk = local_chunk.index_select(0, order)
        chunk_count = int(sorted_chunk.max().item()) + 1 if int(sorted_chunk.numel()) else 1
        counts = torch.bincount(sorted_chunk.cpu(), minlength=max(1, chunk_count)).to(device=dst_chunk.device, dtype=torch.long)
        ptr = torch.empty(int(counts.numel()) + 1, dtype=torch.long, device=dst_chunk.device)
        ptr[0] = 0
        ptr[1:] = torch.cumsum(counts, dim=0)
        if isinstance(row, dict):
            row["_chunk_bucket_order"] = order
            row["_chunk_bucket_indptr"] = ptr
        cached = order
        cached_ptr = ptr
    order = cached.long().to(device=dst_chunk.device)
    ptr = cached_ptr.long().to(device=dst_chunk.device)
    chunk_count = int(ptr.numel()) - 1
    if chunk_order is None or int(chunk_order.numel()) == 0:
        counts = ptr[1:] - ptr[:-1]
        return order, counts
    requested = chunk_order.long().to(device=dst_chunk.device)
    requested = requested[(requested >= 0) & (requested < chunk_count)]
    if int(requested.numel()) > 1:
        requested = torch.unique_consecutive(requested)
    if int(requested.numel()) < chunk_count:
        seen = torch.zeros(chunk_count, dtype=torch.bool, device=dst_chunk.device)
        if int(requested.numel()):
            seen[requested] = True
        remaining = torch.nonzero(~seen, as_tuple=True)[0].long()
        requested = torch.cat((requested, remaining), dim=0)
    counts = (ptr[1:] - ptr[:-1]).index_select(0, requested)
    pieces = [
        order[int(ptr[int(chunk)].item()) : int(ptr[int(chunk) + 1].item())]
        for chunk in requested.cpu().tolist()
    ]
    return torch.cat(pieces, dim=0) if pieces else order.new_empty((0,)), counts


def _slice_csc_prefix(row: Mapping[str, Any], dst_end: int) -> Mapping[str, Any]:
    dst_nodes = row["dst_nodes"].long()
    src_nodes = row["src_nodes"].long()
    indptr = row["indptr"].long()
    indices = row["indices"].long()
    edge_ids = row["edge_ids"].long()
    device = dst_nodes.device
    end = max(0, min(int(dst_end), int(dst_nodes.numel())))
    if end == int(dst_nodes.numel()):
        return row
    if end == 0:
        return _slice_csc_row(row, dst_nodes.new_empty((0,)))
    edge_end = int(indptr[end].item())
    selected_src = indices[:edge_end].long()
    extra_src = torch.unique(selected_src[selected_src >= end], sorted=True)
    keep_src = torch.cat((torch.arange(end, dtype=torch.long, device=device), extra_src.to(device=device)), dim=0)
    new_src = selected_src.clone()
    remote = new_src >= end
    if bool(torch.any(remote).item()):
        new_src[remote] = end + torch.searchsorted(extra_src.to(device=device), new_src[remote])
    out = dict(row)
    out.pop("route", None)
    _drop_chunk_cache(out)
    out["src_nodes"] = src_nodes.index_select(0, keep_src)
    out["dst_nodes"] = dst_nodes[:end]
    out["edge_ids"] = edge_ids[:edge_end]
    out["indptr"] = indptr[: end + 1].clone()
    out["indices"] = new_src
    if "ts" in row:
        out["ts"] = row["ts"][:edge_end]
    if "node_chunk" in row:
        out["node_chunk"] = row["node_chunk"].long().index_select(0, keep_src)
    if "src_feature_row" in row:
        out["src_feature_row"] = row["src_feature_row"].long().index_select(0, keep_src)
    if "edge_feature_row" in row:
        out["edge_feature_row"] = row["edge_feature_row"].long()[:edge_end]
    if "edge_feature_ids" in row:
        out["edge_feature_ids"] = row["edge_feature_ids"].long()[:edge_end]
    if "edge_gcn_norm" in row:
        out["edge_gcn_norm"] = row["edge_gcn_norm"].float()[:edge_end]
    if "self_gcn_norm" in row:
        out["self_gcn_norm"] = row["self_gcn_norm"].float()[:end]
    out["_src_parent_row"] = keep_src.long()
    out["_dst_parent_row"] = torch.arange(end, dtype=torch.long, device=device)
    out["_edge_parent_row"] = torch.arange(edge_end, dtype=torch.long, device=device)
    out["_chunk_base"] = row.get("_chunk_base", 0)
    out["chunk_limited"] = torch.tensor(True)
    return out


def _chunk_rank(row: Mapping[str, Any], dst_chunk: Tensor, *, chunk_order: Tensor | None) -> Tensor:
    if int(dst_chunk.numel()) == 0:
        return dst_chunk.long()
    base_value = row.get("_chunk_base")
    if isinstance(base_value, Tensor):
        base = int(base_value.item())
    elif base_value is not None:
        base = int(base_value)
    else:
        base = int(dst_chunk.min().item())
    local_chunk = dst_chunk.long() - base
    if chunk_order is None or int(chunk_order.numel()) == 0:
        return local_chunk
    order = chunk_order.long().to(device=local_chunk.device)
    return order.index_select(0, local_chunk.clamp_(0, int(order.numel()) - 1))


def _slice_csc_row(row: Mapping[str, Any], keep_dst: Tensor) -> Mapping[str, Any]:
    dst_nodes = row["dst_nodes"].long()
    src_nodes = row["src_nodes"].long()
    indptr = row["indptr"].long()
    indices = row["indices"].long()
    edge_ids = row["edge_ids"].long()
    device = dst_nodes.device
    keep_dst = keep_dst.long().to(device=device)
    if int(keep_dst.numel()) == int(dst_nodes.numel()):
        return row
    if int(keep_dst.numel()) == 0:
        out = dict(row)
        _drop_chunk_cache(out)
        out.update(
            {
                "src_nodes": src_nodes.new_empty((0,)),
                "dst_nodes": dst_nodes.new_empty((0,)),
                "edge_ids": edge_ids.new_empty((0,)),
                "ts": row.get("ts", torch.empty(0, dtype=torch.float32)).new_empty((0,)),
                "indptr": torch.zeros(1, dtype=torch.long, device=device),
                "indices": indices.new_empty((0,)),
                "node_chunk": row.get("node_chunk", src_nodes.new_empty((0,))).new_empty((0,)),
                "src_feature_row": row.get("src_feature_row", src_nodes.new_empty((0,))).new_empty((0,)),
                "edge_feature_row": row.get("edge_feature_row", edge_ids.new_empty((0,))).new_empty((0,)),
                "edge_gcn_norm": row.get("edge_gcn_norm", edge_ids.new_empty((0,), dtype=torch.float32)).new_empty((0,)),
                "self_gcn_norm": row.get("self_gcn_norm", dst_nodes.new_empty((0,), dtype=torch.float32)).new_empty((0,)),
                "_src_parent_row": torch.empty(0, dtype=torch.long, device=device),
                "_dst_parent_row": torch.empty(0, dtype=torch.long, device=device),
                "_edge_parent_row": torch.empty(0, dtype=torch.long, device=device),
                "_chunk_base": row.get("_chunk_base", row["node_chunk"].long().min() if "node_chunk" in row and int(row["node_chunk"].numel()) else 0),
            }
        )
        return out

    counts = indptr[1:] - indptr[:-1]
    old_dst_rows = torch.repeat_interleave(torch.arange(int(counts.numel()), dtype=torch.long, device=device), counts)
    keep_dst_mask = torch.zeros(int(dst_nodes.numel()), dtype=torch.bool, device=device)
    keep_dst_mask[keep_dst] = True
    keep_edge = (
        keep_dst_mask.index_select(0, old_dst_rows)
        if int(old_dst_rows.numel())
        else torch.empty(0, dtype=torch.bool, device=device)
    )
    selected_old_dst = old_dst_rows[keep_edge]
    selected_old_src = indices[keep_edge]
    selected_edges = torch.nonzero(keep_edge, as_tuple=True)[0].long()

    src_keep_mask = torch.zeros(int(src_nodes.numel()), dtype=torch.bool, device=device)
    src_keep_mask[keep_dst] = True
    if int(selected_old_src.numel()) > 0:
        src_keep_mask[selected_old_src] = True
    extra_src = torch.nonzero(src_keep_mask, as_tuple=True)[0].long()
    if int(extra_src.numel()) > 0:
        in_dst_prefix = extra_src < int(dst_nodes.numel())
        is_kept_dst = torch.zeros_like(in_dst_prefix)
        if bool(torch.any(in_dst_prefix).item()):
            is_kept_dst[in_dst_prefix] = keep_dst_mask.index_select(0, extra_src[in_dst_prefix])
        extra_src = extra_src[~is_kept_dst]
    keep_src = torch.cat((keep_dst, extra_src), dim=0)

    src_row = torch.full((int(src_nodes.numel()),), -1, dtype=torch.long, device=device)
    dst_row = torch.full((int(dst_nodes.numel()),), -1, dtype=torch.long, device=device)
    src_row[keep_src] = torch.arange(int(keep_src.numel()), dtype=torch.long, device=device)
    dst_row[keep_dst] = torch.arange(int(keep_dst.numel()), dtype=torch.long, device=device)
    new_dst = dst_row.index_select(0, selected_old_dst)
    new_src = src_row.index_select(0, selected_old_src)
    order = torch.argsort(new_dst, stable=True)
    new_dst = new_dst.index_select(0, order)
    new_src = new_src.index_select(0, order)
    sorted_edges = selected_edges.index_select(0, order)
    new_counts = torch.bincount(new_dst, minlength=int(keep_dst.numel()))
    new_indptr = torch.empty(int(keep_dst.numel()) + 1, dtype=torch.long, device=device)
    new_indptr[0] = 0
    new_indptr[1:] = torch.cumsum(new_counts, dim=0)

    out = dict(row)
    out.pop("route", None)
    _drop_chunk_cache(out)
    out["src_nodes"] = src_nodes.index_select(0, keep_src)
    out["dst_nodes"] = dst_nodes.index_select(0, keep_dst)
    out["edge_ids"] = edge_ids.index_select(0, sorted_edges)
    out["indptr"] = new_indptr
    out["indices"] = new_src
    if "ts" in row:
        out["ts"] = row["ts"].index_select(0, sorted_edges)
    if "node_chunk" in row:
        out["node_chunk"] = row["node_chunk"].long().index_select(0, keep_src)
    if "src_feature_row" in row:
        out["src_feature_row"] = row["src_feature_row"].long().index_select(0, keep_src)
    if "edge_feature_row" in row:
        out["edge_feature_row"] = row["edge_feature_row"].long().index_select(0, sorted_edges)
    if "edge_gcn_norm" in row:
        out["edge_gcn_norm"] = row["edge_gcn_norm"].float().index_select(0, sorted_edges)
    if "self_gcn_norm" in row:
        out["self_gcn_norm"] = row["self_gcn_norm"].float().index_select(0, keep_dst)
    out["_src_parent_row"] = keep_src.long()
    out["_dst_parent_row"] = keep_dst.long()
    out["_edge_parent_row"] = sorted_edges.long()
    out["_chunk_base"] = row.get("_chunk_base", row["node_chunk"].long().min() if "node_chunk" in row and int(row["node_chunk"].numel()) else 0)
    out["chunk_limited"] = torch.tensor(True)
    return out


def _drop_chunk_cache(row: dict[str, Any]) -> None:
    row.pop("_chunk_bucket_order", None)
    row.pop("_chunk_bucket_indptr", None)
    row.pop("_chunk_rank_indptr", None)


def _read_snapshot_features(
    store: StoreBundle,
    row: Mapping[str, Any],
    *,
    comm: CommScheduler | None = None,
    defer_finish: bool = False,
) -> tuple[dict[str, Tensor], bool, PendingNodeFeatureFetch | None]:
    features: dict[str, Tensor] = {}
    requires_node_exchange = False
    pending: PendingNodeFeatureFetch | None = None
    src_nodes = row.get("src_nodes")
    if src_nodes is not None and int(src_nodes.numel()) > 0 and store.features.node_features:
        if _has_temporal_node_features(store):
            src_feature_row = row.get("src_feature_row")
            node_features = (
                store.features.read_node_rows_at(src_feature_row.long(), int(row.get("snapshot_id", 0)))
                if src_feature_row is not None and int(src_feature_row.numel()) == int(src_nodes.numel())
                else store.features.read_nodes_at(src_nodes.long(), int(row.get("snapshot_id", 0)))
            )
            requires_node_exchange = False
        else:
            if bool(defer_finish):
                pending = launch_node_feature_fetch(store, src_nodes.long(), comm=comm)
                requires_node_exchange = bool(pending.remote)
                if not pending.remote and not pending.response_handles:
                    from starrygl.executor.runtime.exchange import finish_node_feature_fetch

                    features.update(finish_node_feature_fetch(pending))
                    pending = None
            else:
                node_features, requires_node_exchange = materialize_node_features(
                    store,
                    src_nodes.long(),
                    comm=comm,
                    assume_unique=True,
                )
                features.update(node_features)
        if _has_temporal_node_features(store):
            features.update(node_features)
    elif src_nodes is not None and store.features.node_features:
        features.update(_empty_node_features(store, snapshot_id=int(row.get("snapshot_id", 0))))
    edge_ids = row.get("edge_feature_ids", row.get("edge_ids"))
    if edge_ids is not None and int(edge_ids.numel()) > 0 and store.features.edge_features:
        features.update(store.features.read_edges(edge_ids.long()))
    return features, requires_node_exchange, pending


def _empty_node_features(store: StoreBundle, *, snapshot_id: int) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for name, value in store.features.node_features.items():
        tensor = value
        if tensor.dim() >= 3:
            sid = max(0, min(int(snapshot_id), int(tensor.shape[0]) - 1))
            tensor = tensor[int(sid)]
        out[str(name)] = tensor.new_empty((0, *tensor.shape[1:]))
    return out


def _read_block_features(
    store: StoreBundle,
    block: GraphBlock,
    *,
    comm: CommScheduler | None = None,
    defer_finish: bool = False,
) -> tuple[dict[str, Tensor], bool, PendingNodeFeatureFetch | None]:
    features: dict[str, Tensor] = {}
    requires_node_exchange = False
    pending: PendingNodeFeatureFetch | None = None
    if int(block.src_nodes.numel()) > 0 and store.features.node_features:
        snapshot_id = int(block.cache.get("snapshot_id", 0))
        if _has_temporal_node_features(store):
            node_features = store.features.read_nodes_at(block.src_nodes.long(), snapshot_id)
            requires_node_exchange = False
            features.update(node_features)
        else:
            if bool(defer_finish):
                pending = launch_node_feature_fetch(store, block.src_nodes.long(), comm=comm)
                requires_node_exchange = bool(pending.remote)
                if not pending.remote and not pending.response_handles:
                    from starrygl.executor.runtime.exchange import finish_node_feature_fetch

                    features.update(finish_node_feature_fetch(pending))
                    pending = None
            else:
                node_features, requires_node_exchange = materialize_node_features(store, block.src_nodes.long(), comm=comm)
                features.update(node_features)
    if int(block.edge_ids.numel()) > 0 and store.features.edge_features:
        features.update(store.features.read_edges(block.edge_ids.long()))
    return features, requires_node_exchange, pending


def launch_deferred_snapshot_feature_fetches(
    batch: Batch,
    store: StoreBundle,
    *,
    comm: CommScheduler | None,
    sampler_options: Mapping[str, Any] | None = None,
) -> Batch:
    values = getattr(getattr(batch, "meta", None), "values", None)
    if not isinstance(values, Mapping) or not bool(values.get("_deferred_snapshot_feature_launch", False)):
        return batch
    features_by_window: list[Mapping[str, Tensor]] = []
    pending_items: list[dict[str, Any]] = []
    edge_blocks: list[dict[str, Any]] = []
    edge_pieces: list[Tensor] = []
    requires_node_exchange = False
    for window_id, layer_blocks in enumerate(batch.iter_mfgs()):
        if not layer_blocks:
            features_by_window.append({})
            continue
        block = layer_blocks[0]
        _attach_comm_to_blocks(layer_blocks, comm)
        features, needs_exchange, pending = _read_snapshot_block_features(
            store,
            block,
            comm=comm,
            defer_finish=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
            read_edge_features=False,
        )
        features_by_window.append(features)
        requires_node_exchange = requires_node_exchange or bool(needs_exchange)
        if pending is not None:
            pending_items.append({"window": int(window_id), "pending": pending})
        for layer_id, layer_block in enumerate(layer_blocks):
            edge_ids = layer_block.cache.get("edge_feature_ids", layer_block.edge_ids)
            if isinstance(edge_ids, Tensor) and int(edge_ids.numel()) > 0 and store.features.edge_features:
                edge_blocks.append({"window": int(window_id), "layer": int(layer_id), "edge_ids": edge_ids.long()})
                edge_pieces.append(edge_ids.long())
    batch.features = _window_feature_mapping(features_by_window)
    meta_values = dict(values)
    meta_values.pop("_deferred_snapshot_feature_launch", None)
    meta_values["requires_node_exchange"] = bool(requires_node_exchange)
    if pending_items:
        existing = list(meta_values.get("_pending_node_feature_fetches", ()))
        meta_values["_pending_node_feature_fetches"] = tuple(existing + pending_items)
    pending_edge = _launch_snapshot_edge_feature_fetch(store, edge_pieces, edge_blocks, comm=comm)
    if pending_edge is not None:
        existing_edges = list(meta_values.get("_pending_edge_feature_fetches", ()))
        meta_values["_pending_edge_feature_fetches"] = tuple(existing_edges + [pending_edge])
    batch.meta = BatchMeta(
        rank=batch.meta.rank,
        epoch=batch.meta.epoch,
        step=batch.meta.step,
        values=with_dependency_sources(
            meta_values,
            features=batch.features,
            targets=batch.targets,
            state=batch.state,
            requires_node_exchange=bool(requires_node_exchange),
            pending_node_features=tuple(pending_items) if pending_items else None,
            pending_edge_features=pending_edge,
        ),
    )
    return batch


def prelaunch_deferred_snapshot_feature_counts(batch: Batch, store: StoreBundle) -> int:
    values = getattr(getattr(batch, "meta", None), "values", None)
    if not isinstance(values, Mapping) or not bool(values.get("_deferred_snapshot_feature_launch", False)):
        return 0
    if batch.mfgs is None:
        return 0
    launched = 0
    if store.features.node_features and not _has_temporal_node_features(store):
        for layer_blocks in batch.iter_mfgs():
            if layer_blocks and int(layer_blocks[0].src_nodes.numel()) > 0:
                launched += 1
    if store.features.edge_features:
        has_edges = any(
            int(layer_block.cache.get("edge_feature_ids", layer_block.edge_ids).numel()) > 0
            for layer_blocks in batch.iter_mfgs()
            for layer_block in layer_blocks
        )
        if has_edges:
            launched += 1
    return int(launched)


def _launch_snapshot_edge_feature_fetch(
    store: StoreBundle,
    edge_pieces: Sequence[Tensor],
    edge_blocks: Sequence[Mapping[str, Any]],
    *,
    comm: CommScheduler | None,
) -> Mapping[str, Any] | None:
    if not edge_pieces or not store.features.edge_features:
        return None
    unique_edge_ids = torch.unique(torch.cat(tuple(edge_pieces), dim=0), sorted=True)
    pending: PendingEdgeFeatureFetch = launch_edge_feature_fetch(
        store,
        unique_edge_ids,
        names=tuple(store.features.edge_features.keys()),
        comm=comm,
        assume_unique=True,
        defer_local_read=True,
    )
    return {
        "pending": pending,
        "unique_edge_ids": unique_edge_ids.long(),
        "blocks": tuple(edge_blocks),
        "feature_windows": tuple(
            {"window": int(item["window"]), "edge_ids": item["edge_ids"]}
            for item in edge_blocks
            if int(item.get("layer", 0)) == 0
        ),
    }


def _read_snapshot_block_features(
    store: StoreBundle,
    block: GraphBlock,
    *,
    comm: CommScheduler | None = None,
    defer_finish: bool = False,
    read_edge_features: bool = True,
) -> tuple[dict[str, Tensor], bool, PendingNodeFeatureFetch | None]:
    features: dict[str, Tensor] = {}
    requires_node_exchange = False
    pending: PendingNodeFeatureFetch | None = None
    snapshot_id = int(block.cache.get("snapshot_id", 0))
    if int(block.src_nodes.numel()) > 0 and store.features.node_features:
        if _has_temporal_node_features(store):
            src_feature_row = block.cache.get("src_feature_row")
            node_features = (
                store.features.read_node_rows_at(src_feature_row.long(), snapshot_id)
                if isinstance(src_feature_row, Tensor) and int(src_feature_row.numel()) == int(block.src_nodes.numel())
                else store.features.read_nodes_at(block.src_nodes.long(), snapshot_id)
            )
            features.update(node_features)
        elif bool(defer_finish):
            pending = launch_node_feature_fetch(store, block.src_nodes.long(), comm=comm, defer_local_read=True)
            requires_node_exchange = bool(pending.remote)
            if not pending.remote and not pending.response_handles and pending.local_rows is None:
                from starrygl.executor.runtime.exchange import finish_node_feature_fetch

                features.update(finish_node_feature_fetch(pending))
                pending = None
        else:
            node_features, requires_node_exchange = materialize_node_features(
                store,
                block.src_nodes.long(),
                comm=comm,
                assume_unique=True,
            )
            features.update(node_features)
    elif store.features.node_features:
        features.update(_empty_node_features(store, snapshot_id=snapshot_id))
    edge_ids = block.cache.get("edge_feature_ids", block.edge_ids)
    if bool(read_edge_features) and isinstance(edge_ids, Tensor) and int(edge_ids.numel()) > 0 and store.features.edge_features:
        features.update(store.features.read_edges(edge_ids.long()))
    return features, requires_node_exchange, pending


def _window_feature_mapping(features_by_window: Sequence[Mapping[str, Tensor]]) -> dict[str, tuple[Tensor | None, ...]]:
    keys = sorted({key for features in features_by_window for key in features.keys()})
    return {
        key: tuple(features.get(key) for features in features_by_window)
        for key in keys
    }


def _snapshot_target_ts(row: Mapping[str, Any], count: int) -> Tensor | None:
    ts = row.get("ts")
    if ts is None or int(count) == 0:
        return None
    if int(ts.numel()) == 0:
        return ts.new_empty((0,))
    return ts[-1].reshape(1).expand(int(count)).clone()


def _local_owner(store: StoreBundle, target_ids: Tensor) -> Tensor:
    return torch.full_like(target_ids.long(), int(store.graph.rank), dtype=torch.long)


def _local_node_rows(nodes: Tensor, target: Tensor) -> Tensor:
    if int(target.numel()) == 0:
        return torch.empty(0, dtype=torch.long, device=target.device)
    return compact_lookup_rows(nodes, target)


_sampled_edge_ids = graph_block_sampled_edge_ids


def _node_label(store: StoreBundle, node_ids: Tensor) -> Tensor | None:
    return _node_label_at(store, node_ids, snapshot_id=0)


def _edge_label(store: StoreBundle, edge_ids: Tensor) -> Tensor | None:
    if int(edge_ids.numel()) == 0:
        return None
    if store.labels.edge_label is None:
        return torch.ones(int(edge_ids.numel()), dtype=torch.float32, device=edge_ids.device)
    index = store.graph.partition.get("edge_dist_index") if store.graph.prepare is not None else None
    rows = edge_ids.long() if index is None else _dist_loc(index.long().index_select(0, edge_ids.long()))
    if int(rows.numel()) and int(rows.max().item()) >= int(store.labels.edge_label.shape[0]):
        return torch.ones(int(edge_ids.numel()), dtype=torch.float32, device=edge_ids.device)
    return store.labels.read_edge_rows(rows)


def _node_label_at(store: StoreBundle, node_ids: Tensor, *, snapshot_id: int) -> Tensor | None:
    if store.labels.node_label is None or int(node_ids.numel()) == 0:
        return None
    index = store.graph.partition.get("node_dist_index") if store.graph.prepare is not None else None
    rows = node_ids.long() if index is None else _dist_loc(index.long().index_select(0, node_ids.long()))
    if store.labels.node_label.dim() >= 3:
        return store.labels.read_node_rows_at(rows, int(snapshot_id))
    return store.labels.read_node_rows(rows)


def _has_temporal_node_features(store: StoreBundle) -> bool:
    return any(value.dim() >= 3 for value in store.features.node_features.values())


def _dist_loc(value: Tensor) -> Tensor:
    return value.long() & ((1 << 48) - 1)


def _snapshot_slices_by_id(view: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    return {int(row["snapshot_id"]): row for row in view.get("slices", [])}


def _split_snapshot_ids(time_ptr_2: Tensor, split_ptr: Tensor | None) -> Tensor:
    if split_ptr is None or int(split_ptr.numel()) == 0:
        return torch.empty(0, dtype=torch.long)
    ids = []
    cursor = 0
    top = time_ptr_2.long().cpu()
    for row in split_ptr.long().cpu():
        matches = torch.nonzero(torch.all(top[cursor:] == row, dim=1), as_tuple=True)[0]
        if int(matches.numel()) == 0:
            continue
        sid = cursor + int(matches[0].item())
        ids.append(sid)
        cursor = sid + 1
    return torch.tensor(ids, dtype=torch.long)


def _supervised_snapshot_ids(store: StoreBundle, snapshot_ids: Tensor) -> Tensor:
    if int(snapshot_ids.numel()) == 0:
        return snapshot_ids
    if not _uses_next_snapshot_label(store):
        return snapshot_ids
    last_global = int(store.graph.time_ptr_2.shape[0]) - 1
    return snapshot_ids[snapshot_ids.long() < last_global].contiguous()


def _uses_next_snapshot_label(store: StoreBundle) -> bool:
    source = str(getattr(store.labels, "node_label_source", "")).strip().lower()
    return source in {
        "snapshot_next_in_degree",
        "snapshot_next_log_in_degree",
        "log_snapshot_next_in_degree",
    }


def _chunk_decay_tensor(chunk_decay: Sequence[int] | Tensor | None) -> Tensor:
    if chunk_decay is None:
        return torch.empty(0, dtype=torch.long)
    out = torch.as_tensor(chunk_decay, dtype=torch.long).flatten()
    return out[out >= 0]


def _plan_meta(plan: SnapshotWindowPlan) -> dict[str, Any]:
    return {
        "policy": plan.policy,
        "runtime_plan": plan,
        "input_kind": plan.input_kind,
        "storage_view": plan.storage_view,
        "materialize_policy": plan.materialize_policy,
        "target_snapshot_id": int(plan.target_id),
        "snapshot_ids": plan.window_ids,
        "chunk_limits": plan.chunk_limits_or_full(),
    }


__all__ = [
    "SnapshotPolicy",
    "SnapshotWindowPlan",
    "build_snapshot_window_plans",
    "iter_snapshot_windows",
    "launch_deferred_snapshot_feature_fetches",
    "materialize_snapshot_batch",
    "materialize_snapshot_window_batch",
    "prelaunch_deferred_snapshot_feature_counts",
    "snapshot_row_to_graph_block",
]
