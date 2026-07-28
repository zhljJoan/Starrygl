from __future__ import annotations

import math
import os
import time
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.distributed as dist
from torch import Tensor

from starrygl.batch import Batch, BatchMeta, BatchWindow, WindowContext
from starrygl.store import StoreBundle
from starrygl.task import NegativeSamplePool, TargetRoute, TaskTarget, sampling_roots_from_target
from starrygl.utils.index import compact_lookup_rows
from starrygl.utils.route import dist_part
from starrygl.view import GraphBlock

from starrygl.executor.runtime.exchange import (
    PendingNodeFeatureFetch,
    launch_edge_feature_fetch,
    launch_node_feature_fetch,
    materialize_edge_features,
    materialize_local_edge_features,
    materialize_node_features,
    prelaunch_staged_feature_counts,
    stage_edge_feature_fetch,
    stage_node_feature_fetch,
)
from starrygl.executor.runtime.comm import CommScheduler
from starrygl.executor.runtime.materialize import materialized_batch, with_dependency_sources
from starrygl.executor.runtime.graph_blocks import (
    event_rows_to_graph_block,
    local_edge_index,
    root_nodes_to_graph_block,
    sampled_edge_ids as graph_block_sampled_edge_ids,
    sampled_feature_graph,
    unique_mfg_edge_ids,
)
from starrygl.executor.runtime.targets import (
    edge_sampling_root_target,
    event_edge_target,
    event_node_target,
    event_runtime_target,
    node_sampling_root_target,
    with_negative_samples,
)
from .plan import RuntimeBatchPlan
from starrygl.executor.runtime.sampling import build_native_event_sampler, native_feature_block, native_target_block, sample_native_blocks


def build_event_window_plans(
    store: StoreBundle,
    *,
    split: str = "train",
    policy: str = "event_window",
) -> list[RuntimeBatchPlan]:
    ptr = store.graph.split_time_ptr_2.get(split)
    if ptr is None:
        ptr = store.graph.time_ptr_2
    plans = []
    for step, (begin, end) in enumerate(ptr.long().tolist()):
        if int(begin) == int(end):
            continue
        plans.append(
            RuntimeBatchPlan(
                split=split,
                window_id=step,
                input_kind="event",
                storage_view="event_view",
                materialize_policy=policy,
                window_ids=torch.tensor([step], dtype=torch.long),
                target_id=step,
            )
        )
    return plans


def iter_event_windows(
    store: StoreBundle,
    *,
    split: str = "train",
    policy: str = "event_window",
    num_layers: int = 1,
    fanouts: tuple[int, ...] | list[int] | None = None,
    sampler_options: Mapping[str, Any] | None = None,
    num_negatives: int = 0,
    generator: object | None = None,
    comm: CommScheduler | None = None,
) -> Iterator[BatchWindow]:
    view = store.graph.event_view
    if _is_node_prediction(sampler_options):
        yield from _iter_node_label_event_windows(
            store,
            view,
            split=split,
            policy=policy,
            num_layers=num_layers,
            fanouts=fanouts,
            sampler_options=sampler_options,
            num_negatives=num_negatives,
            generator=generator,
            comm=comm,
        )
        return
    drop_last = bool((sampler_options or {}).get("drop_last", False))
    native_sampler = (
        build_native_event_sampler(
            store,
            view,
            fanouts=fanouts,
            num_layers=num_layers,
            options=sampler_options,
        )
        if policy == "neighbor_sample" and not bool((sampler_options or {}).get("no_sample", False))
        else None
    )
    for step, begin, end, local_batches, total_batches in _iter_edge_event_ranges(
        store,
        view,
        split=split,
        policy=policy,
        sampler_options=sampler_options,
        drop_last=drop_last,
    ):
        plan = RuntimeBatchPlan(
            split=split,
            window_id=int(step),
            input_kind="event",
            storage_view="event_view",
            materialize_policy=policy,
            window_ids=torch.tensor([int(step)], dtype=torch.long),
            target_id=int(step),
        )
        batch = materialize_event_window_batch(
            store,
            view,
            begin=int(begin),
            end=int(end),
            plan=plan,
            num_layers=num_layers,
            fanouts=fanouts,
            native_sampler=native_sampler,
            sampler_options=sampler_options,
            num_negatives=num_negatives,
            generator=generator,
            comm=comm,
        )
        aligned_values = {
            "edge_local_batches": int(local_batches),
            "edge_global_batches": int(total_batches),
            "edge_empty_padding": bool(int(begin) == int(end) and int(step) >= int(local_batches)),
            "edge_has_local_data": bool(int(begin) < int(end)),
        }
        if batch.meta is not None:
            batch.meta = BatchMeta(
                rank=batch.meta.rank,
                epoch=batch.meta.epoch,
                step=batch.meta.step,
                values={**dict(batch.meta.values), **aligned_values},
            )
        yield BatchWindow(
            elements=(batch,),
            context=WindowContext(split=split, window_id=int(step)),
            meta=BatchMeta(
                rank=store.graph.rank,
                step=int(step),
                values={**_plan_meta(plan), **aligned_values},
            ),
        )


def _iter_edge_event_ranges(
    store: StoreBundle,
    view: Mapping[str, Any],
    *,
    split: str,
    policy: str,
    sampler_options: Mapping[str, Any] | None,
    drop_last: bool,
) -> Iterator[tuple[int, int, int, int, int]]:
    batch_size = int(
        (sampler_options or {}).get("edge_batch_size", 0)
        or (sampler_options or {}).get("event_batch_size", 0)
        or 0
    )
    local_ptr = _edge_event_split_ptr(view, split=split, sampler_options=sampler_options)
    skip_batches = max(0, int((sampler_options or {}).get("skip_batches_per_epoch", 0) or 0))
    if batch_size <= 0:
        plans = build_event_window_plans(store, split=split, policy=policy)
        plan_by_step = {int(plan.window_id): plan for plan in plans}
        last_step = max(plan_by_step) if plan_by_step else -1
        for step in sorted(plan_by_step):
            if int(step) < int(skip_batches):
                continue
            if bool(drop_last) and int(step) == int(last_step):
                continue
            if step >= int(local_ptr.shape[0]):
                yield int(step), 0, 0, int(local_ptr.shape[0]), int(last_step + 1)
            else:
                begin, end = (int(v) for v in local_ptr[step].long().tolist())
                yield int(step), int(begin), int(end), int(local_ptr.shape[0]), int(last_step + 1)
        return

    ranges: list[tuple[int, int]] = []
    for begin, end in _compact_contiguous_ptr(local_ptr).long().tolist():
        begin = int(begin)
        end = int(end)
        if begin >= end:
            continue
        left = begin
        while left < end:
            right = min(end, left + batch_size)
            right = _preserve_timestamp_boundary(view, left=left, right=right, end=end, sampler_options=sampler_options)
            if bool(drop_last) and right - left < batch_size:
                break
            ranges.append((int(left), int(right)))
            left = int(right)
    local_batches = int(len(ranges))
    total_batches = _dist_min_int(local_batches) if bool(drop_last) else _dist_max_int(local_batches)
    profile = bool((sampler_options or {}).get("profile_runtime", False))
    if profile:
        print(
            f"[starrygl.profile] edge_event_batches "
            f"rank={int(store.graph.rank)} split={split} local_batches={local_batches} "
            f"global_batches={total_batches} edge_batch_size={batch_size}",
            flush=True,
        )
    for step in range(min(int(skip_batches), int(total_batches)), total_batches):
        if step < local_batches:
            begin, end = ranges[step]
        else:
            begin = end = 0
        yield int(step), int(begin), int(end), int(local_batches), int(total_batches)


def _compact_contiguous_ptr(ptr: Tensor) -> Tensor:
    ptr = ptr.long().reshape(-1, 2)
    if int(ptr.numel()) == 0 or int(ptr.shape[0]) <= 1:
        return ptr
    rows: list[tuple[int, int]] = []
    current_begin = int(ptr[0, 0].item())
    current_end = int(ptr[0, 1].item())
    for begin_t, end_t in ptr[1:]:
        begin = int(begin_t.item())
        end = int(end_t.item())
        if begin == current_end:
            current_end = end
            continue
        rows.append((current_begin, current_end))
        current_begin, current_end = begin, end
    rows.append((current_begin, current_end))
    return torch.tensor(rows, dtype=torch.long)


def _preserve_timestamp_boundary(
    view: Mapping[str, Any],
    *,
    left: int,
    right: int,
    end: int,
    sampler_options: Mapping[str, Any] | None,
) -> int:
    if not bool((sampler_options or {}).get("preserve_event_timestamp_boundary", False)):
        return int(right)
    if int(right) >= int(end) or int(right) <= int(left):
        return int(right)
    ts = view.get("ts") if isinstance(view, Mapping) else None
    if not isinstance(ts, torch.Tensor) or int(ts.numel()) <= int(right):
        return int(right)
    boundary_ts = ts[int(right) - 1]
    while int(right) < int(end) and bool((ts[int(right)] == boundary_ts).item()):
        right += 1
    return int(right)


def _edge_event_split_ptr(
    view: Mapping[str, Any],
    *,
    split: str,
    sampler_options: Mapping[str, Any] | None,
) -> Tensor:
    splits = view.get("split_time_ptr_2", {}) if isinstance(view, Mapping) else {}
    ptr = splits.get(split) if isinstance(splits, Mapping) else None
    if isinstance(ptr, torch.Tensor) and int(ptr.numel()) > 0 and not bool((sampler_options or {}).get("edge_runtime_resplit", False)):
        return ptr
    if not bool((sampler_options or {}).get("edge_runtime_split", False)):
        if ptr is None:
            ptr = view.get("time_ptr_2", torch.empty((0, 2), dtype=torch.long))
        return ptr if isinstance(ptr, torch.Tensor) else torch.empty((0, 2), dtype=torch.long)

    full_ptr = view.get("time_ptr_2") if isinstance(view, Mapping) else None
    if not isinstance(full_ptr, torch.Tensor) or int(full_ptr.numel()) == 0:
        train_ptr = splits.get("train") if isinstance(splits, Mapping) else None
        full_ptr = train_ptr if isinstance(train_ptr, torch.Tensor) else ptr
    if not isinstance(full_ptr, torch.Tensor) or int(full_ptr.numel()) == 0:
        return torch.empty((0, 2), dtype=torch.long)
    begin = int(full_ptr[:, 0].long().min().item())
    end = int(full_ptr[:, 1].long().max().item())
    if begin >= end:
        return torch.empty((0, 2), dtype=torch.long)
    train_ratio = float((sampler_options or {}).get("edge_split_train_ratio", 0.7))
    val_ratio = float((sampler_options or {}).get("edge_split_val_ratio", 0.15))
    train_ratio = max(0.0, min(1.0, train_ratio))
    val_ratio = max(0.0, min(1.0 - train_ratio, val_ratio))
    total = int(end - begin)
    train_end = begin + int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    key = str(split).strip().lower()
    if key == "train":
        left, right = begin, train_end
    elif key in {"val", "valid", "validation"}:
        left, right = train_end, val_end
    elif key == "test":
        left, right = val_end, end
    else:
        left, right = begin, end
    if left >= right:
        return torch.empty((0, 2), dtype=torch.long)
    return torch.tensor([[int(left), int(right)]], dtype=torch.long)


def materialize_event_window_batch(
    store: StoreBundle,
    view: Mapping[str, Any],
    *,
    begin: int,
    end: int,
    plan: RuntimeBatchPlan,
    num_layers: int = 1,
    fanouts: tuple[int, ...] | list[int] | None = None,
    native_sampler: Any | None = None,
    sampler_options: Mapping[str, Any] | None = None,
    num_negatives: int = 0,
    generator: object | None = None,
    comm: CommScheduler | None = None,
    node_label_rows: Tensor | None = None,
) -> Batch:
    profile = bool((sampler_options or {}).get("profile_runtime", False))
    workload = profile or bool((sampler_options or {}).get("workload_summary", False))
    debug_event = _debug_event_enabled(plan)
    materialize_profile: dict[str, float] = {}
    _debug_event_phase("target_slice_begin", enabled=debug_event, store=store, plan=plan, begin=begin, end=end)
    target_edge_rows = torch.arange(int(begin), int(end), dtype=torch.long, device=view["src"].device)
    start = _profile_start(profile)
    target_src = view["src"].index_select(0, target_edge_rows).long()
    target_dst = view["dst"].index_select(0, target_edge_rows).long()
    target_edge_ids = view["edge_ids"].index_select(0, target_edge_rows).long()
    ts = view["ts"].index_select(0, target_edge_rows) if "ts" in view else None
    node_target = _node_label_target(
        store,
        split=plan.split,
        edge_ts=ts,
        sampler_options=sampler_options,
        label_rows=node_label_rows,
    )
    if node_target is None:
        target_edge_rows, target_src, target_dst, target_edge_ids, ts = _filter_train_remote_positive_edges(
            store,
            target_edge_rows,
            target_src,
            target_dst,
            target_edge_ids,
            ts,
            split=plan.split,
            sampler_options=sampler_options,
            generator=generator,
        )
    _profile_add(materialize_profile, "materialize_target_slice", start, profile)
    _debug_event_phase("target_slice_end", enabled=debug_event, store=store, plan=plan, edges=int(target_edge_rows.numel()))
    start = _profile_start(profile)
    _debug_event_phase("target_build_begin", enabled=debug_event, store=store, plan=plan)
    if node_target is None:
        negative_pool = _negative_dst_pool(view, sampler_options)
        root_target = edge_sampling_root_target(
            target_ids=target_edge_ids,
            target_ts=ts,
            pos_src=target_src,
            pos_dst=target_dst,
            negative_pool=negative_pool,
            edge_ids=target_edge_ids,
        )
    else:
        root_target = node_sampling_root_target(
            target_ids=node_target["node_ids"],
            target_ts=node_target.get("target_ts"),
            node_ids=node_target["node_ids"],
            label=node_target["label"],
            pos_src=target_src,
            pos_dst=target_dst,
            edge_ids=target_edge_ids,
        )
    _profile_add(materialize_profile, "materialize_target_build", start, profile)
    _debug_event_phase("target_build_end", enabled=debug_event, store=store, plan=plan)
    if int(num_negatives) > 0:
        start = _profile_start(profile)
        _debug_event_phase("negative_begin", enabled=debug_event, store=store, plan=plan)
        root_target = with_negative_samples(
            root_target,
            num_negatives=int(num_negatives),
            generator=_compatible_generator(root_target.pos_src, generator),
        )
        _profile_add(materialize_profile, "materialize_negative", start, profile)
        _debug_event_phase("negative_end", enabled=debug_event, store=store, plan=plan, neg=int(root_target.neg_dst.numel()) if root_target.neg_dst is not None else 0)
    no_sample = bool((sampler_options or {}).get("no_sample", False))
    if plan.materialize_policy == "neighbor_sample" and not no_sample and (
        int(target_edge_rows.numel()) > 0 or int(root_target.target_ids.numel()) > 0
    ):
        if native_sampler is None:
            raise ValueError("neighbor_sample requires a native sampler")
        start = _profile_start(profile)
        _debug_event_phase("roots_begin", enabled=debug_event, store=store, plan=plan)
        roots = sampling_roots_from_target(root_target)
        root_profile = (
            _root_profile(roots.node_ids, roots.groups)
            if workload
            else {"root_count": int(roots.node_ids.numel())}
        )
        sample_root_nodes, sample_root_ts = _deduplicate_roots(
            roots.node_ids,
            roots.ts,
            enabled=bool((sampler_options or {}).get("deduplicate_roots", False)),
        )
        root_profile["sample_root_count"] = int(sample_root_nodes.numel())
        _profile_add(materialize_profile, "materialize_roots", start, profile)
        _debug_event_phase("roots_end", enabled=debug_event, store=store, plan=plan, roots=int(sample_root_nodes.numel()))
        start = _profile_start(profile)
        _debug_event_phase("native_sample_begin", enabled=debug_event, store=store, plan=plan, roots=int(sample_root_nodes.numel()))
        if profile:
            print(
                f"[starrygl.profile] native_sample_begin "
                f"rank={int(store.graph.rank)} step={int(plan.window_id)} "
                f"roots={int(sample_root_nodes.numel())}",
                flush=True,
            )
        blocks = sample_native_blocks(native_sampler, root_nodes=sample_root_nodes, root_ts=sample_root_ts)
        native_stats = getattr(native_sampler, "profile_stats", None)
        if profile and isinstance(native_stats, Mapping):
            _copy_last_native_sample_stats(materialize_profile, native_stats)
        _debug_event_phase(
            "native_sample_end",
            enabled=debug_event,
            store=store,
            plan=plan,
            blocks=len(blocks),
            sampled_edges=sum(int(block.edge_ids.numel()) for block in blocks),
        )
        if profile:
            sampled_edges = sum(int(block.edge_ids.numel()) for block in blocks)
            print(
                f"[starrygl.profile] native_sample_end "
                f"rank={int(store.graph.rank)} step={int(plan.window_id)} "
                f"blocks={len(blocks)} sampled_edges={sampled_edges} "
                f"seconds={time.perf_counter() - start:.6f}",
                flush=True,
            )
        _profile_add(materialize_profile, "materialize_native_sample", start, profile)
        start = _profile_start(profile)
        _debug_event_phase("sample_postprocess_begin", enabled=debug_event, store=store, plan=plan)
        feature_graph = sampled_feature_graph(blocks)
        graph = native_target_block(blocks)
        mfgs: tuple[tuple[GraphBlock, ...], ...] = (tuple(blocks),)
        reuse_sampled_edge_ids = bool((sampler_options or {}).get("reuse_sampled_edge_ids_for_features", False))
        sampled_edge_ids = graph_block_sampled_edge_ids(blocks) if reuse_sampled_edge_ids else (graph.edge_ids if len(blocks) == 1 else graph_block_sampled_edge_ids(blocks))
        sampled_edge_ids_sorted = bool(reuse_sampled_edge_ids)
        sampled_profile = _sampled_profile(blocks) if workload else {}
        if workload and isinstance(native_stats, Mapping):
            _copy_last_native_counter_stats(sampled_profile, native_stats)
        _profile_add(materialize_profile, "materialize_sample_postprocess", start, profile)
        _debug_event_phase("sample_postprocess_end", enabled=debug_event, store=store, plan=plan, src=int(feature_graph.src_nodes.numel()), sampled_edges=int(sampled_edge_ids.numel()))
    else:
        start = _profile_start(profile)
        _debug_event_phase("event_graph_begin", enabled=debug_event, store=store, plan=plan)
        if no_sample:
            roots = sampling_roots_from_target(root_target, include_negative=True)
            root_profile = _root_profile(roots.node_ids, roots.groups) if workload else {}
            graph = root_nodes_to_graph_block(roots.node_ids, roots.ts)
        else:
            root_profile = (
                {
                    "root_count": int(target_src.numel()) + int(target_dst.numel()),
                    "unique_root_count": int(torch.unique(torch.cat((target_src, target_dst), dim=0)).numel()) if int(target_src.numel()) else 0,
                }
                if workload
                else {}
            )
            graph = event_rows_to_graph_block(view, target_edge_rows, extra_nodes=_target_extra_nodes(root_target))
        feature_graph = graph
        mfgs = ((graph,),)
        sampled_edge_ids = graph.edge_ids
        sampled_edge_ids_sorted = False
        sampled_profile = (
            {
                "sampled_raw_edges": int(graph.edge_ids.numel()),
                "sampled_deduped_edges": int(graph.edge_ids.numel()),
                "sampled_src_nodes": int(graph.src_nodes.numel()),
                "sampled_dst_nodes": int(graph.dst_nodes.numel()),
            }
            if workload
            else {}
        )
        _profile_add(materialize_profile, "materialize_event_graph", start, profile)
        _debug_event_phase("event_graph_end", enabled=debug_event, store=store, plan=plan, src=int(graph.src_nodes.numel()), edges=int(graph.edge_ids.numel()))
    defer_feature_launch = bool((sampler_options or {}).get("defer_event_feature_launch", False))
    features: dict[str, Tensor] = {}
    pending_edge_features = None
    pending_node_features = None
    requires_node_exchange = False
    attach_block_edge_features = bool((sampler_options or {}).get("attach_block_edge_features", True))
    reuse_sampled_edge_ids = bool((sampler_options or {}).get("reuse_sampled_edge_ids_for_features", False))
    if not defer_feature_launch:
        start = _profile_start(profile)
        _debug_event_phase("attach_comm_begin", enabled=debug_event, store=store, plan=plan)
        if profile:
            print(f"[starrygl.profile] attach_comm_begin rank={int(store.graph.rank)} step={int(plan.window_id)}", flush=True)
        _attach_comm_to_event_blocks(mfgs, comm)
        _debug_event_phase("attach_edge_features_begin", enabled=debug_event, store=store, plan=plan)
        pending_edge_features = (
            _attach_edge_features_to_blocks(
                store,
                mfgs,
                comm=comm,
                unique_edge_ids=sampled_edge_ids if reuse_sampled_edge_ids and sampled_edge_ids_sorted else None,
            )
            if attach_block_edge_features
            else None
        )
        attached_edge_features = pending_edge_features is not None
        _debug_event_phase("attach_edge_features_end", enabled=debug_event, store=store, plan=plan, attached=bool(attached_edge_features))
        if profile:
            print(f"[starrygl.profile] attach_comm_end rank={int(store.graph.rank)} step={int(plan.window_id)}", flush=True)
            print(f"[starrygl.profile] feature_read_begin rank={int(store.graph.rank)} step={int(plan.window_id)}", flush=True)
        _debug_event_phase("feature_read_begin", enabled=debug_event, store=store, plan=plan, src=int(feature_graph.src_nodes.numel()))
        features, requires_node_exchange, pending_node_features = _read_event_features(
            store,
            feature_graph,
            comm=comm,
            defer_finish=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
            read_edge_features=False,
            assume_unique_node_features=not bool((sampler_options or {}).get("deduplicate_node_feature_fetch", False)),
        )
        if profile:
            print(
                f"[starrygl.profile] feature_read_end rank={int(store.graph.rank)} step={int(plan.window_id)} "
                f"features={tuple(features.keys())} pending={pending_node_features is not None} "
                f"requires_exchange={bool(requires_node_exchange)}",
                flush=True,
            )
        if "x" not in features:
            features["x"] = torch.empty(
                (int(feature_graph.src_nodes.numel()), 0),
                dtype=torch.float32,
                device=feature_graph.src_nodes.device,
            )
        _profile_add(materialize_profile, "materialize_feature_read", start, profile)
        _debug_event_phase("feature_read_end", enabled=debug_event, store=store, plan=plan, pending=bool(pending_node_features is not None), exchange=bool(requires_node_exchange))
        if _nonempty_feature_names(store.features.edge_features):
            start = _profile_start(profile)
            _debug_event_phase("pos_edge_read_begin", enabled=debug_event, store=store, plan=plan, edges=int(target_edge_ids.numel()))
            pos_edge = materialize_local_edge_features(
                store,
                target_edge_ids,
                names=_nonempty_feature_names(store.features.edge_features),
            )
            if int(target_edge_ids.numel()) > 0:
                _set_positive_edge_features(features, pos_edge)
            _profile_add(materialize_profile, "materialize_pos_edge_read", start, profile)
            _debug_event_phase("pos_edge_read_end", enabled=debug_event, store=store, plan=plan)
    else:
        features["x"] = torch.empty(
            (int(feature_graph.src_nodes.numel()), 0),
            dtype=torch.float32,
            device=feature_graph.src_nodes.device,
        )
    target_route: TargetRoute | None
    if bool((sampler_options or {}).get("lazy_target_rows", False)):
        target_route = TargetRoute(edge_rows=target_edge_rows)
    else:
        start = _profile_start(profile)
        if profile:
            print(f"[starrygl.profile] target_rows_begin rank={int(store.graph.rank)} step={int(plan.window_id)}", flush=True)
        pos_src_rows, pos_dst_rows = _target_edge_rows(graph, target_src, target_dst)
        neg_src_rows, neg_dst_rows = _negative_edge_rows(graph, root_target)
        if profile:
            print(f"[starrygl.profile] target_rows_end rank={int(store.graph.rank)} step={int(plan.window_id)}", flush=True)
        _profile_add(materialize_profile, "materialize_target_rows", start, profile)
        target_route = TargetRoute(
            edge_rows=target_edge_rows,
            pos_src_rows=pos_src_rows,
            pos_dst_rows=pos_dst_rows,
            neg_src_rows=neg_src_rows,
            neg_dst_rows=neg_dst_rows,
        )
    start = _profile_start(profile)
    if root_target.target_kind == "node":
        if profile:
            print(f"[starrygl.profile] node_target_route_begin rank={int(store.graph.rank)} step={int(plan.window_id)}", flush=True)
        target_nodes = root_target.node_ids if root_target.node_ids is not None else root_target.target_ids
        target_rows = _target_node_rows(graph, target_nodes.long())
        target_ids = root_target.target_ids
        target_ts = root_target.target_ts
        target_label = root_target.label
        if int(target_rows.numel()):
            valid_target = target_rows >= 0
            if not bool(torch.all(valid_target).item()):
                keep = valid_target.nonzero(as_tuple=True)[0]
                if profile:
                    print(
                        f"[starrygl.profile] node_target_route_miss "
                        f"rank={int(store.graph.rank)} step={int(plan.window_id)} "
                        f"missing={int(target_rows.numel()) - int(keep.numel())}",
                        flush=True,
                    )
                target_rows = target_rows.index_select(0, keep)
                target_nodes = target_nodes.index_select(0, keep.to(device=target_nodes.device))
                target_ids = target_ids.index_select(0, keep.to(device=target_ids.device))
                if target_ts is not None:
                    target_ts = target_ts.index_select(0, keep.to(device=target_ts.device))
                if target_label is not None:
                    target_label = target_label.index_select(0, keep.to(device=target_label.device))
        task_target = event_node_target(
            target_ids=target_ids,
            target_nodes=target_nodes,
            target_rows=target_rows,
            target_owner=_local_owner(store, target_ids),
            target_ts=target_ts,
            label=target_label,
            pos_src=target_src,
            pos_dst=target_dst,
            pos_src_rows=_target_node_rows(graph, target_src.long()) if int(target_src.numel()) else None,
            pos_dst_rows=_target_node_rows(graph, target_dst.long()) if int(target_dst.numel()) else None,
            edge_ids=target_edge_ids,
        )
        target_route = task_target.target_route
        if profile:
            print(f"[starrygl.profile] node_target_route_end rank={int(store.graph.rank)} step={int(plan.window_id)}", flush=True)
    else:
        task_target = event_edge_target(
            target_ids=target_edge_ids,
            target_ts=ts,
            target_owner=_local_owner(store, target_edge_ids),
            label=_edge_label(store, target_edge_ids),
            pos_src=target_src,
            pos_dst=target_dst,
            neg_src=root_target.neg_src,
            neg_dst=root_target.neg_dst,
            neg_loss_weight=root_target.neg_loss_weight,
            negative_pool=negative_pool,
            target_route=target_route,
            edge_ids=target_edge_ids,
        )
    sampled_target_overlap = _edge_id_overlap_count(sampled_edge_ids, target_edge_ids)
    mask = view.get("state_write_mask")
    runtime_target = event_runtime_target(
        window_id=plan.window_id,
        edge_ids=target_edge_ids,
        sampled_edge_ids=sampled_edge_ids,
        src=target_src,
        dst=target_dst,
        sampled_target_overlap=sampled_target_overlap,
        neg_dst=root_target.neg_dst,
        neg_src=root_target.neg_src,
        ts=ts,
        node_ids=root_target.target_ids if root_target.target_kind == "node" else None,
        state_write_mask=None if mask is None else mask.index_select(0, target_edge_rows),
    )
    _profile_add(materialize_profile, "materialize_batch_build", start, profile)
    meta_values: dict[str, Any] = {
        "policy": plan.policy,
        "runtime_plan": plan,
        "requires_node_exchange": bool(requires_node_exchange),
        "mfg_shape": (1, len(mfgs[0])),
        "target_edge_count": int(target_edge_rows.numel()),
        "sampled_edge_count": int(sampled_edge_ids.numel()),
        "fanouts": tuple(int(v) for v in fanouts or ()),
        **root_profile,
        **sampled_profile,
    }
    if feature_graph is not graph:
        meta_values["feature_node_ids"] = feature_graph.src_nodes.long()
    if materialize_profile:
        meta_values.update({key: round(float(value), 6) for key, value in materialize_profile.items()})
    if pending_node_features is not None:
        meta_values["_pending_node_feature_fetches"] = ({"window": 0, "pending": pending_node_features},)
    if pending_edge_features is not None:
        meta_values["_pending_edge_feature_fetches"] = pending_edge_features
    if defer_feature_launch:
        staged_feature_reads = None
        if bool((sampler_options or {}).get("stage_event_feature_reads", False)):
            stage_device = (sampler_options or {}).get("_feature_stage_device")
            stage_remote_route = bool((sampler_options or {}).get("stage_event_remote_route", False))
            staged_feature_reads = {}
            node_feature_names = _nonempty_feature_names(store.features.node_features)
            if node_feature_names:
                staged_node = stage_node_feature_fetch(
                    store,
                    feature_graph.src_nodes.long(),
                    names=node_feature_names,
                    assume_unique=not bool((sampler_options or {}).get("deduplicate_node_feature_fetch", False)),
                    output_device=stage_device,
                    stage_remote_route=stage_remote_route,
                )
                if staged_node is not None:
                    staged_feature_reads["node"] = staged_node
            edge_feature_names = _nonempty_feature_names(store.features.edge_features)
            if (
                bool((sampler_options or {}).get("stage_pos_edge_features", False))
                and edge_feature_names
                and int(target_edge_ids.numel()) > 0
            ):
                staged_pos_edge = stage_edge_feature_fetch(
                    store,
                    target_edge_ids.long(),
                    names=edge_feature_names,
                    assume_unique=True,
                    output_device=stage_device,
                    stage_remote_route=stage_remote_route,
                )
                if staged_pos_edge is not None:
                    staged_feature_reads["pos_edge"] = staged_pos_edge
            if bool(attach_block_edge_features) and edge_feature_names:
                unique_edges = (
                    sampled_edge_ids
                    if reuse_sampled_edge_ids and sampled_edge_ids_sorted and isinstance(sampled_edge_ids, Tensor) and int(sampled_edge_ids.numel()) > 0
                    else unique_mfg_edge_ids(mfgs)
                )
                if unique_edges is not None:
                    staged_edges = stage_edge_feature_fetch(
                        store,
                        unique_edges.long(),
                        names=edge_feature_names,
                        assume_unique=True,
                        output_device=stage_device,
                        stage_remote_route=stage_remote_route,
                    )
                    if staged_edges is not None:
                        staged_feature_reads["block_edge"] = staged_edges
            if not staged_feature_reads:
                staged_feature_reads = None
        meta_values["_deferred_event_feature_launch"] = {
            "feature_node_ids": feature_graph.src_nodes.long(),
            "attach_block_edge_features": bool(attach_block_edge_features),
            "target_edge_ids": target_edge_ids.long(),
            "unique_block_edge_ids": sampled_edge_ids.long() if reuse_sampled_edge_ids and sampled_edge_ids_sorted else None,
            "staged_feature_reads": staged_feature_reads,
        }
    batch_features = {key: (value,) for key, value in features.items()}
    batch_targets = {"task": task_target, "runtime": runtime_target}
    return materialized_batch(
        mode="event",
        features=batch_features,
        targets=batch_targets,
        mfgs=mfgs,
        graph=graph,
        num_layers=int(num_layers),
        window=WindowContext(split=plan.split, window_id=plan.window_id),
        rank=store.graph.rank,
        step=plan.window_id,
        meta_values=meta_values,
        requires_node_exchange=bool(requires_node_exchange),
        pending_node_features=pending_node_features,
        pending_edge_features=pending_edge_features,
        deferred_feature_launch=bool(defer_feature_launch),
    )


def launch_deferred_event_feature_fetches(
    batch: Batch,
    store: StoreBundle,
    *,
    comm: CommScheduler | None,
    sampler_options: Mapping[str, Any] | None = None,
) -> Batch:
    values = getattr(getattr(batch, "meta", None), "values", None)
    if not isinstance(values, Mapping) or "_deferred_event_feature_launch" not in values:
        return batch
    if batch.mfgs is None:
        return batch
    info = values.get("_deferred_event_feature_launch")
    if not isinstance(info, Mapping):
        return batch
    staged_feature_reads = info.get("staged_feature_reads")
    if not isinstance(staged_feature_reads, Mapping):
        staged_feature_reads = {}
    profile = bool((sampler_options or {}).get("profile_runtime", False))
    profile_device = _profile_device_from_batch(batch)
    launch_profile: dict[str, float] = {}
    start = _profile_start(profile, profile_device)
    _attach_comm_to_event_blocks(batch.mfgs, comm)
    _profile_add(launch_profile, "launch_feature_attach_comm", start, profile, profile_device)
    pending_edge_features = None
    if bool(info.get("attach_block_edge_features", True)):
        start = _profile_start(profile, profile_device)
        unique_block_edge_ids = info.get("unique_block_edge_ids")
        pending_edge_features = _attach_edge_features_to_blocks(
            store,
            batch.mfgs,
            comm=comm,
            staged=staged_feature_reads.get("block_edge"),
            unique_edge_ids=unique_block_edge_ids if isinstance(unique_block_edge_ids, Tensor) else None,
            defer_local_read=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
            profile=launch_profile if profile else None,
            profile_device=profile_device,
        )
        _profile_add(launch_profile, "launch_feature_edge_attach_total", start, profile, profile_device)
    feature_node_ids = info.get("feature_node_ids")
    if not isinstance(feature_node_ids, Tensor):
        feature_node_ids = batch.graph.src_nodes if batch.graph is not None else torch.empty(0, dtype=torch.long)
    start = _profile_start(profile, profile_device)
    feature_graph = GraphBlock(
        src_nodes=feature_node_ids.long(),
        dst_nodes=feature_node_ids.long(),
        edge_ids=feature_node_ids.new_empty((0,)),
        format="native",
        row=feature_node_ids.new_empty((0,)),
        col=feature_node_ids.new_empty((0,)),
        edge_index=torch.empty((2, 0), dtype=torch.long, device=feature_node_ids.device),
        num_src=int(feature_node_ids.numel()),
        num_dst=int(feature_node_ids.numel()),
    )
    _profile_add(launch_profile, "launch_feature_graph_build", start, profile, profile_device)
    start = _profile_start(profile, profile_device)
    features, requires_node_exchange, pending_node_features = _read_event_features(
        store,
        feature_graph,
        comm=comm,
        defer_finish=bool((sampler_options or {}).get("defer_node_feature_finish", False)),
        read_edge_features=bool(info.get("attach_block_edge_features", True)) and pending_edge_features is None,
        staged_node_features=staged_feature_reads.get("node"),
        profile=launch_profile if profile else None,
        profile_device=profile_device,
        assume_unique_node_features=not bool((sampler_options or {}).get("deduplicate_node_feature_fetch", False)),
    )
    _profile_add(launch_profile, "launch_feature_read_event_total", start, profile, profile_device)
    if "x" not in features:
        features["x"] = torch.empty((int(feature_node_ids.numel()), 0), dtype=torch.float32, device=feature_node_ids.device)
    target_edge_ids = info.get("target_edge_ids")
    if isinstance(target_edge_ids, Tensor) and _nonempty_feature_names(store.features.edge_features):
        start = _profile_start(profile, profile_device)
        pos_edge = _finish_staged_pos_edge_features(
            staged_feature_reads.get("pos_edge"),
            profile=launch_profile if profile else None,
            profile_device=profile_device,
        )
        if pos_edge is None:
            pos_edge = materialize_local_edge_features(
                store,
                target_edge_ids.long(),
                names=_nonempty_feature_names(store.features.edge_features),
                profile=launch_profile if profile else None,
                profile_prefix="launch_feature_pos_edge",
                profile_device=profile_device,
            )
        _profile_add(launch_profile, "launch_feature_pos_edge_total", start, profile, profile_device)
        if int(target_edge_ids.numel()) > 0:
            _set_positive_edge_features(features, pos_edge)
    batch.features = {key: (value,) for key, value in features.items()}
    meta_values = dict(values)
    meta_values.pop("_deferred_event_feature_launch", None)
    meta_values["requires_node_exchange"] = bool(requires_node_exchange)
    if pending_node_features is not None:
        meta_values["_pending_node_feature_fetches"] = ({"window": 0, "pending": pending_node_features},)
    if pending_edge_features is not None:
        meta_values["_pending_edge_feature_fetches"] = pending_edge_features
    if launch_profile:
        meta_values.update({key: round(float(value), 6) for key, value in launch_profile.items()})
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
            pending_node_features=pending_node_features,
            pending_edge_features=pending_edge_features,
        ),
    )
    return batch


def prelaunch_deferred_event_feature_counts(batch: Batch, store: StoreBundle) -> int:
    values = getattr(getattr(batch, "meta", None), "values", None)
    if not isinstance(values, Mapping):
        return 0
    info = values.get("_deferred_event_feature_launch")
    if not isinstance(info, Mapping):
        return 0
    staged_feature_reads = info.get("staged_feature_reads")
    if not isinstance(staged_feature_reads, Mapping):
        return 0
    launched = 0
    if bool(info.get("attach_block_edge_features", True)):
        if prelaunch_staged_feature_counts(staged_feature_reads.get("block_edge"), store, "edge_dist_index"):
            launched += 1
    if prelaunch_staged_feature_counts(staged_feature_reads.get("node"), store, "node_dist_index"):
        launched += 1
    return launched


def _attach_comm_to_event_blocks(mfgs, comm: CommScheduler | None) -> None:
    if comm is None:
        return
    for window in mfgs:
        for block in window:
            block.cache["comm"] = comm


def _attach_edge_features_to_blocks(
    store: StoreBundle,
    mfgs,
    *,
    comm: CommScheduler | None,
    staged=None,
    unique_edge_ids: Tensor | None = None,
    defer_local_read: bool = False,
    profile: dict[str, float] | None = None,
    profile_device: torch.device | None = None,
) -> tuple[Mapping[str, Any], ...] | None:
    edge_feature_names = _nonempty_feature_names(store.features.edge_features)
    if not edge_feature_names:
        return None
    enabled = profile is not None
    start = _profile_start(enabled, profile_device)
    edge_blocks: list[tuple[int, int, Tensor]] = []
    edge_pieces: list[Tensor] = []
    for window_id, window in enumerate(mfgs):
        for layer_id, block in enumerate(window):
            if int(block.edge_ids.numel()) > 0:
                edge_blocks.append((int(window_id), int(layer_id), block.edge_ids.long()))
                edge_pieces.append(block.edge_ids.long())
    _profile_add(profile, "launch_feature_edge_collect", start, enabled, profile_device)
    if not edge_pieces:
        device = next(iter(store.features.edge_features.values())).device
        materialize_edge_features(
            store,
            torch.empty(0, dtype=torch.long, device=device),
            names=edge_feature_names,
            comm=comm,
            assume_unique=True,
            profile=profile,
            profile_prefix="launch_feature_edge_empty",
            profile_device=profile_device,
        )
        return None
    if unique_edge_ids is None:
        start = _profile_start(enabled, profile_device)
        all_edge_ids = torch.cat(edge_pieces, dim=0)
        _profile_add(profile, "launch_feature_edge_cat", start, enabled, profile_device)
        start = _profile_start(enabled, profile_device)
        unique_edge_ids = torch.unique(all_edge_ids, sorted=True)
        _profile_add(profile, "launch_feature_edge_unique", start, enabled, profile_device)
    else:
        unique_edge_ids = unique_edge_ids.long()
    start = _profile_start(enabled, profile_device)
    pending = launch_edge_feature_fetch(
        store,
        unique_edge_ids,
        names=edge_feature_names,
        comm=comm,
        assume_unique=True,
        staged=staged,
        defer_local_read=bool(defer_local_read),
        profile=profile,
        profile_prefix="launch_feature_edge_fetch",
        profile_device=profile_device,
    )
    _profile_add(profile, "launch_feature_edge_fetch_total", start, enabled, profile_device)
    return (
        {
            "pending": pending,
            "unique_edge_ids": unique_edge_ids.long(),
            "blocks": tuple(
                {
                    "window": window_id,
                    "layer": layer_id,
                    "edge_ids": edge_ids,
                }
                for window_id, layer_id, edge_ids in edge_blocks
            ),
        },
    )


def _finish_staged_pos_edge_features(
    staged,
    *,
    profile: dict[str, float] | None = None,
    profile_device: torch.device | None = None,
) -> dict[str, Tensor] | None:
    if staged is None:
        return None
    enabled = profile is not None
    start = _profile_start(enabled, profile_device)
    staged.wait()
    _profile_add(profile, "launch_feature_pos_edge_staged_wait", start, enabled, profile_device)
    if int(staged.missing_ids.numel()) != 0:
        return None
    return dict(staged.out)


def _set_positive_edge_features(features: dict[str, Tensor], values: Mapping[str, Tensor]) -> None:
    if "edge" in values:
        edge = values["edge"]
    elif values:
        edge = next(iter(values.values()))
    else:
        return
    features["pos_edge_feat"] = edge
    features.setdefault("edge", edge)


_sampled_feature_graph = sampled_feature_graph
_sampled_edge_ids = graph_block_sampled_edge_ids
_local_edge_index = local_edge_index
_unique_mfg_edge_ids = unique_mfg_edge_ids


def _target_extra_nodes(target: TaskTarget) -> Tensor | None:
    pieces = []
    if target.target_kind == "node":
        nodes = target.node_ids if target.node_ids is not None else target.target_ids
        if nodes is not None and int(nodes.numel()) > 0:
            pieces.append(nodes.long())
    if target.neg_src is not None and int(target.neg_src.numel()) > 0:
        pieces.append(target.neg_src.long())
    if target.neg_dst is not None and int(target.neg_dst.numel()) > 0:
        pieces.append(target.neg_dst.long())
    if not pieces:
        return None
    return torch.cat(pieces, dim=0)


def _node_label_target(
    store: StoreBundle,
    *,
    split: str,
    edge_ts: Tensor | None,
    sampler_options: Mapping[str, Any] | None,
    label_rows: Tensor | None = None,
) -> dict[str, Tensor] | None:
    if not _is_node_prediction(sampler_options):
        return None
    labels = store.labels.node_label
    nodes = store.labels.node_label_ids
    if labels is None or nodes is None:
        return None
    ts = store.labels.node_label_ts
    if label_rows is not None:
        pos = label_rows.long().to(device=nodes.device)
    else:
        split_mask = _node_label_split_mask(store.labels.node_label_split, split=split, rows=int(nodes.numel()))
        if ts is not None and edge_ts is not None and int(edge_ts.numel()) > 0:
            edge_ts = edge_ts.to(device=ts.device, dtype=ts.dtype).reshape(-1)
            left = edge_ts.min()
            right = edge_ts.max()
            split_mask = split_mask & (ts >= left) & (ts <= right)
        pos = split_mask.nonzero(as_tuple=True)[0]
    if int(pos.numel()) == 0:
        return {
            "node_ids": nodes.new_empty((0,)),
            "target_ts": None if ts is None else ts.new_empty((0,)),
            "label": labels.new_empty((0, *labels.shape[1:])) if labels.dim() > 1 else labels.new_empty((0,)),
        }
    return {
        "node_ids": nodes.index_select(0, pos.to(device=nodes.device)).long(),
        "target_ts": None if ts is None else ts.index_select(0, pos.to(device=ts.device)),
        "label": labels.index_select(0, pos.to(device=labels.device)),
    }


def _is_node_prediction(sampler_options: Mapping[str, Any] | None) -> bool:
    return str((sampler_options or {}).get("_task_name", "")).strip().lower() == "node_prediction"


def _iter_node_label_event_windows(
    store: StoreBundle,
    view: Mapping[str, Any],
    *,
    split: str,
    policy: str,
    num_layers: int,
    fanouts: tuple[int, ...] | list[int] | None,
    sampler_options: Mapping[str, Any] | None,
    num_negatives: int,
    generator: object | None,
    comm: CommScheduler | None,
) -> Iterator[BatchWindow]:
    labels = store.labels.node_label
    nodes = store.labels.node_label_ids
    if labels is None or nodes is None:
        return
    split_mask = _node_label_split_mask(store.labels.node_label_split, split=split, rows=int(nodes.numel()))
    rows = split_mask.nonzero(as_tuple=True)[0].long()
    batch_size = int((sampler_options or {}).get("node_label_batch_size", 0) or (sampler_options or {}).get("batch_size", 0) or 3000)
    batch_size = max(1, batch_size)
    profile = bool((sampler_options or {}).get("profile_runtime", False))
    if profile:
        print(
            f"[starrygl.profile] node_label_event_batches "
            f"rank={int(store.graph.rank)} split={split} labels={int(rows.numel())} batch_size={batch_size}",
            flush=True,
        )
    native_sampler = (
        build_native_event_sampler(
            store,
            view,
            fanouts=fanouts,
            num_layers=num_layers,
            options=sampler_options,
        )
        if policy == "neighbor_sample" and not bool((sampler_options or {}).get("no_sample", False))
        else None
    )
    local_batches = int(math.ceil(int(rows.numel()) / batch_size)) if int(rows.numel()) else 0
    total_batches = _dist_max_int(local_batches)
    for step in range(total_batches):
        begin_row = int(step) * batch_size
        label_rows = rows[int(begin_row) : int(begin_row) + batch_size].contiguous()
        edge_begin, edge_end = _event_range_for_label_rows(store, view, label_rows)
        if profile and step < 3:
            print(
                f"[starrygl.profile] node_label_event_batch "
                f"rank={int(store.graph.rank)} split={split} step={int(step)} "
                f"label_rows={int(label_rows.numel())} edge_begin={int(edge_begin)} "
                f"edge_end={int(edge_end)} edge_count={int(edge_end) - int(edge_begin)}",
                flush=True,
            )
        plan = RuntimeBatchPlan(
            split=split,
            window_id=int(step),
            input_kind="event",
            storage_view="event_view",
            materialize_policy=policy,
            window_ids=torch.tensor([int(step)], dtype=torch.long),
            target_id=int(step),
        )
        batch = materialize_event_window_batch(
            store,
            view,
            begin=int(edge_begin),
            end=int(edge_end),
            plan=plan,
            num_layers=num_layers,
            fanouts=fanouts,
            native_sampler=native_sampler,
            sampler_options=sampler_options,
            num_negatives=num_negatives,
            generator=generator,
            comm=comm,
            node_label_rows=label_rows,
        )
        yield BatchWindow(
            elements=(batch,),
            context=WindowContext(split=split, window_id=int(step)),
            meta=BatchMeta(
                rank=store.graph.rank,
                step=int(step),
                values={
                    **_plan_meta(plan),
                    "node_label_local_batches": int(local_batches),
                    "node_label_global_batches": int(total_batches),
                    "node_label_empty_padding": bool(int(label_rows.numel()) == 0 and int(step) >= int(local_batches)),
                },
            ),
        )


def _dist_max_int(value: int) -> int:
    value = int(value)
    if not (dist.is_available() and dist.is_initialized()):
        return max(0, value)
    backend = str(dist.get_backend()).lower()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))) if backend == "nccl" else torch.device("cpu")
    tensor = torch.tensor([max(0, value)], dtype=torch.long, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return int(tensor.item())


def _dist_min_int(value: int) -> int:
    value = int(value)
    if not (dist.is_available() and dist.is_initialized()):
        return max(0, value)
    backend = str(dist.get_backend()).lower()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))) if backend == "nccl" else torch.device("cpu")
    tensor = torch.tensor([max(0, value)], dtype=torch.long, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
    return int(tensor.item())


def _debug_event_enabled(plan: RuntimeBatchPlan) -> bool:
    try:
        after = int(os.environ.get("STARRYGL_DEBUG_AFTER_STEP", "-1"))
    except ValueError:
        after = -1
    return after >= 0 and int(plan.window_id) >= after


def _debug_event_phase(
    phase: str,
    *,
    enabled: bool,
    store: StoreBundle,
    plan: RuntimeBatchPlan,
    **values: object,
) -> None:
    if not bool(enabled):
        return
    suffix = " ".join(f"{key}={value}" for key, value in values.items())
    print(
        f"[starrygl.event_debug] phase={phase} rank={int(store.graph.rank)} "
        f"step={int(plan.window_id)}{(' ' + suffix) if suffix else ''}",
        flush=True,
    )


def _event_range_for_label_rows(store: StoreBundle, view: Mapping[str, Any], label_rows: Tensor) -> tuple[int, int]:
    ts = store.labels.node_label_ts
    event_ts = view.get("ts")
    if ts is None or event_ts is None or int(label_rows.numel()) == 0 or int(event_ts.numel()) == 0:
        return 0, 0
    batch_ts = ts.index_select(0, label_rows.to(device=ts.device)).to(device=event_ts.device, dtype=event_ts.dtype)
    left = batch_ts.min().reshape(1)
    right = batch_ts.max().reshape(1)
    begin = torch.searchsorted(event_ts.reshape(-1), left, right=False).item()
    end = torch.searchsorted(event_ts.reshape(-1), right, right=True).item()
    return int(begin), int(end)


def _node_label_split_mask(split_values: Tensor | None, *, split: str, rows: int) -> Tensor:
    if split_values is None:
        return torch.ones(int(rows), dtype=torch.bool)
    code = {"train": 0, "val": 1, "valid": 1, "validation": 1, "test": 2}.get(str(split).strip().lower(), 0)
    return split_values.long().reshape(-1)[: int(rows)] == int(code)


def _read_event_features(
    store: StoreBundle,
    graph: GraphBlock,
    *,
    comm: CommScheduler | None = None,
    defer_finish: bool = False,
    read_edge_features: bool = True,
    staged_node_features=None,
    profile: dict[str, float] | None = None,
    profile_device: torch.device | None = None,
    assume_unique_node_features: bool = True,
) -> tuple[dict[str, Tensor], bool, PendingNodeFeatureFetch | None]:
    features: dict[str, Tensor] = {}
    requires_node_exchange = False
    pending: PendingNodeFeatureFetch | None = None
    enabled = profile is not None
    node_feature_names = _nonempty_feature_names(store.features.node_features)
    if node_feature_names:
        if bool(defer_finish):
            start = _profile_start(enabled, profile_device)
            pending = launch_node_feature_fetch(
                store,
                graph.src_nodes,
                names=node_feature_names,
                comm=comm,
                assume_unique=bool(assume_unique_node_features),
                staged=staged_node_features,
                defer_local_read=True,
                profile=profile,
                profile_prefix="launch_feature_node_fetch",
                profile_device=profile_device,
            )
            _profile_add(profile, "launch_feature_node_fetch_launch", start, enabled, profile_device)
            requires_node_exchange = bool(pending.remote)
            if not pending.remote and not pending.response_handles and pending.local_rows is None:
                from starrygl.executor.runtime.exchange import finish_node_feature_fetch

                start = _profile_start(enabled, profile_device)
                features.update(finish_node_feature_fetch(pending))
                _profile_add(profile, "launch_feature_node_fetch_finish_local", start, enabled, profile_device)
                pending = None
        else:
            start = _profile_start(enabled, profile_device)
            node_features, requires_node_exchange = materialize_node_features(
                store,
                graph.src_nodes,
                names=node_feature_names,
                comm=comm,
                assume_unique=bool(assume_unique_node_features),
                profile=profile,
                profile_prefix="launch_feature_node_fetch",
                profile_device=profile_device,
            )
            _profile_add(profile, "launch_feature_node_materialize", start, enabled, profile_device)
            features.update(node_features)
    edge_feature_names = _nonempty_feature_names(store.features.edge_features)
    if bool(read_edge_features) and int(graph.edge_ids.numel()) > 0 and edge_feature_names:
        start = _profile_start(enabled, profile_device)
        features.update(store.features.read_edges(graph.edge_ids, names=edge_feature_names))
        _profile_add(profile, "launch_feature_inline_edge_read", start, enabled, profile_device)
    return features, requires_node_exchange, pending


def _nonempty_feature_names(features: Mapping[str, Tensor]) -> tuple[str, ...]:
    out = []
    for name, value in features.items():
        if value.dim() == 0:
            continue
        if value.dim() > 1 and int(value.shape[-1]) == 0:
            continue
        out.append(str(name))
    return tuple(out)


def _local_owner(store: StoreBundle, target_ids: Tensor) -> Tensor:
    return torch.full_like(target_ids.long(), int(store.graph.rank), dtype=torch.long)


def _filter_train_remote_positive_edges(
    store: StoreBundle,
    target_edge_rows: Tensor,
    target_src: Tensor,
    target_dst: Tensor,
    target_edge_ids: Tensor,
    ts: Tensor | None,
    *,
    split: str,
    sampler_options: Mapping[str, Any] | None,
    generator: object | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    if str(split) != "train":
        return target_edge_rows, target_src, target_dst, target_edge_ids, ts
    prob = float((sampler_options or {}).get("remote_positive_keep_prob", 1.0))
    if prob >= 1.0 or int(target_src.numel()) == 0:
        return target_edge_rows, target_src, target_dst, target_edge_ids, ts
    if prob <= 0.0:
        prob = 0.0
    index = store.graph.partition.get("node_dist_index") if store.graph.prepare is not None else None
    if not isinstance(index, Tensor):
        return target_edge_rows, target_src, target_dst, target_edge_ids, ts
    src_rank = dist_part(index.long().index_select(0, target_src.to(device=index.device).long()))
    dst_rank = dist_part(index.long().index_select(0, target_dst.to(device=index.device).long()))
    remote = src_rank != dst_rank
    hot_node_ids = _hot_node_ids_from_store(store)
    if int(hot_node_ids.numel()) > 0:
        src_hot = _membership_mask(target_src.long(), hot_node_ids.to(device=target_src.device)).to(device=remote.device)
        dst_hot = _membership_mask(target_dst.long(), hot_node_ids.to(device=target_dst.device)).to(device=remote.device)
        remote = remote & ~(src_hot | dst_hot)
    if not bool(remote.any().item()):
        return target_edge_rows, target_src, target_dst, target_edge_ids, ts
    keep = ~remote
    remote_pos = remote.nonzero(as_tuple=True)[0]
    if prob > 0.0 and int(remote_pos.numel()) > 0:
        rand_gen = _compatible_generator(remote_pos, generator)
        keep_remote = torch.rand(int(remote_pos.numel()), device=remote_pos.device, generator=rand_gen) < float(prob)
        keep.index_copy_(0, remote_pos, keep_remote)
    keep_pos = keep.nonzero(as_tuple=True)[0]
    if int(keep_pos.numel()) == int(target_edge_rows.numel()):
        return target_edge_rows, target_src, target_dst, target_edge_ids, ts
    keep_pos = keep_pos.to(device=target_edge_rows.device)
    return (
        target_edge_rows.index_select(0, keep_pos),
        target_src.index_select(0, keep_pos.to(device=target_src.device)),
        target_dst.index_select(0, keep_pos.to(device=target_dst.device)),
        target_edge_ids.index_select(0, keep_pos.to(device=target_edge_ids.device)),
        None if ts is None else ts.index_select(0, keep_pos.to(device=ts.device)),
    )


def _edge_label(store: StoreBundle, edge_ids: Tensor) -> Tensor | None:
    if store.labels.edge_label is None or int(edge_ids.numel()) == 0:
        return None
    index = store.graph.partition.get("edge_dist_index") if store.graph.prepare is not None else None
    rows = edge_ids.long() if index is None else _dist_loc(index.long().index_select(0, edge_ids.long()))
    return store.labels.read_edge_rows(rows)


def _edge_id_overlap_count(lhs: Tensor | None, rhs: Tensor | None) -> int:
    if lhs is None or rhs is None or int(lhs.numel()) == 0 or int(rhs.numel()) == 0:
        return 0
    left = torch.unique(lhs.detach().long().cpu(), sorted=True)
    right = torch.unique(rhs.detach().long().cpu(), sorted=True)
    idx = torch.searchsorted(left, right)
    valid = idx < int(left.numel())
    if not bool(valid.any().item()):
        return 0
    safe = idx.clamp_max(int(left.numel()) - 1)
    return int((valid & (left.index_select(0, safe) == right)).sum().item())


def _target_edge_rows(graph: GraphBlock, src: Tensor, dst: Tensor) -> tuple[Tensor, Tensor]:
    return _target_node_rows(graph, src.long()), _target_node_rows(graph, dst.long())


def _negative_edge_rows(graph: GraphBlock, target: TaskTarget) -> tuple[Tensor | None, Tensor | None]:
    if target.neg_dst is None:
        return None, None
    neg_src = target.neg_src
    neg_src_rows = None if neg_src is None else _target_node_rows(graph, neg_src.long())
    return neg_src_rows, _target_node_rows(graph, target.neg_dst.long())


def _target_node_rows(graph: GraphBlock, target: Tensor) -> Tensor:
    rows = _local_node_rows(graph, graph.dst_nodes.long(), target.long(), key="dst")
    if bool(torch.any(rows < 0).item()) and not torch.equal(graph.src_nodes.long(), graph.dst_nodes.long()):
        rows = _local_node_rows(graph, graph.src_nodes.long(), target.long(), key="src")
    return rows


def _local_node_rows(graph: GraphBlock, nodes: Tensor, target: Tensor, *, key: str) -> Tensor:
    del graph, key
    if int(target.numel()) == 0:
        return torch.empty(0, dtype=torch.long, device=target.device)
    return compact_lookup_rows(nodes, target)


def _negative_dst_pool(view: Mapping[str, Any], options: Mapping[str, Any] | None = None) -> NegativeSamplePool:
    options = {} if options is None else options
    local = view.get("dst_pool")
    if local is None:
        dst = view.get("dst")
        local = torch.unique(dst.long(), sorted=True) if dst is not None and int(dst.numel()) else torch.empty(0, dtype=torch.long)
    global_ = view.get("global_dst_pool")
    if global_ is None or int(global_.numel()) == 0:
        global_ = local
    hot = view.get("hot_node_ids")
    if isinstance(hot, Tensor) and int(hot.numel()) > 0:
        local = _merge_local_hot_dst_pool(local.long(), global_.long(), hot.long())
    if str(options.get("negative_global_pool", "")).strip().lower() in {"remote", "remote_dst", "nonlocal_dst"}:
        global_ = _cached_remote_dst_pool(view, local.long(), global_.long())
        if int(global_.numel()) == 0:
            global_ = local
    local_prob = float(options.get("negative_local_prob", 1.0))
    global_prob = float(options.get("negative_global_prob", 0.0))
    correction = str(options.get("negative_weight_correction", "none"))
    local_weight = 1.0
    global_weight = 1.0
    local_membership_map = None
    p_local, p_global = _negative_mix_prob(local_prob, global_prob)
    if correction in {"inverse_probability", "inverse_prob", "unbiased"}:
        local_weight = 1.0 / max(p_local, 1e-12) if p_local > 0.0 else 0.0
        global_weight = 1.0 / max(p_global, 1e-12) if p_global > 0.0 else 0.0
    elif correction == "memshare":
        local_count = max(1.0, float(local.numel()))
        global_count = max(1.0, float(global_.numel()))
        local_weight = 1.0
        global_weight = (p_local / max(p_global, 1e-12)) * (global_count / local_count) if p_global > 0.0 else 1.0
    return NegativeSamplePool(
        mode="dst",
        local_dst_ids=local.long(),
        global_dst_ids=global_.long(),
        local_prob=local_prob,
        global_prob=global_prob,
        local_loss_weight=local_weight,
        global_loss_weight=global_weight,
        local_membership_map=local_membership_map,
    )


def _negative_mix_prob(local_prob: float, global_prob: float) -> tuple[float, float]:
    local = max(0.0, float(local_prob))
    global_ = max(0.0, float(global_prob))
    total = local + global_
    if total == 0.0:
        return 1.0, 0.0
    return local / total, global_ / total


def _copy_last_native_sample_stats(materialize_profile: dict[str, float], native_stats: Mapping[str, Any]) -> None:
    mapping = {
        "last_native_neighbor_sample_seconds": "materialize_native_neighbor_sample",
        "last_native_sampling_output_seconds": "materialize_native_sampling_output",
        "last_native_block_build_seconds": "materialize_native_block_build",
        "last_native_sample_total_seconds": "materialize_native_sample_total_wall",
    }
    for src, dst in mapping.items():
        value = native_stats.get(src)
        if value is None:
            continue
        try:
            materialize_profile[dst] = float(value)
        except (TypeError, ValueError):
            continue


def _copy_last_native_counter_stats(sampled_profile: dict[str, int | float], native_stats: Mapping[str, Any]) -> None:
    prefix = "last_native_counter_"
    for key, value in native_stats.items():
        if not str(key).startswith(prefix):
            continue
        name = "native_" + str(key)[len(prefix) :]
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric == 0:
            continue
        sampled_profile[name] = int(numeric) if numeric.is_integer() else numeric


def _cached_remote_dst_pool(view: Mapping[str, Any], local: Tensor, global_: Tensor) -> Tensor:
    if int(local.numel()) == 0 or int(global_.numel()) == 0:
        return global_.long()
    cached = view.get("_dst_pool_remote")
    if isinstance(cached, Tensor):
        return cached
    ids = global_.long().cpu()
    keep = compact_lookup_rows(local.long().cpu(), ids) < 0
    remote = global_.long().index_select(0, keep.to(device=global_.device).nonzero(as_tuple=True)[0])
    if isinstance(view, dict):
        view["_dst_pool_remote"] = remote
    return remote


def _hot_node_ids_from_store(store: StoreBundle) -> Tensor:
    if store.graph.prepare is None:
        return torch.empty(0, dtype=torch.long)
    hot = store.graph.partition.get("hot_node_ids")
    if not isinstance(hot, Tensor):
        return torch.empty(0, dtype=torch.long)
    return hot.long()


def _merge_local_hot_dst_pool(local: Tensor, global_: Tensor, hot: Tensor) -> Tensor:
    if int(hot.numel()) == 0:
        return local.long()
    if int(global_.numel()) > 0:
        hot = hot.index_select(0, _membership_mask(hot.long(), global_.long()).nonzero(as_tuple=True)[0])
    if int(hot.numel()) == 0:
        return local.long()
    if int(local.numel()) == 0:
        return torch.unique(hot.long(), sorted=True)
    return torch.unique(torch.cat((local.long(), hot.long().to(device=local.device)), dim=0), sorted=True)


def _membership_mask(values: Tensor, candidates: Tensor) -> Tensor:
    if int(values.numel()) == 0:
        return torch.empty(0, dtype=torch.bool, device=values.device)
    if int(candidates.numel()) == 0:
        return torch.zeros(int(values.numel()), dtype=torch.bool, device=values.device)
    sorted_candidates = torch.unique(candidates.long().to(device=values.device), sorted=True)
    idx = torch.searchsorted(sorted_candidates, values.long())
    valid = idx < int(sorted_candidates.numel())
    safe = idx.clamp_max(max(0, int(sorted_candidates.numel()) - 1))
    return valid & (sorted_candidates.index_select(0, safe) == values.long())


def _compatible_generator(like: Tensor | None, generator: object | None) -> torch.Generator | None:
    if generator is None or like is None:
        return None
    if not isinstance(generator, torch.Generator):
        return None
    try:
        return generator if str(generator.device) == str(like.device) else None
    except Exception:
        return None


def _deduplicate_roots(nodes: Tensor, ts: Tensor | None, *, enabled: bool = True) -> tuple[Tensor, Tensor | None]:
    if not bool(enabled) or int(nodes.numel()) <= 1:
        return nodes.long(), None if ts is None else ts
    node_ids = nodes.long()
    pos = torch.arange(int(node_ids.numel()), dtype=torch.long, device=node_ids.device)
    if ts is None:
        _, inverse = torch.unique(node_ids, sorted=False, return_inverse=True)
    else:
        key = _packed_node_ts_key(node_ids, ts.to(device=node_ids.device, dtype=torch.long))
        if key is None:
            key_2d = torch.stack((node_ids, ts.to(device=node_ids.device, dtype=torch.long)), dim=1)
            _, inverse = torch.unique(key_2d, dim=0, sorted=False, return_inverse=True)
        else:
            _, inverse = torch.unique(key, sorted=False, return_inverse=True)
    first = torch.full((int(inverse.max().item()) + 1,), int(node_ids.numel()), dtype=torch.long, device=node_ids.device)
    first.scatter_reduce_(0, inverse, pos, reduce="amin", include_self=True)
    keep = first.index_select(0, inverse) == pos
    index = keep.nonzero(as_tuple=True)[0]
    return node_ids.index_select(0, index), None if ts is None else ts.index_select(0, index.to(device=ts.device))


def _packed_node_ts_key(node_ids: Tensor, ts: Tensor) -> Tensor | None:
    if int(node_ids.numel()) == 0:
        return node_ids.long()
    factor = int(node_ids.max().item()) + 1
    if factor <= 0:
        return None
    shifted_ts = ts.long() - ts.long().min()
    max_shift = int(shifted_ts.max().item()) if int(shifted_ts.numel()) else 0
    if max_shift > torch.iinfo(torch.long).max // max(1, factor):
        return None
    return shifted_ts.mul(int(factor)).add(node_ids.long())


def _root_profile(nodes: Tensor, groups: Mapping[str, tuple[int, int]] | None) -> dict[str, int]:
    out = {
        "root_count": int(nodes.numel()),
        "unique_root_count": int(torch.unique(nodes.long()).numel()) if int(nodes.numel()) else 0,
    }
    if groups is not None:
        for name, (begin, end) in groups.items():
            out[f"root_{name}_count"] = max(0, int(end) - int(begin))
    return out


def _sampled_profile(blocks: Sequence[GraphBlock]) -> dict[str, int]:
    raw_edges = 0
    deduped_edges = 0
    src_nodes = 0
    dst_nodes = 0
    for block in blocks:
        raw_edges += int(block.cache.get("raw_edge_count", int(block.edge_ids.numel())))
        deduped_edges += int(block.cache.get("deduped_edge_count", int(block.edge_ids.numel())))
        src_nodes += int(block.src_nodes.numel())
        dst_nodes += int(block.dst_nodes.numel())
    return {
        "sampled_raw_edges": raw_edges,
        "sampled_deduped_edges": deduped_edges,
        "sampled_src_nodes": src_nodes,
        "sampled_dst_nodes": dst_nodes,
    }


def _dist_loc(value: Tensor) -> Tensor:
    return value.long() & ((1 << 48) - 1)


def _profile_start(enabled: bool, device: torch.device | None = None) -> float:
    if enabled:
        _profile_sync(device)
    return time.perf_counter() if enabled else 0.0


def _profile_add(
    stats: dict[str, float] | None,
    key: str,
    start: float,
    enabled: bool,
    device: torch.device | None = None,
) -> None:
    if enabled and stats is not None:
        _profile_sync(device)
        stats[key] = stats.get(key, 0.0) + (time.perf_counter() - float(start))


def _profile_sync(device: torch.device | None) -> None:
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _profile_device_from_batch(batch: Batch) -> torch.device | None:
    if batch.graph is not None and isinstance(batch.graph.src_nodes, Tensor):
        return batch.graph.src_nodes.device
    if batch.mfgs is not None:
        for window in batch.mfgs:
            for block in window:
                if isinstance(block.src_nodes, Tensor):
                    return block.src_nodes.device
    return None


def _plan_meta(plan: RuntimeBatchPlan) -> dict[str, Any]:
    return {
        "policy": plan.policy,
        "runtime_plan": plan,
        "input_kind": plan.input_kind,
        "storage_view": plan.storage_view,
        "materialize_policy": plan.materialize_policy,
        "event_window_id": int(plan.window_id),
    }


__all__ = [
    "build_event_window_plans",
    "event_rows_to_graph_block",
    "iter_event_windows",
    "launch_deferred_event_feature_fetches",
    "materialize_event_window_batch",
    "prelaunch_deferred_event_feature_counts",
]
