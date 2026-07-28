from __future__ import annotations

import json
import os
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from queue import Queue
from threading import Semaphore, Thread
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from starrygl.batch import Batch, BatchMeta
from starrygl.model import ModelOutput, StarryModel
from starrygl.model._graph_ops import edge_scores
from starrygl.store import StoreBundle
from starrygl.task import NegativeSamplePool, StarryTask, TargetRoute, TaskTarget, materialize_negative_samples
from starrygl.task.prediction import _binary_rank_metrics
from starrygl.view import GraphBlock

from starrygl.executor.runtime.batches import BatchMode, iter_batches
from starrygl.executor.runtime.access import (
    AccessScheduler,
    AccessTicket,
    _finish_pending_feature_fetches,
)
from starrygl.executor.runtime.comm import CommScheduler
from starrygl.executor.runtime.state_access import (
    _PendingHydrateRead,
    _compact_state_query,
    _finish_hydrate_state,
    _hydrate_state,
    _store_hydrated_read,
    _submit_hydrate_batch_window,
    _submit_hydrate_state,
    _take_prefetched_hydrate,
    _with_prefetched_hydrate,
)
from starrygl.executor.runtime.memory import (
    commit_empty_state_delta as _commit_empty_state,
    commit_state_delta as _commit_state,
    finish_shared_state as _finish_shared_state,
    flush_pending_state as _flush_pending_state,
    launch_pending_shared_state as _launch_pending_shared_state,
    poll_shared_state as _poll_shared_state,
)
from starrygl.executor.runtime.event import launch_deferred_event_feature_fetches, prelaunch_deferred_event_feature_counts
from starrygl.executor.runtime.model_exec import encode_model
from starrygl.executor.runtime.snapshot import (
    SnapshotPolicy,
    _snapshot_edge_target,
    _snapshot_edge_target_route,
    _snapshot_slices_by_id,
    _target_snapshot_row,
    build_snapshot_window_plans,
    launch_deferred_snapshot_feature_fetches,
    materialize_snapshot_window_batch,
    prelaunch_deferred_snapshot_feature_counts,
)


@dataclass(frozen=True)
class EpochResult:
    loss: float
    steps: int
    metrics: Mapping[str, float] = field(default_factory=dict)


@dataclass
class _AccessPipelineItem:
    batch_window: Any
    materialize_seconds: float
    tickets: tuple[AccessTicket, ...] = ()


@dataclass
class _SampledAccessItem:
    batch_window: Any
    materialize_seconds: float


def fit_epoch(
    *,
    store: StoreBundle,
    model: StarryModel,
    task: StarryTask,
    optimizer: torch.optim.Optimizer | None,
    mode: BatchMode,
    split: str = "train",
    policy: SnapshotPolicy = "full_snapshot",
    chunk_decay: Sequence[int] | Tensor | None = None,
    num_full_snapshots: int = 1,
    num_layers: int = 1,
    fanouts: Sequence[int] | Tensor | None = None,
    sampler_options: Mapping[str, Any] | None = None,
    num_negatives: int = 0,
    state_manager: object | Mapping[str, object] | None = None,
    generator: torch.Generator | None = None,
    comm: CommScheduler | None = None,
    device: str | torch.device | None = None,
    compute_metrics: bool = True,
    gradient_sync: str | None = None,
    mid_epoch_step: int = 0,
    mid_epoch_steps: Sequence[int] | None = None,
    mid_epoch_callback: Any | None = None,
) -> EpochResult:
    model.train()
    _sync_model_parameters(model, gradient_sync)
    sampler_options = _with_task_name(_with_materialize_device(sampler_options, device), task)
    sampler_options = _with_epoch_chunk_order(store, sampler_options, split=split, generator=generator)
    scheduler = comm if comm is not None else CommScheduler()
    access_scheduler = AccessScheduler()
    _bind_state_comm(state_manager, scheduler)
    node_regression_mse = _is_node_regression_mse(task)
    report_scale, backward_scale = _distributed_node_regression_scales(
        store,
        device=device,
        gradient_sync=gradient_sync,
    ) if node_regression_mse else (None, None)
    total_loss = 0.0
    total_steps = 0
    batch_steps = 0
    metric_sums: dict[str, Tensor | float] = {}
    profile = bool((sampler_options or {}).get("profile_runtime", False))
    workload_summary = bool((sampler_options or {}).get("workload_summary", False))
    workload_enabled = bool(profile or workload_summary)
    progress_every = int((sampler_options or {}).get("progress_every", 0) or 0)
    profile_batch_topk = int((sampler_options or {}).get("profile_batch_topk", 20))
    profile_output_dir = (sampler_options or {}).get("profile_output_dir")
    defer_state_hydrate = bool((sampler_options or {}).get("defer_state_hydrate", False))
    max_batches = int((sampler_options or {}).get("max_batches_per_epoch", 0) or 0)
    skip_batches = int((sampler_options or {}).get("skip_batches_per_epoch", 0) or 0)
    debug_after_step = int(os.environ.get("STARRYGL_DEBUG_AFTER_STEP", "-1"))
    prefetch_depth = int((sampler_options or {}).get("prefetch_windows", 0))
    lookahead_counts = bool((sampler_options or {}).get("lookahead_feature_counts", False))
    prefetch_move_batch = bool((sampler_options or {}).get("prefetch_move_batch", False)) and device is not None
    staged_event_prefetch = (
        mode == "event"
        and _dist_world_size() > 1
        and bool((sampler_options or {}).get("defer_event_feature_launch", False))
    )
    staged_snapshot_prefetch = (
        mode == "snapshot"
        and bool((sampler_options or {}).get("defer_snapshot_feature_launch", False))
    )
    snapshot_threaded_materialize_prefetch = _snapshot_threaded_materialize_prefetch_enabled(mode, sampler_options)
    snapshot_deferred_materialize_prefetch = _snapshot_deferred_materialize_prefetch_enabled(mode, sampler_options)
    if staged_event_prefetch and lookahead_counts:
        prefetch_depth = max(int(prefetch_depth), 2)
    access_pipeline_launched_queue = bool((sampler_options or {}).get("access_pipeline_launched_queue", False))
    access_pipeline = bool(
        (sampler_options or {}).get("access_pipeline", False)
        or access_pipeline_launched_queue
    )
    access_pipeline_depth = int((sampler_options or {}).get("access_pipeline_depth", 2) or 0)
    access_pipeline_prelaunch_counts = bool((sampler_options or {}).get("access_pipeline_prelaunch_counts", False))
    access_pipeline_stage_state_hydrate = bool((sampler_options or {}).get("access_pipeline_stage_state_hydrate", False))
    if access_pipeline_launched_queue and access_pipeline_stage_state_hydrate:
        if int(getattr(store.graph, "rank", -1)) == 0:
            print(
                "[starrygl.runtime] staging state hydration at the current batch boundary; "
                "double-buffer lookahead is feature-only",
                flush=True,
            )
        access_pipeline_stage_state_hydrate = False
    final_shared_flush = bool((sampler_options or {}).get("final_shared_flush", True))
    state_commit_wait_interval = int((sampler_options or {}).get("state_commit_wait_interval", 1) or 0)
    if access_pipeline:
        access_pipeline_depth = max(1, access_pipeline_depth)
        if access_pipeline_launched_queue:
            access_pipeline_depth = max(2, access_pipeline_depth)
        prefetch_depth = max(int(prefetch_depth), access_pipeline_depth + 1)
    threaded_prefetch_depth = prefetch_depth if (
        staged_event_prefetch
        or snapshot_deferred_materialize_prefetch
        or snapshot_threaded_materialize_prefetch
        or _dist_world_size() <= 1
    ) else 0
    # State hydrate launches collectives. Keep those launches on the main
    # thread so ranks cannot diverge through Python background scheduling.
    prefetch_state_hydrate = False
    profile_stats: dict[str, float] = {}
    profile_counts: dict[str, float] = {}
    profile_batches: list[dict[str, Any]] = []
    profile_device = torch.device(device) if device is not None else None
    mid_steps = [int(v) for v in (mid_epoch_steps or ()) if int(v) > 0]
    if not mid_steps and int(mid_epoch_step or 0) > 0:
        mid_steps = [int(mid_epoch_step)]
    mid_steps = sorted(set(mid_steps))
    mid_index = 0

    def _maybe_mid_eval() -> None:
        nonlocal mid_index
        while mid_epoch_callback is not None and mid_index < len(mid_steps) and batch_steps >= mid_steps[mid_index]:
            mid_index += 1
            _flush_pending_state(state_manager, shared=True)
            mid_epoch_callback(int(batch_steps))
            model.train()

    if profile:
        try:
            from starrygl.executor.runtime.layerwise import get_layerwise_profile

            get_layerwise_profile(reset=True)
        except Exception:
            pass
        try:
            from starrygl.executor.runtime.comm import get_comm_profile

            get_comm_profile(reset=True)
        except Exception:
            pass
    sampler_options = _with_model_snapshot_options(sampler_options, model)
    if device is not None and bool((sampler_options or {}).get("feature_cache_on_device", False)):
        store.features.to(device)
    batch_iter = iter_batches(
        store,
        mode=mode,
        split=split,
        policy=policy,
        chunk_decay=chunk_decay,
        num_full_snapshots=num_full_snapshots,
        num_layers=num_layers,
        fanouts=fanouts,
        sampler_options=sampler_options,
        num_negatives=num_negatives,
        generator=generator,
        comm=scheduler,
    )
    if skip_batches > 0 and mode != "event":
        batch_iter = _skip_batch_windows(batch_iter, skip_batches)
    if max_batches > 0:
        batch_iter = _limit_batch_windows(batch_iter, max_batches)
    def _prefetch_batch_window(window):
        if prefetch_move_batch:
            window = _move_batch_window(window, device)
        if prefetch_state_hydrate:
            window = _submit_hydrate_batch_window(window, state_manager)
        return window

    if (prefetch_move_batch or prefetch_state_hydrate) and not access_pipeline:
        batch_iter = _prefetch_map_iter(
            batch_iter,
            threaded_prefetch_depth,
            _prefetch_batch_window,
        )
    else:
        if staged_event_prefetch:
            batch_iter = _prefetch_iter_after_first(batch_iter, threaded_prefetch_depth)
        else:
            batch_iter = _prefetch_iter(batch_iter, threaded_prefetch_depth)
    batch_iterator = iter(batch_iter)
    buffered_batch_window = None
    buffered_materialize_seconds = 0.0
    iterator_exhausted = False

    def _next_batch_window():
        nonlocal buffered_batch_window, buffered_materialize_seconds, iterator_exhausted
        if buffered_batch_window is not None:
            window = buffered_batch_window
            seconds = float(buffered_materialize_seconds)
            buffered_batch_window = None
            buffered_materialize_seconds = 0.0
            return window, seconds
        if iterator_exhausted:
            raise StopIteration
        start_next = _profile_start(profile, profile_device)
        window = next(batch_iterator)
        seconds = _profile_add(profile_stats, "materialize_next", start_next, profile, profile_device)
        return window, seconds

    def _buffer_next_batch_window() -> bool:
        nonlocal buffered_batch_window, buffered_materialize_seconds, iterator_exhausted
        if buffered_batch_window is not None or iterator_exhausted:
            return False
        if max_batches > 0 and batch_steps >= max_batches:
            return False
        start_next = _profile_start(profile, profile_device)
        try:
            buffered_batch_window = next(batch_iterator)
        except StopIteration:
            iterator_exhausted = True
            return False
        buffered_materialize_seconds = _profile_add(profile_stats, "materialize_next", start_next, profile, profile_device)
        return True

    def _prelaunch_buffered_counts() -> int:
        if not lookahead_counts or buffered_batch_window is None:
            return 0
        launched = 0
        for lookahead_batch in buffered_batch_window:
            if staged_event_prefetch:
                launched += prelaunch_deferred_event_feature_counts(lookahead_batch, store)
            if staged_snapshot_prefetch:
                launched += prelaunch_deferred_snapshot_feature_counts(lookahead_batch, store)
        return launched

    def _prelaunch_access_counts(batch_window) -> int:
        if not (lookahead_counts and access_pipeline_prelaunch_counts):
            return 0
        launched = 0
        for batch in batch_window:
            if staged_event_prefetch:
                launched += prelaunch_deferred_event_feature_counts(batch, store)
            if staged_snapshot_prefetch:
                launched += prelaunch_deferred_snapshot_feature_counts(batch, store)
        return int(launched)

    def _launch_access_for_window(batch_window, materialize_seconds: float) -> _AccessPipelineItem:
        start = _profile_start(profile, profile_device)
        elements = []
        tickets = []
        changed = False
        for batch in batch_window:
            if _skip_empty_padding_access(batch):
                elements.append(batch)
                tickets.append(access_scheduler.submit(batch))
                continue
            if staged_event_prefetch:
                batch = launch_deferred_event_feature_fetches(batch, store, comm=scheduler, sampler_options=sampler_options)
                changed = True
            if staged_snapshot_prefetch:
                batch = launch_deferred_snapshot_feature_fetches(batch, store, comm=scheduler, sampler_options=sampler_options)
                changed = True
            if prefetch_move_batch:
                batch = _move_batch(batch, device)
                changed = True
            elif device is not None:
                batch = _move_batch(batch, device)
                changed = True
            if (
                defer_state_hydrate
                and access_pipeline_stage_state_hydrate
                and _take_prefetched_hydrate(batch, remove=False) is None
            ):
                pending = _submit_hydrate_state(batch, state_manager)
                if pending:
                    batch = _with_prefetched_hydrate(batch, pending)
                    changed = True
            elements.append(batch)
            tickets.append(access_scheduler.submit(batch))
        if changed:
            batch_window = replace(batch_window, elements=tuple(elements))
        _profile_phase(profile_stats, None, "access_pipeline_launch", start, profile, profile_device)
        return _AccessPipelineItem(
            batch_window=batch_window,
            materialize_seconds=float(materialize_seconds),
            tickets=tuple(tickets),
        )

    sampled_access_queue: deque[_SampledAccessItem] = deque()
    launched_access_queue: deque[_AccessPipelineItem] = deque()

    def _fill_access_queue(target_depth: int | None = None) -> None:
        if not access_pipeline:
            return
        target = int(access_pipeline_depth if target_depth is None else target_depth)
        target = max(1, target)
        while len(sampled_access_queue) < target:
            try:
                window, seconds = _next_batch_window()
            except StopIteration:
                return
            start = _profile_start(profile, profile_device)
            launched_counts = _prelaunch_access_counts(window)
            if launched_counts:
                _profile_count(profile_counts, "access_pipeline_count_launches", workload_enabled, launched_counts)
            _profile_phase(profile_stats, None, "access_pipeline_prelaunch_counts", start, profile, profile_device)
            sampled_access_queue.append(_SampledAccessItem(batch_window=window, materialize_seconds=float(seconds)))
            _profile_count(profile_counts, "access_pipeline_sampled_queue_put", workload_enabled)

    def _fill_launched_access_queue(target_depth: int | None = None) -> None:
        if not access_pipeline:
            return
        target = int(access_pipeline_depth if target_depth is None else target_depth)
        target = max(1, target)
        while len(launched_access_queue) < target:
            missing_sampled = target - len(launched_access_queue)
            _fill_access_queue(target_depth=max(1, missing_sampled))
            if not sampled_access_queue:
                break
            sampled = sampled_access_queue.popleft()
            _profile_count(profile_counts, "access_pipeline_sampled_queue_get", workload_enabled)
            launched_access_queue.append(_launch_access_for_window(sampled.batch_window, sampled.materialize_seconds))
            _profile_count(profile_counts, "access_pipeline_launched_queue_put", workload_enabled)

    def _next_access_item() -> _AccessPipelineItem:
        if access_pipeline:
            if not access_pipeline_launched_queue:
                _fill_access_queue()
                if not sampled_access_queue:
                    raise StopIteration
                sampled = sampled_access_queue.popleft()
                _profile_count(profile_counts, "access_pipeline_sampled_queue_get", workload_enabled)
                return _launch_access_for_window(sampled.batch_window, sampled.materialize_seconds)
            _fill_launched_access_queue(target_depth=2)
            if not launched_access_queue:
                raise StopIteration
            item = launched_access_queue.popleft()
            _profile_count(profile_counts, "access_pipeline_launched_queue_get", workload_enabled)
            return item
        window, seconds = _next_batch_window()
        return _AccessPipelineItem(batch_window=window, materialize_seconds=float(seconds))

    def _can_lookahead_from_meta(batch: Batch) -> bool:
        if not lookahead_counts:
            return False
        return _can_prefetch_from_meta(batch)

    def _can_prefetch_from_meta(batch: Batch) -> bool:
        values = getattr(getattr(batch, "meta", None), "values", None)
        if not isinstance(values, Mapping):
            return int(max_batches) > 0 and batch_steps < int(max_batches)
        if int(max_batches) > 0 and batch_steps >= int(max_batches):
            return False
        global_batches = values.get("edge_global_batches")
        if global_batches is None:
            return int(max_batches) > 0 and batch_steps < int(max_batches)
        step = int(values.get("runtime_plan").window_id) if values.get("runtime_plan") is not None else int(getattr(getattr(batch, "meta", None), "step", batch_steps - 1))
        return int(step) + 1 < int(global_batches)

    def _should_overlap_prefetch_from_meta(batch: Batch) -> bool:
        return _can_prefetch_from_meta(batch)

    def _is_edge_empty_padding(batch: Batch) -> bool:
        values = getattr(getattr(batch, "meta", None), "values", None)
        return bool(isinstance(values, Mapping) and values.get("edge_empty_padding", False))

    def _skip_empty_padding_access(batch: Batch) -> bool:
        if not _is_edge_empty_padding(batch):
            return False
        values = getattr(getattr(batch, "meta", None), "values", None)
        plan = values.get("runtime_plan") if isinstance(values, Mapping) else None
        policy = str(getattr(plan, "materialize_policy", ""))
        if not policy and isinstance(values, Mapping):
            policy = str(values.get("materialize_policy", ""))
        return policy not in {"event_window", "full_event"}

    def _state_commit_wait_due(*, force: bool = False) -> bool:
        if force:
            return True
        if int(state_commit_wait_interval) <= 0:
            return False
        if int(state_commit_wait_interval) == 1:
            return True
        return int(batch_steps) > 0 and int(batch_steps) % int(state_commit_wait_interval) == 0

    stop_requested = False
    if access_pipeline_launched_queue:
        _fill_launched_access_queue(target_depth=2)
    while True:
        if max_batches > 0 and batch_steps >= max_batches:
            break
        # Shared-hot cache refresh is an approximate input optimization. Poll
        # completed refreshes here without blocking exact owner-state progress.
        _poll_shared_state(state_manager)
        start = _profile_start(profile, profile_device)
        _debug_train_phase(
            "next_begin",
            enabled=debug_after_step >= 0 and batch_steps >= debug_after_step,
            store=store,
            step=batch_steps,
        )
        try:
            access_item = _next_access_item()
            batch_window = access_item.batch_window
            materialize_seconds = access_item.materialize_seconds
        except StopIteration:
            break
        _debug_train_phase(
            "next_end",
            enabled=debug_after_step >= 0 and batch_steps >= debug_after_step,
            store=store,
            step=batch_steps,
        )
        for batch_index, batch in enumerate(batch_window):
            if max_batches > 0 and batch_steps >= max_batches:
                stop_requested = True
                break
            access_ticket = (
                access_item.tickets[batch_index]
                if batch_index < len(access_item.tickets)
                else None
            )
            batch_steps += 1
            debug_batch = debug_after_step >= 0 and batch_steps >= debug_after_step
            _debug_train_phase("batch_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if staged_event_prefetch and not access_pipeline:
                start = _profile_start(profile, profile_device)
                batch = launch_deferred_event_feature_fetches(batch, store, comm=scheduler, sampler_options=sampler_options)
                _profile_phase(profile_stats, None, "launch_deferred_event_features", start, profile, profile_device)
                if _can_lookahead_from_meta(batch):
                    start = _profile_start(profile, profile_device)
                    buffered_next = _buffer_next_batch_window()
                    _profile_phase(profile_stats, None, "lookahead_buffer_next", start, profile, profile_device)
                    if buffered_next:
                        _debug_train_phase(
                            "lookahead_next_end",
                            enabled=debug_batch,
                            store=store,
                            step=batch_steps,
                        )
                    start = _profile_start(profile, profile_device)
                    launched_counts = _prelaunch_buffered_counts()
                    if launched_counts:
                        _profile_count(profile_counts, "lookahead_feature_count_launches", workload_enabled, launched_counts)
                    _profile_phase(profile_stats, None, "lookahead_feature_counts", start, profile, profile_device)
            if staged_snapshot_prefetch and not access_pipeline:
                start = _profile_start(profile, profile_device)
                batch = launch_deferred_snapshot_feature_fetches(batch, store, comm=scheduler, sampler_options=sampler_options)
                _profile_phase(profile_stats, None, "launch_deferred_snapshot_features", start, profile, profile_device)
            batch_profile = _profile_batch_start(batch, materialize_seconds, profile)
            _profile_materialize_meta(profile_stats, batch_profile, batch, profile)
            _profile_count(profile_counts, "batches", workload_enabled)
            _profile_sampled_edges(profile_stats, profile_counts, batch, workload_enabled)
            _workload_feature_counts(profile_counts, batch, store, enabled=workload_enabled)
            start = _profile_start(profile, profile_device)
            _debug_train_phase("flush_state_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] flush_state_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            if _state_commit_wait_due():
                _flush_pending_state(state_manager)
            _debug_train_phase("flush_state_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] flush_state_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "flush_state", start, profile, profile_device)
            start = _profile_start(profile, profile_device)
            _debug_train_phase("move_batch_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] move_batch_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            if not prefetch_move_batch and not access_pipeline:
                batch = _move_batch(batch, device)
            _debug_train_phase("move_batch_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] move_batch_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "move_batch", start, profile, profile_device)
            state_profile_before = _state_profile_snapshot(state_manager) if workload_enabled else {}
            start = _profile_start(profile, profile_device)
            pending_hydrate = None
            if defer_state_hydrate:
                if access_ticket is not None and not access_ticket.state_ready:
                    pending_hydrate = access_ticket.state_pending
                elif access_ticket is None:
                    pending_hydrate = _take_prefetched_hydrate(batch)
                _debug_train_phase("submit_hydrate_state_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] submit_hydrate_state_begin rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                if pending_hydrate is None:
                    pending_hydrate = _submit_hydrate_state(batch, state_manager)
                if access_ticket is None:
                    access_ticket = access_scheduler.submit(
                        batch,
                        state_pending=pending_hydrate,
                    )
                elif access_ticket.state_ready:
                    access_scheduler.attach_state(access_ticket, pending_hydrate)
                _debug_train_phase("submit_hydrate_state_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] submit_hydrate_state_end rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                _profile_phase(profile_stats, batch_profile, "submit_hydrate_state", start, profile, profile_device)
            else:
                _debug_train_phase("hydrate_state_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] hydrate_state_begin rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                batch = _hydrate_state(batch, state_manager)
                _debug_train_phase("hydrate_state_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] hydrate_state_end rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                _profile_phase(profile_stats, batch_profile, "hydrate_state", start, profile, profile_device)
                if access_ticket is None:
                    access_ticket = access_scheduler.submit(batch, state_pending=())
            _profile_state_fetch_delta(
                profile_stats,
                profile_counts,
                batch_profile,
                state_profile_before,
                _state_profile_snapshot(state_manager) if workload_enabled else {},
                workload_enabled,
            )
            start = _profile_start(profile, profile_device)
            _debug_train_phase("finish_feature_fetch_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] finish_feature_fetch_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            def _observe_feature_access(name, operation):
                phase_start = _profile_start(profile, profile_device)
                result = operation()
                _profile_phase(
                    profile_stats,
                    batch_profile,
                    name,
                    phase_start,
                    profile,
                    profile_device,
                )
                return result

            batch = access_scheduler.await_features(
                access_ticket,
                device=device,
                observe=_observe_feature_access if profile else None,
            )
            _debug_train_phase("finish_feature_fetch_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] finish_feature_fetch_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "finish_feature_fetch", start, profile, profile_device)
            if _is_empty_supervision(batch) and not _needs_empty_collective_encode(batch) and not _needs_empty_state_encode(batch):
                if profile:
                    print(
                        f"[starrygl.profile] empty_supervision_branch rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                if not access_ticket.state_ready:
                    start = _profile_start(profile, profile_device)
                    if profile:
                        print(
                            f"[starrygl.profile] finish_hydrate_state_begin rank={int(getattr(store.graph, 'rank', -1))} "
                            f"step={int(getattr(batch.meta, 'step', -1))}",
                            flush=True,
                        )
                    batch = access_scheduler.await_state(access_ticket)
                    if profile:
                        print(
                            f"[starrygl.profile] finish_hydrate_state_end rank={int(getattr(store.graph, 'rank', -1))} "
                            f"step={int(getattr(batch.meta, 'step', -1))}",
                            flush=True,
                        )
                    _profile_phase(profile_stats, batch_profile, "finish_hydrate_state", start, profile, profile_device)
                else:
                    batch = access_scheduler.await_state(access_ticket)
                access_scheduler.release(access_ticket)
                start = _profile_start(profile, profile_device)
                _debug_train_phase("commit_empty_state_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                _commit_empty_state(state_manager)
                _debug_train_phase("commit_empty_state_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] commit_empty_state_end rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                _profile_phase(profile_stats, batch_profile, "commit_empty_state", start, profile, profile_device)
                start = _profile_start(profile, profile_device)
                if profile:
                    print(
                        f"[starrygl.profile] commit_empty_state_wait_begin rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                if profile:
                    print(
                        f"[starrygl.profile] commit_empty_state_wait_end rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                _profile_phase(profile_stats, batch_profile, "commit_state_wait", start, profile, profile_device)
                _debug_train_phase("mid_eval_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                _maybe_mid_eval()
                _debug_train_phase("mid_eval_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                _debug_train_phase("batch_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                _profile_batch_done(profile_batches, batch_profile, profile)
                continue
            start = _profile_start(profile, profile_device)
            _debug_train_phase("supervision_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] supervision_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            batch = _prepare_supervision(task.supervision(batch), num_negatives=num_negatives, generator=generator)
            access_scheduler.update_batch(access_ticket, batch)
            _debug_train_phase("supervision_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] supervision_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "supervision", start, profile, profile_device)
            if optimizer is not None:
                start = _profile_start(profile, profile_device)
                _debug_train_phase("zero_grad_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                optimizer.zero_grad(set_to_none=True)
                _debug_train_phase("zero_grad_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                _profile_phase(profile_stats, batch_profile, "zero_grad", start, profile, profile_device)
            if not access_ticket.state_ready:
                start = _profile_start(profile, profile_device)
                _debug_train_phase("finish_hydrate_state_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] finish_hydrate_state_begin rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                batch = access_scheduler.await_state(access_ticket)
                _debug_train_phase("finish_hydrate_state_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] finish_hydrate_state_end rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                _profile_phase(profile_stats, batch_profile, "finish_hydrate_state", start, profile, profile_device)
            else:
                batch = access_scheduler.await_state(access_ticket)
            access_scheduler.release(access_ticket)
            start = _profile_start(profile, profile_device)
            _debug_train_phase("encode_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] encode_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            with _eval_autocast_context(device, sampler_options):
                output = encode_model(model, batch)
            _profile_model_aux_counts(profile_counts, output, workload_enabled)
            _debug_train_phase("encode_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] encode_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "encode", start, profile, profile_device)
            if _is_empty_supervision(batch):
                start = _profile_start(profile, profile_device)
                with torch.no_grad():
                    delta = model.state_update(batch, output)
                _profile_phase(profile_stats, batch_profile, "state_update", start, profile, profile_device)
                start = _profile_start(profile, profile_device)
                _commit_state(state_manager, delta)
                _profile_phase(profile_stats, batch_profile, "commit_state_launch", start, profile, profile_device)
                start = _profile_start(profile, profile_device)
                _launch_pending_shared_state(state_manager)
                _profile_phase(profile_stats, batch_profile, "launch_shared_after_compute", start, profile, profile_device)
                _maybe_mid_eval()
                _profile_batch_done(profile_batches, batch_profile, profile)
                continue
            start = _profile_start(profile, profile_device)
            _debug_train_phase("state_update_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] state_update_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            with torch.no_grad():
                delta = model.state_update(batch, output)
            _debug_train_phase("state_update_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] state_update_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "state_update", start, profile, profile_device)
            start = _profile_start(profile, profile_device)
            _debug_train_phase("commit_state_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] commit_state_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _commit_state(state_manager, delta)
            _debug_train_phase("commit_state_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] commit_state_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "commit_state_launch", start, profile, profile_device)
            start = _profile_start(profile, profile_device)
            _debug_train_phase("commit_state_wait_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] commit_state_wait_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _debug_train_phase("commit_state_wait_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] commit_state_wait_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "commit_state_wait", start, profile, profile_device)
            start = _profile_start(profile, profile_device)
            _debug_train_phase("loss_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] loss_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            loss = task.compute_loss(output, batch)
            _debug_train_phase("loss_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] loss_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "loss", start, profile, profile_device)
            start = _profile_start(profile, profile_device)
            backward_loss = loss if backward_scale is None else loss * backward_scale.to(device=loss.device, dtype=loss.dtype)
            _debug_train_phase("backward_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] backward_begin rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            backward_loss.backward()
            _debug_train_phase("backward_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            if profile:
                print(
                    f"[starrygl.profile] backward_end rank={int(getattr(store.graph, 'rank', -1))} "
                    f"step={int(getattr(batch.meta, 'step', -1))}",
                    flush=True,
                )
            _profile_phase(profile_stats, batch_profile, "backward", start, profile, profile_device)
            if optimizer is not None:
                start = _profile_start(profile, profile_device)
                _debug_train_phase("gradient_sync_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] gradient_sync_begin rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                _sync_gradients(model, gradient_sync)
                _debug_train_phase("gradient_sync_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] gradient_sync_end rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                _profile_phase(profile_stats, batch_profile, "gradient_sync", start, profile, profile_device)
                start = _profile_start(profile, profile_device)
                _debug_train_phase("optimizer_step_begin", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] optimizer_step_begin rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                optimizer.step()
                _debug_train_phase("optimizer_step_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
                if profile:
                    print(
                        f"[starrygl.profile] optimizer_step_end rank={int(getattr(store.graph, 'rank', -1))} "
                        f"step={int(getattr(batch.meta, 'step', -1))}",
                        flush=True,
                    )
                _profile_phase(profile_stats, batch_profile, "optimizer_step", start, profile, profile_device)
            start = _profile_start(profile, profile_device)
            _launch_pending_shared_state(state_manager)
            _profile_phase(profile_stats, batch_profile, "launch_shared_after_compute", start, profile, profile_device)
            report_loss = loss if report_scale is None else loss * report_scale.to(device=loss.device, dtype=loss.dtype)
            total_loss = _sum_scalar(total_loss, report_loss.detach())
            total_steps += 1
            _maybe_print_progress(
                progress_every,
                phase="train",
                rank=int(getattr(store.graph, "rank", -1)),
                split=split,
                step=total_steps,
                batch_step=int(getattr(batch.meta, "step", -1)),
            )
            if bool(compute_metrics):
                start = _profile_start(profile, profile_device)
                metrics = task.compute_metrics(output, batch)
                if report_scale is not None:
                    metrics = {
                        name: value * report_scale.to(device=value.device, dtype=value.dtype)
                        for name, value in metrics.items()
                    }
                _accumulate(metric_sums, metrics)
                _profile_phase(profile_stats, batch_profile, "metrics", start, profile, profile_device)
            _maybe_mid_eval()
            _debug_train_phase("batch_end", enabled=debug_batch, store=store, batch=batch, step=batch_steps)
            _profile_batch_done(profile_batches, batch_profile, profile)
        if stop_requested:
            break
    access_scheduler.drain(device=device)
    start = _profile_start(profile, profile_device)
    _flush_pending_state(state_manager, shared=bool(final_shared_flush))
    _profile_add(profile_stats, "flush_state_final", start, profile, profile_device)
    if profile:
        rank = int(getattr(store.graph, "rank", -1))
        layerwise_profile: dict[str, float] = {}
        try:
            from starrygl.executor.runtime.layerwise import get_layerwise_profile

            layerwise_profile = get_layerwise_profile(reset=True)
        except Exception:
            layerwise_profile = {}
        comm_profile: dict[str, float] = {}
        try:
            from starrygl.executor.runtime.comm import get_comm_profile

            comm_profile = get_comm_profile(reset=True)
        except Exception:
            comm_profile = {}
        payload = {
            "rank": rank,
            "profile": "fit_epoch",
            "steps": int(total_steps),
            "seconds": {key: round(float(value), 6) for key, value in sorted(profile_stats.items())},
            "counts": dict(sorted(profile_counts.items())),
            "layerwise": {key: round(float(value), 6) for key, value in sorted(layerwise_profile.items())},
            "comm": {key: round(float(value), 6) for key, value in sorted(comm_profile.items())},
            "top_batches_by_sampled_edges": _profile_top_batches(profile_batches, "sampled_raw_edges", profile_batch_topk),
            "top_batches_by_hydrate": _profile_top_batches(profile_batches, "hydrate_state_seconds", profile_batch_topk),
            "top_batches_by_materialize": _profile_top_batches(profile_batches, "materialize_next_seconds", profile_batch_topk),
            "top_batches_by_native_neighbor_sample": _profile_top_batches(profile_batches, "materialize_native_neighbor_sample_seconds", profile_batch_topk),
            "top_batches_by_native_output": _profile_top_batches(profile_batches, "materialize_native_sampling_output_seconds", profile_batch_topk),
            "top_batches_by_native_block_build": _profile_top_batches(profile_batches, "materialize_native_block_build_seconds", profile_batch_topk),
            "top_batches_by_remote_fetch": _profile_top_batches(profile_batches, "remote_fetch_sent_requests", profile_batch_topk),
        }
        _write_profile_payload(profile_output_dir, rank=rank, payload=payload)
        print(json.dumps(_profile_summary_payload(payload), sort_keys=True), flush=True)
    if workload_summary and int(total_steps) > 0:
        _append_workload_metrics(metric_sums, profile_counts, steps=int(total_steps))
    return _result(
        total_loss=total_loss,
        total_steps=total_steps,
        metric_sums=metric_sums,
        distributed_sum=node_regression_mse and _dist_world_size() > 1,
    )


def _with_epoch_chunk_order(
    store: StoreBundle,
    sampler_options: Mapping[str, Any] | None,
    *,
    split: str,
    generator: torch.Generator | None,
) -> Mapping[str, Any] | None:
    if not sampler_options or "chunk_order" not in sampler_options:
        return sampler_options
    raw = sampler_options.get("chunk_order")
    if isinstance(raw, Tensor):
        return sampler_options
    count = int(sampler_options.get("chunks_per_rank", 0) or 0)
    if count <= 0:
        count = _snapshot_chunk_count(store)
    if count <= 0:
        return sampler_options
    policy = str(raw).strip().lower()
    if policy in {"identity", "none"} or (policy == "rand" and str(split) != "train"):
        order = torch.arange(count, dtype=torch.long)
    elif policy in {"rand", "random"}:
        order = torch.randperm(
            count,
            generator=generator if _is_cpu_generator(generator) else None,
            dtype=torch.long,
        )
        order = _broadcast_chunk_order(order)
    else:
        return sampler_options
    out = dict(sampler_options)
    out["chunk_order"] = order
    return out


def _with_model_snapshot_options(
    sampler_options: Mapping[str, Any] | None,
    model: StarryModel,
) -> Mapping[str, Any] | None:
    cell = getattr(model, "runtime_cell", None)
    if cell is None or sampler_options is None or "snapshot_reverse_direction" in sampler_options:
        out = dict(sampler_options or {})
    else:
        out = dict(sampler_options)
        out["snapshot_reverse_direction"] = bool(getattr(cell, "reads_neighbor_state", False))
    return out


def _broadcast_chunk_order(order: Tensor) -> Tensor:
    if not (dist.is_available() and dist.is_initialized()):
        return order
    payload = [order.cpu() if int(dist.get_rank()) == 0 else torch.empty_like(order.cpu())]
    dist.broadcast_object_list(payload, src=0)
    return payload[0].long()


def _is_cpu_generator(generator: torch.Generator | None) -> bool:
    if generator is None:
        return False
    return str(getattr(generator, "device", "cpu")) == "cpu"


def _snapshot_chunk_count(store: StoreBundle) -> int:
    view = getattr(store.graph, "snapshot_csc_view", None)
    if not isinstance(view, Mapping):
        return 0
    count = 0
    for row in view.get("slices", ()) or ():
        if not isinstance(row, Mapping):
            continue
        node_chunk = row.get("node_chunk")
        if isinstance(node_chunk, Tensor) and int(node_chunk.numel()) > 0:
            values = node_chunk.long()
            count = max(count, int(values.max().item() - values.min().item() + 1))
    return int(count)


@torch.no_grad()
def evaluate(
    *,
    store: StoreBundle,
    model: StarryModel,
    task: StarryTask,
    mode: BatchMode,
    split: str = "val",
    policy: SnapshotPolicy = "full_snapshot",
    chunk_decay: Sequence[int] | Tensor | None = None,
    num_full_snapshots: int = 1,
    num_layers: int = 1,
    fanouts: Sequence[int] | Tensor | None = None,
    sampler_options: Mapping[str, Any] | None = None,
    num_negatives: int = 0,
    state_manager: object | Mapping[str, object] | None = None,
    generator: torch.Generator | None = None,
    comm: CommScheduler | None = None,
    device: str | torch.device | None = None,
    commit_state: bool = False,
    compute_metrics: bool = True,
) -> EpochResult:
    model.eval()
    sampler_options = _with_task_name(_with_materialize_device(sampler_options, device), task)
    if (
        mode == "snapshot"
        and bool((sampler_options or {}).get("snapshot_replay_eval", False))
        and _is_node_regression_mse(task)
    ):
        return _evaluate_snapshot_replay(
            store=store,
            model=model,
            task=task,
            split=split,
            sampler_options=sampler_options,
            num_layers=num_layers,
            generator=generator,
            comm=comm,
            device=device,
            compute_metrics=compute_metrics,
        )
    if (
        mode == "snapshot"
        and str(getattr(task, "name", "")).strip().lower() == "edge_prediction"
        and int((sampler_options or {}).get("snapshot_edge_eval_chunk_size", 0) or 0) > 0
    ):
        return _evaluate_snapshot_edge_chunked(
            store=store,
            model=model,
            task=task,
            split=split,
            policy=policy,
            chunk_decay=chunk_decay,
            num_full_snapshots=num_full_snapshots,
            num_layers=num_layers,
            sampler_options=sampler_options,
            num_negatives=num_negatives,
            generator=generator,
            comm=comm,
            device=device,
            compute_metrics=compute_metrics,
        )
    sampler_options = _with_epoch_chunk_order(store, sampler_options, split=split, generator=generator)
    scheduler = comm if comm is not None else CommScheduler()
    access_scheduler = AccessScheduler()
    _bind_state_comm(state_manager, scheduler)
    node_regression_mse = _is_node_regression_mse(task)
    report_scale, _ = _distributed_node_regression_scales(
        store,
        device=device,
        gradient_sync=None,
    ) if node_regression_mse else (None, None)
    total_loss = 0.0
    total_steps = 0
    batch_steps = 0
    processed_steps = 0
    metric_sums: dict[str, Tensor | float] = {}
    defer_state_hydrate = bool((sampler_options or {}).get("defer_state_hydrate", False))
    staged_snapshot_prefetch = (
        mode == "snapshot"
        and bool((sampler_options or {}).get("defer_snapshot_feature_launch", False))
    )
    max_batches = int((sampler_options or {}).get("max_batches_per_epoch", 0) or 0)
    skip_batches = int((sampler_options or {}).get("skip_batches_per_epoch", 0) or 0)
    progress_every = int((sampler_options or {}).get("progress_every", 0) or 0)
    batch_iter = iter_batches(
        store,
        mode=mode,
        split=split,
        policy=policy,
        chunk_decay=chunk_decay,
        num_full_snapshots=num_full_snapshots,
        num_layers=num_layers,
        fanouts=fanouts,
        sampler_options=sampler_options,
        num_negatives=num_negatives,
        generator=generator,
        comm=scheduler,
    )
    if skip_batches > 0 and mode != "event":
        batch_iter = _skip_batch_windows(batch_iter, skip_batches)
    batch_iter = _prefetch_iter(batch_iter, int((sampler_options or {}).get("prefetch_windows", 0)))
    batch_iterator = iter(batch_iter)
    while True:
        if max_batches > 0 and batch_steps >= max_batches:
            _flush_pending_state(state_manager, shared=True)
            return _result(
                total_loss=total_loss,
                total_steps=total_steps,
                metric_sums=metric_sums,
                distributed_sum=node_regression_mse and _dist_world_size() > 1,
            )
        try:
            batch_window = next(batch_iterator)
        except StopIteration:
            break
        for batch in batch_window:
            if max_batches > 0 and batch_steps >= max_batches:
                _flush_pending_state(state_manager, shared=True)
                return _result(
                    total_loss=total_loss,
                    total_steps=total_steps,
                    metric_sums=metric_sums,
                    distributed_sum=node_regression_mse and _dist_world_size() > 1,
                )
            batch_steps += 1
            _flush_pending_state(state_manager)
            if staged_snapshot_prefetch:
                batch = launch_deferred_snapshot_feature_fetches(
                    batch,
                    store,
                    comm=scheduler,
                    sampler_options=sampler_options,
                )
            batch = _move_batch(batch, device)
            pending_hydrate = _submit_hydrate_state(batch, state_manager) if defer_state_hydrate else None
            if pending_hydrate is None:
                batch = _hydrate_state(batch, state_manager)
            access_ticket = access_scheduler.submit(
                batch,
                state_pending=pending_hydrate or (),
            )
            batch = access_scheduler.await_features(access_ticket, device=device)
            if _is_empty_supervision(batch) and not _needs_empty_collective_encode(batch) and not _needs_empty_state_encode(batch):
                batch = access_scheduler.await_state(access_ticket)
                access_scheduler.release(access_ticket)
                if bool(commit_state):
                    _commit_empty_state(state_manager)
                continue
            batch = _prepare_supervision(task.supervision(batch), num_negatives=num_negatives, generator=generator)
            access_scheduler.update_batch(access_ticket, batch)
            batch = access_scheduler.await_state(access_ticket)
            access_scheduler.release(access_ticket)
            output = encode_model(model, batch)
            if _is_empty_supervision(batch):
                if bool(commit_state):
                    _commit_state(state_manager, model.state_update(batch, output))
                continue
            loss = task.compute_loss(output, batch) if bool(compute_metrics) else None
            if bool(commit_state):
                _commit_state(state_manager, model.state_update(batch, output))
            processed_steps += 1
            _maybe_print_progress(
                progress_every,
                phase="eval",
                rank=int(getattr(store.graph, "rank", -1)),
                split=split,
                step=processed_steps,
                batch_step=int(getattr(batch.meta, "step", -1)),
            )
            if not bool(compute_metrics):
                continue
            report_loss = loss if report_scale is None else loss * report_scale.to(device=loss.device, dtype=loss.dtype)
            total_loss = _sum_scalar(total_loss, report_loss.detach())
            total_steps += 1
            metrics = task.compute_metrics(output, batch)
            if report_scale is not None:
                metrics = {
                    name: value * report_scale.to(device=value.device, dtype=value.dtype)
                    for name, value in metrics.items()
                }
            _accumulate(metric_sums, metrics)
    _flush_pending_state(state_manager, shared=True)
    return _result(
        total_loss=total_loss,
        total_steps=total_steps,
        metric_sums=metric_sums,
        distributed_sum=node_regression_mse and _dist_world_size() > 1,
    )


def _maybe_print_progress(
    every: int,
    *,
    phase: str,
    rank: int,
    split: str,
    step: int,
    batch_step: int,
) -> None:
    every = int(every)
    if every <= 0 or int(rank) != 0:
        return
    step = int(step)
    if step <= 0 or step % every != 0:
        return
    print(
        f"[starrygl.progress] phase={phase} split={split} "
        f"rank={rank} step={step} batch_step={batch_step}",
        flush=True,
    )


def _debug_train_phase(
    phase: str,
    *,
    enabled: bool,
    store: StoreBundle,
    step: int,
    batch: Batch | None = None,
) -> None:
    if not bool(enabled):
        return
    meta_step = -1 if batch is None else int(getattr(batch.meta, "step", -1))
    print(
        f"[starrygl.debug] phase={phase} "
        f"rank={int(getattr(store.graph, 'rank', -1))} step={int(step)} batch_step={meta_step}",
        flush=True,
    )


@torch.no_grad()
def _evaluate_snapshot_edge_chunked(
    *,
    store: StoreBundle,
    model: StarryModel,
    task: StarryTask,
    split: str,
    policy: SnapshotPolicy,
    chunk_decay: Sequence[int] | Tensor | None,
    num_full_snapshots: int,
    num_layers: int,
    sampler_options: Mapping[str, Any],
    num_negatives: int,
    generator: torch.Generator | None,
    comm: CommScheduler | None,
    device: str | torch.device | None,
    compute_metrics: bool,
) -> EpochResult:
    scheduler = comm if comm is not None else CommScheduler()
    access_scheduler = AccessScheduler()
    sampler_options = _with_epoch_chunk_order(store, sampler_options, split=split, generator=generator)
    chunk_size = max(1, int((sampler_options or {}).get("snapshot_edge_eval_chunk_size", 1)))
    chunk_count = int((sampler_options or {}).get("chunks_per_rank", 0) or 0)
    if chunk_count <= 0:
        chunk_count = _snapshot_chunk_count(store)
    if chunk_count <= 0:
        return EpochResult(loss=0.0, steps=0, metrics={})
    max_batches = int((sampler_options or {}).get("max_batches_per_epoch", 0) or 0)
    slices = _snapshot_slices_by_id(store.graph.snapshot_csc_view)
    plans = build_snapshot_window_plans(
        store,
        split=split,
        policy=policy,
        chunk_decay=chunk_decay,
        num_full_snapshots=num_full_snapshots,
        task_name=getattr(task, "name", ""),
    )
    total_loss: Tensor | float = 0.0
    total_steps = 0
    metric_sums: dict[str, Tensor | float] = {}
    profile = bool((sampler_options or {}).get("profile_runtime", False))
    profile_device = torch.device(device) if device is not None else None
    profile_seconds: dict[str, float] = {}
    profile_counts: dict[str, float] = {}
    snapshot_blob_cache: dict[int, Any] = {}
    gcn_cache: dict[Any, Any] | None = {} if bool((sampler_options or {}).get("snapshot_eval_gcn_cache", False)) else None
    for plan in plans:
        if max_batches > 0 and total_steps >= max_batches:
            break
        step_profile: dict[str, float] = {}
        node_ids: list[Tensor] = []
        embeddings: list[Tensor] = []
        for begin in range(0, chunk_count, chunk_size):
            end = min(chunk_count, begin + chunk_size)
            chunk_options = dict(sampler_options or {})
            chunk_options["_snapshot_chunk_range"] = (begin, end)
            chunk_options["_skip_snapshot_target"] = True
            chunk_options["_snapshot_blob_cache"] = snapshot_blob_cache
            chunk_options["_materialize_device"] = None
            chunk_options.setdefault("snapshot_row_cache_on_device", False)
            start = _profile_start(profile, profile_device)
            batch = materialize_snapshot_window_batch(
                store,
                slices,
                plan=plan,
                num_layers=num_layers,
                sampler_options=chunk_options,
                num_negatives=0,
                generator=generator,
                comm=scheduler,
            )
            if bool(chunk_options.get("snapshot_eval_evict_blob_after_materialize", False)):
                snapshot_blob_cache.clear()
            elapsed = _profile_add(profile_seconds, "materialize", start, profile, profile_device)
            if profile:
                step_profile["materialize"] = step_profile.get("materialize", 0.0) + elapsed
            if batch is None or batch.graph is None or int(batch.graph.dst_nodes.numel()) == 0:
                continue
            batch.meta = _with_batch_meta_value(batch.meta, "runtime_stream_window_scan", True)
            if gcn_cache is not None:
                batch.meta = _with_batch_meta_value(batch.meta, "runtime_gcn_cache", gcn_cache)
            batch.meta = _with_batch_meta_value(batch.meta, "runtime_chunk_range", (int(begin), int(end)))
            batch.targets = {"runtime": batch.targets.get("runtime", {}) if isinstance(batch.targets, Mapping) else {}}
            start = _profile_start(profile, profile_device)
            batch = _move_batch(batch, device)
            access_ticket = access_scheduler.submit(batch)
            batch = access_scheduler.await_features(access_ticket, device=device)
            batch = access_scheduler.await_state(access_ticket)
            access_scheduler.release(access_ticket)
            elapsed = _profile_add(profile_seconds, "move_and_features", start, profile, profile_device)
            if profile:
                step_profile["move_and_features"] = step_profile.get("move_and_features", 0.0) + elapsed
            start = _profile_start(profile, profile_device)
            with _eval_autocast_context(device, sampler_options):
                output = encode_model(model, batch)
            elapsed = _profile_add(profile_seconds, "encode", start, profile, profile_device)
            if profile:
                step_profile["encode"] = step_profile.get("encode", 0.0) + elapsed
            if output.embeddings is None:
                continue
            node_ids.append(batch.graph.dst_nodes.detach().long().to(device=output.embeddings.device))
            embeddings.append(output.embeddings.detach())
            _profile_count(profile_counts, "encoded_chunks", profile)
        if not embeddings:
            continue
        start = _profile_start(profile, profile_device)
        all_nodes = torch.cat(node_ids, dim=0)
        all_embeddings = torch.cat(embeddings, dim=0)
        _profile_add(profile_seconds, "concat_embeddings", start, profile, profile_device)
        start = _profile_start(profile, profile_device)
        score_batch = _snapshot_edge_score_batch(
            store=store,
            plan=plan,
            split=split,
            nodes=all_nodes,
            embeddings=all_embeddings,
            num_negatives=num_negatives,
            generator=generator,
            sampler_options=sampler_options,
            comm=scheduler,
            device=device,
        )
        elapsed = _profile_add(profile_seconds, "target", start, profile, profile_device)
        if profile:
            step_profile["target"] = step_profile.get("target", 0.0) + elapsed
        scorer = getattr(model, "edge_score", None)
        if scorer is None:
            raise RuntimeError("chunked snapshot edge eval requires model.edge_score")
        start = _profile_start(profile, profile_device)
        with _eval_autocast_context(device, sampler_options):
            aux = _edge_scores_chunked(score_batch, score_batch.graph, all_embeddings, scorer, sampler_options=sampler_options)
        elapsed = _profile_add(profile_seconds, "score", start, profile, profile_device)
        if profile:
            step_profile["score"] = step_profile.get("score", 0.0) + elapsed
        output = ModelOutput(embeddings=all_embeddings, aux=aux)
        if not bool(compute_metrics):
            total_steps += 1
            continue
        start = _profile_start(profile, profile_device)
        loss = task.compute_loss(output, score_batch)
        elapsed = _profile_add(profile_seconds, "loss", start, profile, profile_device)
        if profile:
            step_profile["loss"] = step_profile.get("loss", 0.0) + elapsed
        total_loss = _sum_scalar(total_loss, loss.detach())
        total_steps += 1
        start = _profile_start(profile, profile_device)
        _accumulate(metric_sums, task.compute_metrics(output, score_batch))
        elapsed = _profile_add(profile_seconds, "metrics", start, profile, profile_device)
        if profile:
            step_profile["metrics"] = step_profile.get("metrics", 0.0) + elapsed
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else getattr(store.graph, "rank", 0)
            target = score_batch.targets.get("task") if isinstance(score_batch.targets, Mapping) else None
            target_edges = int(target.target_ids.numel()) if target is not None else 0
            print(
                json.dumps(
                    {
                        "rank": int(rank),
                        "profile": "snapshot_edge_chunked_eval_step",
                        "step": int(total_steps),
                        "target_snapshot_id": int(plan.target_id),
                        "encoded_nodes": int(all_nodes.numel()),
                        "target_edges": target_edges,
                        "seconds": {key: round(float(value), 6) for key, value in sorted(step_profile.items())},
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        _profile_count(profile_counts, "steps", profile)
        _evict_snapshot_blob_cache_for_plan(snapshot_blob_cache, plan)
        if gcn_cache is not None:
            _evict_snapshot_gcn_cache_for_plan(gcn_cache, plan)
    if profile:
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else getattr(store.graph, "rank", 0)
        print(
            json.dumps(
                {
                    "rank": int(rank),
                    "profile": "snapshot_edge_chunked_eval",
                    "steps": int(total_steps),
                    "seconds": {key: round(float(value), 6) for key, value in sorted(profile_seconds.items())},
                    "counts": dict(sorted(profile_counts.items())),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    return _result(
        total_loss=total_loss,
        total_steps=total_steps,
        metric_sums=metric_sums,
    )


def _evict_snapshot_blob_cache_for_plan(cache: dict[int, Any], plan: Any) -> None:
    if not cache:
        return
    window_ids = getattr(plan, "window_ids", None)
    if not isinstance(window_ids, Tensor) or int(window_ids.numel()) == 0:
        cache.clear()
        return
    min_active = int(window_ids.long().min().item())
    for sid in [sid for sid in cache if int(sid) < min_active]:
        del cache[sid]


def _evict_snapshot_gcn_cache_for_plan(cache: dict[Any, Any], plan: Any) -> None:
    if not cache:
        return
    window_ids = getattr(plan, "window_ids", None)
    if not isinstance(window_ids, Tensor) or int(window_ids.numel()) == 0:
        cache.clear()
        return
    min_active = int(window_ids.long().min().item())
    for key in list(cache.keys()):
        if isinstance(key, tuple) and key and int(key[0]) < min_active:
            del cache[key]


def _edge_scores_chunked(
    batch: Batch,
    graph: GraphBlock,
    embeddings: Tensor,
    scorer: Any,
    *,
    sampler_options: Mapping[str, Any],
) -> dict[str, Tensor]:
    target = batch.targets.get("task") if isinstance(batch.targets, Mapping) else None
    if target is None or target.pos_src is None or target.pos_dst is None:
        return edge_scores(batch, graph, embeddings, scorer)
    edge_count = int(target.target_ids.numel())
    chunk_size = int((sampler_options or {}).get("snapshot_edge_score_chunk_size", 250_000) or 0)
    if chunk_size <= 0:
        return edge_scores(batch, graph, embeddings, scorer)
    chunks = (edge_count + chunk_size - 1) // chunk_size
    max_chunks = _distributed_max_int(chunks, device=embeddings.device)
    if max_chunks <= 1:
        return edge_scores(batch, graph, embeddings, scorer)
    pos_scores: list[Tensor] = []
    neg_scores: list[Tensor] = []
    chunk_losses: list[Tensor] = []
    metric_sums: dict[str, Tensor] = {}
    metric_weight = 0.0
    neg_per_pos = 0
    if target.neg_dst is not None and edge_count > 0:
        neg_per_pos = max(1, int(target.neg_dst.numel()) // edge_count)
    for chunk_id in range(max_chunks):
        begin = int(chunk_id) * chunk_size
        end = min(edge_count, begin + chunk_size)
        chunk_target = _slice_edge_task_target(target, begin=begin, end=end, neg_per_pos=neg_per_pos, graph=graph)
        chunk_batch = Batch(
            mode=batch.mode,
            features=batch.features,
            state=batch.state,
            targets={"task": chunk_target},
            mfgs=batch.mfgs,
            blocks=batch.blocks,
            graph=graph,
            num_layers=batch.num_layers,
            window=batch.window,
            meta=batch.meta,
        )
        aux = edge_scores(chunk_batch, graph, embeddings, scorer)
        pos = aux.get("pos_score")
        neg = aux.get("neg_score")
        if pos is None or neg is None or int(pos.numel()) == 0 or int(neg.numel()) == 0:
            continue
        if _keep_chunk_scores_for_metrics(sampler_options):
            pos_scores.append(pos)
            neg_scores.append(neg)
            continue
        chunk_losses.append(
            F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos))
            + F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg), weight=_chunk_neg_weight(chunk_target, neg))
        )
        metrics = _binary_rank_metrics(pos.detach(), neg.detach())
        metrics["margin"] = pos.detach().mean() - neg.detach().mean()
        weight = float(pos.numel())
        metric_weight += weight
        for name, value in metrics.items():
            metric_sums[name] = metric_sums.get(name, value.new_zeros(())) + value.detach() * weight
    out: dict[str, Tensor] = {}
    if pos_scores:
        out["pos_score"] = torch.cat(pos_scores, dim=0)
    if neg_scores:
        out["neg_score"] = torch.cat(neg_scores, dim=0)
    if chunk_losses:
        out["precomputed_loss"] = torch.stack(chunk_losses).mean()
    if metric_weight > 0.0:
        denom = next(iter(metric_sums.values())).new_tensor(metric_weight)
        out["precomputed_metrics"] = {name: value / denom for name, value in metric_sums.items()}
    return out


def _keep_chunk_scores_for_metrics(sampler_options: Mapping[str, Any]) -> bool:
    return bool((sampler_options or {}).get("snapshot_edge_keep_chunk_scores", False))


def _chunk_neg_weight(target: TaskTarget, neg: Tensor) -> Tensor | None:
    if target.neg_loss_weight is None:
        return None
    return target.neg_loss_weight.to(device=neg.device, dtype=neg.dtype)


def _distributed_max_int(value: int, *, device: torch.device) -> int:
    if not (dist.is_available() and dist.is_initialized()):
        return int(value)
    tensor_device = device if device.type == "cuda" else torch.device("cpu")
    item = torch.tensor(int(value), dtype=torch.long, device=tensor_device)
    dist.all_reduce(item, op=dist.ReduceOp.MAX)
    return int(item.item())


def _slice_edge_task_target(target: TaskTarget, *, begin: int, end: int, neg_per_pos: int, graph: GraphBlock) -> TaskTarget:
    pos_slice = slice(int(begin), int(end))
    neg_begin = int(begin) * int(neg_per_pos)
    neg_end = int(end) * int(neg_per_pos)
    neg_slice = slice(neg_begin, neg_end)
    chunk = TaskTarget(
        target_kind=target.target_kind,
        target_ids=target.target_ids[pos_slice],
        target_ts=None if target.target_ts is None else target.target_ts[pos_slice],
        target_owner=None if target.target_owner is None else target.target_owner[pos_slice],
        label=None if target.label is None else target.label[pos_slice],
        pos_src=None if target.pos_src is None else target.pos_src[pos_slice],
        pos_dst=None if target.pos_dst is None else target.pos_dst[pos_slice],
        neg_src=None if target.neg_src is None else target.neg_src[neg_slice],
        neg_dst=None if target.neg_dst is None else target.neg_dst[neg_slice],
        neg_loss_weight=None if target.neg_loss_weight is None else target.neg_loss_weight[neg_slice],
        negative_pool=None,
        edge_ids=None if target.edge_ids is None else target.edge_ids[pos_slice],
    )
    return replace(chunk, target_route=_snapshot_edge_target_route(graph, chunk))


def _snapshot_edge_score_batch(
    *,
    store: StoreBundle,
    plan,
    split: str,
    nodes: Tensor,
    embeddings: Tensor,
    num_negatives: int,
    generator: torch.Generator | None,
    sampler_options: Mapping[str, Any],
    comm: CommScheduler,
    device: str | torch.device | None,
) -> Batch:
    graph = GraphBlock(
        src_nodes=nodes,
        dst_nodes=nodes,
        edge_ids=torch.empty(0, dtype=torch.long, device=nodes.device),
        format="native",
        num_src=int(nodes.numel()),
        num_dst=int(nodes.numel()),
        exec_mode="DISTRIBUTED_FULL" if int(comm.world_size) > 1 else "LOCAL_FULL",
    )
    graph.cache["comm"] = comm
    node_dist_index = store.graph.partition.get("node_dist_index")
    if isinstance(node_dist_index, Tensor):
        graph.cache["node_dist_index"] = node_dist_index.long()
    target_row = _target_snapshot_row(store, int(plan.target_id))
    target = _snapshot_edge_target(
        store,
        target_row,
        graph=graph,
        split=split,
        num_negatives=num_negatives,
        generator=generator,
        sampler_options=sampler_options,
    )
    batch = Batch(
        mode="snapshot",
        features={},
        targets={"task": target},
        graph=graph,
        num_layers=1,
        meta=BatchMeta(rank=store.graph.rank, step=int(plan.window_id), values={"chunked_snapshot_edge_eval": True}),
    )
    return _move_batch(batch, device)


def _eval_autocast_context(device: str | torch.device | None, sampler_options: Mapping[str, Any] | None):
    dtype_name = str((sampler_options or {}).get("eval_autocast_dtype", "")).strip().lower()
    if dtype_name in {"", "none", "false", "off"}:
        return nullcontext()
    resolved = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if resolved.type != "cuda":
        return nullcontext()
    if dtype_name in {"float16", "fp16", "half"}:
        dtype = torch.float16
    elif dtype_name in {"bfloat16", "bf16"}:
        dtype = torch.bfloat16
    else:
        raise ValueError(f"unsupported eval_autocast_dtype: {dtype_name}")
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def _evaluate_snapshot_replay(
    *,
    store: StoreBundle,
    model: StarryModel,
    task: StarryTask,
    split: str,
    sampler_options: Mapping[str, Any],
    num_layers: int,
    generator: torch.Generator | None,
    comm: CommScheduler | None,
    device: str | torch.device | None,
    compute_metrics: bool,
) -> EpochResult:
    """Flare-style eval: warm recurrent state on train, score eval split."""

    scheduler = comm if comm is not None else CommScheduler()
    access_scheduler = AccessScheduler()
    replay_options = dict(sampler_options or {})
    replay_options.pop("snapshot_replay_eval", None)
    replay_options = _with_epoch_chunk_order(store, replay_options, split="train", generator=generator)
    policy = str(replay_options.pop("snapshot_replay_policy", "full_snapshot"))
    num_layers = int(num_layers)
    state_key = str(getattr(getattr(model, "runtime_cell", None), "state_key", "node_recurrent"))
    report_scale, _ = _distributed_node_regression_scales(store, device=device, gradient_sync=None)
    carried: Tensor | None = None
    total_loss = 0.0
    total_steps = 0
    metric_sums: dict[str, Tensor | float] = {}
    for current_split, score in (("train", False), (split, True)):
        batch_iter = iter_batches(
            store,
            mode="snapshot",
            split=current_split,
            policy=policy,  # type: ignore[arg-type]
            chunk_decay=None,
            num_full_snapshots=1,
            num_layers=num_layers,
            sampler_options=replay_options,
            num_negatives=0,
            generator=generator,
            comm=scheduler,
        )
        batch_iter = _prefetch_iter(batch_iter, int(replay_options.get("prefetch_windows", 0)))
        for batch_window in batch_iter:
            for batch in batch_window:
                batch = _move_batch(batch, device)
                access_ticket = access_scheduler.submit(batch)
                batch = access_scheduler.complete(access_ticket, device=device)
                access_scheduler.release(access_ticket)
                if carried is not None:
                    batch.state = {**dict(batch.state), state_key: carried}
                batch.meta = _with_batch_meta_value(batch.meta, "runtime_persist_state", True)
                batch = _prepare_supervision(task.supervision(batch), num_negatives=0, generator=generator)
                output = encode_model(model, batch)
                if output.state_embeddings is not None:
                    carried = output.state_embeddings.detach()
                if not score or _is_empty_supervision(batch) or not bool(compute_metrics):
                    continue
                loss = task.compute_loss(output, batch)
                report_loss = loss * report_scale.to(device=loss.device, dtype=loss.dtype)
                total_loss = _sum_scalar(total_loss, report_loss.detach())
                total_steps += 1
                metrics = {
                    name: value * report_scale.to(device=value.device, dtype=value.dtype)
                    for name, value in task.compute_metrics(output, batch).items()
                }
                _accumulate(metric_sums, metrics)
    return _result(
        total_loss=total_loss,
        total_steps=total_steps,
        metric_sums=metric_sums,
        distributed_sum=_dist_world_size() > 1,
    )


def _with_batch_meta_value(meta: BatchMeta | None, key: str, value: Any) -> BatchMeta:
    values = dict(meta.values) if meta is not None else {}
    values[str(key)] = value
    return BatchMeta(
        rank=None if meta is None else meta.rank,
        epoch=None if meta is None else meta.epoch,
        step=None if meta is None else meta.step,
        values=values,
    )


def _prepare_supervision(batch, *, num_negatives: int, generator: torch.Generator | None):
    if int(num_negatives) < 1:
        return batch
    target = batch.targets.get("task") if isinstance(batch.targets, Mapping) else None
    if not isinstance(target, TaskTarget) or target.neg_dst is not None:
        return batch
    updated = materialize_negative_samples(target, num_negatives=int(num_negatives), generator=generator)
    targets = dict(batch.targets)
    targets["task"] = updated
    batch.targets = targets
    return batch


def _sync_gradients(model: StarryModel, mode: str | None) -> None:
    sync = str(mode or "").strip().lower()
    if sync not in {"all_reduce", "ddp", "mean"}:
        return
    if not (dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1):
        return
    scale = float(dist.get_world_size())
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        parameter.grad.div_(scale)


def _sync_model_parameters(model: StarryModel, mode: str | None) -> None:
    sync = str(mode or "").strip().lower()
    if sync not in {"all_reduce", "ddp", "mean"}:
        return
    if not (dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1):
        return
    with torch.no_grad():
        for parameter in model.parameters():
            dist.broadcast(parameter, src=0)
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)


def _with_task_name(options: Mapping[str, Any] | None, task: StarryTask) -> Mapping[str, Any]:
    out = dict(options or {})
    out.setdefault("_task_name", getattr(task, "name", ""))
    return out


def _profile_start(enabled: bool, device: torch.device | None) -> float:
    if not enabled:
        return 0.0
    _profile_sync(device)
    return time.perf_counter()


def _profile_add(stats: dict[str, float], key: str, start: float, enabled: bool, device: torch.device | None) -> float:
    if not enabled:
        return 0.0
    _profile_sync(device)
    elapsed = time.perf_counter() - float(start)
    stats[key] = stats.get(key, 0.0) + elapsed
    return elapsed


def _profile_phase(
    stats: dict[str, float],
    batch_profile: dict[str, Any] | None,
    key: str,
    start: float,
    enabled: bool,
    device: torch.device | None,
) -> float:
    elapsed = _profile_add(stats, key, start, enabled, device)
    if batch_profile is not None:
        batch_profile[f"{key}_seconds"] = round(float(elapsed), 6)
    return elapsed


def _profile_sync(device: torch.device | None) -> None:
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _profile_count(counts: dict[str, float], key: str, enabled: bool, value: int | float = 1) -> None:
    if enabled:
        counts[key] = counts.get(key, 0.0) + float(value)


def _profile_sampled_edges(stats: dict[str, float], counts: dict[str, float], batch, enabled: bool) -> None:
    if not enabled or batch.mfgs is None:
        return
    values = getattr(getattr(batch, "meta", None), "values", {}) or {}
    if not isinstance(values, Mapping):
        values = {}
    raw = 0
    deduped = 0
    for window in batch.mfgs:
        for block in window:
            raw += int(block.cache.get("raw_edge_count", int(block.edge_ids.numel())))
            deduped += int(block.cache.get("deduped_edge_count", int(block.edge_ids.numel())))
    counts["sampled_raw_edges"] = counts.get("sampled_raw_edges", 0.0) + float(raw)
    counts["sampled_deduped_edges"] = counts.get("sampled_deduped_edges", 0.0) + float(deduped)
    if raw > 0:
        stats["sampled_dedup_ratio_sum"] = stats.get("sampled_dedup_ratio_sum", 0.0) + (float(deduped) / float(raw))
    for key, value in values.items():
        if not str(key).startswith("native_"):
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            numeric = float(value)
        elif isinstance(value, Tensor) and int(value.numel()) == 1:
            numeric = float(value.item())
        else:
            continue
        if numeric == 0:
            continue
        counts[str(key)] = counts.get(str(key), 0.0) + float(numeric)
        stats[str(key)] = stats.get(str(key), 0.0) + float(numeric)


def _workload_feature_counts(counts: dict[str, float], batch, store: StoreBundle, *, enabled: bool) -> None:
    if not enabled:
        return
    values = getattr(getattr(batch, "meta", None), "values", {}) or {}
    if not isinstance(values, Mapping):
        values = {}
    node_ids = values.get("feature_node_ids")
    if not isinstance(node_ids, Tensor):
        graph = getattr(batch, "graph", None)
        node_ids = getattr(graph, "src_nodes", None)
    node_count = int(node_ids.numel()) if isinstance(node_ids, Tensor) else 0
    if node_count > 0:
        _profile_count(counts, "node_feature_ids", True, node_count)
        _profile_count(counts, "node_feature_bytes", True, node_count * _feature_payload_bytes(store.features.node_features))

    edge_ids_seen = 0
    pending_edge_items = values.get("_pending_edge_feature_fetches")
    if pending_edge_items:
        for item in pending_edge_items:
            if not isinstance(item, Mapping):
                continue
            unique_edge_ids = item.get("unique_edge_ids")
            if isinstance(unique_edge_ids, Tensor):
                edge_ids_seen += int(unique_edge_ids.numel())
    elif batch.mfgs is not None:
        pieces = [
            block.edge_ids.long()
            for window in batch.mfgs
            for block in window
            if int(block.edge_ids.numel()) > 0
        ]
        edge_ids_seen = int(torch.unique(torch.cat(pieces), sorted=False).numel()) if pieces else 0
    if edge_ids_seen > 0:
        _profile_count(counts, "edge_feature_ids", True, edge_ids_seen)
        _profile_count(counts, "edge_feature_bytes", True, edge_ids_seen * _feature_payload_bytes(store.features.edge_features))

    target_edge_count = int(values.get("target_edge_count", 0) or 0)
    if target_edge_count > 0 and store.features.edge_features:
        _profile_count(counts, "pos_edge_feature_ids", True, target_edge_count)
        _profile_count(counts, "pos_edge_feature_bytes", True, target_edge_count * _feature_payload_bytes(store.features.edge_features))


def _profile_model_aux_counts(counts: dict[str, float], output: ModelOutput, enabled: bool) -> None:
    if not enabled:
        return
    aux = getattr(output, "aux", {}) or {}
    if not isinstance(aux, Mapping):
        return
    for key in ("model_layer_edge_count", "model_layer_block_count"):
        value = aux.get(key)
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            numeric = float(value)
        elif isinstance(value, Tensor) and int(value.numel()) == 1 and not value.is_cuda:
            numeric = float(value.detach().reshape(()).item())
        else:
            continue
        if numeric:
            _profile_count(counts, str(key), True, numeric)


def _feature_payload_bytes(features: Mapping[str, Tensor]) -> int:
    total = 0
    for value in features.values():
        if not isinstance(value, Tensor) or value.dim() == 0:
            continue
        width = 1 if value.dim() == 1 else int(value.shape[-1])
        if width <= 0:
            continue
        total += int(width) * int(value.element_size())
    return int(total)


def _append_workload_metrics(metric_sums: dict[str, Tensor | float], counts: Mapping[str, float], *, steps: int) -> None:
    scale = max(1, int(steps))
    for key, value in sorted(counts.items()):
        if not str(key).startswith((
            "sampled_",
            "native_",
            "node_feature_",
            "edge_feature_",
            "pos_edge_feature_",
            "remote_fetch_",
            "state_mailbox_",
            "model_layer_",
        )):
            continue
        total = _dist_sum_scalar(float(value))
        metric_sums[f"workload_{key}_total"] = total * scale


def _profile_materialize_meta(
    stats: dict[str, float],
    batch_profile: dict[str, Any] | None,
    batch,
    enabled: bool,
) -> None:
    if not enabled:
        return
    values = getattr(getattr(batch, "meta", None), "values", {}) or {}
    for key, value in values.items():
        if not str(key).startswith(("materialize_", "launch_feature_")):
            continue
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            continue
        stats[str(key)] = stats.get(str(key), 0.0) + seconds
        if batch_profile is not None:
            batch_profile[f"{key}_seconds"] = round(seconds, 6)


def _profile_state_fetch_delta(
    stats: dict[str, float],
    counts: dict[str, float],
    batch_profile: dict[str, Any] | None,
    before: Mapping[str, int],
    after: Mapping[str, int],
    enabled: bool,
) -> None:
    if not enabled:
        return
    delta = {key: int(after.get(key, 0)) - int(before.get(key, 0)) for key in set(before) | set(after)}
    delta = {key: value for key, value in delta.items() if value}
    if not delta:
        return
    remote_sent = 0
    remote_served = 0
    response_values = 0
    served_values = 0
    requested_nodes = 0
    for key, value in delta.items():
        counts[key] = counts.get(key, 0) + int(value)
        if batch_profile is not None:
            batch_profile[key] = int(value)
        if key.endswith("_sent_requests"):
            remote_sent += int(value)
        elif key.endswith("_received_requests"):
            remote_served += int(value)
        elif key.endswith("_response_values"):
            response_values += int(value)
        elif key.endswith("_served_values"):
            served_values += int(value)
        elif key.endswith("_requested_nodes"):
            requested_nodes += int(value)
    for key, value in (
        ("remote_fetch_sent_requests", remote_sent),
        ("remote_fetch_received_requests", remote_served),
        ("remote_fetch_response_values", response_values),
        ("remote_fetch_served_values", served_values),
        ("remote_fetch_requested_nodes", requested_nodes),
    ):
        if value:
            counts[key] = counts.get(key, 0) + int(value)
            stats[key] = stats.get(key, 0.0) + float(value)
            if batch_profile is not None:
                batch_profile[key] = int(value)


def _profile_batch_start(batch, materialize_seconds: float, enabled: bool) -> dict[str, Any] | None:
    if not enabled:
        return None
    values = getattr(getattr(batch, "meta", None), "values", {}) or {}
    out: dict[str, Any] = {
        "step": int(getattr(getattr(batch, "meta", None), "step", -1)),
        "materialize_next_seconds": round(float(materialize_seconds), 6),
    }
    for key in (
        "target_edge_count",
        "root_count",
        "unique_root_count",
        "root_pos_src_count",
        "root_pos_dst_count",
        "root_neg_src_count",
        "root_neg_dst_count",
        "sample_root_count",
        "sampled_edge_count",
        "sampled_raw_edges",
        "sampled_deduped_edges",
        "sampled_src_nodes",
        "sampled_dst_nodes",
    ):
        if key in values:
            out[key] = int(values[key])
    for key, value in values.items():
        if not str(key).startswith("native_"):
            continue
        if isinstance(value, (int, float)):
            out[str(key)] = int(value) if float(value).is_integer() else float(value)
        elif isinstance(value, Tensor) and int(value.numel()) == 1:
            numeric = float(value.item())
            out[str(key)] = int(numeric) if numeric.is_integer() else numeric
    if out.get("root_count", 0):
        out["root_unique_ratio"] = round(float(out.get("unique_root_count", 0)) / float(out["root_count"]), 6)
    if out.get("sampled_raw_edges", 0):
        out["sampled_dedup_ratio"] = round(float(out.get("sampled_deduped_edges", 0)) / float(out["sampled_raw_edges"]), 6)
    return out


def _profile_batch_done(rows: list[dict[str, Any]], row: dict[str, Any] | None, enabled: bool) -> None:
    if enabled and row is not None:
        rows.append(row)


def _profile_top_batches(rows: list[dict[str, Any]], key: str, topk: int) -> list[dict[str, Any]]:
    if int(topk) <= 0:
        return []
    return sorted(rows, key=lambda row: float(row.get(key, 0.0)), reverse=True)[: int(topk)]


def _snapshot_threaded_materialize_prefetch_enabled(mode: BatchMode, sampler_options: Mapping[str, Any] | None) -> bool:
    if mode != "snapshot":
        return False
    options = sampler_options or {}
    if not bool(options.get("snapshot_threaded_materialize_prefetch", False)):
        return False
    # Snapshot materialization can launch collectives when feature fetch is
    # deferred/launched during materialize. Keep threaded prefetch to the
    # local-data path only; layerwise boundary exchange remains in model
    # execution, not this access-stage queue.
    if bool(options.get("defer_snapshot_feature_launch", False)):
        return False
    if bool(options.get("defer_node_feature_finish", False)):
        return False
    return True


def _snapshot_deferred_materialize_prefetch_enabled(mode: BatchMode, sampler_options: Mapping[str, Any] | None) -> bool:
    if mode != "snapshot":
        return False
    options = sampler_options or {}
    if not bool(options.get("defer_snapshot_feature_launch", False)):
        return False
    # The background thread only builds snapshot graph/MFG containers. Feature
    # collectives are launched later by launch_deferred_snapshot_feature_fetches
    # in the main access stage, preserving global collective order.
    return True


def _write_profile_payload(output_dir: object, *, rank: int, payload: Mapping[str, Any]) -> None:
    if output_dir is None:
        return
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    with (path / f"fit_epoch_rank{int(rank):03d}.jsonl").open("a") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")


def _profile_summary_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "rank": payload.get("rank", -1),
        "profile": payload.get("profile", "fit_epoch"),
        "steps": payload.get("steps", 0),
        "seconds": payload.get("seconds", {}),
        "counts": payload.get("counts", {}),
        "layerwise": payload.get("layerwise", {}),
        "comm": payload.get("comm", {}),
        "top_sampled_steps": [row.get("step", -1) for row in payload.get("top_batches_by_sampled_edges", [])[:5]],
        "top_hydrate_steps": [row.get("step", -1) for row in payload.get("top_batches_by_hydrate", [])[:5]],
        "top_materialize_steps": [row.get("step", -1) for row in payload.get("top_batches_by_materialize", [])[:5]],
        "top_native_neighbor_steps": [row.get("step", -1) for row in payload.get("top_batches_by_native_neighbor_sample", [])[:5]],
        "top_native_output_steps": [row.get("step", -1) for row in payload.get("top_batches_by_native_output", [])[:5]],
        "top_native_block_build_steps": [row.get("step", -1) for row in payload.get("top_batches_by_native_block_build", [])[:5]],
        "top_remote_fetch_steps": [row.get("step", -1) for row in payload.get("top_batches_by_remote_fetch", [])[:5]],
    }


def _with_materialize_device(
    sampler_options: Mapping[str, Any] | None,
    device: str | torch.device | None,
) -> Mapping[str, Any] | None:
    if device is None:
        return sampler_options
    options = dict(sampler_options or {})
    if bool(options.get("stage_event_feature_reads", False)):
        options.setdefault("_feature_stage_device", torch.device(device))
    if bool(options.get("prefetch_move_batch", False)):
        options["snapshot_materialize_on_device"] = False
        options.pop("_materialize_device", None)
        return options
    if bool(options.get("snapshot_materialize_on_device", True)):
        options.setdefault("_materialize_device", torch.device(device))
    return options


def _move_batch_window(batch_window, device: str | torch.device | None):
    if device is None:
        return batch_window
    return replace(batch_window, elements=tuple(_move_batch(batch, device) for batch in batch_window))


def _move_batch(batch, device: str | torch.device | None):
    if device is None:
        return batch
    target = torch.device(device)
    graph_memo: dict[int, GraphBlock] = {}
    batch.features = _move_value(batch.features, target)
    batch.state = _move_value(batch.state, target)
    batch.targets = _move_value(batch.targets, target)
    if batch.graph is not None:
        batch.graph = _move_graph_block(batch.graph, target, graph_memo)
    if batch.blocks is not None:
        batch.blocks = tuple(_move_graph_block(block, target, graph_memo) for block in batch.blocks)
    if batch.mfgs is not None:
        batch.mfgs = tuple(tuple(_move_graph_block(block, target, graph_memo) for block in window) for window in batch.mfgs)
    return batch


def _move_graph_block(block: GraphBlock, device: torch.device, memo: dict[int, GraphBlock] | None = None) -> GraphBlock:
    key = id(block)
    if memo is not None and key in memo:
        return memo[key]
    if _graph_block_on_device(block, device):
        if memo is not None:
            memo[key] = block
        return block
    moved = GraphBlock(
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
        srcdata=_move_value(block.srcdata, device),
        dstdata=_move_value(block.dstdata, device),
        edata=_move_value(block.edata, device),
        cache=_move_graph_cache(block.cache, device),
        route=block.route,
        exec_mode=block.exec_mode,
    )
    if memo is not None:
        memo[key] = moved
    return moved


def _graph_block_on_device(block: GraphBlock, device: torch.device) -> bool:
    for value in (
        block.src_nodes,
        block.dst_nodes,
        block.edge_ids,
        block.indptr,
        block.indices,
        block.row,
        block.col,
        block.edge_index,
    ):
        if isinstance(value, torch.Tensor) and value.device != device:
            return False
    for mapping in (block.srcdata, block.dstdata, block.edata):
        for value in mapping.values():
            if isinstance(value, torch.Tensor) and value.device != device:
                return False
    for key, value in block.cache.items():
        if isinstance(value, torch.Tensor) and not str(key).startswith("node_row_map:") and value.device != device:
            return False
    return True


def _move_value(value: Any, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, TaskTarget):
        return replace(value, **{name: _move_value(getattr(value, name), device) for name in value.__dataclass_fields__})
    if isinstance(value, NegativeSamplePool):
        return replace(value, **{name: _move_value(getattr(value, name), device) for name in value.__dataclass_fields__})
    if isinstance(value, TargetRoute):
        return replace(value, **{name: _move_value(getattr(value, name), device) for name in value.__dataclass_fields__})
    if isinstance(value, Mapping):
        return {key: _move_value(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_value(item, device) for item in value)
    if isinstance(value, list):
        return [_move_value(item, device) for item in value]
    return value


def _move_graph_cache(cache: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in cache.items():
        if isinstance(value, torch.Tensor) and str(key).startswith("node_row_map:"):
            continue
        if isinstance(value, torch.Tensor) and str(key) == "node_dist_index":
            moved[key] = value
            continue
        moved[key] = _move_value(value, device)
    return moved


def _is_empty_supervision(batch) -> bool:
    target = batch.targets.get("task") if isinstance(batch.targets, Mapping) else None
    ids = getattr(target, "target_ids", None)
    return ids is not None and int(ids.numel()) == 0


def _needs_empty_collective_encode(batch) -> bool:
    values = getattr(getattr(batch, "meta", None), "values", None)
    if isinstance(values, Mapping) and bool(values.get("edge_empty_padding", False)):
        return False
    target = batch.targets.get("task") if isinstance(batch.targets, Mapping) else None
    route = getattr(target, "target_route", None)
    collect = getattr(route, "endpoint_collect", None)
    return bool(collect is not None and getattr(collect, "node_dist_index", None) is not None)


def _needs_empty_state_encode(batch) -> bool:
    target = batch.targets.get("task") if isinstance(batch.targets, Mapping) else None
    if getattr(target, "target_kind", None) != "node":
        return False
    pos_src = getattr(target, "pos_src", None)
    pos_dst = getattr(target, "pos_dst", None)
    return bool(pos_src is not None and pos_dst is not None and int(pos_src.numel()) > 0 and int(pos_dst.numel()) > 0)


def _state_profile_snapshot(state_manager: object | Mapping[str, object] | None) -> dict[str, int]:
    out: dict[str, int] = {}
    seen: set[int] = set()
    for manager in _iter_state_profile_managers(state_manager, seen):
        counters = getattr(manager, "profile_counters", None)
        if not callable(counters):
            continue
        for key, value in counters().items():
            out[key] = out.get(key, 0) + int(value)
    return out


def _iter_state_profile_managers(state_manager: object | Mapping[str, object] | None, seen: set[int]):
    if state_manager is None:
        return
    managers = state_manager.values() if isinstance(state_manager, Mapping) else (state_manager,)
    for manager in managers:
        if manager is None:
            continue
        ident = id(manager)
        if ident in seen:
            continue
        seen.add(ident)
        yield manager
        for attr in ("memory_manager", "shared_manager", "mailbox_manager", "shared_mailbox_manager"):
            child = getattr(manager, attr, None)
            if child is not None:
                yield from _iter_state_profile_managers(child, seen)


def _bind_state_comm(state_manager: object | Mapping[str, object] | None, comm: CommScheduler) -> None:
    if state_manager is None:
        return
    managers = state_manager.values() if isinstance(state_manager, Mapping) else (state_manager,)
    for manager in managers:
        if hasattr(manager, "comm") and getattr(manager, "comm") is None:
            setattr(manager, "comm", comm)
        for attr in ("memory_manager", "shared_manager", "mailbox_manager", "shared_mailbox_manager"):
            child = getattr(manager, attr, None)
            if child is not None and hasattr(child, "comm") and getattr(child, "comm") is None:
                setattr(child, "comm", comm)


def _accumulate(out: dict[str, Tensor | float], metrics: Mapping[str, Tensor]) -> None:
    for name, value in metrics.items():
        out[name] = _sum_scalar(out.get(name, 0.0), value.detach())


def _sum_scalar(current: Tensor | float, value: Tensor) -> Tensor | float:
    scalar = value.reshape(()).detach()
    if isinstance(current, Tensor):
        return current + scalar.to(device=current.device)
    if current == 0.0:
        return scalar
    return float(current) + float(scalar.detach().cpu().item())


def _scalar_float(value: Tensor | float) -> float:
    if isinstance(value, Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def _result(
    *,
    total_loss: Tensor | float,
    total_steps: int,
    metric_sums: Mapping[str, Tensor | float],
    distributed_sum: bool = False,
) -> EpochResult:
    if int(total_steps) == 0:
        return EpochResult(loss=0.0, steps=0, metrics={name: 0.0 for name in metric_sums})
    metric_denominator = None
    if "num_examples" in metric_sums:
        metric_denominator = metric_sums["num_examples"]
        if _dist_world_size() > 1:
            metric_denominator = _dist_sum_scalar(metric_denominator)
            metric_sums = {
                name: _dist_sum_scalar(value)
                for name, value in metric_sums.items()
            }
    if bool(distributed_sum):
        total_loss = _dist_sum_scalar(total_loss)
        metric_sums = {name: _dist_sum_scalar(value) for name, value in metric_sums.items()}
    loss_value = _scalar_float(total_loss)
    if metric_denominator is not None:
        denom = max(1.0, _scalar_float(metric_denominator))
        return EpochResult(
            loss=loss_value / int(total_steps),
            steps=int(total_steps),
            metrics={
                name: _scalar_float(value) / denom
                for name, value in metric_sums.items()
                if name != "num_examples"
            },
        )
    return EpochResult(
        loss=loss_value / int(total_steps),
        steps=int(total_steps),
        metrics={name: _scalar_float(value) / int(total_steps) for name, value in metric_sums.items()},
    )


def _dist_sum_scalar(value: Tensor | float) -> Tensor | float:
    if not (dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1):
        return value
    if isinstance(value, Tensor):
        out = value.detach().reshape(()).clone()
    else:
        device = (
            torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device())))
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        out = torch.tensor(float(value), dtype=torch.float32, device=device)
    dist.all_reduce(out, op=dist.ReduceOp.SUM)
    return out


def _is_node_regression_mse(task: StarryTask) -> bool:
    return (
        str(getattr(task, "name", "")).strip().lower() == "node_prediction"
        and str(getattr(task, "loss", "")).strip().lower() == "mse"
        and str(getattr(task, "target_owner", "")).strip().lower() == "node_master"
    )


def _distributed_node_regression_scales(
    store: StoreBundle,
    *,
    device: str | torch.device | None,
    gradient_sync: str | None,
) -> tuple[Tensor | None, Tensor | None]:
    world_size = _dist_world_size()
    if world_size <= 1:
        return None, None
    count = _local_node_owner_count(store)
    dev = torch.device(device) if device is not None else (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))) if torch.cuda.is_available() else torch.device("cpu")
    )
    local = torch.tensor(float(count), dtype=torch.float32, device=dev)
    total = local.clone()
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    if float(total.item()) <= 0.0:
        return None, None
    report_scale = local / total
    sync = str(gradient_sync or "").strip().lower()
    backward_scale = report_scale * float(world_size) if sync in {"all_reduce", "ddp", "mean"} else report_scale
    return report_scale, backward_scale


def _local_node_owner_count(store: StoreBundle) -> int:
    index = store.graph.partition.get("node_dist_index") if store.graph.prepare is not None else None
    if isinstance(index, Tensor) and int(index.numel()) > 0:
        part = index.long() >> 48
        return int((part == int(store.graph.rank)).sum().item())
    ids = getattr(store.labels, "node_label_ids", None)
    if isinstance(ids, Tensor) and int(ids.numel()) > 0:
        return int(ids.numel())
    labels = getattr(store.labels, "node_label", None)
    if isinstance(labels, Tensor):
        if labels.dim() >= 3:
            return int(labels.shape[1])
        if labels.dim() >= 1:
            return int(labels.shape[0])
    ids = getattr(store.features, "node_ids", None)
    if isinstance(ids, Tensor) and int(ids.numel()) > 0:
        return int(ids.numel())
    return 0


def _dist_world_size() -> int:
    if not (dist.is_available() and dist.is_initialized()):
        return 1
    return int(dist.get_world_size())


def _prefetch_iter(iterable, depth: int):
    if int(depth) <= 0:
        yield from iterable
        return
    capacity = max(1, int(depth))
    queue: Queue = Queue(maxsize=capacity)
    slots = Semaphore(capacity)
    sentinel = object()

    def produce() -> None:
        iterator = iter(iterable)
        try:
            while True:
                slots.acquire()
                try:
                    item = next(iterator)
                except StopIteration:
                    queue.put((True, sentinel))
                    return
                queue.put((True, item))
        except BaseException as exc:  # propagate background materialize failures
            queue.put((False, exc))

    thread = Thread(target=produce, daemon=True)
    thread.start()
    while True:
        ok, item = queue.get()
        slots.release()
        if not ok:
            raise item
        if item is sentinel:
            break
        yield item


def _prefetch_iter_after_first(iterable, depth: int):
    iterator = iter(iterable)
    try:
        first = next(iterator)
    except StopIteration:
        return
    yield first
    yield from _prefetch_iter(iterator, depth)


def _limit_batch_windows(iterable, max_batches: int):
    remaining = int(max_batches)
    if remaining <= 0:
        yield from iterable
        return
    iterator = iter(iterable)
    while remaining > 0:
        try:
            window = next(iterator)
        except StopIteration:
            break
        size = len(window) if hasattr(window, "__len__") else 1
        if int(size) <= remaining:
            yield window
            remaining -= int(size)
            continue
        elements = tuple(window)[:remaining]
        if elements:
            yield replace(window, elements=elements)
        break


def _skip_batch_windows(iterable, skip_batches: int):
    remaining = int(skip_batches)
    if remaining <= 0:
        yield from iterable
        return
    iterator = iter(iterable)
    while True:
        try:
            window = next(iterator)
        except StopIteration:
            return
        size = len(window) if hasattr(window, "__len__") else 1
        if int(size) <= remaining:
            remaining -= int(size)
            continue
        elements = tuple(window)[remaining:]
        if elements:
            yield replace(window, elements=elements)
        break
    yield from iterator


def _prefetch_map_iter(iterable, depth: int, fn):
    if int(depth) <= 0:
        for item in iterable:
            yield fn(item)
        return
    capacity = max(1, int(depth))
    queue: Queue = Queue(maxsize=capacity)
    slots = Semaphore(capacity)
    sentinel = object()

    def produce() -> None:
        iterator = iter(iterable)
        try:
            while True:
                slots.acquire()
                try:
                    item = next(iterator)
                except StopIteration:
                    queue.put((True, sentinel))
                    return
                queue.put((True, fn(item)))
        except BaseException as exc:  # propagate background materialize failures
            queue.put((False, exc))

    thread = Thread(target=produce, daemon=True)
    thread.start()
    while True:
        ok, item = queue.get()
        slots.release()
        if not ok:
            raise item
        if item is sentinel:
            break
        yield item


__all__ = ["EpochResult", "evaluate", "fit_epoch"]
