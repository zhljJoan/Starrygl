from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
import time
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch import Tensor

from starrygl.model import StateDelta
from starrygl.utils.index import compact_lookup_rows


def _memory_profile(message: str) -> None:
    if os.environ.get("STARRYGL_PROFILE_MEMORY", "") != "1":
        return
    rank = int(dist.get_rank()) if dist.is_available() and dist.is_initialized() else -1
    print(f"[starrygl.profile.memory] rank={rank} {message}", flush=True)


@dataclass
class AsyncMemoryCommitHandle:
    memory_delta: StateDelta | None = None
    shared_delta: StateDelta | None = None
    owner_future: Future | None = None
    owner_handle: Any | None = None
    memory_applied: bool = False
    shared_applied: bool = False

    def done(self) -> bool:
        owner_done = self.owner_future is None or self.owner_future.done()
        owner_done = owner_done and self.owner_handle is None
        return bool(owner_done and self.memory_applied and self.shared_applied)


@dataclass
class PendingSharedSync:
    handles: list[AsyncMemoryCommitHandle]
    memory_nodes: Any | None = None
    memory_values: Any | None = None
    memory_timestamps: Any | None = None
    mailbox_nodes: Any | None = None
    mailbox_values: Any | None = None
    mailbox_timestamps: Any | None = None
    packed_nodes: Any | None = None
    packed_values: Any | None = None
    packed_memory_dim: int = 0
    packed_mailbox_dim: int = 0
    packed_mailbox_ts_dim: int = 0
    packed_has_masks: bool = False


@dataclass
class PendingRuntimeRead:
    manager: Any
    pending: Any
    shared: bool = False


@dataclass
class PendingMemoryMailboxRead:
    node_ids: Tensor
    ready_memory: Any | None
    ready_mailbox: Any | None
    out_memory_values: Tensor | None
    out_memory_versions: Tensor | None
    out_memory_timestamps: Tensor | None
    out_mailbox_values: Tensor | None
    out_mailbox_versions: Tensor | None
    out_mailbox_timestamps: Tensor | None
    missing_pos: Tensor | None
    order: Tensor
    recv_memory_values: Any | None
    recv_memory_versions: Any | None
    recv_memory_timestamps: Any | None
    recv_mailbox_values: Any | None
    recv_mailbox_versions: Any | None
    recv_mailbox_timestamps: Any | None
    scheduler: Any | None
    remote_inverse: Tensor | None = None


@dataclass
class PendingStaleRefresh:
    manager: Any
    pending: Any
    target_manager: Any | None


@dataclass
class _EpochMemoryMailboxCache:
    node_ids: Tensor
    memory_values: Tensor
    memory_versions: Tensor
    memory_timestamps: Tensor | None
    mailbox_values: Tensor | None
    mailbox_versions: Tensor | None
    mailbox_timestamps: Tensor | None


def commit_state_delta(
    state_manager: object | Mapping[str, object] | None,
    delta: StateDelta | None,
) -> None:
    if state_manager is None:
        return
    if delta is None:
        commit_empty_state_delta(state_manager)
        return
    manager = state_manager.get(delta.kind) if isinstance(state_manager, Mapping) else state_manager
    if manager is None:
        return
    commit = getattr(manager, "commit")
    commit(delta)


def commit_empty_state_delta(state_manager: object | Mapping[str, object] | None) -> None:
    if state_manager is None:
        return
    for manager in _state_managers(state_manager):
        if not needs_empty_state_commit(manager):
            continue
        base = getattr(manager, "memory_manager", manager)
        values = getattr(base, "values", None)
        if values is None:
            continue
        kind = getattr(manager, "kind", getattr(base, "kind", "state"))
        device = getattr(values, "device", torch.device("cpu"))
        timestamps = None
        base_timestamps = getattr(base, "timestamps", None)
        if base_timestamps is not None:
            timestamps = torch.empty(0, dtype=base_timestamps.dtype, device=device)
        metadata = {}
        mailbox = getattr(manager, "mailbox_manager", None)
        if mailbox is not None and getattr(mailbox, "values", None) is not None:
            mailbox_values = getattr(mailbox, "values")
            mailbox_timestamps = getattr(mailbox, "timestamps", None)
            metadata = {
                "mailbox_nodes": torch.empty(0, dtype=torch.long, device=device),
                "mailbox_messages": torch.empty(
                    (0, int(mailbox_values.shape[-1])),
                    dtype=mailbox_values.dtype,
                    device=mailbox_values.device,
                ),
                "mailbox_timestamps": torch.empty(
                    0,
                    dtype=(mailbox_timestamps.dtype if mailbox_timestamps is not None else torch.float32),
                    device=(mailbox_timestamps.device if mailbox_timestamps is not None else device),
                ),
            }
        manager.commit(
            StateDelta(
                node_ids=torch.empty(0, dtype=torch.long, device=device),
                values=torch.empty((0, *values.shape[1:]), dtype=values.dtype, device=device),
                kind=kind,
                timestamps=timestamps,
                metadata=metadata,
            )
        )


def needs_empty_state_commit(manager: object) -> bool:
    if not (dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1):
        return False
    if not bool(getattr(manager, "async_owner_collective", False)):
        return False
    return True


def flush_pending_state(
    state_manager: object | Mapping[str, object] | None,
    *,
    shared: bool = False,
) -> None:
    if state_manager is None:
        return
    for manager in _state_managers(state_manager):
        if bool(shared):
            flush = getattr(manager, "handle_last_async", None)
            if flush is not None:
                flush()
            continue
        owner_flush = getattr(manager, "handle_owner_async", None)
        if owner_flush is not None:
            owner_flush()
        launch_shared = getattr(manager, "launch_shared", None)
        if launch_shared is not None:
            launch_shared()


def finish_shared_state(state_manager: object | Mapping[str, object] | None) -> None:
    if state_manager is None:
        return
    for manager in _state_managers(state_manager):
        finish = getattr(manager, "finish_shared_async", None)
        if finish is not None:
            finish()


def launch_pending_shared_state(state_manager: object | Mapping[str, object] | None) -> None:
    if state_manager is None:
        return
    for manager in _state_managers(state_manager):
        launch = getattr(manager, "launch_shared", None)
        if launch is not None:
            launch()


def poll_shared_state(state_manager: object | Mapping[str, object] | None) -> None:
    if state_manager is None:
        return
    for manager in _state_managers(state_manager):
        poll = getattr(manager, "finish_shared_ready", None)
        if poll is not None:
            poll()


def _state_managers(state_manager: object | Mapping[str, object]):
    return state_manager.values() if isinstance(state_manager, Mapping) else (state_manager,)


class MemoryChangeRateFilter:
    """Runtime-side change-rate filter for shared-hot memory commits."""

    def __init__(
        self,
        *,
        dim: int,
        num_rows: int = 0,
        min_change_norm: float = 0.0,
        min_cosine_distance: float | None = None,
        max_skip: int = 10,
    ) -> None:
        self.dim = int(dim)
        self.min_change_norm = float(min_change_norm)
        self.min_cosine_distance = None if min_cosine_distance is None else float(min_cosine_distance)
        self.max_skip = int(max_skip)
        self.count = torch.zeros(int(num_rows), 1)
        self.increment = torch.zeros(int(num_rows), self.dim)
        self.historical = torch.zeros(int(num_rows), self.dim)

    def allow(self, rows: Tensor, change: Tensor | None = None, *, values: Tensor | None = None) -> Tensor:
        if int(rows.numel()) == 0:
            device = values.device if values is not None else change.device if change is not None else torch.device("cpu")
            return torch.empty(0, dtype=torch.bool, device=device)
        if values is not None and self.min_cosine_distance is not None:
            rows = rows.long().to(device=values.device)
            self._ensure_device(values.device)
            self._ensure_rows(rows)
            values_2d = values.detach().reshape(int(rows.numel()), -1)
            if int(values_2d.shape[1]) != self.dim:
                values_2d = _fit_last_dim(values_2d, self.dim)
            historical = self.historical.index_select(0, rows).to(dtype=values.dtype)
            distance = 1.0 - torch.nn.functional.cosine_similarity(values_2d, historical, dim=1)
            stale = self.count.index_select(0, rows).reshape(-1).to(device=values.device) > self.max_skip
            return (distance > float(self.min_cosine_distance)) | stale
        if change is None:
            return torch.ones(int(rows.numel()), dtype=torch.bool, device=values.device if values is not None else rows.device)
        if self.min_change_norm <= 0.0:
            return torch.ones(int(rows.numel()), dtype=torch.bool, device=change.device)
        rows = rows.long().to(device=change.device)
        self._ensure_device(change.device)
        self._ensure_rows(rows)
        return torch.linalg.vector_norm(change.reshape(int(change.shape[0]), -1), dim=1) >= float(self.min_change_norm)

    @torch.no_grad()
    def update(self, rows: Tensor, change: Tensor | None = None, *, values: Tensor | None = None, keep: Tensor | None = None) -> None:
        if int(rows.numel()) == 0:
            return
        if values is not None:
            rows = rows.long().to(device=values.device)
            self._ensure_device(values.device)
            self._ensure_rows(rows)
            values = values.detach().reshape(int(rows.numel()), -1)
            if int(values.shape[1]) != self.dim:
                values = _fit_last_dim(values, self.dim)
            if keep is None:
                keep = torch.ones(int(rows.numel()), dtype=torch.bool, device=values.device)
            else:
                keep = keep.detach().to(device=values.device).bool()
            if bool(keep.any().item()):
                keep_pos = keep.nonzero(as_tuple=True)[0]
                keep_rows = rows.index_select(0, keep_pos)
                self.historical.index_copy_(0, keep_rows, values.index_select(0, keep_pos).to(dtype=self.historical.dtype))
                self.count.index_fill_(0, keep_rows, 0)
            skipped = ~keep
            if bool(skipped.any().item()):
                skipped_rows = rows.index_select(0, skipped.nonzero(as_tuple=True)[0])
                self.count.index_add_(
                    0,
                    skipped_rows,
                    torch.ones(int(skipped_rows.numel()), 1, dtype=self.count.dtype, device=self.count.device),
                )
            return
        if change is None:
            return
        rows = rows.long().to(device=change.device)
        self._ensure_device(change.device)
        self._ensure_rows(rows)
        change = change.detach().reshape(int(rows.numel()), -1)
        if int(change.shape[1]) != self.dim:
            change = _fit_last_dim(change, self.dim)
        self.increment.index_add_(0, rows, change.to(dtype=self.increment.dtype))
        self.count.index_add_(
            0,
            rows,
            torch.ones(int(rows.numel()), 1, dtype=self.count.dtype, device=self.count.device),
        )

    @torch.no_grad()
    def clear(self) -> None:
        self.count.zero_()
        self.increment.zero_()
        self.historical.zero_()

    def _ensure_rows(self, rows: Tensor) -> None:
        if int(rows.numel()) == 0:
            return
        need = int(rows.max().item()) + 1
        if need <= int(self.count.shape[0]):
            return
        extra = need - int(self.count.shape[0])
        self.count = torch.cat((self.count, self.count.new_zeros((extra, 1))), dim=0)
        self.increment = torch.cat((self.increment, self.increment.new_zeros((extra, self.dim))), dim=0)
        self.historical = torch.cat((self.historical, self.historical.new_zeros((extra, self.dim))), dim=0)

    def _ensure_device(self, device: torch.device) -> None:
        if self.count.device == device:
            return
        self.count = self.count.to(device=device, non_blocking=True)
        self.increment = self.increment.to(device=device, non_blocking=True)
        self.historical = self.historical.to(device=device, non_blocking=True)


class AsyncMemoryCommitter:
    """Runtime-owned async memory commit API for TGN-style state deltas.

    Models return `StateDelta`; this wrapper owns authoritative commits,
    delayed shared-hot replica refresh, and runtime-side change-rate filtering.
    """

    def __init__(
        self,
        memory_manager: Any,
        *,
        shared_manager: Any | None = None,
        mailbox_manager: Any | None = None,
        shared_mailbox_manager: Any | None = None,
        change_filter: MemoryChangeRateFilter | None = None,
        staged_shared: bool = True,
        use_shared_filter: bool = True,
        background_owner: bool = False,
        bounded_stale_reads: bool = False,
        stale_miss_fallback: str = "owner",
        shared_flush_interval: int = 1,
        epoch_stale_reads: bool = False,
        skip_remote_non_hot_owner_commit: bool = False,
    ) -> None:
        self.memory_manager = memory_manager
        self.shared_manager = shared_manager
        self.mailbox_manager = mailbox_manager
        self.shared_mailbox_manager = shared_mailbox_manager
        self.change_filter = change_filter
        self.staged_shared = bool(staged_shared)
        self.use_shared_filter = bool(use_shared_filter)
        self.async_owner_collective = bool(background_owner) and _distributed()
        self.background_owner = bool(background_owner) and not _distributed()
        self.bounded_stale_reads = bool(bounded_stale_reads)
        self.stale_miss_fallback = str(stale_miss_fallback)
        self.shared_flush_interval = max(1, int(shared_flush_interval))
        self.epoch_stale_reads = bool(epoch_stale_reads)
        self.skip_remote_non_hot_owner_commit = bool(skip_remote_non_hot_owner_commit)
        self.pending: list[AsyncMemoryCommitHandle] = []
        self.pending_shared_sync: list[PendingSharedSync] = []
        self.pending_stale_refresh: list[PendingStaleRefresh] = []
        self.pending_epoch_refresh: list[PendingMemoryMailboxRead] = []
        self.epoch_cache: _EpochMemoryMailboxCache | None = None
        self.commit_count = 0
        self.kind = getattr(memory_manager, "kind", "node_memory")
        self.comm = getattr(memory_manager, "comm", None)
        self._profile_counters: dict[str, int] = {}
        self._profile_shared = os.environ.get("STARRYGL_PROFILE_SHARED", "") == "1"
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"starrygl-{self.kind}-commit")
            if self.background_owner
            else None
        )

    def read(self, *args: Any, **kwargs: Any):
        self.handle_owner_async()
        return self._overlay_shared_state(self.memory_manager.read(*args, **kwargs))

    def materialize(self, *args: Any, **kwargs: Any):
        self.handle_owner_async()
        if self.bounded_stale_reads and args:
            return self._materialize_bounded_stale(args[0])
        return self._overlay_shared_state(self.memory_manager.materialize(*args, **kwargs))

    def submit_materialize_async(self, node_ids, **kwargs: Any):
        self.handle_owner_async()
        if self.bounded_stale_reads:
            return PendingRuntimeRead(manager=None, pending=self._materialize_bounded_stale(node_ids), shared=False)
        submit = getattr(self.memory_manager, "submit_materialize_async", None)
        pending = submit(node_ids, **kwargs) if callable(submit) else self.memory_manager.materialize(node_ids, **kwargs)
        return PendingRuntimeRead(manager=self.memory_manager, pending=pending, shared=True)

    def finish_materialize_async(self, pending: PendingRuntimeRead):
        if pending.manager is None:
            return pending.pending
        finish = getattr(pending.manager, "finish_materialize_async", None)
        read = finish(pending.pending) if callable(finish) else pending.pending
        return self._overlay_shared_state(read) if pending.shared else read

    def submit_materialize_with_mailbox_async(self, node_ids, **kwargs: Any):
        if self.mailbox_manager is None or self.bounded_stale_reads:
            return None
        if self.epoch_stale_reads:
            return self._submit_epoch_stale_materialize_with_mailbox(node_ids, **kwargs)
        self.handle_owner_async()
        memory = self.memory_manager
        mailbox = self.mailbox_manager
        if not all(hasattr(manager, "row_map") and hasattr(manager, "read") for manager in (memory, mailbox)):
            return None
        nodes = node_ids.long()
        if not (_distributed() and getattr(memory, "node_dist_index", None) is not None):
            return PendingMemoryMailboxRead(
                node_ids=nodes,
                ready_memory=self._overlay_shared_state(memory.materialize(nodes, **kwargs) if hasattr(memory, "materialize") else memory.read(nodes, **kwargs)),
                ready_mailbox=self._overlay_shared_mailbox(mailbox.materialize(nodes) if hasattr(mailbox, "materialize") else mailbox.read(nodes)),
                out_memory_values=None,
                out_memory_versions=None,
                out_memory_timestamps=None,
                out_mailbox_values=None,
                out_mailbox_versions=None,
                out_mailbox_timestamps=None,
                missing_pos=None,
                order=nodes.new_empty((0,)),
                recv_memory_values=None,
                recv_memory_versions=None,
                recv_memory_timestamps=None,
                recv_mailbox_values=None,
                recv_mailbox_versions=None,
                recv_mailbox_timestamps=None,
                scheduler=None,
            )
        return self._submit_materialize_with_mailbox_distributed(nodes, **kwargs)

    def finish_materialize_with_mailbox_async(self, pending: PendingMemoryMailboxRead):
        if pending.scheduler is None:
            return pending.ready_memory, pending.ready_mailbox
        scheduler = pending.scheduler
        recv_memory_values = scheduler.finish_push(pending.recv_memory_values) if pending.recv_memory_values is not None else None
        recv_memory_versions = scheduler.finish_push(pending.recv_memory_versions) if pending.recv_memory_versions is not None else None
        recv_memory_timestamps = scheduler.finish_push(pending.recv_memory_timestamps) if pending.recv_memory_timestamps is not None else None
        recv_mailbox_values = scheduler.finish_push(pending.recv_mailbox_values) if pending.recv_mailbox_values is not None else None
        recv_mailbox_versions = scheduler.finish_push(pending.recv_mailbox_versions) if pending.recv_mailbox_versions is not None else None
        recv_mailbox_timestamps = scheduler.finish_push(pending.recv_mailbox_timestamps) if pending.recv_mailbox_timestamps is not None else None

        memory = self.memory_manager
        mailbox = self.mailbox_manager
        order = pending.order
        if recv_memory_values is not None:
            recv_memory_values = _restore_sorted_payload(recv_memory_values, order)
        if recv_memory_versions is not None:
            recv_memory_versions = _restore_sorted_payload(recv_memory_versions, order)
        if recv_memory_timestamps is not None:
            recv_memory_timestamps = _restore_sorted_payload(recv_memory_timestamps, order)
        if recv_mailbox_values is not None:
            recv_mailbox_values = _restore_sorted_payload(recv_mailbox_values, order)
        if recv_mailbox_versions is not None:
            recv_mailbox_versions = _restore_sorted_payload(recv_mailbox_versions, order)
        if recv_mailbox_timestamps is not None:
            recv_mailbox_timestamps = _restore_sorted_payload(recv_mailbox_timestamps, order)
        if pending.remote_inverse is not None:
            inverse = pending.remote_inverse
            if recv_memory_values is not None:
                recv_memory_values = recv_memory_values.index_select(0, inverse.to(device=recv_memory_values.device).long())
            if recv_memory_versions is not None:
                recv_memory_versions = recv_memory_versions.index_select(0, inverse.to(device=recv_memory_versions.device).long())
            if recv_memory_timestamps is not None:
                recv_memory_timestamps = recv_memory_timestamps.index_select(0, inverse.to(device=recv_memory_timestamps.device).long())
            if recv_mailbox_values is not None:
                recv_mailbox_values = recv_mailbox_values.index_select(0, inverse.to(device=recv_mailbox_values.device).long())
            if recv_mailbox_versions is not None:
                recv_mailbox_versions = recv_mailbox_versions.index_select(0, inverse.to(device=recv_mailbox_versions.device).long())
            if recv_mailbox_timestamps is not None:
                recv_mailbox_timestamps = recv_mailbox_timestamps.index_select(0, inverse.to(device=recv_mailbox_timestamps.device).long())

        if pending.ready_memory is not None and pending.ready_mailbox is not None and pending.missing_pos is None:
            return pending.ready_memory, pending.ready_mailbox
        from starrygl.store.mailbox import MailboxRead
        from starrygl.store.state import StateRead

        if pending.out_memory_values is None or pending.out_memory_versions is None or pending.missing_pos is None:
            memory_read = pending.ready_memory
        else:
            pos = pending.missing_pos.to(device=pending.out_memory_values.device)
            pending.out_memory_values.index_copy_(0, pos, recv_memory_values.to(device=pending.out_memory_values.device, dtype=pending.out_memory_values.dtype))
            pending.out_memory_versions.index_copy_(0, pending.missing_pos.to(device=pending.out_memory_versions.device), recv_memory_versions.to(device=pending.out_memory_versions.device, dtype=pending.out_memory_versions.dtype))
            if pending.out_memory_timestamps is not None and recv_memory_timestamps is not None:
                pending.out_memory_timestamps.index_copy_(0, pending.missing_pos.to(device=pending.out_memory_timestamps.device), recv_memory_timestamps.to(device=pending.out_memory_timestamps.device, dtype=pending.out_memory_timestamps.dtype))
            memory_read = StateRead(
                node_ids=pending.node_ids.to(device=memory.values.device),
                values=pending.out_memory_values,
                versions=pending.out_memory_versions,
                timestamps=pending.out_memory_timestamps,
            )
        if pending.out_mailbox_values is None or pending.out_mailbox_versions is None or pending.out_mailbox_timestamps is None or pending.missing_pos is None:
            mailbox_read = pending.ready_mailbox
        else:
            pending.out_mailbox_values.index_copy_(0, pending.missing_pos.to(device=pending.out_mailbox_values.device), recv_mailbox_values.to(device=pending.out_mailbox_values.device, dtype=pending.out_mailbox_values.dtype))
            pending.out_mailbox_versions.index_copy_(0, pending.missing_pos.to(device=pending.out_mailbox_versions.device), recv_mailbox_versions.to(device=pending.out_mailbox_versions.device, dtype=pending.out_mailbox_versions.dtype))
            pending.out_mailbox_timestamps.index_copy_(0, pending.missing_pos.to(device=pending.out_mailbox_timestamps.device), recv_mailbox_timestamps.to(device=pending.out_mailbox_timestamps.device, dtype=pending.out_mailbox_timestamps.dtype))
            mailbox_read = MailboxRead(
                node_ids=pending.node_ids.to(device=mailbox.values.device),
                values=pending.out_mailbox_values,
                versions=pending.out_mailbox_versions,
                timestamps=pending.out_mailbox_timestamps,
            )
        return self._overlay_shared_state(memory_read), self._overlay_shared_mailbox(mailbox_read)

    def read_all_rows(self, *args: Any, **kwargs: Any):
        self.handle_owner_async()
        return self.memory_manager.read_all_rows(*args, **kwargs)

    def reset(self) -> None:
        self.memory_manager.reset()
        if self.mailbox_manager is not None and hasattr(self.mailbox_manager, "reset"):
            self.mailbox_manager.reset()
        if self.shared_manager is not None and hasattr(self.shared_manager, "reset"):
            self.shared_manager.reset()
        if self.shared_mailbox_manager is not None and hasattr(self.shared_mailbox_manager, "reset"):
            self.shared_mailbox_manager.reset()
        self.pending.clear()
        self.pending_shared_sync.clear()
        self.pending_stale_refresh.clear()
        self.commit_count = 0
        if self.change_filter is not None:
            self.change_filter.clear()

    def commit(self, delta: StateDelta) -> None:
        _memory_profile(f"commit_begin kind={self.kind} nodes={int(delta.node_ids.numel())}")
        handle = self.submit_commit(delta)
        _memory_profile(f"commit_after_submit kind={self.kind}")
        if self.staged_shared:
            self.pending = [item for item in self.pending if not item.done()]
        else:
            _memory_profile(f"commit_wait_begin kind={self.kind}")
            self.wait(handle)
            _memory_profile(f"commit_wait_end kind={self.kind}")

    def submit_commit(self, delta: StateDelta) -> AsyncMemoryCommitHandle:
        _memory_profile(f"submit_begin kind={self.kind} nodes={int(delta.node_ids.numel())}")
        owner_delta = self._owner_delta(delta)
        handle = AsyncMemoryCommitHandle(memory_delta=owner_delta, shared_applied=self.shared_manager is None)
        _memory_profile(f"submit_owner_begin kind={self.kind}")
        local_owner_only = bool(self.skip_remote_non_hot_owner_commit and _distributed())
        owner_handle = None if local_owner_only else self._submit_owner_async(owner_delta)
        _memory_profile(f"submit_owner_end kind={self.kind} async={owner_handle is not None}")
        if owner_handle is not None:
            handle.owner_handle = owner_handle
        elif local_owner_only:
            _memory_profile(f"submit_apply_owner_local_begin kind={self.kind}")
            self._apply_owner_local(owner_delta)
            _memory_profile(f"submit_apply_owner_local_end kind={self.kind}")
            handle.memory_applied = True
        elif self._executor is None:
            _memory_profile(f"submit_apply_owner_begin kind={self.kind}")
            self._apply_owner(owner_delta)
            _memory_profile(f"submit_apply_owner_end kind={self.kind}")
            handle.memory_applied = True
        else:
            handle.owner_future = self._executor.submit(self._apply_owner, owner_delta)
        _memory_profile(f"submit_shared_delta_begin kind={self.kind}")
        start = time.perf_counter()
        shared_delta = self._shared_delta(delta)
        self._profile_add_us(f"shared_{self.kind}_submit_delta_us", start)
        _memory_profile(
            f"submit_shared_delta_end kind={self.kind} "
            f"shared_nodes={0 if shared_delta is None else int(shared_delta.node_ids.numel())}"
        )
        shared_nodes = None if shared_delta is None else shared_delta.metadata.get("shared_allowed_node_ids")
        _memory_profile(f"submit_shared_mailbox_begin kind={self.kind}")
        start = time.perf_counter()
        shared_mailbox_delta = self._shared_mailbox_delta(delta, allowed_node_ids=shared_nodes)
        self._profile_add_us(f"shared_{self.kind}_submit_mailbox_us", start)
        _memory_profile(
            f"submit_shared_mailbox_end kind={self.kind} "
            f"mailbox_nodes={0 if shared_mailbox_delta is None else int(shared_mailbox_delta.node_ids.numel())}"
        )
        if shared_delta is not None and self.shared_manager is not None:
            handle.shared_delta = shared_delta
            if not self.staged_shared:
                self._apply_shared(shared_delta)
                handle.shared_applied = True
        if shared_mailbox_delta is not None and self.shared_mailbox_manager is not None:
            if not self.staged_shared:
                self._apply_shared_mailbox(shared_mailbox_delta)
                handle.shared_applied = True
            else:
                handle.shared_delta = _merge_delta_metadata(handle.shared_delta, shared_mailbox_delta)
                handle.shared_applied = False
        self.pending.append(handle)
        self.commit_count += 1
        return handle

    def synchronize_shared(self) -> None:
        self.launch_shared()
        self.finish_shared_async()

    def finish_shared_async(self) -> None:
        if self.pending_shared_sync:
            for sync in self.pending_shared_sync:
                self._finish_shared_sync(sync)
            self.pending_shared_sync.clear()
        self.pending = [item for item in self.pending if not item.done()]

    def finish_shared_ready(self) -> None:
        if not self.pending_shared_sync:
            return
        remaining: list[PendingSharedSync] = []
        for sync in self.pending_shared_sync:
            if _shared_sync_ready(sync):
                self._finish_shared_sync(sync)
            else:
                remaining.append(sync)
        self.pending_shared_sync = remaining
        self.pending = [item for item in self.pending if not item.done()]

    def launch_shared(self) -> None:
        _memory_profile(f"launch_shared_begin kind={self.kind} pending={len(self.pending)}")
        shared_handles: list[AsyncMemoryCommitHandle] = []
        shared_deltas: list[StateDelta | None] = []
        for handle in self.pending:
            _memory_profile(f"launch_shared_finish_owner_begin kind={self.kind}")
            start = time.perf_counter()
            self._finish_owner(handle)
            self._profile_add_us(f"shared_{self.kind}_launch_finish_owner_us", start)
            _memory_profile(f"launch_shared_finish_owner_end kind={self.kind}")
            if handle.shared_applied:
                handle.shared_applied = True
                continue
            if self.shared_manager is None and self.shared_mailbox_manager is None:
                handle.shared_applied = True
                continue
            if handle.shared_delta is None:
                continue
            shared_handles.append(handle)
            shared_deltas.append(handle.shared_delta)
            handle.shared_delta = None
        if shared_handles:
            _memory_profile(f"launch_shared_sync_begin kind={self.kind} handles={len(shared_handles)}")
            start = time.perf_counter()
            self.pending_shared_sync.append(
                self._launch_shared_sync(shared_handles, shared_deltas)
            )
            self._profile_add_us(f"shared_{self.kind}_launch_sync_us", start)
            _memory_profile(f"launch_shared_sync_end kind={self.kind} handles={len(shared_handles)}")

    def handle_last_async(self) -> None:
        self.handle_stale_refresh_async()
        self.synchronize_shared()
        self.finish_epoch_refresh_async()
        self.pending = [handle for handle in self.pending if not handle.done()]

    def handle_owner_async(self) -> None:
        self.handle_stale_refresh_async()
        for handle in self.pending:
            self._finish_owner(handle)
        self.pending = [handle for handle in self.pending if not handle.done()]

    def handle_shared_async(self) -> None:
        self.handle_stale_refresh_async()
        self.finish_shared_async()

    def handle_stale_refresh_async(self) -> None:
        if not self.pending_stale_refresh:
            return
        remaining: list[PendingStaleRefresh] = []
        for refresh in self.pending_stale_refresh:
            finish = getattr(refresh.manager, "finish_materialize_async", None)
            if not callable(finish):
                continue
            read = finish(refresh.pending)
            target = refresh.target_manager
            if target is not None and int(read.node_ids.numel()) > 0:
                _commit_state_local(
                    target,
                    StateDelta(
                        kind=getattr(target, "kind", self.kind),
                        node_ids=read.node_ids.to(device=read.values.device),
                        values=read.values,
                        timestamps=None if read.timestamps is None else read.timestamps.to(device=read.values.device),
                    ),
                )
        self.pending_stale_refresh = remaining

    def finish_epoch_refresh_async(self) -> None:
        if not self.pending_epoch_refresh:
            return
        memory_reads = []
        mailbox_reads = []
        for pending in self.pending_epoch_refresh:
            memory, mailbox = self.finish_materialize_with_mailbox_async(pending)
            if memory is not None and int(memory.node_ids.numel()) > 0:
                memory_reads.append(memory)
                mailbox_reads.append(mailbox)
        self.pending_epoch_refresh.clear()
        if not memory_reads:
            return
        nodes = torch.cat([read.node_ids.detach().long().to(device=self.memory_manager.values.device) for read in memory_reads], dim=0)
        memory_values = torch.cat([read.values.detach().to(device=self.memory_manager.values.device, dtype=self.memory_manager.values.dtype) for read in memory_reads], dim=0)
        memory_versions = torch.cat([read.versions.detach().to(device=self.memory_manager.versions.device, dtype=self.memory_manager.versions.dtype) for read in memory_reads], dim=0)
        memory_timestamps = None
        if getattr(self.memory_manager, "timestamps", None) is not None:
            parts = [
                (
                    read.timestamps.detach().to(device=self.memory_manager.timestamps.device, dtype=self.memory_manager.timestamps.dtype)
                    if read.timestamps is not None
                    else self.memory_manager.timestamps.new_zeros((int(read.node_ids.numel()),))
                )
                for read in memory_reads
            ]
            memory_timestamps = torch.cat(parts, dim=0)
        mailbox_values = None
        mailbox_versions = None
        mailbox_timestamps = None
        if self.mailbox_manager is not None and any(item is not None for item in mailbox_reads):
            mailbox_values = torch.cat([
                (
                    read.values.detach().to(device=self.mailbox_manager.values.device, dtype=self.mailbox_manager.values.dtype)
                    if read is not None
                    else self.mailbox_manager.values.new_zeros((int(memory_reads[i].node_ids.numel()), *self.mailbox_manager.values.shape[1:]))
                )
                for i, read in enumerate(mailbox_reads)
            ], dim=0)
            mailbox_versions = torch.cat([
                (
                    read.versions.detach().to(device=self.mailbox_manager.versions.device, dtype=self.mailbox_manager.versions.dtype)
                    if read is not None
                    else self.mailbox_manager.versions.new_zeros((int(memory_reads[i].node_ids.numel()),))
                )
                for i, read in enumerate(mailbox_reads)
            ], dim=0)
            mailbox_timestamps = torch.cat([
                (
                    read.timestamps.detach().to(device=self.mailbox_manager.timestamps.device, dtype=self.mailbox_manager.timestamps.dtype)
                    if read is not None
                    else self.mailbox_manager.timestamps.new_zeros((int(memory_reads[i].node_ids.numel()), *self.mailbox_manager.timestamps.shape[1:]))
                )
                for i, read in enumerate(mailbox_reads)
            ], dim=0)
        self.epoch_cache = _deduplicate_epoch_cache(
            _EpochMemoryMailboxCache(
                node_ids=nodes,
                memory_values=memory_values,
                memory_versions=memory_versions,
                memory_timestamps=memory_timestamps,
                mailbox_values=mailbox_values,
                mailbox_versions=mailbox_versions,
                mailbox_timestamps=mailbox_timestamps,
            )
        )
        self._profile_counters[f"epoch_stale_{self.kind}_cached_nodes"] = int(self.epoch_cache.node_ids.numel())

    def wait(self, handle: AsyncMemoryCommitHandle) -> None:
        self._finish_owner(handle)
        if not handle.shared_applied and handle.shared_delta is not None:
            sync = self._launch_shared_sync([handle], [handle.shared_delta])
            handle.shared_delta = None
            self._finish_shared_sync(sync)
            handle.shared_applied = True

    def _finish_owner(self, handle: AsyncMemoryCommitHandle) -> None:
        if handle.memory_applied:
            return
        if handle.owner_future is not None:
            _memory_profile(f"finish_owner_future_begin kind={self.kind}")
            handle.owner_future.result()
            _memory_profile(f"finish_owner_future_end kind={self.kind}")
            handle.owner_future = None
        if handle.owner_handle is not None:
            memory_handle, mailbox_handle = handle.owner_handle
            _memory_profile(f"finish_owner_memory_begin kind={self.kind}")
            self._finish_manager_async(self.memory_manager, memory_handle)
            _memory_profile(f"finish_owner_memory_end kind={self.kind}")
            _memory_profile(f"finish_owner_mailbox_begin kind={self.kind}")
            self._finish_manager_async(self.mailbox_manager, mailbox_handle)
            _memory_profile(f"finish_owner_mailbox_end kind={self.kind}")
            handle.owner_handle = None
        handle.memory_applied = True

    def _apply_owner(self, delta: StateDelta) -> None:
        with torch.no_grad():
            self._apply_memory(delta)
            self._apply_mailbox(delta)

    def _apply_owner_local(self, delta: StateDelta) -> None:
        with torch.no_grad():
            _commit_state_local(self.memory_manager, delta)
            if self.mailbox_manager is not None:
                nodes = delta.metadata.get("mailbox_nodes")
                messages = delta.metadata.get("mailbox_messages")
                timestamps = delta.metadata.get("mailbox_timestamps")
                if isinstance(nodes, Tensor) and isinstance(messages, Tensor) and isinstance(timestamps, Tensor):
                    _commit_mailbox_local(self.mailbox_manager, nodes.long(), messages, timestamps)

    def _owner_delta(self, delta: StateDelta) -> StateDelta:
        if not self.skip_remote_non_hot_owner_commit or int(delta.node_ids.numel()) == 0:
            return delta
        keep = self._owner_commit_keep_mask(delta.node_ids.detach().long())
        if keep is None or bool(torch.all(keep).item()):
            return delta
        keep_pos = keep.nonzero(as_tuple=True)[0]
        node_ids = delta.node_ids.detach().long().index_select(0, keep_pos.to(device=delta.node_ids.device))
        values = delta.values.detach().index_select(0, keep_pos.to(device=delta.values.device))
        timestamps = None if delta.timestamps is None else delta.timestamps.detach().index_select(0, keep_pos.to(device=delta.timestamps.device))
        metadata = dict(delta.metadata)
        if not _filter_mailbox_metadata_by_aligned_delta(metadata, delta.node_ids.detach().long(), keep_pos):
            _filter_mailbox_metadata_to_node_ids(metadata, node_ids)
        return StateDelta(
            kind=delta.kind,
            node_ids=node_ids.to(device=values.device),
            values=values,
            timestamps=None if timestamps is None else timestamps.to(device=values.device),
            metadata=metadata,
        )

    def _owner_commit_keep_mask(self, node_ids: Tensor) -> Tensor | None:
        if not _distributed():
            return None
        rows = _present_rows(self.memory_manager, node_ids)
        if rows is None:
            return None
        return rows >= 0

    def _submit_owner_async(self, delta: StateDelta) -> tuple[Any | None, Any | None] | None:
        if not self.async_owner_collective:
            return None
        submit_memory = getattr(self.memory_manager, "submit_commit_async", None)
        if not callable(submit_memory):
            return None
        _memory_profile(f"submit_owner_memory_begin kind={self.kind}")
        memory_handle = submit_memory(delta)
        _memory_profile(f"submit_owner_memory_end kind={self.kind} handle={memory_handle is not None}")
        mailbox_handle = None
        if self.mailbox_manager is not None:
            submit_mailbox = getattr(self.mailbox_manager, "submit_commit_async", None)
            if callable(submit_mailbox):
                _memory_profile(f"submit_owner_mailbox_begin kind={self.kind}")
                mailbox_handle = submit_mailbox(delta)
                _memory_profile(f"submit_owner_mailbox_end kind={self.kind} handle={mailbox_handle is not None}")
            else:
                self.mailbox_manager.commit(delta)
        return memory_handle, mailbox_handle

    def _finish_manager_async(self, manager: Any | None, handle: Any | None) -> None:
        if manager is None or handle is None:
            return
        finish = getattr(manager, "finish_commit_async", None)
        if callable(finish):
            finish(handle)

    def _apply_memory(self, delta: StateDelta) -> None:
        self.memory_manager.commit(delta)

    def _apply_mailbox(self, delta: StateDelta) -> None:
        if self.mailbox_manager is not None:
            self.mailbox_manager.commit(delta)

    def _apply_shared(self, delta: StateDelta) -> None:
        if self.shared_manager is not None:
            filtered = _filter_delta_to_manager(delta, self.shared_manager)
            if filtered is not None:
                self.shared_manager.commit(filtered)

    def _apply_shared_mailbox(self, delta: StateDelta) -> None:
        if self.shared_mailbox_manager is not None:
            filtered = _filter_delta_to_manager(delta, self.shared_mailbox_manager)
            if filtered is not None:
                self.shared_mailbox_manager.commit(filtered)

    def _launch_shared_sync(self, handles: list[AsyncMemoryCommitHandle], deltas: list[StateDelta | None]) -> PendingSharedSync:
        from starrygl.executor.runtime.comm import CommScheduler

        scheduler = self.comm if self.comm is not None else CommScheduler()
        sync = PendingSharedSync(handles=list(handles))
        memory_delta = None
        mailbox_delta = None
        if self.shared_manager is not None:
            start = time.perf_counter()
            memory_delta = _compact_state_deltas_for_manager(
                [item for item in deltas if item is not None and item.kind != "mailbox"],
                self.shared_manager,
            )
            self._profile_add_us(f"shared_{self.kind}_compact_memory_us", start)
        if self.shared_mailbox_manager is not None:
            start = time.perf_counter()
            mailbox_delta = _compact_mailbox_deltas_for_manager(
                [item for item in deltas if item is not None],
                self.shared_mailbox_manager,
            )
            self._profile_add_us(f"shared_{self.kind}_compact_mailbox_us", start)
        if (
            self.shared_manager is not None
            and self.shared_mailbox_manager is not None
            and memory_delta is not None
            and mailbox_delta is not None
            and os.environ.get("STARRYGL_PACK_SHARED_STATE", "") == "1"
            and _same_node_ids(memory_delta.node_ids, mailbox_delta.node_ids)
        ):
            nodes, memory_values, memory_ts = _state_payload_for_manager(memory_delta, self.shared_manager)
            _, mailbox_values, mailbox_ts = _mailbox_payload_for_manager(mailbox_delta, self.shared_mailbox_manager)
            memory_flat = memory_values.reshape(int(nodes.numel()), -1)
            memory_ts_flat = memory_ts.reshape(int(nodes.numel()), 1).to(device=memory_flat.device, dtype=memory_flat.dtype)
            mailbox_flat = mailbox_values.reshape(int(nodes.numel()), -1).to(device=memory_flat.device, dtype=memory_flat.dtype)
            mailbox_ts_flat = mailbox_ts.reshape(int(nodes.numel()), -1).to(device=memory_flat.device, dtype=memory_flat.dtype)
            packed = torch.cat((memory_flat, memory_ts_flat, mailbox_flat, mailbox_ts_flat), dim=1)
            group = _launch_shared_all_gather_group(
                scheduler,
                {
                    "nodes": nodes.long(),
                    "values": packed.contiguous(),
                },
                name_prefix=f"shared_hot:{self.kind}:packed",
            )
            sync.packed_nodes = group["nodes"]
            sync.packed_values = group["values"]
            sync.packed_memory_dim = int(memory_flat.shape[1])
            sync.packed_mailbox_dim = int(mailbox_flat.shape[1])
            sync.packed_mailbox_ts_dim = int(mailbox_ts_flat.shape[1])
            return sync
        if (
            self.shared_manager is not None
            and self.shared_mailbox_manager is not None
            and memory_delta is not None
            and mailbox_delta is not None
            and os.environ.get("STARRYGL_PACK_SHARED_UNION", "") == "1"
        ):
            nodes, packed, memory_dim, mailbox_dim, mailbox_ts_dim = _packed_shared_union_payload(
                memory_delta,
                self.shared_manager,
                mailbox_delta,
                self.shared_mailbox_manager,
            )
            group = _launch_shared_all_gather_group(
                scheduler,
                {
                    "nodes": nodes.long(),
                    "values": packed.contiguous(),
                },
                name_prefix=f"shared_hot:{self.kind}:packed_union",
            )
            sync.packed_nodes = group["nodes"]
            sync.packed_values = group["values"]
            sync.packed_memory_dim = int(memory_dim)
            sync.packed_mailbox_dim = int(mailbox_dim)
            sync.packed_mailbox_ts_dim = int(mailbox_ts_dim)
            sync.packed_has_masks = True
            return sync
        memory_recv_counts: Tensor | None = None
        mailbox_recv_counts: Tensor | None = None
        if (
            self.shared_manager is not None
            and self.shared_mailbox_manager is not None
            and memory_delta is not None
            and mailbox_delta is not None
            and _distributed()
            and os.environ.get("STARRYGL_SHARED_MULTI_COUNTS", "") == "1"
        ):
            memory_len = int(memory_delta.node_ids.numel())
            mailbox_len = int(mailbox_delta.node_ids.numel())
            counts = _all_gather_lengths_multi((memory_len, mailbox_len), group=getattr(scheduler, "group", None))
            memory_recv_counts = counts[0]
            mailbox_recv_counts = counts[1]
        if self.shared_manager is not None:
            nodes, values, timestamps = _state_payload_for_manager(memory_delta, self.shared_manager)
            start = time.perf_counter()
            group = _launch_shared_all_gather_group(
                scheduler,
                {
                    "nodes": nodes.long(),
                    "values": values.contiguous(),
                    "timestamps": timestamps.contiguous(),
                },
                name_prefix=f"shared_hot:{self.kind}:memory",
                recv_counts=memory_recv_counts,
            )
            self._profile_add_us(f"shared_{self.kind}_launch_memory_group_us", start)
            sync.memory_nodes = group["nodes"]
            sync.memory_values = group["values"]
            sync.memory_timestamps = group["timestamps"]
        if self.shared_mailbox_manager is not None:
            nodes, values, timestamps = _mailbox_payload_for_manager(mailbox_delta, self.shared_mailbox_manager)
            start = time.perf_counter()
            group = _launch_shared_all_gather_group(
                scheduler,
                {
                    "nodes": nodes.long(),
                    "values": values.contiguous(),
                    "timestamps": timestamps.contiguous(),
                },
                name_prefix=f"shared_hot:{self.kind}:mailbox",
                recv_counts=mailbox_recv_counts,
            )
            self._profile_add_us(f"shared_{self.kind}_launch_mailbox_group_us", start)
            sync.mailbox_nodes = group["nodes"]
            sync.mailbox_values = group["values"]
            sync.mailbox_timestamps = group["timestamps"]
        return sync

    def _finish_shared_sync(self, sync: PendingSharedSync) -> None:
        from starrygl.executor.runtime.comm import CommScheduler

        scheduler = self.comm if self.comm is not None else CommScheduler()
        if (
            self.shared_manager is not None
            and self.shared_mailbox_manager is not None
            and sync.packed_nodes is not None
            and sync.packed_values is not None
        ):
            nodes = scheduler.finish_all_gather(sync.packed_nodes).long()
            packed = scheduler.finish_all_gather(sync.packed_values)
            if int(nodes.numel()):
                memory_dim = int(sync.packed_memory_dim)
                mailbox_dim = int(sync.packed_mailbox_dim)
                mailbox_ts_dim = int(sync.packed_mailbox_ts_dim)
                if sync.packed_has_masks:
                    memory_mask = packed[:, 0] > 0.5
                    memory_begin = 1
                    memory_values = packed[:, memory_begin:memory_begin + memory_dim].to(dtype=self.shared_manager.values.dtype)
                    memory_ts_col = memory_begin + memory_dim
                    memory_ts = packed[:, memory_ts_col].to(dtype=self.shared_manager.timestamps.dtype)
                    mailbox_mask_col = memory_ts_col + 1
                    mailbox_mask = packed[:, mailbox_mask_col] > 0.5
                    mailbox_begin = mailbox_mask_col + 1
                    mailbox_values = packed[:, mailbox_begin:mailbox_begin + mailbox_dim].to(dtype=self.shared_mailbox_manager.values.dtype)
                    mailbox_ts_begin = mailbox_begin + mailbox_dim
                    mailbox_ts = packed[:, mailbox_ts_begin:mailbox_ts_begin + mailbox_ts_dim].to(dtype=self.shared_mailbox_manager.timestamps.dtype)
                    memory_pos = memory_mask.nonzero(as_tuple=True)[0]
                    if int(memory_pos.numel()):
                        memory_nodes = nodes.index_select(0, memory_pos.to(device=nodes.device))
                        memory_values = memory_values.index_select(0, memory_pos.to(device=memory_values.device))
                        memory_ts = memory_ts.index_select(0, memory_pos.to(device=memory_ts.device))
                        memory_nodes, memory_values, memory_ts = _latest_by_node(memory_nodes, memory_values, memory_ts)
                        _commit_state_local(
                            self.shared_manager,
                            StateDelta(
                                kind=getattr(self.shared_manager, "kind", self.kind),
                                node_ids=memory_nodes.to(device=memory_values.device),
                                values=memory_values,
                                timestamps=memory_ts.to(device=memory_values.device),
                            ),
                        )
                    mailbox_pos = mailbox_mask.nonzero(as_tuple=True)[0]
                    if int(mailbox_pos.numel()):
                        mailbox_nodes = nodes.index_select(0, mailbox_pos.to(device=nodes.device))
                        mailbox_values = mailbox_values.reshape(int(packed.shape[0]), *self.shared_mailbox_manager.values.shape[1:])
                        mailbox_ts = mailbox_ts.reshape(int(packed.shape[0]), *self.shared_mailbox_manager.timestamps.shape[1:])
                        mailbox_values = mailbox_values.index_select(0, mailbox_pos.to(device=mailbox_values.device))
                        mailbox_ts = mailbox_ts.index_select(0, mailbox_pos.to(device=mailbox_ts.device))
                        mailbox_nodes, latest_pos = _latest_positions_by_node(
                            mailbox_nodes,
                            mailbox_ts.reshape(int(mailbox_nodes.numel()), -1).amax(dim=1),
                        )
                        mailbox_values = mailbox_values.index_select(0, latest_pos.to(device=mailbox_values.device))
                        mailbox_ts = mailbox_ts.index_select(0, latest_pos.to(device=mailbox_ts.device))
                        _commit_mailbox_local(
                            self.shared_mailbox_manager,
                            mailbox_nodes.to(device=mailbox_values.device),
                            mailbox_values,
                            mailbox_ts.to(device=mailbox_values.device),
                        )
                else:
                    memory_values = packed[:, :memory_dim].to(dtype=self.shared_manager.values.dtype)
                    memory_ts = packed[:, memory_dim].to(dtype=self.shared_manager.timestamps.dtype)
                    mailbox_begin = memory_dim + 1
                    mailbox_values = packed[:, mailbox_begin:mailbox_begin + mailbox_dim].to(dtype=self.shared_mailbox_manager.values.dtype)
                    mailbox_ts = packed[:, mailbox_begin + mailbox_dim:mailbox_begin + mailbox_dim + mailbox_ts_dim].to(dtype=self.shared_mailbox_manager.timestamps.dtype)
                    nodes, latest_pos = _latest_positions_by_node(nodes, memory_ts)
                    memory_values = memory_values.index_select(0, latest_pos.to(device=memory_values.device))
                    memory_ts = memory_ts.index_select(0, latest_pos.to(device=memory_ts.device))
                    _commit_state_local(
                        self.shared_manager,
                        StateDelta(
                            kind=getattr(self.shared_manager, "kind", self.kind),
                            node_ids=nodes.to(device=memory_values.device),
                            values=memory_values,
                            timestamps=memory_ts.to(device=memory_values.device),
                        ),
                    )
                    mailbox_values = mailbox_values.reshape(int(packed.shape[0]), *self.shared_mailbox_manager.values.shape[1:])
                    mailbox_ts = mailbox_ts.reshape(int(packed.shape[0]), *self.shared_mailbox_manager.timestamps.shape[1:])
                    mailbox_values = mailbox_values.index_select(0, latest_pos.to(device=mailbox_values.device))
                    mailbox_ts = mailbox_ts.index_select(0, latest_pos.to(device=mailbox_ts.device))
                    _commit_mailbox_local(
                        self.shared_mailbox_manager,
                        nodes.to(device=mailbox_values.device),
                        mailbox_values,
                        mailbox_ts.to(device=mailbox_values.device),
                    )
        if self.shared_manager is not None and sync.memory_nodes is not None and sync.memory_values is not None:
            start = time.perf_counter()
            nodes = scheduler.finish_all_gather(sync.memory_nodes).long()
            values = scheduler.finish_all_gather(sync.memory_values)
            timestamps = (
                scheduler.finish_all_gather(sync.memory_timestamps)
                if sync.memory_timestamps is not None
                else None
            )
            self._profile_add_us(f"shared_{self.kind}_finish_memory_gather_us", start)
            if int(nodes.numel()):
                start = time.perf_counter()
                nodes, values, timestamps = _latest_by_node(nodes, values, timestamps)
                self._profile_add_us(f"shared_{self.kind}_finish_memory_latest_us", start)
                start = time.perf_counter()
                _commit_state_local(
                    self.shared_manager,
                    StateDelta(
                        kind=getattr(self.shared_manager, "kind", self.kind),
                        node_ids=nodes.to(device=values.device),
                        values=values,
                        timestamps=None if timestamps is None else timestamps.to(device=values.device),
                    ),
                )
                self._profile_add_us(f"shared_{self.kind}_finish_memory_commit_us", start)
        if self.shared_mailbox_manager is not None and sync.mailbox_nodes is not None and sync.mailbox_values is not None:
            start = time.perf_counter()
            nodes = scheduler.finish_all_gather(sync.mailbox_nodes).long()
            values = scheduler.finish_all_gather(sync.mailbox_values)
            timestamps = scheduler.finish_all_gather(sync.mailbox_timestamps) if sync.mailbox_timestamps is not None else None
            self._profile_add_us(f"shared_{self.kind}_finish_mailbox_gather_us", start)
            if int(nodes.numel()) and timestamps is not None:
                start = time.perf_counter()
                nodes, values, timestamps = _latest_by_node(nodes, values, timestamps.reshape(-1))
                self._profile_add_us(f"shared_{self.kind}_finish_mailbox_latest_us", start)
                start = time.perf_counter()
                _commit_mailbox_local(self.shared_mailbox_manager, nodes.to(device=values.device), values, timestamps.to(device=values.device))
                self._profile_add_us(f"shared_{self.kind}_finish_mailbox_commit_us", start)
        for handle in sync.handles:
            handle.shared_applied = True

    def _overlay_shared_state(self, owner_read):
        if self.shared_manager is None or int(owner_read.node_ids.numel()) == 0:
            return owner_read
        shared_nodes, shared_pos, shared_rows = _nodes_present_rows_in_manager(owner_read.node_ids, self.shared_manager)
        if int(shared_nodes.numel()) == 0:
            return owner_read
        shared = _state_read_by_rows(self.shared_manager, shared_nodes, shared_rows)
        owner_ts = owner_read.timestamps
        shared_ts = shared.timestamps
        if owner_ts is None or shared_ts is None:
            return owner_read
        owner_hot_ts = owner_ts.index_select(0, shared_pos.to(device=owner_ts.device))
        keep = shared_ts.to(device=owner_ts.device, dtype=owner_ts.dtype) > owner_hot_ts
        if not bool(keep.any().item()):
            return owner_read
        values = owner_read.values.clone()
        timestamps = owner_ts.clone()
        versions = owner_read.versions.clone()
        owner_keep_pos = shared_pos.to(device=values.device).index_select(0, keep.nonzero(as_tuple=True)[0].to(device=shared_pos.device))
        shared_keep_pos = keep.nonzero(as_tuple=True)[0]
        values.index_copy_(0, owner_keep_pos, shared.values.to(device=values.device, dtype=values.dtype).index_select(0, shared_keep_pos.to(device=shared.values.device)))
        timestamps.index_copy_(0, owner_keep_pos.to(device=timestamps.device), shared_ts.to(device=timestamps.device, dtype=timestamps.dtype).index_select(0, shared_keep_pos.to(device=shared_ts.device)))
        versions.index_copy_(
            0,
            owner_keep_pos.to(device=versions.device),
            torch.maximum(
                versions.index_select(0, owner_keep_pos.to(device=versions.device)),
                shared.versions.to(device=versions.device, dtype=versions.dtype).index_select(0, shared_keep_pos.to(device=shared.versions.device)),
            ),
        )
        from starrygl.store.state import StateRead

        return StateRead(node_ids=owner_read.node_ids, values=values, versions=versions, timestamps=timestamps, metadata=owner_read.metadata)

    def _materialize_bounded_stale(self, node_ids):
        from starrygl.store.state import StateRead

        nodes = node_ids.long()
        device = self.memory_manager.values.device
        out_values = self.memory_manager.values.new_zeros((int(nodes.numel()), *self.memory_manager.values.shape[1:]))
        out_versions = self.memory_manager.versions.new_zeros((int(nodes.numel()),))
        out_timestamps = None
        if self.memory_manager.timestamps is not None:
            out_timestamps = self.memory_manager.timestamps.new_zeros((int(nodes.numel()),))
        filled = torch.zeros(int(nodes.numel()), dtype=torch.bool, device=nodes.device)

        owner_rows = _present_rows(self.memory_manager, nodes)
        if owner_rows is not None:
            owner_pos = (owner_rows >= 0).nonzero(as_tuple=True)[0]
            if int(owner_pos.numel()):
                read = _state_read_by_rows(
                    self.memory_manager,
                    nodes.index_select(0, owner_pos).to(device=device),
                    owner_rows.index_select(0, owner_pos).to(device=device),
                )
                out_values.index_copy_(0, owner_pos.to(device=out_values.device), read.values)
                out_versions.index_copy_(0, owner_pos.to(device=out_versions.device), read.versions)
                if out_timestamps is not None and read.timestamps is not None:
                    out_timestamps.index_copy_(0, owner_pos.to(device=out_timestamps.device), read.timestamps)
                filled.index_fill_(0, owner_pos.to(device=filled.device), True)

        shared_rows = _present_rows(self.shared_manager, nodes) if self.shared_manager is not None else None
        if shared_rows is not None:
            shared_pos = ((shared_rows >= 0) & (~filled.to(device=shared_rows.device))).nonzero(as_tuple=True)[0]
            if int(shared_pos.numel()):
                read = _state_read_by_rows(
                    self.shared_manager,
                    nodes.index_select(0, shared_pos.to(device=nodes.device)).to(device=self.shared_manager.values.device),
                    shared_rows.index_select(0, shared_pos).to(device=self.shared_manager.values.device),
                )
                out_values.index_copy_(0, shared_pos.to(device=out_values.device), read.values.to(device=out_values.device, dtype=out_values.dtype))
                out_versions.index_copy_(0, shared_pos.to(device=out_versions.device), read.versions.to(device=out_versions.device, dtype=out_versions.dtype))
                if out_timestamps is not None and read.timestamps is not None:
                    out_timestamps.index_copy_(0, shared_pos.to(device=out_timestamps.device), read.timestamps.to(device=out_timestamps.device, dtype=out_timestamps.dtype))
                filled.index_fill_(0, shared_pos.to(device=filled.device), True)

        miss_pos = (~filled).nonzero(as_tuple=True)[0]
        if int(miss_pos.numel()):
            miss_nodes = nodes.index_select(0, miss_pos)
            submit = getattr(self.memory_manager, "submit_materialize_async", None)
            if callable(submit):
                try:
                    pending = submit(miss_nodes)
                except KeyError:
                    if self.stale_miss_fallback == "owner":
                        raise
                    pending = None
                if pending is None:
                    pass
                else:
                    self.pending_stale_refresh.append(
                        PendingStaleRefresh(
                            manager=self.memory_manager,
                            pending=pending,
                            target_manager=self.shared_manager,
                        )
                    )
                    if self.stale_miss_fallback == "owner":
                        read = self.memory_manager.finish_materialize_async(pending)
                        self.pending_stale_refresh.pop()
                        out_values.index_copy_(0, miss_pos.to(device=out_values.device), read.values.to(device=out_values.device, dtype=out_values.dtype))
                        out_versions.index_copy_(0, miss_pos.to(device=out_versions.device), read.versions.to(device=out_versions.device, dtype=out_versions.dtype))
                        if out_timestamps is not None and read.timestamps is not None:
                            out_timestamps.index_copy_(0, miss_pos.to(device=out_timestamps.device), read.timestamps.to(device=out_timestamps.device, dtype=out_timestamps.dtype))
            elif self.stale_miss_fallback == "owner":
                read = self.memory_manager.materialize(miss_nodes)
                out_values.index_copy_(0, miss_pos.to(device=out_values.device), read.values.to(device=out_values.device, dtype=out_values.dtype))
                out_versions.index_copy_(0, miss_pos.to(device=out_versions.device), read.versions.to(device=out_versions.device, dtype=out_versions.dtype))
                if out_timestamps is not None and read.timestamps is not None:
                    out_timestamps.index_copy_(0, miss_pos.to(device=out_timestamps.device), read.timestamps.to(device=out_timestamps.device, dtype=out_timestamps.dtype))

        self._profile_counters[f"bounded_stale_{self.kind}_read_rows"] = self._profile_counters.get(f"bounded_stale_{self.kind}_read_rows", 0) + int(nodes.numel())
        self._profile_counters[f"bounded_stale_{self.kind}_cache_rows"] = self._profile_counters.get(f"bounded_stale_{self.kind}_cache_rows", 0) + int(filled.sum().item())
        self._profile_counters[f"bounded_stale_{self.kind}_miss_rows"] = self._profile_counters.get(f"bounded_stale_{self.kind}_miss_rows", 0) + int(miss_pos.numel())
        return StateRead(node_ids=nodes, values=out_values, versions=out_versions, timestamps=out_timestamps)

    def materialize_mailbox(self, node_ids):
        if self.mailbox_manager is None:
            return None
        self.handle_owner_async()
        owner = self.mailbox_manager.materialize(node_ids) if hasattr(self.mailbox_manager, "materialize") else self.mailbox_manager.read(node_ids)
        return self._overlay_shared_mailbox(owner)

    def submit_materialize_mailbox_async(self, node_ids):
        if self.mailbox_manager is None:
            return None
        self.handle_owner_async()
        submit = getattr(self.mailbox_manager, "submit_materialize_async", None)
        pending = submit(node_ids) if callable(submit) else self.mailbox_manager.materialize(node_ids)
        return PendingRuntimeRead(manager=self.mailbox_manager, pending=pending, shared=True)

    def finish_materialize_mailbox_async(self, pending: PendingRuntimeRead | None):
        if pending is None:
            return None
        finish = getattr(pending.manager, "finish_materialize_async", None)
        read = finish(pending.pending) if callable(finish) else pending.pending
        return self._overlay_shared_mailbox(read) if pending.shared else read

    def materialize_local_with_mailbox_if_all_present(self, node_ids):
        if self.mailbox_manager is None:
            return None
        self.handle_owner_async()
        memory = self.memory_manager
        mailbox = self.mailbox_manager
        if not all(hasattr(manager, "row_map") and hasattr(manager, "read") for manager in (memory, mailbox)):
            return None
        if memory.row_map is None or mailbox.row_map is None:
            return None
        nodes = node_ids.long()
        device = getattr(memory, "values").device
        query = nodes.to(device=device, non_blocking=True)
        if bool(getattr(memory, "row_map_is_identity", False)):
            memory_row_map = None
            memory_rows = query
        else:
            memory_row_map = memory._row_map_on(query.device)
            memory_rows = memory_row_map.index_select(0, query)
        if bool(getattr(mailbox, "row_map_is_identity", False)):
            mailbox_rows = query
        else:
            mailbox_row_map = mailbox._row_map_on(query.device)
            if (
                memory_row_map is not None
                and memory_row_map.device == mailbox_row_map.device
                and memory_row_map.shape == mailbox_row_map.shape
                and memory_row_map.data_ptr() == mailbox_row_map.data_ptr()
            ):
                mailbox_rows = memory_rows
            else:
                mailbox_rows = mailbox_row_map.index_select(0, query)
        full_local = bool(getattr(memory, "row_map_all_present", False)) and bool(getattr(mailbox, "row_map_all_present", False))
        local_missing = False if full_local else bool(torch.any((memory_rows < 0) | (mailbox_rows < 0)).item())
        if _distributed() and not full_local:
            flag = torch.tensor(
                [1 if local_missing else 0],
                dtype=torch.int32,
                device=(
                    torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device())))
                    if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl"
                    else torch.device("cpu")
                ),
            )
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if bool(int(flag.item())):
                return None
        elif local_missing:
            return None
        key = f"state_mailbox_{self.kind}_combined_local_reads"
        self._profile_counters[key] = self._profile_counters.get(key, 0) + 1
        owner_memory = _state_read_by_rows(memory, query, memory_rows)
        owner_mailbox = _mailbox_read_by_rows(mailbox, query, mailbox_rows)
        return self._overlay_shared_state(owner_memory), self._overlay_shared_mailbox(owner_mailbox)

    def _submit_materialize_with_mailbox_distributed(self, nodes: Tensor, **kwargs: Any) -> PendingMemoryMailboxRead:
        from starrygl.executor.runtime.comm import CommScheduler, Route
        from starrygl.store.mailbox import MailboxRead
        from starrygl.store.state import StateRead
        from starrygl.utils.route import dist_part

        node_access = kwargs.pop("node_access", None)
        memory = self.memory_manager
        mailbox = self.mailbox_manager
        assert mailbox is not None
        device = memory.values.device
        nodes = nodes.long()
        query = nodes.to(device=device, non_blocking=True)
        memory_rows = _present_rows(memory, query)
        mailbox_rows = _present_rows(mailbox, query)
        if memory_rows is None or mailbox_rows is None:
            raise RuntimeError("combined memory/mailbox hydrate requires row maps")
        present = (memory_rows >= 0) & (mailbox_rows >= 0)
        full_local = bool(torch.all(present).item()) if int(present.numel()) else True
        remote_needed = _remote_epoch_needed(not full_local)
        if full_local and not remote_needed:
            return PendingMemoryMailboxRead(
                node_ids=nodes,
                ready_memory=self._overlay_shared_state(_state_read_by_rows(memory, query, memory_rows)),
                ready_mailbox=self._overlay_shared_mailbox(_mailbox_read_by_rows(mailbox, query, mailbox_rows)),
                out_memory_values=None,
                out_memory_versions=None,
                out_memory_timestamps=None,
                out_mailbox_values=None,
                out_mailbox_versions=None,
                out_mailbox_timestamps=None,
                missing_pos=None,
                order=nodes.new_empty((0,)),
                recv_memory_values=None,
                recv_memory_versions=None,
                recv_memory_timestamps=None,
                recv_mailbox_values=None,
                recv_mailbox_versions=None,
                recv_mailbox_timestamps=None,
                scheduler=None,
            )

        out_memory_values = memory.values.new_empty((int(nodes.numel()), *memory.values.shape[1:]))
        out_memory_versions = memory.versions.new_empty((int(nodes.numel()),))
        out_memory_timestamps = None if memory.timestamps is None else memory.timestamps.new_empty((int(nodes.numel()),))
        out_mailbox_values = mailbox.values.new_empty((int(nodes.numel()), *mailbox.values.shape[1:]))
        out_mailbox_versions = mailbox.versions.new_empty((int(nodes.numel()),))
        out_mailbox_timestamps = mailbox.timestamps.new_empty((int(nodes.numel()), *mailbox.timestamps.shape[1:]))
        if bool(present.any().item()):
            local_pos = present.nonzero(as_tuple=True)[0]
            local_memory = _state_read_by_rows(memory, query.index_select(0, local_pos), memory_rows.index_select(0, local_pos))
            local_mailbox = _mailbox_read_by_rows(mailbox, query.index_select(0, local_pos), mailbox_rows.index_select(0, local_pos))
            out_memory_values.index_copy_(0, local_pos.to(device=out_memory_values.device), local_memory.values)
            out_memory_versions.index_copy_(0, local_pos.to(device=out_memory_versions.device), local_memory.versions)
            if out_memory_timestamps is not None and local_memory.timestamps is not None:
                out_memory_timestamps.index_copy_(0, local_pos.to(device=out_memory_timestamps.device), local_memory.timestamps)
            out_mailbox_values.index_copy_(0, local_pos.to(device=out_mailbox_values.device), local_mailbox.values)
            out_mailbox_versions.index_copy_(0, local_pos.to(device=out_mailbox_versions.device), local_mailbox.versions)
            out_mailbox_timestamps.index_copy_(0, local_pos.to(device=out_mailbox_timestamps.device), local_mailbox.timestamps)

        missing_pos = (~present).nonzero(as_tuple=True)[0]
        missing_nodes = query.index_select(0, missing_pos) if int(missing_pos.numel()) else query.new_empty((0,))
        remote_inverse = None
        remote_query = missing_nodes
        if int(missing_nodes.numel()) > 1:
            remote_query, remote_inverse = torch.unique(missing_nodes.long(), sorted=True, return_inverse=True)
        if node_access is not None:
            scheduler = node_access.scheduler
            order = node_access.order.to(device=device).long()
            send_counts = node_access.send_counts.long().cpu()
            recv_counts = node_access.recv_counts.long().cpu()
            recv_nodes = node_access.recv_nodes
            self._profile_counters[f"state_mailbox_{self.kind}_node_access_request_reused"] = (
                self._profile_counters.get(f"state_mailbox_{self.kind}_node_access_request_reused", 0) + 1
            )
        else:
            world_size = int(dist.get_world_size())
            scheduler = self.comm if self.comm is not None else CommScheduler()
            owner = (
                dist_part(memory._node_dist_index_on(remote_query.device).index_select(0, remote_query)).to(device=device)
                if int(remote_query.numel())
                else remote_query.new_empty((0,))
            )
            order = torch.argsort(owner, stable=True) if int(remote_query.numel()) else torch.empty(0, dtype=torch.long, device=device)
            send_owner = owner.index_select(0, order) if int(remote_query.numel()) else owner
            send_counts = torch.bincount(send_owner.long(), minlength=world_size).to(dtype=torch.long).cpu()
            recv_counts = _all_to_all_counts(send_counts)
            request_route = Route(
                send_sizes=tuple(int(v) for v in send_counts.tolist()),
                recv_sizes=tuple(int(v) for v in recv_counts.tolist()),
                send_index=order,
            )
            recv_nodes = scheduler.finish_push(
                scheduler.launch_push(request_route, remote_query.long(), name=f"state_mailbox_request:{self.kind}:nodes")
            )
        if int(recv_nodes.numel()):
            response_memory = memory.read(recv_nodes.to(device=memory.values.device), **kwargs)
            response_mailbox = mailbox.read(recv_nodes.to(device=mailbox.values.device))
        else:
            response_memory = StateRead(
                node_ids=recv_nodes,
                values=memory.values.new_empty((0, *memory.values.shape[1:])),
                versions=memory.versions.new_empty((0,)),
                timestamps=None if memory.timestamps is None else memory.timestamps.new_empty((0,)),
            )
            response_mailbox = MailboxRead(
                node_ids=recv_nodes,
                values=mailbox.values.new_empty((0, *mailbox.values.shape[1:])),
                versions=mailbox.versions.new_empty((0,)),
                timestamps=mailbox.timestamps.new_empty((0, *mailbox.timestamps.shape[1:])),
            )
        response_route = Route(
            send_sizes=tuple(int(v) for v in recv_counts.tolist()),
            recv_sizes=tuple(int(v) for v in send_counts.tolist()),
            send_index=None,
        )
        recv_memory_values = scheduler.launch_push(response_route, response_memory.values.detach().contiguous(), name=f"state_mailbox_response:{self.kind}:memory_values")
        recv_memory_versions = scheduler.launch_push(response_route, response_memory.versions.detach().contiguous(), name=f"state_mailbox_response:{self.kind}:memory_versions")
        recv_memory_timestamps = None
        if memory.timestamps is not None:
            send_ts = response_memory.timestamps.detach().contiguous() if response_memory.timestamps is not None else memory.timestamps.new_empty((0,))
            recv_memory_timestamps = scheduler.launch_push(response_route, send_ts, name=f"state_mailbox_response:{self.kind}:memory_timestamps")
        recv_mailbox_values = scheduler.launch_push(response_route, response_mailbox.values.detach().contiguous(), name=f"state_mailbox_response:{self.kind}:mailbox_values")
        recv_mailbox_versions = scheduler.launch_push(response_route, response_mailbox.versions.detach().contiguous(), name=f"state_mailbox_response:{self.kind}:mailbox_versions")
        recv_mailbox_timestamps = scheduler.launch_push(response_route, response_mailbox.timestamps.detach().contiguous(), name=f"state_mailbox_response:{self.kind}:mailbox_timestamps")

        key = f"state_mailbox_{self.kind}_combined_remote_calls"
        self._profile_counters[key] = self._profile_counters.get(key, 0) + 1
        self._profile_counters[f"{key}_requested_nodes"] = self._profile_counters.get(f"{key}_requested_nodes", 0) + int(missing_nodes.numel())
        self._profile_counters[f"{key}_unique_requested_nodes"] = self._profile_counters.get(f"{key}_unique_requested_nodes", 0) + int(remote_query.numel())
        return PendingMemoryMailboxRead(
            node_ids=nodes.to(device=memory.values.device),
            ready_memory=None,
            ready_mailbox=None,
            out_memory_values=out_memory_values,
            out_memory_versions=out_memory_versions,
            out_memory_timestamps=out_memory_timestamps,
            out_mailbox_values=out_mailbox_values,
            out_mailbox_versions=out_mailbox_versions,
            out_mailbox_timestamps=out_mailbox_timestamps,
            missing_pos=missing_pos.long(),
            order=order.long(),
            recv_memory_values=recv_memory_values,
            recv_memory_versions=recv_memory_versions,
            recv_memory_timestamps=recv_memory_timestamps,
            recv_mailbox_values=recv_mailbox_values,
            recv_mailbox_versions=recv_mailbox_versions,
            recv_mailbox_timestamps=recv_mailbox_timestamps,
            scheduler=scheduler,
            remote_inverse=remote_inverse,
        )

    def _submit_epoch_stale_materialize_with_mailbox(self, nodes: Tensor, **kwargs: Any) -> PendingMemoryMailboxRead:
        from starrygl.store.mailbox import MailboxRead
        from starrygl.store.state import StateRead

        memory = self.memory_manager
        mailbox = self.mailbox_manager
        assert mailbox is not None
        query = nodes.long().to(device=memory.values.device, non_blocking=True)
        memory_rows = _present_rows(memory, query)
        mailbox_rows = _present_rows(mailbox, query)
        if memory_rows is None or mailbox_rows is None:
            return self._submit_materialize_with_mailbox_distributed(nodes, **kwargs)

        out_memory_values = memory.values.new_zeros((int(query.numel()), *memory.values.shape[1:]))
        out_memory_versions = memory.versions.new_zeros((int(query.numel()),))
        out_memory_timestamps = None if memory.timestamps is None else memory.timestamps.new_zeros((int(query.numel()),))
        out_mailbox_values = mailbox.values.new_zeros((int(query.numel()), *mailbox.values.shape[1:]))
        out_mailbox_versions = mailbox.versions.new_zeros((int(query.numel()),))
        out_mailbox_timestamps = mailbox.timestamps.new_zeros((int(query.numel()), *mailbox.timestamps.shape[1:]))

        filled = torch.zeros(int(query.numel()), dtype=torch.bool, device=query.device)
        present = (memory_rows >= 0) & (mailbox_rows >= 0)
        if bool(present.any().item()):
            local_pos = present.nonzero(as_tuple=True)[0]
            local_memory = _state_read_by_rows(memory, query.index_select(0, local_pos), memory_rows.index_select(0, local_pos))
            local_mailbox = _mailbox_read_by_rows(mailbox, query.index_select(0, local_pos), mailbox_rows.index_select(0, local_pos))
            out_memory_values.index_copy_(0, local_pos.to(device=out_memory_values.device), local_memory.values)
            out_memory_versions.index_copy_(0, local_pos.to(device=out_memory_versions.device), local_memory.versions)
            if out_memory_timestamps is not None and local_memory.timestamps is not None:
                out_memory_timestamps.index_copy_(0, local_pos.to(device=out_memory_timestamps.device), local_memory.timestamps)
            out_mailbox_values.index_copy_(0, local_pos.to(device=out_mailbox_values.device), local_mailbox.values)
            out_mailbox_versions.index_copy_(0, local_pos.to(device=out_mailbox_versions.device), local_mailbox.versions)
            out_mailbox_timestamps.index_copy_(0, local_pos.to(device=out_mailbox_timestamps.device), local_mailbox.timestamps)
            filled.index_fill_(0, local_pos, True)

        cache_hits = self._fill_from_epoch_cache(
            query,
            filled,
            out_memory_values,
            out_memory_versions,
            out_memory_timestamps,
            out_mailbox_values,
            out_mailbox_versions,
            out_mailbox_timestamps,
        )
        missing_pos = (~filled).nonzero(as_tuple=True)[0]
        refresh_pos = (~present).nonzero(as_tuple=True)[0]
        refresh_nodes = query.index_select(0, refresh_pos) if int(refresh_pos.numel()) else query.new_empty((0,))
        if self.stale_miss_fallback == "owner" and (_distributed() or int(refresh_nodes.numel()) > 0):
            # Every rank must enter the same refresh communication epoch. Ranks
            # without misses send an empty request but still serve remote owner
            # requests from other ranks.
            self.pending_epoch_refresh.append(self._submit_materialize_with_mailbox_distributed(refresh_nodes, **kwargs))

        self._profile_counters[f"epoch_stale_{self.kind}_read_rows"] = self._profile_counters.get(f"epoch_stale_{self.kind}_read_rows", 0) + int(query.numel())
        self._profile_counters[f"epoch_stale_{self.kind}_local_rows"] = self._profile_counters.get(f"epoch_stale_{self.kind}_local_rows", 0) + int(present.sum().item())
        self._profile_counters[f"epoch_stale_{self.kind}_cache_rows"] = self._profile_counters.get(f"epoch_stale_{self.kind}_cache_rows", 0) + int(cache_hits)
        self._profile_counters[f"epoch_stale_{self.kind}_zero_rows"] = self._profile_counters.get(f"epoch_stale_{self.kind}_zero_rows", 0) + int(missing_pos.numel())
        self._profile_counters[f"epoch_stale_{self.kind}_refresh_calls"] = self._profile_counters.get(f"epoch_stale_{self.kind}_refresh_calls", 0) + (1 if int(refresh_pos.numel()) else 0)
        self._profile_counters[f"epoch_stale_{self.kind}_refresh_rows"] = self._profile_counters.get(f"epoch_stale_{self.kind}_refresh_rows", 0) + int(refresh_pos.numel())

        memory_read = StateRead(
            node_ids=query,
            values=out_memory_values,
            versions=out_memory_versions,
            timestamps=out_memory_timestamps,
        )
        mailbox_read = MailboxRead(
            node_ids=query,
            values=out_mailbox_values,
            versions=out_mailbox_versions,
            timestamps=out_mailbox_timestamps,
        )
        return PendingMemoryMailboxRead(
            node_ids=query,
            ready_memory=self._overlay_shared_state(memory_read),
            ready_mailbox=self._overlay_shared_mailbox(mailbox_read),
            out_memory_values=None,
            out_memory_versions=None,
            out_memory_timestamps=None,
            out_mailbox_values=None,
            out_mailbox_versions=None,
            out_mailbox_timestamps=None,
            missing_pos=None,
            order=query.new_empty((0,)),
            recv_memory_values=None,
            recv_memory_versions=None,
            recv_memory_timestamps=None,
            recv_mailbox_values=None,
            recv_mailbox_versions=None,
            recv_mailbox_timestamps=None,
            scheduler=None,
        )

    def _fill_from_epoch_cache(
        self,
        query: Tensor,
        filled: Tensor,
        out_memory_values: Tensor,
        out_memory_versions: Tensor,
        out_memory_timestamps: Tensor | None,
        out_mailbox_values: Tensor,
        out_mailbox_versions: Tensor,
        out_mailbox_timestamps: Tensor,
    ) -> int:
        cache = self.epoch_cache
        if cache is None or int(cache.node_ids.numel()) == 0 or int(query.numel()) == 0:
            return 0
        pos = (~filled).nonzero(as_tuple=True)[0]
        if int(pos.numel()) == 0:
            return 0
        nodes = query.index_select(0, pos)
        rows = torch.searchsorted(cache.node_ids.to(device=nodes.device), nodes)
        valid = rows < int(cache.node_ids.numel())
        if bool(valid.any().item()):
            valid_pos = valid.nonzero(as_tuple=True)[0]
            rows_valid = rows.index_select(0, valid_pos)
            valid = cache.node_ids.to(device=nodes.device).index_select(0, rows_valid) == nodes.index_select(0, valid_pos)
            valid_pos = valid_pos.index_select(0, valid.nonzero(as_tuple=True)[0])
            rows_valid = rows.index_select(0, valid_pos)
        else:
            return 0
        if int(valid_pos.numel()) == 0:
            return 0
        target_pos = pos.index_select(0, valid_pos).to(device=out_memory_values.device)
        out_memory_values.index_copy_(0, target_pos, cache.memory_values.index_select(0, rows_valid.to(device=cache.memory_values.device)).to(device=out_memory_values.device, dtype=out_memory_values.dtype))
        out_memory_versions.index_copy_(0, target_pos.to(device=out_memory_versions.device), cache.memory_versions.index_select(0, rows_valid.to(device=cache.memory_versions.device)).to(device=out_memory_versions.device, dtype=out_memory_versions.dtype))
        if out_memory_timestamps is not None and cache.memory_timestamps is not None:
            out_memory_timestamps.index_copy_(0, target_pos.to(device=out_memory_timestamps.device), cache.memory_timestamps.index_select(0, rows_valid.to(device=cache.memory_timestamps.device)).to(device=out_memory_timestamps.device, dtype=out_memory_timestamps.dtype))
        if cache.mailbox_values is not None:
            out_mailbox_values.index_copy_(0, target_pos.to(device=out_mailbox_values.device), cache.mailbox_values.index_select(0, rows_valid.to(device=cache.mailbox_values.device)).to(device=out_mailbox_values.device, dtype=out_mailbox_values.dtype))
        if cache.mailbox_versions is not None:
            out_mailbox_versions.index_copy_(0, target_pos.to(device=out_mailbox_versions.device), cache.mailbox_versions.index_select(0, rows_valid.to(device=cache.mailbox_versions.device)).to(device=out_mailbox_versions.device, dtype=out_mailbox_versions.dtype))
        if cache.mailbox_timestamps is not None:
            out_mailbox_timestamps.index_copy_(0, target_pos.to(device=out_mailbox_timestamps.device), cache.mailbox_timestamps.index_select(0, rows_valid.to(device=cache.mailbox_timestamps.device)).to(device=out_mailbox_timestamps.device, dtype=out_mailbox_timestamps.dtype))
        filled.index_fill_(0, pos.index_select(0, valid_pos), True)
        return int(valid_pos.numel())

    def profile_counters(self) -> dict[str, int]:
        return dict(self._profile_counters)

    def _profile_add_us(self, key: str, start: float) -> None:
        if not self._profile_shared:
            return
        us = int((time.perf_counter() - start) * 1_000_000)
        self._profile_counters[key] = self._profile_counters.get(key, 0) + us

    def _overlay_shared_mailbox(self, owner):
        if owner is None:
            return None
        if self.shared_mailbox_manager is None or int(owner.node_ids.numel()) == 0:
            return owner
        shared_nodes, shared_pos, shared_rows = _nodes_present_rows_in_manager(owner.node_ids, self.shared_mailbox_manager)
        if int(shared_nodes.numel()) == 0:
            return owner
        shared = _mailbox_read_by_rows(self.shared_mailbox_manager, shared_nodes, shared_rows)
        owner_max = owner.timestamps.amax(dim=1)
        shared_max = shared.timestamps.amax(dim=1)
        owner_hot_max = owner_max.index_select(0, shared_pos.to(device=owner_max.device))
        keep = shared_max.to(device=owner_max.device, dtype=owner_max.dtype) > owner_hot_max
        if not bool(keep.any().item()):
            return owner
        values = owner.values.clone()
        timestamps = owner.timestamps.clone()
        versions = owner.versions.clone()
        owner_keep_pos = shared_pos.to(device=values.device).index_select(0, keep.nonzero(as_tuple=True)[0].to(device=shared_pos.device))
        shared_keep_pos = keep.nonzero(as_tuple=True)[0]
        values.index_copy_(0, owner_keep_pos, shared.values.to(device=values.device, dtype=values.dtype).index_select(0, shared_keep_pos.to(device=shared.values.device)))
        timestamps.index_copy_(0, owner_keep_pos.to(device=timestamps.device), shared.timestamps.to(device=timestamps.device, dtype=timestamps.dtype).index_select(0, shared_keep_pos.to(device=shared.timestamps.device)))
        versions.index_copy_(
            0,
            owner_keep_pos.to(device=versions.device),
            torch.maximum(
                versions.index_select(0, owner_keep_pos.to(device=versions.device)),
                shared.versions.to(device=versions.device, dtype=versions.dtype).index_select(0, shared_keep_pos.to(device=shared.versions.device)),
            ),
        )
        from starrygl.store.mailbox import MailboxRead

        return MailboxRead(node_ids=owner.node_ids, values=values, versions=versions, timestamps=timestamps, metadata=owner.metadata)

    def _shared_delta(self, delta: StateDelta) -> StateDelta | None:
        node_ids = delta.metadata.get("memory_filter_node_ids")
        rows = delta.metadata.get("memory_filter_rows")
        change = delta.metadata.get("memory_filter_change")
        if node_ids is None or rows is None:
            if self.shared_manager is not None:
                node_ids, pos, rows = _nodes_present_rows_in_manager(delta.node_ids.detach().long(), self.shared_manager)
                values = delta.values.detach().index_select(0, pos.to(device=delta.values.device))
                timestamps = (
                    None
                    if delta.timestamps is None
                    else delta.timestamps.detach().index_select(0, pos.to(device=delta.timestamps.device))
                )
                if self.change_filter is not None and int(node_ids.numel()):
                    keep = self.change_filter.allow(rows.detach().long(), values=values)
                    self.change_filter.update(rows.detach().long(), values=values, keep=keep)
                    if self.use_shared_filter:
                        keep_pos = keep.nonzero(as_tuple=True)[0]
                        node_ids = node_ids.index_select(0, keep_pos.to(device=node_ids.device))
                        rows = rows.index_select(0, keep_pos.to(device=rows.device))
                        values = values.index_select(0, keep_pos.to(device=values.device))
                        if timestamps is not None:
                            timestamps = timestamps.index_select(0, keep_pos.to(device=timestamps.device))
                return StateDelta(
                    kind=delta.kind,
                    node_ids=node_ids.to(device=values.device),
                    values=values,
                    timestamps=None if timestamps is None else timestamps.to(device=values.device),
                    metadata={
                        "shared_rows": rows.detach().long(),
                        "shared_allowed_node_ids": node_ids.detach().long(),
                    },
                )
            return StateDelta(
                kind=delta.kind,
                node_ids=delta.node_ids.detach(),
                values=delta.values.detach(),
                timestamps=None if delta.timestamps is None else delta.timestamps.detach(),
                metadata={**delta.metadata, "shared_allowed_node_ids": delta.node_ids.detach().long()},
            )
        node_ids = node_ids.detach().long()
        rows = rows.detach().long()
        values = delta.metadata.get("memory_filter_values")
        if values is None:
            values = _select_by_node_ids(delta.node_ids.detach().long(), delta.values.detach(), node_ids)
        else:
            values = values.detach()
        timestamps = delta.metadata.get("memory_filter_timestamps")
        if timestamps is None and delta.timestamps is not None:
            timestamps = _select_by_node_ids(delta.node_ids.detach().long(), delta.timestamps.detach(), node_ids)
        elif timestamps is not None:
            timestamps = timestamps.detach()
        if self.change_filter is not None:
            if values is not None and getattr(self.change_filter, "min_cosine_distance", None) is not None:
                keep = self.change_filter.allow(rows, values=values)
                self.change_filter.update(rows, values=values, keep=keep)
            elif change is not None:
                change = change.detach()
                keep = self.change_filter.allow(rows, change)
                self.change_filter.update(rows, change)
            else:
                keep = None
            if keep is not None and self.use_shared_filter:
                keep_pos = keep.nonzero(as_tuple=True)[0]
                node_ids = node_ids[keep]
                rows = rows[keep]
                values = values.index_select(0, keep_pos.to(device=values.device))
                if timestamps is not None:
                    timestamps = timestamps.index_select(0, keep_pos.to(device=timestamps.device))
        if int(node_ids.numel()) == 0:
            values = values.new_empty((0, *values.shape[1:]))
            timestamps = None if timestamps is None else timestamps.new_empty((0,))
        return StateDelta(
            kind=delta.kind,
            node_ids=node_ids.to(device=values.device),
            values=values,
            timestamps=None if timestamps is None else timestamps.to(device=values.device),
            metadata={"shared_rows": rows, "shared_allowed_node_ids": node_ids.detach().long()},
        )

    def _shared_mailbox_delta(self, delta: StateDelta, *, allowed_node_ids: Tensor | None = None) -> StateDelta | None:
        if self.shared_mailbox_manager is None:
            return None
        messages = delta.metadata.get("mailbox_messages")
        timestamps = delta.metadata.get("mailbox_timestamps")
        nodes = delta.metadata.get("mailbox_nodes")
        if messages is None or timestamps is None or nodes is None:
            return None
        nodes = nodes.detach().long()
        messages = messages.detach()
        timestamps = timestamps.detach()
        if allowed_node_ids is not None:
            pos = _mailbox_allowed_positions(
                nodes,
                allowed_node_ids.detach().long(),
                self.shared_mailbox_manager,
            )
            nodes = nodes.index_select(0, pos.to(device=nodes.device))
            messages = messages.index_select(0, pos.to(device=messages.device))
            timestamps = timestamps.index_select(0, pos.to(device=timestamps.device))
        return StateDelta(
            kind="mailbox",
            node_ids=nodes,
            values=messages,
            timestamps=timestamps,
            metadata={
                "mailbox_nodes": nodes,
                "mailbox_messages": messages,
                "mailbox_timestamps": timestamps,
            },
        )


def _mailbox_allowed_positions(nodes: Tensor, allowed_node_ids: Tensor, manager: Any) -> Tensor:
    if int(nodes.numel()) == 0 or int(allowed_node_ids.numel()) == 0:
        return torch.empty(0, dtype=torch.long, device=nodes.device)
    row_map = getattr(manager, "row_map", None)
    if row_map is not None:
        row_map_on = getattr(manager, "_row_map_on", None)
        mapped = row_map_on(nodes.device) if callable(row_map_on) else row_map.to(device=nodes.device)
        node_rows = mapped.index_select(0, nodes.long())
        allowed_rows = mapped.index_select(0, allowed_node_ids.to(device=nodes.device).long())
        allowed_rows = allowed_rows[allowed_rows >= 0]
        valid = node_rows >= 0
        if int(allowed_rows.numel()) == 0:
            return torch.empty(0, dtype=torch.long, device=nodes.device)
        keep_rows = torch.zeros(int(getattr(manager, "values").shape[0]), dtype=torch.bool, device=nodes.device)
        keep_rows.index_fill_(0, allowed_rows.long(), True)
        return (valid & keep_rows.index_select(0, node_rows.clamp_min(0).long())).nonzero(as_tuple=True)[0]
    allowed_node_ids = allowed_node_ids.to(device=nodes.device)
    sorted_allowed, _ = torch.sort(allowed_node_ids)
    lookup = torch.searchsorted(sorted_allowed, nodes)
    valid = lookup < int(sorted_allowed.numel())
    safe_lookup = lookup.clamp_max(max(int(sorted_allowed.numel()) - 1, 0))
    return (valid & (sorted_allowed.index_select(0, safe_lookup) == nodes)).nonzero(as_tuple=True)[0]


def _state_read_by_rows(manager: Any, node_ids: Tensor, rows: Tensor):
    from starrygl.store.state import StateRead

    rows = rows.to(device=manager.values.device)
    return StateRead(
        node_ids=node_ids.long(),
        values=manager.values.index_select(0, rows),
        versions=manager.versions.index_select(0, rows),
        timestamps=None if manager.timestamps is None else manager.timestamps.index_select(0, rows),
    )


def _state_payload_for_manager(delta: StateDelta | None, manager: Any) -> tuple[Tensor, Tensor, Tensor]:
    device = manager.values.device
    nodes = torch.empty(0, dtype=torch.long, device=device) if delta is None else delta.node_ids.to(device=device).long()
    values = (
        manager.values.new_empty((0, *manager.values.shape[1:]))
        if delta is None
        else delta.values.to(device=device, dtype=manager.values.dtype)
    )
    timestamps = (
        manager.timestamps.new_empty((0,))
        if delta is None or delta.timestamps is None
        else delta.timestamps.to(device=manager.timestamps.device, dtype=manager.timestamps.dtype)
    )
    return nodes, values, timestamps


def _mailbox_payload_for_manager(delta: StateDelta | None, manager: Any) -> tuple[Tensor, Tensor, Tensor]:
    device = manager.values.device
    nodes = torch.empty(0, dtype=torch.long, device=device) if delta is None else delta.node_ids.to(device=device).long()
    values = (
        manager.values.new_empty((0, int(manager.values.shape[-1])))
        if delta is None
        else delta.values.to(device=device, dtype=manager.values.dtype).reshape(int(delta.node_ids.numel()), -1)
    )
    timestamps = (
        manager.timestamps.new_empty((0,))
        if delta is None or delta.timestamps is None
        else delta.timestamps.to(device=manager.timestamps.device, dtype=manager.timestamps.dtype).reshape(-1)
    )
    return nodes, values, timestamps


def _packed_shared_union_payload(
    memory_delta: StateDelta,
    memory_manager: Any,
    mailbox_delta: StateDelta,
    mailbox_manager: Any,
) -> tuple[Tensor, Tensor, int, int, int]:
    memory_nodes, memory_values, memory_ts = _state_payload_for_manager(memory_delta, memory_manager)
    mailbox_nodes, mailbox_values, mailbox_ts = _mailbox_payload_for_manager(mailbox_delta, mailbox_manager)
    device = memory_manager.values.device
    nodes = torch.unique(torch.cat((memory_nodes.to(device=device), mailbox_nodes.to(device=device)), dim=0), sorted=True)
    memory_flat = memory_values.reshape(int(memory_nodes.numel()), -1)
    mailbox_flat = mailbox_values.reshape(int(mailbox_nodes.numel()), -1).to(device=device, dtype=memory_flat.dtype)
    memory_ts_flat = memory_ts.reshape(int(memory_nodes.numel()), 1).to(device=device, dtype=memory_flat.dtype)
    mailbox_ts_flat = mailbox_ts.reshape(int(mailbox_nodes.numel()), -1).to(device=device, dtype=memory_flat.dtype)

    memory_mask, aligned_memory, aligned_memory_ts = _align_shared_payload(
        nodes,
        memory_nodes.to(device=device),
        memory_flat.to(device=device),
        memory_ts_flat,
    )
    mailbox_mask, aligned_mailbox, aligned_mailbox_ts = _align_shared_payload(
        nodes,
        mailbox_nodes.to(device=device),
        mailbox_flat,
        mailbox_ts_flat,
    )
    memory_mask = memory_mask.to(dtype=memory_flat.dtype).reshape(-1, 1)
    mailbox_mask = mailbox_mask.to(dtype=memory_flat.dtype).reshape(-1, 1)
    packed = torch.cat(
        (
            memory_mask,
            aligned_memory,
            aligned_memory_ts,
            mailbox_mask,
            aligned_mailbox.to(dtype=memory_flat.dtype),
            aligned_mailbox_ts.to(dtype=memory_flat.dtype),
        ),
        dim=1,
    )
    return nodes.long(), packed.contiguous(), int(memory_flat.shape[1]), int(mailbox_flat.shape[1]), int(mailbox_ts_flat.shape[1])


def _align_shared_payload(
    target_nodes: Tensor,
    payload_nodes: Tensor,
    values: Tensor,
    timestamps: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    if int(target_nodes.numel()) == 0:
        return (
            torch.empty(0, dtype=torch.bool, device=target_nodes.device),
            values.new_empty((0, *values.shape[1:])),
            timestamps.new_empty((0, *timestamps.shape[1:])),
        )
    out_values = values.new_zeros((int(target_nodes.numel()), *values.shape[1:]))
    out_ts = timestamps.new_zeros((int(target_nodes.numel()), *timestamps.shape[1:]))
    if int(payload_nodes.numel()) == 0:
        return torch.zeros(int(target_nodes.numel()), dtype=torch.bool, device=target_nodes.device), out_values, out_ts
    lookup = torch.searchsorted(target_nodes, payload_nodes.to(device=target_nodes.device))
    valid = lookup < int(target_nodes.numel())
    if bool(valid.any().item()):
        pos = valid.nonzero(as_tuple=True)[0]
        target_pos = lookup.index_select(0, pos).long()
        out_values.index_copy_(0, target_pos.to(device=out_values.device), values.index_select(0, pos.to(device=values.device)))
        out_ts.index_copy_(0, target_pos.to(device=out_ts.device), timestamps.index_select(0, pos.to(device=timestamps.device)))
        mask = torch.zeros(int(target_nodes.numel()), dtype=torch.bool, device=target_nodes.device)
        mask.index_fill_(0, target_pos.to(device=mask.device), True)
        return mask, out_values, out_ts
    return torch.zeros(int(target_nodes.numel()), dtype=torch.bool, device=target_nodes.device), out_values, out_ts


def _commit_state_local(manager: Any, delta: StateDelta) -> None:
    commit_local = getattr(manager, "_commit_local", None)
    if callable(commit_local):
        commit_local(delta)
    else:
        manager.commit(delta)


def _commit_mailbox_local(manager: Any, nodes: Tensor, messages: Tensor, timestamps: Tensor) -> None:
    append = getattr(manager, "append", None)
    if callable(append):
        append(nodes.long(), messages, timestamps)
        return
    manager.commit(
        StateDelta(
            kind="mailbox",
            node_ids=nodes.long(),
            values=messages,
            timestamps=timestamps,
            metadata={
                "mailbox_nodes": nodes.long(),
                "mailbox_messages": messages,
                "mailbox_timestamps": timestamps,
            },
        )
    )


def _mailbox_read_by_rows(manager: Any, node_ids: Tensor, rows: Tensor):
    from starrygl.store.mailbox import MailboxRead

    rows = rows.to(device=manager.values.device)
    versions = manager.versions.index_select(0, rows)
    return MailboxRead(
        node_ids=node_ids.long(),
        values=manager.values.index_select(0, rows),
        versions=versions.amax(dim=1),
        timestamps=manager.timestamps.index_select(0, rows),
    )


def _restore_sorted_payload(payload: Tensor, order: Tensor) -> Tensor:
    if int(order.numel()) == 0:
        return payload
    restored = payload.new_empty(payload.shape)
    restored.index_copy_(0, order.to(device=payload.device).long(), payload)
    return restored


def _deduplicate_epoch_cache(cache: _EpochMemoryMailboxCache) -> _EpochMemoryMailboxCache:
    if int(cache.node_ids.numel()) <= 1:
        return cache
    order = torch.argsort(cache.node_ids, stable=True)
    nodes = cache.node_ids.index_select(0, order)
    keep = torch.ones(int(nodes.numel()), dtype=torch.bool, device=nodes.device)
    keep[:-1] = nodes[:-1] != nodes[1:]
    keep_idx = keep.nonzero(as_tuple=True)[0]
    index = order.index_select(0, keep_idx)
    nodes = nodes.index_select(0, keep_idx)

    def select(value: Tensor | None) -> Tensor | None:
        if value is None:
            return None
        return value.index_select(0, index.to(device=value.device))

    return _EpochMemoryMailboxCache(
        node_ids=nodes,
        memory_values=select(cache.memory_values),
        memory_versions=select(cache.memory_versions),
        memory_timestamps=select(cache.memory_timestamps),
        mailbox_values=select(cache.mailbox_values),
        mailbox_versions=select(cache.mailbox_versions),
        mailbox_timestamps=select(cache.mailbox_timestamps),
    )


def _remote_epoch_needed(local_needed: bool) -> bool:
    if not _distributed():
        return bool(local_needed)
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device())))
        if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl"
        else torch.device("cpu")
    )
    flag = torch.tensor([1 if bool(local_needed) else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(int(flag.item()))


def _all_to_all_counts(send_counts: Tensor) -> Tensor:
    if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device())))
        send = send_counts.to(device=device)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        return recv.cpu()
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    return recv_counts


def _launch_shared_all_gather_group(
    scheduler: Any,
    payloads: dict[str, Tensor],
    *,
    name_prefix: str,
    recv_counts: Tensor | None = None,
) -> dict[str, Any]:
    if not payloads:
        return {}
    if not _distributed():
        return {
            name: scheduler.launch_all_gather(payload, name=f"{name_prefix}_{name}")
            for name, payload in payloads.items()
        }
    first = next(iter(payloads.values()))
    send_len = int(first.shape[0])
    for name, payload in payloads.items():
        if int(payload.shape[0]) != send_len:
            raise RuntimeError(f"shared sync payload {name} has inconsistent first dimension")
    if recv_counts is None:
        recv_counts = _all_gather_lengths(send_len, group=getattr(scheduler, "group", None))
    launch_known_counts = getattr(scheduler, "launch_all_gather_with_counts", None)
    if not callable(launch_known_counts):
        return {
            name: scheduler.launch_all_gather(payload.contiguous(), name=f"{name_prefix}_{name}")
            for name, payload in payloads.items()
        }
    return {
        name: launch_known_counts(payload.contiguous(), recv_counts, name=f"{name_prefix}_{name}")
        for name, payload in payloads.items()
    }


def _all_gather_lengths(send_len: int, *, group: dist.ProcessGroup | None = None) -> Tensor:
    if not _distributed():
        return torch.tensor([int(send_len)], dtype=torch.long)
    world_size = int(dist.get_world_size(group=group))
    backend = str(dist.get_backend(group=group)).lower()
    if torch.cuda.is_available() and backend == "nccl":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device())))
        send = torch.tensor([int(send_len)], dtype=torch.long, device=device)
        recv = torch.empty(world_size, dtype=torch.long, device=device)
        if hasattr(dist, "all_gather_into_tensor"):
            dist.all_gather_into_tensor(recv, send, group=group)
        else:
            parts = [torch.empty_like(send) for _ in range(world_size)]
            dist.all_gather(parts, send, group=group)
            recv = torch.cat(parts, dim=0)
        return recv.cpu()
    send = torch.tensor([int(send_len)], dtype=torch.long)
    parts = [torch.empty_like(send) for _ in range(world_size)]
    dist.all_gather(parts, send, group=group)
    return torch.cat(parts, dim=0)


def _all_gather_lengths_multi(send_lens: tuple[int, ...], *, group: dist.ProcessGroup | None = None) -> Tensor:
    if not _distributed():
        return torch.tensor([[int(item)] for item in send_lens], dtype=torch.long)
    world_size = int(dist.get_world_size(group=group))
    backend = str(dist.get_backend(group=group)).lower()
    if torch.cuda.is_available() and backend == "nccl":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device())))
        send = torch.tensor([int(item) for item in send_lens], dtype=torch.long, device=device)
        recv = torch.empty(world_size * int(send.numel()), dtype=torch.long, device=device)
        if hasattr(dist, "all_gather_into_tensor"):
            dist.all_gather_into_tensor(recv, send, group=group)
        else:
            parts = [torch.empty_like(send) for _ in range(world_size)]
            dist.all_gather(parts, send, group=group)
            recv = torch.cat(parts, dim=0)
        return recv.reshape(world_size, int(send.numel())).transpose(0, 1).contiguous().cpu()
    send = torch.tensor([int(item) for item in send_lens], dtype=torch.long)
    parts = [torch.empty_like(send) for _ in range(world_size)]
    dist.all_gather(parts, send, group=group)
    return torch.stack(parts, dim=0).transpose(0, 1).contiguous()


def _shared_sync_ready(sync: PendingSharedSync) -> bool:
    for handle in (
        sync.packed_nodes,
        sync.packed_values,
        sync.memory_nodes,
        sync.memory_values,
        sync.memory_timestamps,
        sync.mailbox_nodes,
        sync.mailbox_values,
        sync.mailbox_timestamps,
    ):
        if handle is None:
            continue
        ready = getattr(handle, "ready", None)
        if not callable(ready) or not bool(ready()):
            return False
    return True


def _select_by_node_ids(base_ids: Tensor, values: Tensor, node_ids: Tensor) -> Tensor:
    if int(node_ids.numel()) == 0:
        return values.new_empty((0, *values.shape[1:]))
    if int(base_ids.numel()) == 0:
        raise KeyError("cannot select shared memory values from an empty delta")
    pos = compact_lookup_rows(base_ids, node_ids)
    if bool(torch.any(pos < 0).item()):
        raise KeyError("shared memory node is not present in StateDelta")
    return values.index_select(0, pos.to(device=values.device))


def _fit_last_dim(value: Tensor, dim: int) -> Tensor:
    if int(value.shape[-1]) == int(dim):
        return value
    if int(value.shape[-1]) > int(dim):
        return value[..., :dim]
    pad = value.new_zeros((*value.shape[:-1], int(dim) - int(value.shape[-1])))
    return torch.cat((value, pad), dim=-1)


def _merge_delta_metadata(left: StateDelta | None, right: StateDelta) -> StateDelta:
    if left is None:
        return right
    metadata = dict(left.metadata)
    metadata.update(right.metadata)
    return StateDelta(
        kind=left.kind,
        node_ids=left.node_ids,
        values=left.values,
        timestamps=left.timestamps,
        metadata=metadata,
    )


def _nodes_present_in_manager(node_ids: Tensor, manager: Any) -> tuple[Tensor, Tensor]:
    nodes, pos, _ = _nodes_present_rows_in_manager(node_ids, manager)
    return nodes, pos


def _present_rows(manager: Any | None, node_ids: Tensor) -> Tensor | None:
    if manager is None:
        return None
    nodes = node_ids.long()
    row_map = getattr(manager, "row_map", None)
    if row_map is not None:
        row_map_on = getattr(manager, "_row_map_on", None)
        mapped = row_map_on(nodes.device) if callable(row_map_on) else row_map.to(device=nodes.device)
        return mapped.index_select(0, nodes)
    node_dist_index = getattr(manager, "node_dist_index", None)
    if node_dist_index is not None and _distributed():
        from starrygl.utils.route import dist_loc, dist_part

        index_on = getattr(manager, "_node_dist_index_on", None)
        dist_index = index_on(nodes.device) if callable(index_on) else node_dist_index.to(device=nodes.device)
        selected = dist_index.index_select(0, nodes)
        rows = dist_loc(selected)
        owner = dist_part(selected)
        rows = torch.where(owner == int(dist.get_rank()), rows, torch.full_like(rows, -1))
    else:
        rows = nodes
    values = getattr(manager, "values", None)
    if isinstance(values, Tensor):
        rows = torch.where(rows < int(values.shape[0]), rows, torch.full_like(rows, -1))
    return rows.long()


def _nodes_present_rows_in_manager(node_ids: Tensor, manager: Any) -> tuple[Tensor, Tensor, Tensor]:
    row_map = getattr(manager, "row_map", None)
    if row_map is None:
        pos = torch.arange(int(node_ids.numel()), dtype=torch.long, device=node_ids.device)
        return node_ids, pos, pos
    row_map_on = getattr(manager, "_row_map_on", None)
    mapped = row_map_on(node_ids.device) if callable(row_map_on) else row_map.to(device=node_ids.device)
    rows = mapped.index_select(0, node_ids.long())
    keep = rows >= 0
    pos = keep.nonzero(as_tuple=True)[0]
    return node_ids.index_select(0, pos), pos, rows.index_select(0, pos)


def _compact_state_deltas_for_manager(deltas: list[StateDelta], manager: Any) -> StateDelta | None:
    nodes: list[Tensor] = []
    values: list[Tensor] = []
    timestamps: list[Tensor] = []
    kind = getattr(manager, "kind", "node_memory")
    for delta in deltas:
        if int(delta.node_ids.numel()) == 0:
            continue
        filtered = _filter_delta_to_manager(delta, manager)
        if filtered is None or int(filtered.node_ids.numel()) == 0:
            continue
        nodes.append(filtered.node_ids.detach().long())
        values.append(filtered.values.detach())
        if filtered.timestamps is not None:
            timestamps.append(filtered.timestamps.detach())
    if not nodes:
        return None
    merged_nodes = torch.cat(nodes, dim=0)
    merged_values = torch.cat(values, dim=0)
    merged_ts = torch.cat(timestamps, dim=0) if len(timestamps) == len(nodes) else None
    merged_nodes, merged_values, merged_ts = _latest_by_node(merged_nodes, merged_values, merged_ts)
    return StateDelta(
        kind=kind,
        node_ids=merged_nodes.to(device=merged_values.device),
        values=merged_values,
        timestamps=None if merged_ts is None else merged_ts.to(device=merged_values.device),
        metadata={},
    )


def _compact_mailbox_deltas_for_manager(deltas: list[StateDelta], manager: Any) -> StateDelta | None:
    nodes: list[Tensor] = []
    messages: list[Tensor] = []
    timestamps: list[Tensor] = []
    for delta in deltas:
        metadata = dict(delta.metadata)
        _filter_mailbox_metadata_to_manager(metadata, manager)
        mailbox_nodes = metadata.get("mailbox_nodes")
        mailbox_messages = metadata.get("mailbox_messages")
        mailbox_timestamps = metadata.get("mailbox_timestamps")
        if not (
            isinstance(mailbox_nodes, Tensor)
            and isinstance(mailbox_messages, Tensor)
            and isinstance(mailbox_timestamps, Tensor)
            and int(mailbox_nodes.numel()) > 0
        ):
            continue
        nodes.append(mailbox_nodes.detach().long())
        messages.append(mailbox_messages.detach())
        timestamps.append(mailbox_timestamps.detach())
    if not nodes:
        return None
    merged_nodes = torch.cat(nodes, dim=0)
    merged_messages = torch.cat(messages, dim=0)
    merged_ts = torch.cat(timestamps, dim=0).reshape(-1)
    merged_nodes, merged_messages, merged_ts = _latest_by_node(merged_nodes, merged_messages, merged_ts)
    return StateDelta(
        kind="mailbox",
        node_ids=merged_nodes.to(device=merged_messages.device),
        values=merged_messages,
        timestamps=merged_ts.to(device=merged_messages.device),
        metadata={
            "mailbox_nodes": merged_nodes.to(device=merged_messages.device),
            "mailbox_messages": merged_messages,
            "mailbox_timestamps": merged_ts.to(device=merged_messages.device),
        },
    )


def _latest_by_node(node_ids: Tensor, values: Tensor, timestamps: Tensor | None) -> tuple[Tensor, Tensor, Tensor | None]:
    node_ids = node_ids.long()
    if int(node_ids.numel()) <= 1:
        return node_ids, values, timestamps
    unique_nodes, latest_pos = _latest_positions_by_node(node_ids, timestamps)
    return (
        unique_nodes,
        values.index_select(0, latest_pos.to(device=values.device)),
        None if timestamps is None else timestamps.reshape(-1).index_select(0, latest_pos.to(device=timestamps.device)),
    )


def _latest_positions_by_node(node_ids: Tensor, timestamps: Tensor | None) -> tuple[Tensor, Tensor]:
    node_ids = node_ids.long()
    if int(node_ids.numel()) <= 1:
        return node_ids, torch.arange(int(node_ids.numel()), dtype=torch.long, device=node_ids.device)
    unique_nodes, inverse = torch.unique(node_ids, sorted=True, return_inverse=True)
    if int(unique_nodes.numel()) == int(node_ids.numel()):
        return node_ids, torch.arange(int(node_ids.numel()), dtype=torch.long, device=node_ids.device)
    if timestamps is None:
        latest_pos = torch.full((int(unique_nodes.numel()),), -1, dtype=torch.long, device=node_ids.device)
        pos = torch.arange(int(node_ids.numel()), dtype=torch.long, device=node_ids.device)
        latest_pos.scatter_reduce_(0, inverse, pos, reduce="amax", include_self=True)
        return unique_nodes, latest_pos
    ts = timestamps.reshape(-1)
    if ts.is_floating_point():
        min_ts = -torch.inf
    else:
        min_ts = torch.iinfo(ts.dtype).min
    latest_ts = ts.new_full((int(unique_nodes.numel()),), min_ts)
    latest_ts.scatter_reduce_(0, inverse.to(device=ts.device), ts, reduce="amax", include_self=True)
    keep = ts == latest_ts.index_select(0, inverse.to(device=ts.device))
    pos = torch.arange(int(node_ids.numel()), dtype=torch.long, device=node_ids.device)
    latest_pos = torch.full((int(unique_nodes.numel()),), -1, dtype=torch.long, device=node_ids.device)
    latest_pos.scatter_reduce_(0, inverse, pos.masked_fill(~keep.to(device=pos.device), -1), reduce="amax", include_self=True)
    return unique_nodes, latest_pos


def _same_node_ids(left: Tensor, right: Tensor) -> bool:
    if int(left.numel()) != int(right.numel()):
        return False
    if int(left.numel()) == 0:
        return True
    right_on_left = right.to(device=left.device, dtype=left.dtype)
    return bool(torch.equal(left, right_on_left))


def _filter_delta_to_manager(delta: StateDelta, manager: Any) -> StateDelta | None:
    row_map = getattr(manager, "row_map", None)
    if row_map is None or int(delta.node_ids.numel()) == 0:
        return delta
    nodes = delta.node_ids.long()
    row_map_on = getattr(manager, "_row_map_on", None)
    mapped = row_map_on(nodes.device) if callable(row_map_on) else row_map.to(device=nodes.device)
    rows = mapped.index_select(0, nodes)
    keep = rows >= 0
    if not bool(keep.any().item()):
        return None
    pos = keep.nonzero(as_tuple=True)[0]
    metadata = dict(delta.metadata)
    _filter_mailbox_metadata_to_manager(metadata, manager)
    return StateDelta(
        kind=delta.kind,
        node_ids=delta.node_ids.index_select(0, pos.to(device=delta.node_ids.device)),
        values=delta.values.index_select(0, pos.to(device=delta.values.device)),
        timestamps=None if delta.timestamps is None else delta.timestamps.index_select(0, pos.to(device=delta.timestamps.device)),
        metadata=metadata,
    )


def _filter_mailbox_metadata_to_manager(metadata: dict[str, Any], manager: Any) -> None:
    mailbox_nodes = metadata.get("mailbox_nodes")
    mailbox_messages = metadata.get("mailbox_messages")
    mailbox_timestamps = metadata.get("mailbox_timestamps")
    if not (
        isinstance(mailbox_nodes, Tensor)
        and isinstance(mailbox_messages, Tensor)
        and isinstance(mailbox_timestamps, Tensor)
        and int(mailbox_messages.shape[0]) == int(mailbox_nodes.numel())
        and int(mailbox_timestamps.shape[0]) == int(mailbox_nodes.numel())
    ):
        return
    row_map = getattr(manager, "row_map", None)
    if row_map is None or int(mailbox_nodes.numel()) == 0:
        return
    row_map_on = getattr(manager, "_row_map_on", None)
    mapped = row_map_on(mailbox_nodes.device) if callable(row_map_on) else row_map.to(device=mailbox_nodes.device)
    rows = mapped.index_select(0, mailbox_nodes.long())
    keep = rows >= 0
    pos = keep.nonzero(as_tuple=True)[0]
    metadata["mailbox_nodes"] = mailbox_nodes.index_select(0, pos.to(device=mailbox_nodes.device))
    metadata["mailbox_messages"] = mailbox_messages.index_select(0, pos.to(device=mailbox_messages.device))
    metadata["mailbox_timestamps"] = mailbox_timestamps.index_select(0, pos.to(device=mailbox_timestamps.device))


def _filter_mailbox_metadata_to_node_ids(metadata: dict[str, Any], allowed_node_ids: Tensor) -> None:
    mailbox_nodes = metadata.get("mailbox_nodes")
    mailbox_messages = metadata.get("mailbox_messages")
    mailbox_timestamps = metadata.get("mailbox_timestamps")
    if not (
        isinstance(mailbox_nodes, Tensor)
        and isinstance(mailbox_messages, Tensor)
        and isinstance(mailbox_timestamps, Tensor)
        and int(mailbox_messages.shape[0]) == int(mailbox_nodes.numel())
        and int(mailbox_timestamps.shape[0]) == int(mailbox_nodes.numel())
    ):
        return
    if int(mailbox_nodes.numel()) == 0:
        return
    allowed = allowed_node_ids.detach().long().to(device=mailbox_nodes.device)
    if int(allowed.numel()) == 0:
        pos = torch.empty(0, dtype=torch.long, device=mailbox_nodes.device)
    else:
        allowed, _ = torch.sort(allowed)
        lookup = torch.searchsorted(allowed, mailbox_nodes.long())
        valid = lookup < int(allowed.numel())
        safe_lookup = lookup.clamp_max(max(int(allowed.numel()) - 1, 0))
        matched = valid & (allowed.index_select(0, safe_lookup) == mailbox_nodes.long())
        pos = matched.nonzero(as_tuple=True)[0]
    metadata["mailbox_nodes"] = mailbox_nodes.index_select(0, pos.to(device=mailbox_nodes.device))
    metadata["mailbox_messages"] = mailbox_messages.index_select(0, pos.to(device=mailbox_messages.device))
    metadata["mailbox_timestamps"] = mailbox_timestamps.index_select(0, pos.to(device=mailbox_timestamps.device))


def _filter_mailbox_metadata_by_aligned_delta(
    metadata: dict[str, Any],
    delta_node_ids: Tensor,
    keep_pos: Tensor,
) -> bool:
    mailbox_nodes = metadata.get("mailbox_nodes")
    mailbox_messages = metadata.get("mailbox_messages")
    mailbox_timestamps = metadata.get("mailbox_timestamps")
    if not (
        isinstance(mailbox_nodes, Tensor)
        and isinstance(mailbox_messages, Tensor)
        and isinstance(mailbox_timestamps, Tensor)
        and int(mailbox_nodes.numel()) == int(delta_node_ids.numel())
        and int(mailbox_messages.shape[0]) == int(mailbox_nodes.numel())
        and int(mailbox_timestamps.shape[0]) == int(mailbox_nodes.numel())
    ):
        return False
    if int(mailbox_nodes.numel()) == 0:
        return True
    delta_on_mailbox = delta_node_ids.to(device=mailbox_nodes.device)
    if not bool(torch.equal(mailbox_nodes.long(), delta_on_mailbox.long())):
        return False
    pos = keep_pos.to(device=mailbox_nodes.device)
    metadata["mailbox_nodes"] = mailbox_nodes.index_select(0, pos)
    metadata["mailbox_messages"] = mailbox_messages.index_select(0, keep_pos.to(device=mailbox_messages.device))
    metadata["mailbox_timestamps"] = mailbox_timestamps.index_select(0, keep_pos.to(device=mailbox_timestamps.device))
    return True


__all__ = [
    "AsyncMemoryCommitHandle",
    "AsyncMemoryCommitter",
    "MemoryChangeRateFilter",
    "commit_empty_state_delta",
    "commit_state_delta",
    "finish_shared_state",
    "flush_pending_state",
    "launch_pending_shared_state",
    "needs_empty_state_commit",
    "poll_shared_state",
]


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1
