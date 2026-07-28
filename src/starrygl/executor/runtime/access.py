from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from dataclasses import replace
from typing import Any, Callable, Mapping, Sequence, TypeVar

import torch
from torch import Tensor

from starrygl.executor.runtime.exchange import (
    finish_edge_feature_fetch,
    finish_node_feature_fetch,
)
from starrygl.executor.runtime.state_access import (
    PendingHydrateRead,
    finish_hydrate_state,
    _take_prefetched_hydrate,
)


_T = TypeVar("_T")
AccessObserver = Callable[[str, Callable[[], Any]], Any]


@dataclass(eq=False)
class AccessTicket:
    sequence: int
    batch: Any
    state_pending: tuple[PendingHydrateRead, ...]
    features_ready: bool
    state_ready: bool
    sealed: bool = False
    released: bool = False

    @property
    def ready(self) -> bool:
        return bool(self.features_ready and self.state_ready)


class AccessScheduler:
    """Own the lifecycle of launched read dependencies for model batches.

    Collective launch order remains owned by ``CommScheduler``. This scheduler
    only records already-launched feature/state reads and completes them at the
    model execution boundaries.
    """

    def __init__(self, *, wait_policy: str = "block") -> None:
        policy = str(wait_policy).strip().lower()
        if policy != "block":
            raise NotImplementedError(
                "AccessScheduler currently implements wait_policy='block' only"
            )
        self.wait_policy = policy
        self._next_sequence = 0
        self._active: dict[int, AccessTicket] = {}
        self._launch_queue: deque[AccessTicket] = deque()
        self._pending_queue: deque[AccessTicket] = deque()
        self._ready_queue: deque[AccessTicket] = deque()

    @property
    def launch_count(self) -> int:
        return len(self._launch_queue)

    @property
    def pending_count(self) -> int:
        return len(self._pending_queue)

    @property
    def ready_count(self) -> int:
        return len(self._ready_queue)

    def submit(
        self,
        batch: Any,
        *,
        state_pending: Sequence[PendingHydrateRead] | None = None,
    ) -> AccessTicket:
        if state_pending is None:
            state_pending = _take_prefetched_hydrate(batch)
        pending_state = tuple(state_pending or ())
        ticket = AccessTicket(
            sequence=self._next_sequence,
            batch=batch,
            state_pending=pending_state,
            features_ready=not _has_pending_feature_fetches(batch),
            state_ready=not pending_state,
        )
        self._next_sequence += 1
        self._active[ticket.sequence] = ticket
        self._launch_queue.append(ticket)
        return ticket

    def attach_state(
        self,
        ticket: AccessTicket,
        pending: Sequence[PendingHydrateRead] | None,
    ) -> None:
        self._require_active(ticket)
        if ticket.sealed:
            raise RuntimeError("cannot attach state dependencies after sealing an access ticket")
        pending_state = tuple(pending or ())
        if not pending_state:
            return
        ticket.state_pending = pending_state
        ticket.state_ready = False

    def update_batch(self, ticket: AccessTicket, batch: Any) -> None:
        self._require_active(ticket)
        ticket.batch = batch

    def seal(self, ticket: AccessTicket) -> None:
        self._require_active(ticket)
        if ticket.sealed:
            return
        if not self._launch_queue or self._launch_queue[0] is not ticket:
            raise RuntimeError("access tickets must be sealed in submission order")
        self._launch_queue.popleft()
        ticket.sealed = True
        if ticket.ready:
            self._ready_queue.append(ticket)
        else:
            self._pending_queue.append(ticket)

    def await_features(
        self,
        ticket: AccessTicket,
        *,
        device: str | torch.device | None = None,
        observe: AccessObserver | None = None,
    ) -> Any:
        self.seal(ticket)
        if ticket.features_ready:
            return ticket.batch
        ticket.batch = finish_pending_feature_fetches(
            ticket.batch,
            device=device,
            observe=observe,
        )
        ticket.features_ready = True
        self._advance(ticket)
        return ticket.batch

    def await_state(self, ticket: AccessTicket) -> Any:
        self.seal(ticket)
        if ticket.state_ready:
            return ticket.batch
        ticket.batch = finish_hydrate_state(ticket.batch, ticket.state_pending)
        ticket.state_pending = ()
        ticket.state_ready = True
        self._advance(ticket)
        return ticket.batch

    def complete(
        self,
        ticket: AccessTicket,
        *,
        device: str | torch.device | None = None,
        observe: AccessObserver | None = None,
    ) -> Any:
        self.await_features(ticket, device=device, observe=observe)
        return self.await_state(ticket)

    def release(self, ticket: AccessTicket) -> None:
        self._require_active(ticket)
        if not ticket.sealed or not ticket.ready:
            raise RuntimeError("cannot release an access ticket with pending dependencies")
        _remove_ticket(self._ready_queue, ticket)
        self._active.pop(ticket.sequence)
        ticket.released = True

    def drain(self, *, device: str | torch.device | None = None) -> None:
        while self._launch_queue:
            ticket = self._launch_queue[0]
            self.complete(ticket, device=device)
            self.release(ticket)
        while self._pending_queue:
            ticket = self._pending_queue[0]
            self.complete(ticket, device=device)
            self.release(ticket)
        while self._ready_queue:
            self.release(self._ready_queue[0])

    def _advance(self, ticket: AccessTicket) -> None:
        if not ticket.sealed or not ticket.ready:
            return
        _remove_ticket(self._pending_queue, ticket)
        if not any(item is ticket for item in self._ready_queue):
            self._ready_queue.append(ticket)

    def _require_active(self, ticket: AccessTicket) -> None:
        active = self._active.get(ticket.sequence)
        if active is not ticket or ticket.released:
            raise RuntimeError("access ticket is not active")


def finish_pending_feature_fetches(
    batch: Any,
    *,
    device: str | torch.device | None = None,
    observe: AccessObserver | None = None,
) -> Any:
    meta = batch.meta
    values = getattr(meta, "values", None)
    if not isinstance(values, Mapping):
        return batch
    pending_items = values.get("_pending_node_feature_fetches")
    target = torch.device(device) if device is not None else None
    features = dict(batch.features)
    if pending_items:
        for item in pending_items:
            if not isinstance(item, Mapping):
                continue
            pending = item.get("pending")
            if pending is None:
                continue
            fetched = _observe(
                observe,
                "finish_node_feature_fetch_total",
                lambda: finish_node_feature_fetch(pending),
            )
            window = item.get("window")
            for key, value in fetched.items():
                if target is not None:
                    value = _observe(
                        observe,
                        "finish_node_feature_to_device",
                        lambda value=value: value.to(device=target),
                    )
                if window is None:
                    features[key] = value
                    continue
                width = len(batch.mfgs) if batch.mfgs is not None else int(window) + 1
                current = features.get(key)
                slots = list(current) if isinstance(current, tuple) else [None for _ in range(int(width))]
                while len(slots) <= int(window):
                    slots.append(None)
                slots[int(window)] = value
                features[key] = tuple(slots)
    pending_edge_items = values.get("_pending_edge_feature_fetches")
    if pending_edge_items:
        _finish_pending_edge_feature_fetches(
            batch,
            pending_edge_items,
            features=features,
            target=target,
            observe=observe,
        )
    batch.features = features
    if pending_items or pending_edge_items:
        updated = dict(values)
        updated.pop("_pending_node_feature_fetches", None)
        updated.pop("_pending_edge_feature_fetches", None)
        batch.meta = replace(meta, values=updated)
    return batch


def _finish_pending_edge_feature_fetches(
    batch: Any,
    pending_items: Sequence[Any],
    *,
    features: dict[str, Any] | None = None,
    target: torch.device | None,
    observe: AccessObserver | None = None,
) -> None:
    if batch.mfgs is None:
        return
    for item in pending_items:
        if not isinstance(item, Mapping):
            continue
        pending = item.get("pending")
        unique_edge_ids = item.get("unique_edge_ids")
        block_items = item.get("blocks")
        if pending is None or not isinstance(unique_edge_ids, Tensor) or not block_items:
            continue
        fetched = _observe(
            observe,
            "finish_edge_feature_fetch_total",
            lambda: finish_edge_feature_fetch(pending),
        )
        if target is not None:
            fetched = _observe(
                observe,
                "finish_edge_feature_to_device",
                lambda: {key: value.to(device=target) for key, value in fetched.items()},
            )
            unique_edge_ids = unique_edge_ids.to(device=target)
        for block_item in block_items:
            if not isinstance(block_item, Mapping):
                continue
            window = int(block_item.get("window", 0))
            layer = int(block_item.get("layer", 0))
            if window < 0 or layer < 0 or window >= len(batch.mfgs) or layer >= len(batch.mfgs[window]):
                continue
            block = batch.mfgs[window][layer]
            item_edge_ids = block_item.get("edge_ids")
            edge_ids = item_edge_ids.long() if isinstance(item_edge_ids, Tensor) else block.edge_ids.long()
            if target is not None:
                edge_ids = edge_ids.to(device=target)
            rows = _observe(
                observe,
                "finish_edge_feature_searchsorted",
                lambda: torch.searchsorted(unique_edge_ids.to(device=edge_ids.device), edge_ids),
            )
            for name, value in fetched.items():
                key = "edge_feat" if str(name) == "edge" else str(name)
                block.edata[key] = _observe(
                    observe,
                    "finish_edge_feature_index_select",
                    lambda value=value: value.index_select(0, rows.to(device=value.device)),
                )
        feature_windows = item.get("feature_windows")
        if features is None or not feature_windows:
            continue
        for feature_item in feature_windows:
            if not isinstance(feature_item, Mapping):
                continue
            window = int(feature_item.get("window", 0))
            edge_ids = feature_item.get("edge_ids")
            if not isinstance(edge_ids, Tensor):
                continue
            if target is not None:
                edge_ids = edge_ids.to(device=target)
            rows = torch.searchsorted(unique_edge_ids.to(device=edge_ids.device), edge_ids.long())
            width = len(batch.mfgs) if batch.mfgs is not None else int(window) + 1
            for name, value in fetched.items():
                selected = value.index_select(0, rows.to(device=value.device))
                current = features.get(str(name))
                slots = list(current) if isinstance(current, tuple) else [None for _ in range(int(width))]
                while len(slots) <= int(window):
                    slots.append(None)
                slots[int(window)] = selected
                features[str(name)] = tuple(slots)


def _has_pending_feature_fetches(batch: Any) -> bool:
    values = getattr(getattr(batch, "meta", None), "values", None)
    if not isinstance(values, Mapping):
        return False
    return bool(
        values.get("_pending_node_feature_fetches")
        or values.get("_pending_edge_feature_fetches")
    )


def _observe(
    observer: AccessObserver | None,
    name: str,
    operation: Callable[[], _T],
) -> _T:
    if observer is None:
        return operation()
    return observer(name, operation)


def _remove_ticket(queue: deque[AccessTicket], ticket: AccessTicket) -> None:
    for index, item in enumerate(queue):
        if item is ticket:
            del queue[index]
            return


_finish_pending_feature_fetches = finish_pending_feature_fetches


__all__ = [
    "AccessObserver",
    "AccessScheduler",
    "AccessTicket",
    "finish_pending_feature_fetches",
]
