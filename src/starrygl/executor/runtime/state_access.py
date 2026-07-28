from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from starrygl.batch import BatchMeta
from starrygl.executor.runtime.exchange import node_access_request_context
from starrygl.executor.runtime.memory import poll_shared_state as _poll_shared_state
from starrygl.view import GraphBlock


@dataclass
class _PendingHydrateRead:
    kind: str
    nodes: Tensor
    compact_nodes: Tensor
    inverse: Tensor | None
    manager: Any
    read_pending: Any
    mailbox_pending: Any | None = None
    mailbox_manager: Any | None = None
    metadata_manager: Any | None = None
    combined: bool = False


def _hydrate_state(batch, state_manager: object | Mapping[str, object] | None):
    if state_manager is None:
        return batch
    _poll_shared_state(state_manager)
    managers = state_manager if isinstance(state_manager, Mapping) else {getattr(state_manager, "kind", "state"): state_manager}
    state = dict(batch.state)
    for kind, manager in managers.items():
        if not (hasattr(manager, "materialize") or hasattr(manager, "read")):
            continue
        nodes = _state_nodes_for_batch(batch, str(kind))
        if nodes is None:
            continue
        node_ts = _state_node_timestamps_for_batch(batch, str(kind), int(nodes.numel()))
        if _state_query_reuses_block_compaction(batch, str(kind), int(nodes.numel())):
            compact_nodes = nodes.long()
            inverse = None
        else:
            compact_nodes, inverse = _compact_state_query(nodes.long(), node_ts)
        read_kwargs = _state_read_kwargs(manager)
        combined = None
        combined_local = getattr(manager, "materialize_local_with_mailbox_if_all_present", None)
        if str(kind) == "node_memory" and callable(combined_local):
            combined = combined_local(compact_nodes.long())
        if combined is None:
            read = manager.materialize(compact_nodes.long(), **read_kwargs) if hasattr(manager, "materialize") else manager.read(compact_nodes.long(), **read_kwargs)
            mailbox = None
        else:
            read, mailbox = combined
        _store_hydrated_read(
            state,
            kind=str(kind),
            read=read,
            nodes=nodes.long(),
            compact_nodes=compact_nodes.long(),
            inverse=inverse,
            manager=manager,
        )
        materialize_mailbox = getattr(manager, "materialize_mailbox", None)
        mailbox_manager = getattr(manager, "mailbox_manager", None)
        if mailbox is not None:
            _store_hydrated_read(
                state,
                kind="mailbox",
                read=mailbox,
                nodes=nodes.long(),
                compact_nodes=compact_nodes.long(),
                inverse=inverse,
            )
        elif str(kind) == "node_memory" and materialize_mailbox is not None:
            mailbox = materialize_mailbox(compact_nodes.long())
            if mailbox is None:
                continue
            _store_hydrated_read(
                state,
                kind="mailbox",
                read=mailbox,
                nodes=nodes.long(),
                compact_nodes=compact_nodes.long(),
                inverse=inverse,
            )
        elif mailbox_manager is not None and str(kind) == "node_memory":
            mailbox = mailbox_manager.materialize(compact_nodes.long()) if hasattr(mailbox_manager, "materialize") else mailbox_manager.read(compact_nodes.long())
            _store_hydrated_read(
                state,
                kind="mailbox",
                read=mailbox,
                nodes=nodes.long(),
                compact_nodes=compact_nodes.long(),
                inverse=inverse,
            )
    batch.state = state
    return batch


def _feature_node_access_context(batch):
    values = getattr(getattr(batch, "meta", None), "values", None)
    if not isinstance(values, Mapping):
        return None
    pending_items = values.get("_pending_node_feature_fetches")
    if not pending_items:
        return None
    if isinstance(pending_items, Mapping):
        pending_items = (pending_items,)
    for item in pending_items:
        pending = item.get("pending") if isinstance(item, Mapping) else item
        context = node_access_request_context(pending)
        if context is not None:
            return context
    return None


def _submit_hydrate_state(batch, state_manager: object | Mapping[str, object] | None) -> list[_PendingHydrateRead]:
    if state_manager is None:
        return []
    _poll_shared_state(state_manager)
    node_access = _feature_node_access_context(batch)
    managers = state_manager if isinstance(state_manager, Mapping) else {getattr(state_manager, "kind", "state"): state_manager}
    pending: list[_PendingHydrateRead] = []
    for kind, manager in managers.items():
        if not (hasattr(manager, "submit_materialize_async") or hasattr(manager, "materialize") or hasattr(manager, "read")):
            continue
        nodes = _state_nodes_for_batch(batch, str(kind))
        if nodes is None:
            continue
        node_ts = _state_node_timestamps_for_batch(batch, str(kind), int(nodes.numel()))
        if _state_query_reuses_block_compaction(batch, str(kind), int(nodes.numel())):
            compact_nodes = nodes.long()
            inverse = None
        else:
            compact_nodes, inverse = _compact_state_query(nodes.long(), node_ts)
        read_kwargs = _state_read_kwargs(manager)
        combined_async = getattr(manager, "submit_materialize_with_mailbox_async", None)
        if str(kind) == "node_memory" and callable(combined_async):
            combined_pending = combined_async(compact_nodes.long(), node_access=node_access, **read_kwargs)
            if combined_pending is not None:
                pending.append(
                    _PendingHydrateRead(
                        kind=str(kind),
                        nodes=nodes.long(),
                        compact_nodes=compact_nodes.long(),
                        inverse=inverse,
                        manager=manager,
                        read_pending=combined_pending,
                        metadata_manager=manager,
                        combined=True,
                    )
                )
                continue
        combined_local = getattr(manager, "materialize_local_with_mailbox_if_all_present", None)
        if str(kind) == "node_memory" and callable(combined_local):
            combined = combined_local(compact_nodes.long())
            if combined is not None:
                read, mailbox = combined
                pending.append(
                    _PendingHydrateRead(
                        kind=str(kind),
                        nodes=nodes.long(),
                        compact_nodes=compact_nodes.long(),
                        inverse=inverse,
                        manager=None,
                        read_pending=read,
                        mailbox_pending=mailbox,
                        metadata_manager=manager,
                    )
                )
                continue
        submit = getattr(manager, "submit_materialize_async", None)
        if callable(submit):
            read_pending = submit(compact_nodes.long(), **read_kwargs)
        else:
            read_pending = manager.materialize(compact_nodes.long(), **read_kwargs) if hasattr(manager, "materialize") else manager.read(compact_nodes.long(), **read_kwargs)
        mailbox_pending = None
        mailbox_manager = None
        submit_mailbox = getattr(manager, "submit_materialize_mailbox_async", None)
        materialize_mailbox = getattr(manager, "materialize_mailbox", None)
        raw_mailbox_manager = getattr(manager, "mailbox_manager", None)
        if str(kind) == "node_memory" and callable(submit_mailbox):
            mailbox_pending = submit_mailbox(compact_nodes.long())
            mailbox_manager = manager
        elif str(kind) == "node_memory" and callable(materialize_mailbox):
            mailbox_pending = materialize_mailbox(compact_nodes.long())
        elif str(kind) == "node_memory" and raw_mailbox_manager is not None:
            mailbox_manager = raw_mailbox_manager
            raw_submit = getattr(raw_mailbox_manager, "submit_materialize_async", None)
            if callable(raw_submit):
                mailbox_pending = raw_submit(compact_nodes.long())
            else:
                mailbox_pending = raw_mailbox_manager.materialize(compact_nodes.long()) if hasattr(raw_mailbox_manager, "materialize") else raw_mailbox_manager.read(compact_nodes.long())
        pending.append(
            _PendingHydrateRead(
                kind=str(kind),
                nodes=nodes.long(),
                compact_nodes=compact_nodes.long(),
                inverse=inverse,
                manager=manager,
                read_pending=read_pending,
                mailbox_pending=mailbox_pending,
                mailbox_manager=mailbox_manager,
                metadata_manager=manager,
            )
        )
    return pending


def _state_read_kwargs(manager: object) -> dict[str, object]:
    out: dict[str, object] = {}
    freshness = getattr(manager, "freshness_policy", None)
    if freshness is not None:
        out["freshness"] = freshness
    min_version = getattr(manager, "min_version", None)
    if min_version is not None:
        out["min_version"] = min_version
    max_staleness = getattr(manager, "max_staleness", None)
    if max_staleness is not None:
        out["max_staleness"] = max_staleness
    return out


def _finish_hydrate_state(batch, pending: Sequence[_PendingHydrateRead]):
    if not pending:
        return batch
    state = dict(batch.state)
    for item in pending:
        if item.combined:
            finish_combined = getattr(item.manager, "finish_materialize_with_mailbox_async", None) if item.manager is not None else None
            read, mailbox = finish_combined(item.read_pending) if callable(finish_combined) else item.read_pending
            _store_hydrated_read(
                state,
                kind=item.kind,
                read=read,
                nodes=item.nodes.long(),
                compact_nodes=item.compact_nodes.long(),
                inverse=item.inverse,
                manager=item.metadata_manager,
            )
            if mailbox is not None:
                _store_hydrated_read(
                    state,
                    kind="mailbox",
                    read=mailbox,
                    nodes=item.nodes.long(),
                    compact_nodes=item.compact_nodes.long(),
                    inverse=item.inverse,
                )
            continue
        finish = getattr(item.manager, "finish_materialize_async", None) if item.manager is not None else None
        read = finish(item.read_pending) if callable(finish) else item.read_pending
        _store_hydrated_read(
            state,
            kind=item.kind,
            read=read,
            nodes=item.nodes.long(),
            compact_nodes=item.compact_nodes.long(),
            inverse=item.inverse,
            manager=item.metadata_manager,
        )
        mailbox = item.mailbox_pending
        if mailbox is not None:
            mailbox_finish = None
            if item.mailbox_manager is not None:
                mailbox_finish = getattr(item.mailbox_manager, "finish_materialize_mailbox_async", None)
                if not callable(mailbox_finish):
                    mailbox_finish = getattr(item.mailbox_manager, "finish_materialize_async", None)
            mailbox = mailbox_finish(mailbox) if callable(mailbox_finish) else mailbox
            _store_hydrated_read(
                state,
                kind="mailbox",
                read=mailbox,
                nodes=item.nodes.long(),
                compact_nodes=item.compact_nodes.long(),
                inverse=item.inverse,
            )
    batch.state = state
    return batch


def _submit_hydrate_batch_window(batch_window, state_manager: object | Mapping[str, object] | None):
    if state_manager is None:
        return batch_window
    elements = []
    changed = False
    for batch in batch_window:
        if _take_prefetched_hydrate(batch, remove=False) is not None:
            elements.append(batch)
            continue
        pending = _submit_hydrate_state(batch, state_manager)
        if pending:
            batch = _with_prefetched_hydrate(batch, pending)
            changed = True
        elements.append(batch)
    if not changed:
        return batch_window
    return replace(batch_window, elements=tuple(elements))


def _with_prefetched_hydrate(batch, pending: Sequence[_PendingHydrateRead]):
    meta = batch.meta or BatchMeta()
    values = dict(meta.values or {})
    values["_pending_state_hydrate"] = tuple(pending)
    batch.meta = replace(meta, values=values)
    return batch


def _take_prefetched_hydrate(batch, *, remove: bool = True):
    meta = batch.meta
    values = getattr(meta, "values", None)
    if not isinstance(values, Mapping):
        return None
    pending = values.get("_pending_state_hydrate")
    if pending is None:
        return None
    if remove:
        updated = dict(values)
        updated.pop("_pending_state_hydrate", None)
        batch.meta = replace(meta, values=updated)
    return pending


def _store_hydrated_read(
    state: dict[str, Any],
    *,
    kind: str,
    read,
    nodes: Tensor,
    compact_nodes: Tensor,
    inverse: Tensor | None,
    manager: object | None = None,
) -> None:
    layout_key = f"{kind}_layout_inverse"
    retain_compact = (
        kind in {"node_memory", "mailbox"}
        and inverse is not None
        and int(compact_nodes.numel()) < int(nodes.numel())
    )
    if retain_compact:
        materialized = read
        materialized_nodes = compact_nodes.long()
        state[layout_key] = inverse.long()
    else:
        materialized = read
        if inverse is not None and int(compact_nodes.numel()) != int(nodes.numel()):
            materialized = _expand_state_read(read, nodes.long(), inverse)
        materialized_nodes = nodes.long()
        state.pop(layout_key, None)

    state[kind] = materialized.values
    state[f"{kind}_node_ids"] = materialized_nodes.to(device=materialized.values.device)
    if materialized.timestamps is not None:
        state[f"{kind}_ts"] = materialized.timestamps
    state[f"{kind}_version"] = materialized.versions
    _apply_shared_memory_metadata(state, kind, nodes.long(), manager, materialized.values)


def _apply_shared_memory_metadata(
    state: dict[str, Any],
    kind: str,
    nodes: Tensor,
    manager: object | None,
    values: Tensor,
) -> None:
    if kind != "node_memory" or manager is None or int(nodes.numel()) == 0:
        return
    shared = getattr(manager, "shared_manager", None)
    row_map = getattr(shared, "row_map", None)
    if shared is None or row_map is None:
        return
    row_map_on = getattr(shared, "_row_map_on", None)
    mapped = row_map_on(nodes.device) if callable(row_map_on) else row_map.to(device=nodes.device)
    rows = mapped.index_select(0, nodes.long())
    mask = rows >= 0
    if not bool(mask.any().item()):
        return
    state["node_memory_shared_mask"] = mask.to(device=values.device)
    state["node_memory_shared_rows"] = rows.to(device=values.device)
    state["node_memory_historical"] = values.detach()


def _state_nodes_for_batch(batch, kind: str) -> Tensor | None:
    graph = batch.graph
    if graph is None and batch.mfgs is not None:
        graph = batch.mfgs[-1][-1]
    first_graph = batch.mfgs[0][0] if batch.mfgs is not None else graph
    target = batch.targets.get("task") if isinstance(batch.targets, Mapping) else None
    if kind == "node_memory":
        if batch.mfgs is not None:
            return _mfg_src_nodes(batch.mfgs)
        return None if first_graph is None else first_graph.src_nodes
    if kind == "mailbox":
        if batch.mfgs is not None:
            return _mfg_src_nodes(batch.mfgs)
        return None if first_graph is None else first_graph.src_nodes
    if kind == "neighbor_recurrent":
        if batch.mfgs is None:
            return None if first_graph is None else first_graph.src_nodes
        nodes = [
            window[-1].src_nodes.long()
            for window in batch.mfgs
            if len(window) > 0 and int(window[-1].src_nodes.numel()) > 0
        ]
        if nodes:
            return torch.cat(nodes, dim=0)
        return torch.empty(0, dtype=torch.long)
    if kind == "node_recurrent":
        if getattr(target, "target_kind", None) == "edge":
            return None if graph is None else graph.dst_nodes
        ids = getattr(target, "target_ids", None)
        return ids if ids is not None else (None if graph is None else graph.dst_nodes)
    if kind == "model_recurrent":
        return torch.zeros(1, dtype=torch.long)
    if graph is not None:
        return graph.dst_nodes
    return getattr(target, "target_ids", None)


def _state_node_timestamps_for_batch(batch, kind: str, count: int) -> Tensor | None:
    graph = batch.graph
    if graph is None and batch.mfgs is not None:
        graph = batch.mfgs[-1][-1]
    first_graph = batch.mfgs[0][0] if batch.mfgs is not None else graph
    if kind in {"node_memory", "mailbox", "neighbor_recurrent"} and first_graph is not None:
        if batch.mfgs is not None and kind in {"node_memory", "mailbox", "neighbor_recurrent"}:
            value = _mfg_src_timestamps(batch.mfgs, last_block_only=(kind == "neighbor_recurrent"))
            if value is not None and int(value.numel()) == int(count):
                return value
        value = first_graph.srcdata.get("ts")
        if value is not None and int(value.numel()) == int(count):
            return value.reshape(-1)
    if graph is not None:
        value = graph.dstdata.get("ts")
        if value is not None and int(value.numel()) == int(count):
            return value.reshape(-1)
    return None


def _state_query_reuses_block_compaction(batch, kind: str, count: int) -> bool:
    graph = batch.graph
    if graph is None and batch.mfgs is not None:
        graph = batch.mfgs[-1][-1]
    first_graph = batch.mfgs[0][0] if batch.mfgs is not None else graph
    if kind in {"node_memory", "mailbox", "neighbor_recurrent"} and first_graph is not None:
        return bool(first_graph.cache.get("src_node_ts_compacted", False)) and int(first_graph.src_nodes.numel()) == int(count)
    if graph is not None:
        return bool(graph.cache.get("dst_node_ts_compacted", False)) and int(graph.dst_nodes.numel()) == int(count)
    return False


def _mfg_src_nodes(mfgs: Sequence[Sequence[GraphBlock]]) -> Tensor | None:
    pieces: list[Tensor] = []
    for window in mfgs:
        for block in window:
            nodes = getattr(block, "src_nodes", None)
            if isinstance(nodes, Tensor) and int(nodes.numel()) > 0:
                pieces.append(nodes.long())
    if pieces:
        return torch.cat(pieces, dim=0)
    return torch.empty(0, dtype=torch.long)


def _mfg_src_timestamps(
    mfgs: Sequence[Sequence[GraphBlock]],
    *,
    last_block_only: bool,
) -> Tensor | None:
    pieces: list[Tensor] = []
    for window in mfgs:
        blocks = window[-1:] if last_block_only else window
        for block in blocks:
            nodes = getattr(block, "src_nodes", None)
            ts = block.srcdata.get("ts") if hasattr(block, "srcdata") else None
            if (
                isinstance(nodes, Tensor)
                and isinstance(ts, Tensor)
                and int(nodes.numel()) > 0
                and int(ts.numel()) == int(nodes.numel())
            ):
                pieces.append(ts.reshape(-1))
            elif isinstance(nodes, Tensor) and int(nodes.numel()) > 0:
                return None
    return torch.cat(pieces, dim=0) if pieces else None


def _compact_state_query(nodes: Tensor, ts: Tensor | None) -> tuple[Tensor, Tensor]:
    if int(nodes.numel()) <= 1:
        return nodes.long(), torch.arange(int(nodes.numel()), dtype=torch.long, device=nodes.device)
    if ts is None:
        return torch.unique(nodes.long(), sorted=True, return_inverse=True)
    node_ids = nodes.long()
    timestamps = ts.to(device=nodes.device).reshape(-1)
    time_order = torch.argsort(timestamps, stable=True)
    order = time_order.index_select(
        0,
        torch.argsort(node_ids.index_select(0, time_order), stable=True),
    )
    sorted_nodes = node_ids.index_select(0, order)
    sorted_ts = timestamps.index_select(0, order)
    first = torch.ones(int(sorted_nodes.numel()), dtype=torch.bool, device=nodes.device)
    first[1:] = (sorted_nodes[1:] != sorted_nodes[:-1]) | (sorted_ts[1:] != sorted_ts[:-1])
    compact_nodes = sorted_nodes[first]
    sorted_inverse = torch.cumsum(first.long(), dim=0) - 1
    inverse = torch.empty_like(sorted_inverse)
    inverse.index_copy_(0, order, sorted_inverse)
    return compact_nodes.long(), inverse.long()


def _expand_state_read(read, nodes: Tensor, inverse: Tensor):
    device = read.values.device
    index = inverse.to(device=device).long()
    values = read.values.index_select(0, index)
    versions = read.versions.index_select(0, inverse.to(device=read.versions.device).long())
    timestamps = None
    if read.timestamps is not None:
        timestamps = read.timestamps.index_select(0, inverse.to(device=read.timestamps.device).long())
    return read.__class__(
        node_ids=nodes.long(),
        values=values,
        versions=versions,
        timestamps=timestamps,
        metadata=getattr(read, "metadata", {}),
    )



PendingHydrateRead = _PendingHydrateRead
hydrate_state = _hydrate_state
submit_hydrate_state = _submit_hydrate_state
finish_hydrate_state = _finish_hydrate_state

__all__ = [
    "PendingHydrateRead",
    "finish_hydrate_state",
    "hydrate_state",
    "submit_hydrate_state",
]
