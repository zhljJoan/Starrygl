from __future__ import annotations

import asyncio
from dataclasses import dataclass
import inspect
import os
from typing import Any, Callable, Mapping, Protocol, Sequence

import torch
from torch import Tensor

from starrygl.batch import Batch
from starrygl.view import GraphBlock


class BatchLocalRecurrentCell(Protocol):
    reads_neighbor_state: bool
    state_key: str

    def materialize(self, blocks: Sequence[GraphBlock], src: Mapping[str, Tensor]) -> tuple[Mapping[str, Tensor], GraphBlock]:
        ...

    def local_forward(self, block: GraphBlock, src: Mapping[str, Tensor], dst: Mapping[str, Tensor]) -> Tensor:
        ...

    def embedding_from_state(self, state: Tensor) -> Tensor:
        ...


class CoupledRecurrentCell(BatchLocalRecurrentCell, Protocol):
    pass


@dataclass(frozen=True)
class WindowScanResult:
    embeddings: Tensor
    state_embeddings: Tensor
    final_block: GraphBlock


@dataclass(frozen=True)
class CoupledStateMaterialization:
    src_state: Tensor
    dst_state: Tensor
    dst_rows: Tensor
    dst_rows_identity: bool = False


@dataclass(frozen=True)
class _LocalWindowInput:
    src: Mapping[str, Tensor]
    block: GraphBlock
    state_like: Tensor


def _comm_stream_for(values: Sequence[Tensor]) -> torch.cuda.Stream | None:
    if not torch.cuda.is_available():
        return None
    for value in values:
        if value.device.type == "cuda":
            return torch.cuda.Stream(device=value.device)
    return None


def _current_stream_for(values: Sequence[Tensor]) -> torch.cuda.Stream | None:
    if not torch.cuda.is_available():
        return None
    for value in values:
        if value.device.type == "cuda":
            return torch.cuda.current_stream(device=value.device)
    return None


def run_batch_local_window_scan(
    batch: Batch,
    *,
    input_project: Callable[[Tensor], Tensor],
    cell: BatchLocalRecurrentCell,
    feature_key: str = "x",
    fallback_feature_key: str = "feat",
    persist_state: bool = False,
) -> WindowScanResult:
    """Run a non-coupled recurrent GNN over ``mfgs[window][layer]``.

    This helper is intentionally narrow: GCN inputs are materialized from the
    current window feature only, while recurrent state is carried inside this
    batch unless ``persist_state`` is explicitly enabled.
    """

    materialized: list[_LocalWindowInput] = []
    for window_id, blocks in enumerate(batch.iter_mfgs()):
        x = input_project(_feature_for_window(batch, feature_key, window_id, fallback_feature_key).float())
        src, block = cell.materialize(blocks, {"x": x})
        state_like = src.get("state_like")
        if state_like is None:
            raise KeyError("batch-local recurrent cell materialize() must return 'state_like'")
        materialized.append(_LocalWindowInput(src=src, block=block, state_like=state_like))

    carried: Tensor | None = None
    final_block: GraphBlock | None = None
    for window in materialized:
        h_prev = _previous_state(
            batch_state=batch.state.get(cell.state_key),
            current=window.state_like,
            carried=carried,
            persist_state=bool(persist_state),
        )
        carried = cell.local_forward(window.block, window.src, {"h_prev": h_prev})
        final_block = window.block
    if carried is None or final_block is None:
        raise ValueError("batch has no recurrent windows")
    embeddings = cell.embedding_from_state(carried) if hasattr(cell, "embedding_from_state") else carried
    return WindowScanResult(embeddings=embeddings, state_embeddings=carried, final_block=final_block)


def run_streaming_window_scan(
    batch: Batch,
    *,
    input_project: Callable[[Tensor], Tensor],
    cell: BatchLocalRecurrentCell,
    feature_key: str = "x",
    fallback_feature_key: str = "feat",
    persist_state: bool = False,
) -> WindowScanResult:
    """Run a non-coupled recurrent scan without retaining all window GCN outputs."""

    carried: Tensor | None = None
    final_block: GraphBlock | None = None
    for window_id, blocks in enumerate(batch.iter_mfgs()):
        x = input_project(_feature_for_window(batch, feature_key, window_id, fallback_feature_key).float())
        src, block = cell.materialize(blocks, {"x": x})
        state_like = src.get("state_like")
        if state_like is None:
            raise KeyError("batch-local recurrent cell materialize() must return 'state_like'")
        h_prev = _previous_state(
            batch_state=batch.state.get(cell.state_key),
            current=state_like,
            carried=carried,
            persist_state=bool(persist_state),
        )
        carried = cell.local_forward(block, src, {"h_prev": h_prev})
        final_block = block
        del src, state_like, h_prev, x
    if carried is None or final_block is None:
        raise ValueError("batch has no recurrent windows")
    embeddings = cell.embedding_from_state(carried) if hasattr(cell, "embedding_from_state") else carried
    return WindowScanResult(embeddings=embeddings, state_embeddings=carried, final_block=final_block)


def run_cached_streaming_window_scan(
    batch: Batch,
    *,
    input_project: Callable[[Tensor], Tensor],
    cell: BatchLocalRecurrentCell,
    gcn_cache: dict[Any, Mapping[str, Tensor]],
    feature_key: str = "x",
    fallback_feature_key: str = "feat",
    persist_state: bool = False,
) -> WindowScanResult:
    """Run streaming recurrent scan while reusing decoupled per-window GCN outputs."""

    carried: Tensor | None = None
    final_block: GraphBlock | None = None
    keys = _window_cache_keys(batch)
    for window_id, blocks in enumerate(batch.iter_mfgs()):
        key = keys[window_id] if window_id < len(keys) else None
        block = blocks[-1]
        cached = gcn_cache.get(key) if key is not None else None
        if cached is None:
            x = input_project(_feature_for_window(batch, feature_key, window_id, fallback_feature_key).float())
            src, block = cell.materialize(blocks, {"x": x})
            if key is not None:
                gcn_cache[key] = _detach_mapping_to_cpu(src)
            del x
        else:
            src = _mapping_to_device(cached, block.dst_nodes.device)
        state_like = src.get("state_like")
        if state_like is None:
            raise KeyError("batch-local recurrent cell materialize() must return 'state_like'")
        h_prev = _previous_state(
            batch_state=batch.state.get(cell.state_key),
            current=state_like,
            carried=carried,
            persist_state=bool(persist_state),
        )
        carried = cell.local_forward(block, src, {"h_prev": h_prev})
        final_block = block
        del state_like, h_prev
    if carried is None or final_block is None:
        raise ValueError("batch has no recurrent windows")
    embeddings = cell.embedding_from_state(carried) if hasattr(cell, "embedding_from_state") else carried
    return WindowScanResult(embeddings=embeddings, state_embeddings=carried, final_block=final_block)


def run_decoupled_window_dag_scan(
    batch: Batch,
    *,
    input_project: Callable[[Tensor], Tensor],
    cell: BatchLocalRecurrentCell,
    feature_key: str = "x",
    fallback_feature_key: str = "feat",
    persist_state: bool = False,
) -> WindowScanResult:
    """Run non-coupled window scan with runtime-visible GCN exchange handles.

    The GCN path is scheduled layer by layer. After a window finishes layer
    ``l`` local compute, the runtime immediately launches the boundary exchange
    for layer ``l + 1`` while later windows in the same layer continue local
    compute. This execution chain fixes the collective launch order by
    ``(layer, window_id)``; await only controls when a launched route is waited
    on and resumed. Recurrent updates are still scanned in window order.
    """

    if str(os.environ.get("STARRYGL_DISABLE_LAYERWISE_DAG", "")).strip().lower() in {"1", "true", "yes", "on"} or not all(
        hasattr(cell, name) for name in ("num_gcn_layers", "compute_gcn_layer", "launch_between_gcn_layers", "finalize_gcn")
    ):
        return run_batch_local_window_scan(
            batch,
            input_project=input_project,
            cell=cell,
            feature_key=feature_key,
            fallback_feature_key=fallback_feature_key,
            persist_state=persist_state,
        )

    windows = [tuple(blocks) for blocks in batch.iter_mfgs()]
    if not windows:
        raise ValueError("batch has no recurrent windows")
    values: list[Tensor] = [
        input_project(_feature_for_window(batch, feature_key, window_id, fallback_feature_key).float())
        for window_id in range(len(windows))
    ]
    comm_stream = _comm_stream_for(values)
    num_layers = int(getattr(cell, "num_gcn_layers"))
    for layer in range(num_layers):
        current_stream = _current_stream_for(values)
        schedule_order = _layer_schedule_order(windows, int(layer), route_first=layer + 1 < num_layers)

        async def run_window_layer(window_id: int, blocks: Sequence[GraphBlock]) -> Tensor:
            block = blocks[min(int(layer), len(blocks) - 1)]
            input_value = _ensure_src_layout(block, values[window_id])
            value = cell.compute_gcn_layer(layer, blocks, input_value)
            if layer + 1 < num_layers:
                handle = cell.launch_between_gcn_layers(
                    layer,
                    blocks,
                    value,
                    stream=comm_stream,
                )
                if str(os.environ.get("STARRYGL_LAYERWISE_IMMEDIATE_WAIT", "")).strip().lower() in {"1", "true", "yes", "on"}:
                    return _wait_layer_handle_sync(handle, current_stream)
                return await _await_layer_handle(handle, current_stream)
            await asyncio.sleep(0.0)
            return value

        scheduled_values = _run_flare_style_coroutines(
            [run_window_layer(window_id, windows[window_id]) for window_id in schedule_order]
        )
        next_values: list[Tensor | None] = [None] * len(windows)
        for window_id, value in zip(schedule_order, scheduled_values):
            next_values[int(window_id)] = value
        if any(value is None for value in next_values):
            raise RuntimeError("layerwise window scan lost a scheduled output")
        values = [value for value in next_values if value is not None]

    materialized: list[_LocalWindowInput] = []
    for value, blocks in zip(values, windows):
        src = cell.finalize_gcn(value)
        state_like = src.get("state_like")
        if state_like is None:
            raise KeyError("decoupled recurrent cell finalize_gcn() must return 'state_like'")
        materialized.append(_LocalWindowInput(src=src, block=blocks[-1], state_like=state_like))

    carried: Tensor | None = None
    final_block: GraphBlock | None = None
    for window in materialized:
        h_prev = _previous_state(
            batch_state=batch.state.get(cell.state_key),
            current=window.state_like,
            carried=carried,
            persist_state=bool(persist_state),
        )
        carried = cell.local_forward(window.block, window.src, {"h_prev": h_prev})
        final_block = window.block
    if carried is None or final_block is None:
        raise ValueError("batch has no recurrent windows")
    embeddings = cell.embedding_from_state(carried) if hasattr(cell, "embedding_from_state") else carried
    return WindowScanResult(embeddings=embeddings, state_embeddings=carried, final_block=final_block)


def _ensure_src_layout(block: GraphBlock, value: Tensor) -> Tensor:
    num_src = int(block.num_src or block.src_nodes.numel())
    if int(value.shape[0]) >= num_src:
        return value
    out = value.new_zeros((num_src, *value.shape[1:]))
    rows = min(int(value.shape[0]), num_src)
    if rows > 0:
        out[:rows] = value[:rows]
    return out


def _layer_schedule_order(windows: Sequence[Sequence[GraphBlock]], layer: int, *, route_first: bool) -> list[int]:
    order = list(range(len(windows)))
    if not route_first or len(order) <= 1:
        return order
    routed: list[int] = []
    local: list[int] = []
    for window_id, blocks in enumerate(windows):
        block = blocks[min(int(layer), len(blocks) - 1)]
        if _needs_layer_exchange(block):
            routed.append(int(window_id))
        else:
            local.append(int(window_id))
    return routed + local


def _needs_layer_exchange(block: GraphBlock) -> bool:
    value = block.cache.get("chunk_limited", False)
    if isinstance(value, Tensor):
        if bool(value.item()):
            return False
    elif bool(value):
        return False
    route = block.route
    if route is None:
        return False
    if isinstance(route, Mapping):
        send_sizes = route.get("send_sizes", ())
        recv_sizes = route.get("recv_sizes", ())
        return bool(sum(int(v) for v in send_sizes) or sum(int(v) for v in recv_sizes))
    send_len = getattr(route, "send_len", 0)
    recv_len = getattr(route, "recv_len", 0)
    return bool(int(send_len) or int(recv_len))


async def _await_layer_handle(handle: Any, stream: torch.cuda.Stream | None) -> Tensor:
    async_wait = getattr(handle, "async_wait", None)
    if callable(async_wait):
        return await async_wait(stream)
    wait_on_stream = getattr(handle, "wait_on_stream", None)
    if callable(wait_on_stream):
        await asyncio.sleep(0.0)
        return wait_on_stream(stream)
    await asyncio.sleep(0.0)
    return handle.wait()


def _wait_layer_handle_sync(handle: Any, stream: torch.cuda.Stream | None) -> Tensor:
    wait_on_stream = getattr(handle, "wait_on_stream", None)
    if callable(wait_on_stream):
        return wait_on_stream(stream)
    return handle.wait()


def _run_flare_style_coroutines(coros: Sequence[Any]) -> list[Tensor]:
    pending: list[tuple[int, Any]] = []
    out: list[Tensor | None] = [None] * len(coros)
    for idx, coro in enumerate(coros):
        if not inspect.iscoroutine(coro):
            raise TypeError(f"expected coroutine, got {type(coro)!r}")
        pending.append((idx, coro))
    remaining = len(pending)
    while remaining > 0:
        current, pending = pending, []
        for idx, coro in current:
            try:
                coro.send(None)
            except StopIteration as exc:
                out[idx] = exc.value
                remaining -= 1
            else:
                pending.append((idx, coro))
    if any(item is None for item in out):
        raise RuntimeError("Flare-style coroutine scan left an unfinished output")
    return [item for item in out if item is not None]


def run_coupled_window_scan(
    batch: Batch,
    *,
    input_project: Callable[[Tensor], Tensor],
    cell: CoupledRecurrentCell,
    feature_key: str = "x",
    fallback_feature_key: str = "feat",
    persist_state: bool = False,
    state_reader: Any | None = None,
    state_materializer: Callable[..., CoupledStateMaterialization | tuple[Tensor, Tensor, Tensor]] | None = None,
    neighbor_state_delay: int = 0,
) -> WindowScanResult:
    """Run a coupled recurrent GNN that reads neighbor previous state.

    The runtime owns state layout conversion: each window receives
    ``src["h_prev"]`` in src layout and ``dst["h_prev"]`` in dst layout before
    local cell computation. Distributed state materialization plugs in through
    ``state_materializer`` or a comm-backed ``state_reader.materialize(...)``.
    """

    carried_owned: Tensor | None = None
    carried_dst: Tensor | None = None
    state_history: list[Tensor] = []
    final_block: GraphBlock | None = None
    delay = max(0, int(neighbor_state_delay))
    external_state_table = _has_external_state_table(batch, cell.state_key)
    for window_id, blocks in enumerate(batch.iter_mfgs()):
        x = input_project(_feature_for_window(batch, feature_key, window_id, fallback_feature_key).float())
        block = blocks[-1]
        owned_prev = _owned_previous_state(
            batch_state=batch.state.get(cell.state_key),
            current=x,
            carried=None if external_state_table else carried_owned,
            persist_state=bool(persist_state),
            state_reader=state_reader,
        )
        if not state_history:
            state_history.append(owned_prev)
        neighbor_owned_prev = state_history[max(0, len(state_history) - 1 - delay)]
        materializer = state_materializer or materialize_coupled_neighbor_state
        materialized = materializer(
            batch=batch,
            blocks=blocks,
            block=block,
            owned_state=neighbor_owned_prev,
            dst_owned_state=owned_prev,
            state_key=cell.state_key,
            state_reader=state_reader,
            prefer_state_reader=bool(external_state_table or state_reader is not None),
        )
        if isinstance(materialized, CoupledStateMaterialization):
            state = materialized
        else:
            src_state, dst_state, dst_rows = materialized
            state = CoupledStateMaterialization(src_state=src_state, dst_state=dst_state, dst_rows=dst_rows)
        src, final_block = cell.materialize(blocks, {"x": x, "h_prev": state.src_state})
        if "h_prev" not in src:
            src = dict(src)
            src["h_prev"] = state.src_state
        updated_dst = cell.local_forward(final_block, src, {"h_prev": state.dst_state})
        carried_dst = updated_dst
        carried_owned = _scatter_dst_state(owned_prev, state.dst_rows, updated_dst, identity_rows=state.dst_rows_identity)
        state_history.append(carried_owned)
    if carried_owned is None or carried_dst is None or final_block is None:
        raise ValueError("batch has no recurrent windows")
    embeddings = cell.embedding_from_state(carried_dst) if hasattr(cell, "embedding_from_state") else carried_dst
    return WindowScanResult(embeddings=embeddings, state_embeddings=carried_owned, final_block=final_block)


def _previous_state(
    *,
    batch_state: Any,
    current: Tensor,
    carried: Tensor | None,
    persist_state: bool,
) -> Tensor:
    if carried is not None and int(carried.shape[0]) == int(current.shape[0]):
        return carried
    if carried is not None:
        return _pad_or_truncate_state(carried, like=current)
    if persist_state and isinstance(batch_state, Tensor) and int(batch_state.shape[0]) >= int(current.shape[0]):
        return batch_state[: int(current.shape[0])].to(device=current.device, dtype=current.dtype)
    if persist_state and isinstance(batch_state, Tensor) and int(batch_state.shape[0]) > 0:
        return _pad_or_truncate_state(batch_state.to(device=current.device, dtype=current.dtype), like=current)
    return current.new_zeros((int(current.shape[0]), int(current.shape[1])))


def _pad_or_truncate_state(state: Tensor, *, like: Tensor) -> Tensor:
    rows = int(like.shape[0])
    if int(state.shape[0]) >= rows:
        return state[:rows].to(device=like.device, dtype=like.dtype)
    out = like.new_zeros((rows, int(state.shape[1])))
    if int(state.shape[0]) > 0:
        out[: int(state.shape[0])] = state.to(device=like.device, dtype=like.dtype)
    return out


def _owned_previous_state(
    *,
    batch_state: Any,
    current: Tensor,
    carried: Tensor | None,
    persist_state: bool,
    state_reader: Any | None = None,
) -> Tensor:
    if carried is not None:
        return carried
    if state_reader is not None and hasattr(state_reader, "read_all_rows"):
        return state_reader.read_all_rows().values.to(device=current.device, dtype=current.dtype)
    if persist_state and isinstance(batch_state, Tensor) and int(batch_state.shape[0]) > 0:
        return batch_state.to(device=current.device, dtype=current.dtype)
    return current.new_zeros((int(current.shape[0]), int(current.shape[1])))


def materialize_coupled_neighbor_state(
    *,
    batch: Batch,
    blocks: Sequence[GraphBlock],
    block: GraphBlock,
    owned_state: Tensor,
    dst_owned_state: Tensor | None = None,
    state_key: str,
    state_reader: Any | None,
    prefer_state_reader: bool = True,
) -> CoupledStateMaterialization:
    del blocks
    dst_owned = owned_state if dst_owned_state is None else dst_owned_state
    table_state = _materialize_from_external_state_table(
        batch=batch,
        block=block,
        state_key=state_key,
        like=owned_state,
    )
    if table_state is not None:
        return table_state
    if prefer_state_reader and state_reader is not None and hasattr(state_reader, "materialize") and _has_node_ids(block):
        src_state = state_reader.materialize(block.src_nodes.long()).values.to(device=owned_state.device, dtype=owned_state.dtype)
        dst_state = state_reader.materialize(block.dst_nodes.long()).values.to(device=dst_owned.device, dtype=dst_owned.dtype)
        dst_rows = _state_rows(dst_owned, block, "dst_state_rows", int(dst_state.shape[0]))
        return CoupledStateMaterialization(src_state=src_state, dst_state=dst_state, dst_rows=dst_rows)
    src_state = _gather_state_rows(owned_state, block, "src_state_rows", _num_src(block))
    dst_read_rows = _state_rows(dst_owned, block, "dst_state_rows", _num_dst(block))
    dst_state = _safe_index_select_rows(dst_owned, dst_read_rows)
    dst_write_rows = _write_state_rows(block, "dst_state_rows", dst_read_rows)
    return CoupledStateMaterialization(
        src_state=src_state,
        dst_state=dst_state,
        dst_rows=dst_write_rows,
        dst_rows_identity=bool(block.cache.get("dst_state_rows_identity", False)),
    )


def _has_external_state_table(batch: Batch, state_key: str) -> bool:
    values = batch.state.get(state_key)
    node_ids = batch.state.get(f"{state_key}_node_ids")
    return isinstance(values, Tensor) and isinstance(node_ids, Tensor) and int(values.shape[0]) == int(node_ids.numel())


def _materialize_from_external_state_table(
    *,
    batch: Batch | None,
    block: GraphBlock,
    state_key: str,
    like: Tensor,
) -> CoupledStateMaterialization | None:
    if batch is None:
        return None
    table = batch.state.get(state_key)
    node_ids = batch.state.get(f"{state_key}_node_ids")
    if not isinstance(table, Tensor) or not isinstance(node_ids, Tensor):
        return None
    if int(table.shape[0]) != int(node_ids.numel()):
        return None
    table = table.to(device=like.device, dtype=like.dtype)
    node_ids = node_ids.to(device=block.src_nodes.device).long()
    src_state, _ = _lookup_state_table(table, node_ids, block.src_nodes.long().to(device=node_ids.device), device=like.device)
    dst_state, dst_rows = _lookup_state_table(table, node_ids, block.dst_nodes.long().to(device=node_ids.device), device=like.device)
    return CoupledStateMaterialization(
        src_state=src_state,
        dst_state=dst_state,
        dst_rows=dst_rows.to(device=like.device),
    )


def _lookup_state_table(
    table: Tensor,
    node_ids: Tensor,
    query: Tensor,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    if int(query.numel()) == 0:
        return table.new_empty((0, int(table.shape[1]))), torch.empty(0, dtype=torch.long, device=device)
    order = torch.argsort(node_ids)
    sorted_ids = node_ids.index_select(0, order)
    pos = torch.searchsorted(sorted_ids, query.long())
    in_range = pos < int(sorted_ids.numel())
    found = torch.zeros_like(in_range, dtype=torch.bool)
    if bool(torch.any(in_range).item()):
        found[in_range] = sorted_ids.index_select(0, pos[in_range]) == query[in_range]
    rows = torch.full((int(query.numel()),), -1, dtype=torch.long, device=node_ids.device)
    if bool(torch.any(found).item()):
        rows[found] = order.index_select(0, pos[found])
    out = table.new_zeros((int(query.numel()), int(table.shape[1])))
    if bool(torch.any(found).item()):
        found_rows = rows[found].to(device=table.device).long()
        out[found.to(device=table.device)] = table.index_select(0, found_rows)
    return out.to(device=device), rows.to(device=device)


def _gather_state_rows(state: Tensor, block: GraphBlock, key: str, count: int) -> Tensor:
    if bool(block.cache.get(f"{key}_identity", False)) and int(count) == int(state.shape[0]):
        return state
    return _safe_index_select_rows(state, _state_rows(state, block, key, count))


def _state_rows(state: Tensor, block: GraphBlock, key: str, count: int) -> Tensor:
    rows = block.cache.get(key)
    if isinstance(rows, Tensor):
        rows = rows.to(device=state.device).long()
        if int(rows.numel()) == 0:
            return rows
        if int(rows.max().item()) < int(state.shape[0]):
            return rows
        if int(state.shape[0]) == int(count) or int(state.shape[0]) == _num_src(block):
            return torch.arange(int(count), dtype=torch.long, device=state.device)
        return rows
    count = min(int(count), int(state.shape[0]))
    return torch.arange(count, dtype=torch.long, device=state.device)


def _write_state_rows(block: GraphBlock, key: str, fallback: Tensor) -> Tensor:
    rows = block.cache.get(key)
    if isinstance(rows, Tensor) and int(rows.numel()) == int(fallback.numel()):
        return rows.to(device=fallback.device).long()
    return fallback


def _safe_index_select_rows(state: Tensor, rows: Tensor) -> Tensor:
    if int(rows.numel()) == 0:
        return state.new_empty((0, int(state.shape[1])))
    present = rows < int(state.shape[0])
    if bool(torch.all(present).item()):
        return state.index_select(0, rows)
    out = state.new_zeros((int(rows.numel()), int(state.shape[1])))
    if bool(torch.any(present).item()):
        out[present] = state.index_select(0, rows[present])
    return out


def _scatter_dst_state(state: Tensor, rows: Tensor, values: Tensor, *, identity_rows: bool = False) -> Tensor:
    rows = rows.to(device=state.device).long()
    if int(rows.numel()) == 0:
        return state
    valid = rows >= 0
    if not bool(torch.all(valid).item()):
        if not bool(torch.any(valid).item()):
            return state
        values = values.index_select(0, torch.nonzero(valid, as_tuple=True)[0].to(device=values.device))
        rows = rows[valid]
    if bool(identity_rows) and int(rows.numel()) == int(state.shape[0]) and tuple(values.shape) == tuple(state.shape):
        return values.to(device=state.device, dtype=state.dtype)
    target_rows = int(rows.max().item()) + 1
    if target_rows > int(state.shape[0]):
        out = state.new_zeros((target_rows, int(state.shape[1])))
        out[: int(state.shape[0])] = state
    else:
        out = state.clone()
    out.index_copy_(0, rows, values.to(device=state.device, dtype=state.dtype))
    return out


def _num_src(block: GraphBlock) -> int:
    return int(block.num_src) if block.num_src is not None else int(block.src_nodes.numel())


def _num_dst(block: GraphBlock) -> int:
    return int(block.num_dst) if block.num_dst is not None else int(block.dst_nodes.numel())


def _has_node_ids(block: GraphBlock) -> bool:
    return int(block.src_nodes.numel()) > 0 and int(block.dst_nodes.numel()) > 0


def _feature_for_window(batch: Batch, key: str, window_id: int, fallback_key: str) -> Tensor:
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


def _detach_mapping_to_cpu(values: Mapping[str, Tensor]) -> Mapping[str, Tensor]:
    return {
        name: value.detach().to(device="cpu") if isinstance(value, Tensor) and value.device.type != "cpu" else value.detach()
        for name, value in values.items()
        if isinstance(value, Tensor)
    }


def _mapping_to_device(values: Mapping[str, Tensor], device: torch.device) -> Mapping[str, Tensor]:
    return {name: value.to(device=device, non_blocking=True) for name, value in values.items()}


def _window_cache_keys(batch: Batch) -> list[tuple[int, int, int, int] | None]:
    target = batch.targets.get("runtime") if isinstance(batch.targets, Mapping) else None
    if not isinstance(target, Mapping):
        return []
    snapshot_ids = target.get("window_snapshot_ids")
    chunk_limits = target.get("window_chunk_limits")
    chunk_range = None
    if batch.meta is not None:
        chunk_range = batch.meta.values.get("runtime_chunk_range")
    if not isinstance(snapshot_ids, Tensor) or not isinstance(chunk_limits, Tensor) or chunk_range is None:
        return []
    begin, end = int(chunk_range[0]), int(chunk_range[1])
    ids = snapshot_ids.long().view(-1).tolist()
    limits = chunk_limits.long().view(-1).tolist()
    return [(int(sid), int(limit), begin, end) for sid, limit in zip(ids, limits)]


__all__ = [
    "BatchLocalRecurrentCell",
    "CoupledStateMaterialization",
    "CoupledRecurrentCell",
    "WindowScanResult",
    "materialize_coupled_neighbor_state",
    "run_batch_local_window_scan",
    "run_cached_streaming_window_scan",
    "run_coupled_window_scan",
    "run_decoupled_window_dag_scan",
    "run_streaming_window_scan",
]
