from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from starrygl.utils.route import (
    DIST_INDEX_LOC_BITS,
    DIST_INDEX_LOC_MASK,
    build_state_write_mask,
    build_state_write_routes_for_rank,
    dist_loc,
)

PREPARE_FORMAT = "starrygl_prepare_v1"
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class PrepareConfig:
    world_size: int
    chunks_per_rank: int = 1
    num_time_slices: int | None = None
    time_ptr_2: Tensor | None = None
    time_split: str = "equal_edges"
    target_batch_size: int | None = None
    partition_backend: str = "speed_partition"
    speed_partition_beta: float = 0.1
    speed_partition_topk_ratio: float = 0.01
    speed_partition_topk_type: str = "degree"
    temporal_csr_bidirectional: bool = False
    temporal_csr_shared: bool = False
    split_ratios: tuple[float, float, float] = (1.0, 0.0, 0.0)
    include_state_write_routes: bool = True
    include_event_view: bool = True
    include_temporal_csr: bool = True
    include_snapshot_csc: bool = True
    profile_prepare: bool = False

    def __post_init__(self) -> None:
        if self.world_size < 1:
            raise ValueError("world_size must be >= 1")
        if self.chunks_per_rank < 1:
            raise ValueError("chunks_per_rank must be >= 1")
        if self.time_split not in {"equal_edges", "batch", "adaptive_batch"}:
            raise ValueError("time_split must be one of: equal_edges, batch, adaptive_batch")
        if self.time_split in {"batch", "adaptive_batch"}:
            if self.target_batch_size is None or int(self.target_batch_size) < 1:
                raise ValueError("target_batch_size must be >= 1 for batch time splitting")
        if self.partition_backend not in {"speed_partition", "round_robin"}:
            raise ValueError("partition_backend must be speed_partition or round_robin")
        if len(self.split_ratios) != 3:
            raise ValueError("split_ratios must have three values: train, val, test")
        if any(float(v) < 0 for v in self.split_ratios):
            raise ValueError("split_ratios must be non-negative")
        if sum(float(v) for v in self.split_ratios) <= 0:
            raise ValueError("split_ratios must contain at least one positive value")


@dataclass(frozen=True)
class Route:
    send_sizes: tuple[int, ...]
    recv_sizes: tuple[int, ...]
    send_index: Tensor | None = None
    recv_src_row: Tensor | None = None
    ticket: int | None = None

    @property
    def send_len(self) -> int:
        return int(sum(self.send_sizes))

    @property
    def recv_len(self) -> int:
        return int(sum(self.recv_sizes))

    def as_dict(self) -> dict[str, Any]:
        return {
            "send_sizes": list(self.send_sizes),
            "recv_sizes": list(self.recv_sizes),
            "send_index": _clone_long_or_none(self.send_index),
            "recv_src_row": _clone_long_or_none(self.recv_src_row),
            "ticket": self.ticket,
        }


@dataclass(frozen=True)
class PreparedViews:
    partition: dict[str, Tensor]
    time_ptr_2: Tensor
    event_views: list[dict[str, Any]]
    temporal_csr_view: dict[str, Any]
    snapshot_csc_views: list[dict[str, Any]]
    split_time_ptr_2: dict[str, Tensor] = field(default_factory=dict)
    split_ranges: dict[str, tuple[int, int]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "format": PREPARE_FORMAT,
            "partition": self.partition,
            "time_ptr_2": self.time_ptr_2,
            "event_views": self.event_views,
            "temporal_csr_view": self.temporal_csr_view,
            "snapshot_csc_views": self.snapshot_csc_views,
            "split_time_ptr_2": self.split_time_ptr_2,
            "split_ranges": dict(self.split_ranges),
            "meta": dict(self.meta),
        }


def prepare_graph_views(
    *,
    src: Tensor,
    dst: Tensor,
    ts: Tensor | None = None,
    num_nodes: int | None = None,
    config: PrepareConfig,
    edge_ids: Tensor | None = None,
    split_labels: Tensor | None = None,
    node_master: Tensor | None = None,
    edge_master: Tensor | None = None,
    hot_node_ids: Tensor | None = None,
) -> PreparedViews:
    """Build the first StarryGL prepare artifacts.

    This is the target-package prepare skeleton. It creates the three physical
    views needed by event, full-graph/chunk, and snapshot/route execution while
    keeping the implementation tensorized and independent of old public APIs.
    """

    src = src.long().cpu().contiguous()
    dst = dst.long().cpu().contiguous()
    ts = None if ts is None else ts.cpu().contiguous()
    edge_count = int(src.numel())
    if int(dst.numel()) != edge_count:
        raise ValueError("src and dst must have the same length")
    if edge_ids is None:
        edge_ids = torch.arange(edge_count, dtype=torch.long)
    else:
        edge_ids = edge_ids.long().cpu().contiguous()
    if int(edge_ids.numel()) != edge_count:
        raise ValueError("edge_ids must have one value per edge")
    if split_labels is not None:
        split_labels = split_labels.long().cpu().contiguous()
        if int(split_labels.numel()) != edge_count:
            raise ValueError("split_labels must have one value per edge")
    if num_nodes is None:
        max_node = int(torch.cat((src, dst)).max().item()) if edge_count else -1
        num_nodes = max_node + 1
    num_nodes = int(num_nodes)
    profile = bool(config.profile_prepare)
    stage_time = time.perf_counter()

    def mark(stage: str) -> None:
        nonlocal stage_time
        if not profile:
            return
        now = time.perf_counter()
        print(f"[prepare] {stage}: {now - stage_time:.3f}s", flush=True)
        stage_time = now

    split_ranges = _resolve_split_ranges(edge_count=edge_count, ts=ts, config=config, split_labels=split_labels)
    split_time_ptr_2 = _resolve_split_time_ptr_2(
        edge_count=edge_count,
        ts=ts,
        config=config,
        split_ranges=split_ranges,
    )
    time_ptr_2 = (
        _resolve_time_ptr_2(edge_count=edge_count, ts=ts, config=config)
        if config.time_ptr_2 is not None
        else _concat_time_ptr_2(split_time_ptr_2)
    )
    mark("time_split")
    node_master, edge_master, hot_node_ids, node_is_hot = _resolve_partition(
        src=src,
        dst=dst,
        ts=ts,
        num_nodes=num_nodes,
        config=config,
        node_master=node_master,
        edge_master=edge_master,
        hot_node_ids=hot_node_ids,
    )
    mark("partition")
    node_to_chunk = _assign_chunks_within_master(
        src=src,
        dst=dst,
        node_master=node_master,
        chunks_per_rank=int(config.chunks_per_rank),
    )
    edge_chunk = node_to_chunk.index_select(0, dst)
    node_dist_index = _build_node_dist_index(
        node_master=node_master,
        hot_node_ids=hot_node_ids,
        node_is_hot=node_is_hot,
    )
    edge_dist_index = _build_dist_index(edge_master)
    mark("chunk_and_dist_index")
    partition = {
        "node_dist_index": node_dist_index,
        "edge_dist_index": edge_dist_index,
        "hot_node_ids": hot_node_ids,
        "hot_node_owner_index": node_dist_index.index_select(0, hot_node_ids) if int(hot_node_ids.numel()) else torch.empty(0, dtype=torch.long),
        "hot_count": torch.tensor(int(hot_node_ids.numel()), dtype=torch.long),
        "node_is_hot": node_is_hot,
        "node_to_chunk": node_to_chunk,
        "edge_chunk": edge_chunk,
    }
    if bool(config.include_event_view):
        state_write_mask = build_state_write_mask(
            src=src,
            dst=dst,
            time_ptr_2=time_ptr_2,
            num_nodes=num_nodes,
        )
        mark("state_write_mask")
        global_dst_pool = torch.unique(dst, sorted=True) if edge_count else torch.empty(0, dtype=torch.long)
        mark("global_dst_pool")
        event_views = [
            _build_event_view_for_rank(
                rank=rank,
                src=src,
                dst=dst,
                ts=ts,
                edge_master=edge_master,
                time_ptr_2=time_ptr_2,
                split_time_ptr_2=split_time_ptr_2,
                state_write_mask=state_write_mask,
                node_dist_index=node_dist_index,
                node_is_hot=node_is_hot,
                hot_node_ids=hot_node_ids,
                global_dst_pool=global_dst_pool,
                world_size=int(config.world_size),
                include_state_write_routes=bool(config.include_state_write_routes),
            )
            for rank in range(int(config.world_size))
        ]
    else:
        event_views = []
    mark("event_views")
    if bool(config.include_temporal_csr):
        temporal_csr_view = _build_temporal_csr_view(
            src=src,
            dst=dst,
            ts=ts,
            edge_ids=edge_ids,
            node_dist_index=node_dist_index,
            edge_dist_index=edge_dist_index,
            edge_master=edge_master,
            node_to_chunk=node_to_chunk,
            edge_chunk=edge_chunk,
            time_ptr_2=time_ptr_2,
            num_nodes=num_nodes,
            bidirectional=bool(config.temporal_csr_bidirectional),
            shared=bool(config.temporal_csr_shared),
            node_is_hot=node_is_hot,
        )
    else:
        temporal_csr_view = {}
    mark("temporal_csr_view")
    if bool(config.include_snapshot_csc):
        snapshot_csc_views = _build_snapshot_csc_views(
            src=src,
            dst=dst,
            ts=ts,
            edge_ids=edge_ids,
            edge_dist_index=edge_dist_index,
            edge_master=edge_master,
            node_master=node_master,
            hot_node_ids=hot_node_ids,
            node_is_hot=node_is_hot,
            node_to_chunk=node_to_chunk,
            time_ptr_2=time_ptr_2,
            num_nodes=num_nodes,
            world_size=int(config.world_size),
        )
    else:
        snapshot_csc_views = []
    mark("snapshot_csc_views")
    return PreparedViews(
        partition=partition,
        time_ptr_2=time_ptr_2,
        event_views=event_views,
        temporal_csr_view=temporal_csr_view,
        snapshot_csc_views=snapshot_csc_views,
        split_time_ptr_2=split_time_ptr_2,
        split_ranges=split_ranges,
        meta={
            "world_size": int(config.world_size),
            "chunks_per_rank": int(config.chunks_per_rank),
            "num_nodes": num_nodes,
            "num_edges": edge_count,
            "time_split": config.time_split,
            "target_batch_size": config.target_batch_size,
            "split_ratios": tuple(float(v) for v in config.split_ratios),
            "split_source": "labels" if split_labels is not None else "ratios",
            "split_ranges": dict(split_ranges),
            "partition_backend": config.partition_backend,
            "speed_partition_beta": float(config.speed_partition_beta),
            "speed_partition_topk_ratio": float(config.speed_partition_topk_ratio),
            "speed_partition_topk_type": str(config.speed_partition_topk_type),
            "include_event_view": bool(config.include_event_view),
            "include_temporal_csr": bool(config.include_temporal_csr),
            "temporal_csr_bidirectional": bool(config.temporal_csr_bidirectional),
            "temporal_csr_shared": bool(config.temporal_csr_shared),
            "include_snapshot_csc": bool(config.include_snapshot_csc),
        },
    )


def _resolve_time_ptr_2(*, edge_count: int, ts: Tensor | None, config: PrepareConfig) -> Tensor:
    if config.time_ptr_2 is not None:
        ptr = config.time_ptr_2.long().cpu().contiguous()
        if ptr.dim() != 2 or int(ptr.size(1)) != 2:
            raise ValueError("time_ptr_2 must have shape [num_slices, 2]")
        return ptr
    if config.time_split == "batch":
        return _batch_time_ptr_2(edge_count=edge_count, target_batch_size=int(config.target_batch_size))
    if config.time_split == "adaptive_batch":
        if ts is None:
            raise ValueError("adaptive_batch time splitting requires ts")
        return _adaptive_batch_time_ptr_2(
            edge_count=edge_count,
            ts=ts,
            target_batch_size=int(config.target_batch_size),
        )
    slices = int(config.num_time_slices or 1)
    if slices < 1:
        raise ValueError("num_time_slices must be >= 1")
    if edge_count == 0:
        return torch.zeros((slices, 2), dtype=torch.long)
    if ts is None:
        bounds = torch.linspace(0, edge_count, steps=slices + 1).round().long()
    else:
        # Lightweight adaptive split: equal edge-count windows after timestamp order.
        # The caller is expected to pass edges sorted by time for hot paths.
        del ts
        bounds = torch.linspace(0, edge_count, steps=slices + 1).round().long()
    return torch.stack((bounds[:-1], bounds[1:]), dim=1).long().contiguous()


def _resolve_split_ranges(
    *,
    edge_count: int,
    ts: Tensor | None,
    config: PrepareConfig,
    split_labels: Tensor | None = None,
) -> dict[str, tuple[int, int]]:
    edge_count = int(edge_count)
    if split_labels is not None:
        return _split_ranges_from_labels(split_labels.long().cpu().contiguous(), edge_count=edge_count)
    ratios = torch.tensor(tuple(float(v) for v in config.split_ratios), dtype=torch.float64)
    ratios = ratios / ratios.sum()
    if edge_count == 0:
        return {name: (0, 0) for name in SPLIT_NAMES}
    first = int(round(float(ratios[0].item()) * edge_count))
    second = int(round(float((ratios[0] + ratios[1]).item()) * edge_count))
    first = max(0, min(edge_count, first))
    second = max(first, min(edge_count, second))
    if ts is not None:
        first = _move_boundary_off_equal_ts(ts=ts, boundary=first, low=0, high=edge_count)
        second = _move_boundary_off_equal_ts(ts=ts, boundary=second, low=first, high=edge_count)
    return {
        "train": (0, int(first)),
        "val": (int(first), int(second)),
        "test": (int(second), edge_count),
    }


def _split_ranges_from_labels(labels: Tensor, *, edge_count: int) -> dict[str, tuple[int, int]]:
    if int(labels.numel()) != int(edge_count):
        raise ValueError("split_labels must have one value per edge")
    if int(edge_count) == 0:
        return {name: (0, 0) for name in SPLIT_NAMES}
    train_count = int((labels == 0).sum().item())
    val_count = int((labels == 1).sum().item())
    test_count = int((labels == 2).sum().item())
    if train_count + val_count + test_count != int(edge_count):
        raise ValueError("split_labels may only contain 0=train, 1=val, 2=test")
    expected = torch.cat(
        (
            torch.zeros(train_count, dtype=labels.dtype),
            torch.ones(val_count, dtype=labels.dtype),
            torch.full((test_count,), 2, dtype=labels.dtype),
        ),
        dim=0,
    )
    if not torch.equal(labels, expected):
        raise ValueError("split_labels must be contiguous in train/val/test order after timestamp sorting")
    train_end = train_count
    val_end = train_count + val_count
    return {
        "train": (0, train_end),
        "val": (train_end, val_end),
        "test": (val_end, int(edge_count)),
    }


def _move_boundary_off_equal_ts(*, ts: Tensor, boundary: int, low: int, high: int) -> int:
    boundary = int(boundary)
    low = int(low)
    high = int(high)
    if boundary <= low or boundary >= high:
        return max(low, min(high, boundary))
    if ts[boundary - 1].item() != ts[boundary].item():
        return boundary
    value = ts[boundary].item()
    window = ts[low:high]
    left = low + int(torch.searchsorted(window, torch.as_tensor(value, dtype=window.dtype), right=False).item())
    right = low + int(torch.searchsorted(window, torch.as_tensor(value, dtype=window.dtype), right=True).item())
    if left == low:
        return right
    if right == high:
        return left
    return left if boundary - left <= right - boundary else right


def _resolve_split_time_ptr_2(
    *,
    edge_count: int,
    ts: Tensor | None,
    config: PrepareConfig,
    split_ranges: dict[str, tuple[int, int]],
) -> dict[str, Tensor]:
    if config.time_ptr_2 is not None:
        ptr = _resolve_time_ptr_2(edge_count=edge_count, ts=ts, config=config)
        return _split_time_ptr_2_by_rows(ptr=ptr, split_ratios=config.split_ratios)
    return {
        name: _resolve_range_time_ptr_2(split=name, begin=begin, end=end, ts=ts, config=config)
        for name, (begin, end) in split_ranges.items()
    }


def _resolve_range_time_ptr_2(*, split: str, begin: int, end: int, ts: Tensor | None, config: PrepareConfig) -> Tensor:
    begin = int(begin)
    end = int(end)
    edge_count = end - begin
    if edge_count <= 0:
        return torch.empty((0, 2), dtype=torch.long)
    if config.time_split == "batch":
        local = _batch_time_ptr_2(edge_count=edge_count, target_batch_size=int(config.target_batch_size))
    elif config.time_split == "adaptive_batch" and split == "train":
        if ts is None:
            raise ValueError("adaptive_batch time splitting requires ts")
        local = _adaptive_batch_time_ptr_2(
            edge_count=edge_count,
            ts=ts[begin:end],
            target_batch_size=int(config.target_batch_size),
        )
    elif config.time_split == "adaptive_batch":
        local = _batch_time_ptr_2(edge_count=edge_count, target_batch_size=int(config.target_batch_size))
    else:
        slices = int(config.num_time_slices or 1)
        local = _equal_edge_time_ptr_2(edge_count=edge_count, slices=slices)
    return local + begin


def _equal_edge_time_ptr_2(*, edge_count: int, slices: int) -> Tensor:
    if int(edge_count) <= 0:
        return torch.empty((0, 2), dtype=torch.long)
    bounds = torch.linspace(0, int(edge_count), steps=int(slices) + 1).round().long()
    return torch.stack((bounds[:-1], bounds[1:]), dim=1).long().contiguous()


def _clip_time_ptr_2(*, ptr: Tensor, begin: int, end: int) -> Tensor:
    rows = []
    begin = int(begin)
    end = int(end)
    for left, right in ptr.tolist():
        left = max(int(left), begin)
        right = min(int(right), end)
        if right > left:
            rows.append((left, right))
    return torch.tensor(rows, dtype=torch.long) if rows else torch.empty((0, 2), dtype=torch.long)


def _select_time_ptr_2_rows(*, ptr: Tensor, begin: int, end: int) -> Tensor:
    begin = int(begin)
    end = int(end)
    if int(ptr.numel()) == 0:
        return torch.empty((0, 2), dtype=torch.long)
    ptr = ptr.long().cpu().contiguous()
    keep = (ptr[:, 0] >= begin) & (ptr[:, 1] <= end)
    return ptr[keep].clone().long().contiguous()


def _split_time_ptr_2_by_rows(*, ptr: Tensor, split_ratios: tuple[float, float, float]) -> dict[str, Tensor]:
    ptr = ptr.long().cpu().contiguous()
    count = int(ptr.shape[0])
    if count == 0:
        return {name: torch.empty((0, 2), dtype=torch.long) for name in SPLIT_NAMES}
    ratios = torch.tensor(tuple(float(v) for v in split_ratios), dtype=torch.float64)
    ratios = ratios / ratios.sum()
    first = max(0, min(count, int(round(float(ratios[0].item()) * count))))
    second = max(first, min(count, int(round(float((ratios[0] + ratios[1]).item()) * count))))
    return {
        "train": ptr[:first].clone(),
        "val": ptr[first:second].clone(),
        "test": ptr[second:].clone(),
    }


def _concat_time_ptr_2(split_time_ptr_2: dict[str, Tensor]) -> Tensor:
    chunks = [split_time_ptr_2[name] for name in SPLIT_NAMES if int(split_time_ptr_2[name].numel()) > 0]
    return torch.cat(chunks, dim=0).long().contiguous() if chunks else torch.empty((0, 2), dtype=torch.long)


def _batch_time_ptr_2(*, edge_count: int, target_batch_size: int) -> Tensor:
    if edge_count == 0:
        return torch.zeros((0, 2), dtype=torch.long)
    bounds = torch.arange(0, int(edge_count), int(target_batch_size), dtype=torch.long)
    if int(bounds[-1].item()) != int(edge_count):
        bounds = torch.cat((bounds, torch.tensor([int(edge_count)], dtype=torch.long)), dim=0)
    return torch.stack((bounds[:-1], bounds[1:]), dim=1).long().contiguous()


def _adaptive_batch_time_ptr_2(*, edge_count: int, ts: Tensor, target_batch_size: int) -> Tensor:
    if edge_count == 0:
        return torch.zeros((0, 2), dtype=torch.long)
    ts = ts.cpu().contiguous()
    if int(ts.numel()) != int(edge_count):
        raise ValueError("ts must have one value per edge")
    rows: list[tuple[int, int]] = []
    begin = 0
    while begin < int(edge_count):
        target = min(begin + int(target_batch_size), int(edge_count))
        if target == int(edge_count):
            end = target
        else:
            left = target
            while left > begin and ts[left - 1].item() == ts[left].item():
                left -= 1
            right = target
            while right < int(edge_count) and ts[right - 1].item() == ts[right].item():
                right += 1
            if left == begin:
                end = right
            elif right == int(edge_count):
                end = left
            else:
                end = left if target - left < right - target else right
        rows.append((begin, end))
        begin = end
    return torch.tensor(rows, dtype=torch.long)


def _resolve_partition(
    *,
    src: Tensor,
    dst: Tensor,
    ts: Tensor | None,
    num_nodes: int,
    config: PrepareConfig,
    node_master: Tensor | None,
    edge_master: Tensor | None,
    hot_node_ids: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if (
        int(config.world_size) > 1
        and node_master is None
        and edge_master is None
        and hot_node_ids is None
        and config.partition_backend == "speed_partition"
    ):
        speed = _run_speed_partition(src=src, dst=dst, ts=ts, num_nodes=num_nodes, config=config)
        if speed is not None:
            node_master = speed["node_master"].long().cpu().contiguous()
            edge_master = speed["edge_owner"].long().cpu().contiguous()
            hot_node_ids = speed.get("hot_node_ids", torch.empty(0, dtype=torch.long)).long().cpu().contiguous()
    if node_master is None:
        node_master = torch.arange(num_nodes, dtype=torch.long) % int(config.world_size)
    else:
        node_master = node_master.long().cpu().contiguous()
    if int(node_master.numel()) != int(num_nodes):
        raise ValueError("node_master must have one value per node")
    if edge_master is None:
        edge_master = node_master.index_select(0, dst.long())
    else:
        edge_master = edge_master.long().cpu().contiguous()
    if int(edge_master.numel()) != int(src.numel()):
        raise ValueError("edge_master must have one value per edge")
    if hot_node_ids is None:
        hot_node_ids = torch.empty(0, dtype=torch.long)
    else:
        hot_node_ids = hot_node_ids.long().cpu().contiguous()
    node_is_hot = torch.zeros(int(num_nodes), dtype=torch.bool)
    if int(hot_node_ids.numel()) > 0:
        node_is_hot[hot_node_ids] = True
    return node_master, edge_master, hot_node_ids, node_is_hot


def _run_speed_partition(*, src: Tensor, dst: Tensor, ts: Tensor | None, num_nodes: int, config: PrepareConfig) -> Mapping[str, Tensor] | None:
    try:
        mod = importlib.import_module("starrygl.native.lib.libstarrygl_sampler")
    except Exception:
        return None
    ts_arg = torch.arange(int(src.numel()), dtype=torch.float64) if ts is None else ts.to(torch.float64).cpu().contiguous()
    return mod.speed_partition(
        src.long().cpu().contiguous(),
        dst.long().cpu().contiguous(),
        ts_arg,
        int(num_nodes),
        int(config.world_size),
        float(config.speed_partition_beta),
        float(config.speed_partition_topk_ratio),
        str(config.speed_partition_topk_type),
    )


def _assign_chunks_within_master(*, src: Tensor, dst: Tensor, node_master: Tensor, chunks_per_rank: int) -> Tensor:
    world_size = int(node_master.max().item()) + 1 if int(node_master.numel()) else 1
    out = torch.empty_like(node_master, dtype=torch.long)
    for rank in range(world_size):
        nodes = (node_master == rank).nonzero(as_tuple=True)[0]
        if int(nodes.numel()) == 0:
            continue
        local_chunk = _metis_partition_subset(
            src=src,
            dst=dst,
            nodes=nodes,
            num_nodes=int(node_master.numel()),
            num_parts=int(chunks_per_rank),
        )
        out[nodes] = int(rank) * int(chunks_per_rank) + local_chunk
    return out.long().contiguous()


def _metis_partition_subset(*, src: Tensor, dst: Tensor, nodes: Tensor, num_nodes: int, num_parts: int) -> Tensor:
    nodes = nodes.long().cpu().contiguous()
    if int(num_parts) <= 1:
        return torch.zeros(int(nodes.numel()), dtype=torch.long)
    if int(nodes.numel()) < int(num_parts):
        return torch.arange(int(nodes.numel()), dtype=torch.long) % int(num_parts)
    local = torch.full((int(num_nodes),), -1, dtype=torch.long)
    local[nodes] = torch.arange(int(nodes.numel()), dtype=torch.long)
    local_src = local.index_select(0, src.long())
    local_dst = local.index_select(0, dst.long())
    keep = (local_src >= 0) & (local_dst >= 0)
    if not bool(keep.any()):
        return torch.arange(int(nodes.numel()), dtype=torch.long) % int(num_parts)
    edge_ids = keep.nonzero(as_tuple=True)[0]
    return _run_metis_partition(
        src=local_src.index_select(0, edge_ids),
        dst=local_dst.index_select(0, edge_ids),
        num_nodes=int(nodes.numel()),
        num_parts=int(num_parts),
    )


def _run_metis_partition(*, src: Tensor, dst: Tensor, num_nodes: int, num_parts: int) -> Tensor:
    try:
        import dgl

        graph = dgl.graph((src.cpu(), dst.cpu()), num_nodes=int(num_nodes))
        graph = dgl.to_bidirected(graph, copy_ndata=False)
        return dgl.metis_partition_assignment(graph, int(num_parts)).long().cpu().contiguous()
    except Exception:
        return torch.arange(int(num_nodes), dtype=torch.long) % int(num_parts)


def _build_event_view_for_rank(
    *,
    rank: int,
    src: Tensor,
    dst: Tensor,
    ts: Tensor | None,
    edge_master: Tensor,
    time_ptr_2: Tensor,
    split_time_ptr_2: dict[str, Tensor],
    state_write_mask: Tensor,
    node_dist_index: Tensor,
    node_is_hot: Tensor,
    hot_node_ids: Tensor,
    global_dst_pool: Tensor,
    world_size: int,
    include_state_write_routes: bool,
) -> dict[str, Any]:
    mask = edge_master == int(rank)
    local_global = mask.nonzero(as_tuple=True)[0].long()
    local_dst = dst.index_select(0, local_global)
    local_pos = torch.full((int(edge_master.numel()),), -1, dtype=torch.long)
    local_pos[local_global] = torch.arange(int(local_global.numel()), dtype=torch.long)
    row = {
        "rank": int(rank),
        "edge_ids": local_global,
        "src": src.index_select(0, local_global),
        "dst": local_dst,
        "ts": ts.index_select(0, local_global) if ts is not None else torch.empty(0, dtype=torch.float32),
        "dst_pool": torch.unique(local_dst, sorted=True) if int(local_dst.numel()) else torch.empty(0, dtype=torch.long),
        "global_dst_pool": global_dst_pool,
        "hot_node_ids": hot_node_ids.long(),
        "time_ptr_2": _localize_time_ptr_2(time_ptr_2=time_ptr_2, local_global=local_global, local_pos=local_pos),
        "split_time_ptr_2": {
            name: _localize_time_ptr_2(time_ptr_2=ptr, local_global=local_global, local_pos=local_pos)
            for name, ptr in split_time_ptr_2.items()
        },
        "state_write_mask": state_write_mask.index_select(0, local_global),
    }
    if include_state_write_routes:
        row["state_write_routes"] = build_state_write_routes_for_rank(
            rank=rank,
            edge_master=edge_master,
            local_global=local_global,
            local_pos=local_pos,
            src=src,
            dst=dst,
            time_ptr_2=time_ptr_2,
            state_write_mask=state_write_mask,
            node_dist_index=node_dist_index,
            node_is_hot=node_is_hot,
            world_size=world_size,
            hot=False,
        )
        row["hot_state_write_events"] = build_state_write_routes_for_rank(
            rank=rank,
            edge_master=edge_master,
            local_global=local_global,
            local_pos=local_pos,
            src=src,
            dst=dst,
            time_ptr_2=time_ptr_2,
            state_write_mask=state_write_mask,
            node_dist_index=node_dist_index,
            node_is_hot=node_is_hot,
            world_size=world_size,
            hot=True,
        )
    return row


def _localize_time_ptr_2(*, time_ptr_2: Tensor, local_global: Tensor, local_pos: Tensor) -> Tensor:
    if int(time_ptr_2.numel()) == 0:
        return torch.empty((0, 2), dtype=torch.long)
    if int(local_global.numel()) == 0:
        return torch.zeros((int(time_ptr_2.shape[0]), 2), dtype=torch.long)
    bounds = time_ptr_2.long().reshape(-1)
    pos = torch.searchsorted(local_global.long().contiguous(), bounds, right=False)
    return pos.reshape(int(time_ptr_2.shape[0]), 2).long().contiguous()


def _build_temporal_csr_view(
    *,
    src: Tensor,
    dst: Tensor,
    ts: Tensor | None,
    edge_ids: Tensor,
    node_dist_index: Tensor,
    edge_dist_index: Tensor,
    edge_master: Tensor,
    node_to_chunk: Tensor,
    edge_chunk: Tensor,
    time_ptr_2: Tensor,
    num_nodes: int,
    bidirectional: bool,
    shared: bool,
    node_is_hot: Tensor,
) -> dict[str, Any]:
    if bidirectional:
        edge_rows = torch.arange(int(src.numel()), dtype=torch.long)
        view_src = torch.stack((src, dst), dim=1).reshape(-1)
        view_dst = torch.stack((dst, src), dim=1).reshape(-1)
        view_ts = torch.stack((ts, ts), dim=1).reshape(-1) if ts is not None else None
        view_edge_rows = torch.stack((edge_rows, edge_rows), dim=1).reshape(-1)
        view_edge_ids = torch.stack((edge_ids, edge_ids), dim=1).reshape(-1)
        view_edge_master = torch.stack((edge_master, edge_master), dim=1).reshape(-1)
        reverse_edge_chunk = node_to_chunk.index_select(0, src)
        view_edge_chunk = torch.stack((edge_chunk, reverse_edge_chunk), dim=1).reshape(-1)
    else:
        view_src = src
        view_dst = dst
        view_ts = ts
        view_edge_rows = torch.arange(int(src.numel()), dtype=torch.long)
        view_edge_ids = edge_ids
        view_edge_master = edge_master
        view_edge_chunk = edge_chunk
    indptr, indices, order = _compressed(primary=view_src, indices=view_dst, num_nodes=num_nodes)
    return {
        "format": "temporal_csr",
        "bidirectional": bool(bidirectional),
        "shared": bool(shared),
        "indptr": indptr,
        "indices": indices,
        "edge_order": order,
        "edge_ids": view_edge_ids,
        "ts": view_ts if view_ts is not None else torch.empty(0, dtype=torch.float32),
        "src": view_src,
        "dst": view_dst,
        "time_ptr_2": time_ptr_2,
        "node_dist_index": node_dist_index,
        "edge_dist_index": edge_dist_index.index_select(0, view_edge_rows),
        "node_chunk": node_to_chunk,
        "edge_chunk": view_edge_chunk,
        "src_chunk": node_to_chunk.index_select(0, view_src),
        "dst_chunk": node_to_chunk.index_select(0, view_dst),
        "node_is_hot": node_is_hot,
        "src_is_hot": node_is_hot.index_select(0, view_src),
        "dst_is_hot": node_is_hot.index_select(0, view_dst),
    }


def _build_snapshot_csc_views(
    *,
    src: Tensor,
    dst: Tensor,
    ts: Tensor | None,
    edge_ids: Tensor,
    edge_dist_index: Tensor,
    edge_master: Tensor,
    node_master: Tensor,
    hot_node_ids: Tensor,
    node_is_hot: Tensor,
    node_to_chunk: Tensor,
    time_ptr_2: Tensor,
    num_nodes: int,
    world_size: int,
) -> list[dict[str, Any]]:
    views = [{"rank": int(rank), "format": "snapshot_csc", "slices": []} for rank in range(world_size)]
    dst_nodes_by_rank = [(node_master == int(rank)).nonzero(as_tuple=True)[0].long() for rank in range(world_size)]
    owned_feature_nodes_by_rank = [
        nodes[~node_is_hot.index_select(0, nodes)] if int(nodes.numel()) else nodes
        for nodes in dst_nodes_by_rank
    ]
    dst_row_map_by_rank = []
    dst_feature_rows_by_rank = []
    hot_row = torch.full((num_nodes,), -1, dtype=torch.long)
    if int(hot_node_ids.numel()) > 0:
        hot_row[hot_node_ids] = torch.arange(int(hot_node_ids.numel()), dtype=torch.long)
    for rank in range(world_size):
        dst_nodes = dst_nodes_by_rank[rank]
        row = torch.full((num_nodes,), -1, dtype=torch.long)
        if int(dst_nodes.numel()) > 0:
            row[dst_nodes] = torch.arange(int(dst_nodes.numel()), dtype=torch.long)
        dst_row_map_by_rank.append(row)
        owned_feature_nodes = owned_feature_nodes_by_rank[rank]
        dst_feature_rows = hot_row.index_select(0, dst_nodes) if int(dst_nodes.numel()) else torch.empty(0, dtype=torch.long)
        if int(owned_feature_nodes.numel()) > 0:
            nonhot_rows = torch.arange(
                int(hot_node_ids.numel()),
                int(hot_node_ids.numel()) + int(owned_feature_nodes.numel()),
                dtype=torch.long,
            )
            dst_feature_rows[row.index_select(0, owned_feature_nodes)] = nonhot_rows
        dst_feature_rows_by_rank.append(dst_feature_rows)
    for sid, (begin, end) in enumerate(time_ptr_2.tolist()):
        edge_range = torch.arange(int(begin), int(end), dtype=torch.long)
        edge_gcn_norm, self_gcn_norm = _snapshot_gcn_norm(
            src=src,
            dst=dst,
            edge_range=edge_range,
            num_nodes=num_nodes,
        )
        slice_rows = []
        recv_nodes_by_rank: list[list[Tensor]] = [[] for _ in range(world_size)]
        edge_dst_master = node_master.index_select(0, dst.index_select(0, edge_range).long())
        for rank in range(world_size):
            local_edges = edge_range[edge_dst_master == int(rank)]
            local_src = src.index_select(0, local_edges)
            local_dst = dst.index_select(0, local_edges)
            dst_nodes = dst_nodes_by_rank[rank]
            src_master = node_master.index_select(0, local_src) if int(local_src.numel()) else local_src
            remote_src = torch.unique(local_src[src_master != int(rank)], sorted=True) if int(local_src.numel()) else torch.empty(0, dtype=torch.long)
            extra_src = remote_src
            owned_feature_nodes = owned_feature_nodes_by_rank[rank]
            one_hop_feature_nodes = remote_src[~node_is_hot.index_select(0, remote_src)] if int(remote_src.numel()) else remote_src
            node_feature_ids = torch.cat((owned_feature_nodes, one_hop_feature_nodes), dim=0)
            src_nodes = torch.cat((dst_nodes, extra_src), dim=0)
            dst_row = dst_row_map_by_rank[rank]
            local_dst_rows = dst_row.index_select(0, local_dst) if int(local_dst.numel()) else local_dst
            local_src_rows = dst_row.index_select(0, local_src) if int(local_src.numel()) else local_src
            if int(remote_src.numel()) > 0 and int(local_src.numel()) > 0:
                remote_mask = src_master != int(rank)
                local_src_rows[remote_mask] = int(dst_nodes.numel()) + torch.searchsorted(remote_src, local_src[remote_mask])
            src_feature_row = dst_feature_rows_by_rank[rank]
            if int(remote_src.numel()) > 0:
                remote_hot = node_is_hot.index_select(0, remote_src)
                remote_feature_row = torch.empty(int(remote_src.numel()), dtype=torch.long)
                if bool(torch.any(remote_hot).item()):
                    remote_feature_row[remote_hot] = hot_row.index_select(0, remote_src[remote_hot])
                if bool(torch.any(~remote_hot).item()):
                    remote_feature_row[~remote_hot] = (
                        int(hot_node_ids.numel())
                        + int(owned_feature_nodes.numel())
                        + torch.searchsorted(one_hop_feature_nodes, remote_src[~remote_hot])
                    )
                src_feature_row = torch.cat((src_feature_row, remote_feature_row), dim=0)
            node_feature_row = (
                torch.arange(int(hot_node_ids.numel()), int(hot_node_ids.numel()) + int(owned_feature_nodes.numel()), dtype=torch.long)
                if int(owned_feature_nodes.numel()) else torch.empty(0, dtype=torch.long)
            )
            if int(one_hop_feature_nodes.numel()) > 0:
                node_feature_row = torch.cat(
                    (
                        node_feature_row,
                        torch.arange(
                            int(hot_node_ids.numel()) + int(owned_feature_nodes.numel()),
                            int(hot_node_ids.numel()) + int(owned_feature_nodes.numel()) + int(one_hop_feature_nodes.numel()),
                            dtype=torch.long,
                        ),
                    ),
                    dim=0,
                )
            csc_indptr, csc_indices, order = _compressed(
                primary=local_dst_rows,
                indices=local_src_rows,
                num_nodes=int(dst_nodes.numel()),
                sort_keys=(
                    node_to_chunk.index_select(0, local_src),
                    ts.index_select(0, local_edges) if ts is not None else local_edges,
                ),
            )
            for peer in range(world_size):
                need = remote_src[node_master.index_select(0, remote_src) == int(peer)]
                recv_nodes_by_rank[rank].append(need)
            slice_rows.append(
                {
                    "snapshot_id": int(sid),
                    "src_nodes": src_nodes,
                    "dst_nodes": dst_nodes,
                    "edge_ids": edge_ids.index_select(0, local_edges.index_select(0, order)) if int(local_edges.numel()) else local_edges,
                    "ts": ts.index_select(0, local_edges.index_select(0, order)) if ts is not None else torch.empty(0, dtype=torch.float32),
                    "indptr": csc_indptr,
                    "indices": csc_indices,
                    "node_chunk": node_to_chunk.index_select(0, src_nodes) if int(src_nodes.numel()) else torch.empty(0, dtype=torch.long),
                    "node_feature_ids": node_feature_ids,
                    "node_feature_row": node_feature_row,
                    "src_feature_row": src_feature_row,
                    "edge_feature_ids": local_edges.index_select(0, order) if int(local_edges.numel()) else local_edges,
                    "edge_feature_row": dist_loc(edge_dist_index.index_select(0, local_edges.index_select(0, order))) if int(local_edges.numel()) else local_edges,
                    "edge_gcn_norm": edge_gcn_norm.index_select(0, local_edges.index_select(0, order) - int(begin)) if int(local_edges.numel()) else torch.empty(0, dtype=torch.float32),
                    "self_gcn_norm": self_gcn_norm.index_select(0, dst_nodes) if int(dst_nodes.numel()) else torch.empty(0, dtype=torch.float32),
                }
            )
        for rank in range(world_size):
            route = _build_collective_route_for_rank(
                rank=rank,
                src_nodes=slice_rows[rank]["src_nodes"],
                recv_nodes_by_rank=recv_nodes_by_rank,
                world_size=world_size,
            )
            row = dict(slice_rows[rank])
            row["route"] = route.as_dict()
            views[rank]["slices"].append(row)
    return views


def _snapshot_gcn_norm(*, src: Tensor, dst: Tensor, edge_range: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
    if int(edge_range.numel()) == 0:
        degree = torch.ones(int(num_nodes), dtype=torch.float32)
        return torch.empty(0, dtype=torch.float32), degree.reciprocal()
    local_src = src.index_select(0, edge_range).long()
    local_dst = dst.index_select(0, edge_range).long()
    weight = torch.ones(int(edge_range.numel()), dtype=torch.float32)
    out_degree = torch.ones(int(num_nodes), dtype=torch.float32)
    in_degree = torch.ones(int(num_nodes), dtype=torch.float32)
    out_degree.index_add_(0, local_src, weight)
    in_degree.index_add_(0, local_dst, weight)
    edge_norm = torch.rsqrt(out_degree.index_select(0, local_src) * in_degree.index_select(0, local_dst))
    self_norm = torch.rsqrt(out_degree * in_degree)
    return edge_norm.nan_to_num_(0.0), self_norm.nan_to_num_(0.0)


def _build_collective_route_for_rank(
    *,
    rank: int,
    src_nodes: Tensor,
    recv_nodes_by_rank: list[list[Tensor]],
    world_size: int,
) -> Route:
    if int(src_nodes.numel()) > 0:
        row = torch.full((int(src_nodes.max().item()) + 1,), -1, dtype=torch.long)
        row[src_nodes] = torch.arange(int(src_nodes.numel()), dtype=torch.long)
    else:
        row = torch.empty(0, dtype=torch.long)
    send_chunks = []
    for peer in range(world_size):
        requested = recv_nodes_by_rank[peer][rank]
        if int(requested.numel()) == 0:
            send_chunks.append(torch.empty(0, dtype=torch.long))
        else:
            if int(requested.max().item()) >= int(row.numel()):
                raise ValueError("route requested a node missing from provider src layout")
            send_chunks.append(row.index_select(0, requested.long()))
    recv_chunks = recv_nodes_by_rank[rank]
    recv_rows = []
    if int(src_nodes.numel()) > 0:
        src_row = torch.full((int(src_nodes.max().item()) + 1,), -1, dtype=torch.long)
        src_row[src_nodes] = torch.arange(int(src_nodes.numel()), dtype=torch.long)
        for nodes in recv_chunks:
            recv_rows.append(src_row.index_select(0, nodes.long()) if int(nodes.numel()) else torch.empty(0, dtype=torch.long))
    else:
        recv_rows = [torch.empty(0, dtype=torch.long) for _ in recv_chunks]
    return Route(
        send_sizes=tuple(int(v.numel()) for v in send_chunks),
        recv_sizes=tuple(int(v.numel()) for v in recv_chunks),
        send_index=torch.cat(send_chunks, dim=0).long() if send_chunks else torch.empty(0, dtype=torch.long),
        recv_src_row=torch.cat(recv_rows, dim=0).long() if recv_rows else torch.empty(0, dtype=torch.long),
    )


def _build_node_dist_index(*, node_master: Tensor, hot_node_ids: Tensor, node_is_hot: Tensor) -> Tensor:
    node_master = node_master.long().cpu().contiguous()
    out = torch.empty_like(node_master, dtype=torch.long)
    if int(hot_node_ids.numel()) > 0:
        hot_loc = torch.arange(int(hot_node_ids.numel()), dtype=torch.long)
        out[hot_node_ids] = _pack_dist_index(part=node_master.index_select(0, hot_node_ids), loc=hot_loc)
    nonhot = (~node_is_hot).nonzero(as_tuple=True)[0].long()
    if int(nonhot.numel()) > 0:
        nonhot_part = node_master.index_select(0, nonhot)
        nonhot_loc = _local_rows_by_part(nonhot_part) + int(hot_node_ids.numel())
        out[nonhot] = _pack_dist_index(part=nonhot_part, loc=nonhot_loc)
    return out


def _build_dist_index(part: Tensor) -> Tensor:
    part = part.long().cpu().contiguous()
    if int(part.numel()) == 0:
        return torch.empty(0, dtype=torch.long)
    return _pack_dist_index(part=part, loc=_local_rows_by_part(part))


def _local_rows_by_part(part: Tensor) -> Tensor:
    order = torch.argsort(part, stable=True)
    sorted_part = part.index_select(0, order)
    change = torch.ones(int(sorted_part.numel()), dtype=torch.bool)
    change[1:] = sorted_part[1:] != sorted_part[:-1]
    group_start = torch.where(change, torch.arange(int(sorted_part.numel()), dtype=torch.long), torch.zeros(int(sorted_part.numel()), dtype=torch.long))
    group_start = torch.cummax(group_start, dim=0).values
    sorted_loc = torch.arange(int(sorted_part.numel()), dtype=torch.long) - group_start
    loc = torch.empty_like(part)
    loc[order] = sorted_loc
    return loc


def _pack_dist_index(*, part: Tensor, loc: Tensor) -> Tensor:
    return (part.long() << DIST_INDEX_LOC_BITS) | loc.long()


def _compressed(
    *,
    primary: Tensor,
    indices: Tensor,
    num_nodes: int,
    sort_keys: tuple[Tensor, ...] = (),
) -> tuple[Tensor, Tensor, Tensor]:
    if int(primary.numel()) == 0:
        return torch.zeros(int(num_nodes) + 1, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
    order = torch.arange(int(primary.numel()), dtype=torch.long)
    for key in reversed(sort_keys):
        order = order.index_select(0, torch.argsort(key.index_select(0, order), stable=True))
    order = order.index_select(0, torch.argsort(primary.long().index_select(0, order), stable=True))
    sorted_primary = primary.long().index_select(0, order)
    sorted_indices = indices.long().index_select(0, order)
    counts = torch.bincount(sorted_primary.clamp_min(0), minlength=int(num_nodes))
    indptr = torch.empty(int(num_nodes) + 1, dtype=torch.long)
    indptr[0] = 0
    indptr[1:] = torch.cumsum(counts[: int(num_nodes)], dim=0)
    return indptr, sorted_indices, order


def _clone_long_or_none(value: Tensor | None) -> Tensor | None:
    return None if value is None else value.long().cpu().contiguous()


__all__ = ["PREPARE_FORMAT", "PrepareConfig", "PreparedViews", "Route", "prepare_graph_views"]
