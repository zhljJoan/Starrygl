from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor

from starrygl.task import NegativeSamplePool, TargetRoute, TaskTarget, materialize_negative_samples


def edge_sampling_root_target(
    *,
    target_ids: Tensor,
    target_ts: Tensor | None,
    pos_src: Tensor,
    pos_dst: Tensor,
    negative_pool: NegativeSamplePool | None = None,
    edge_ids: Tensor | None = None,
) -> TaskTarget:
    return TaskTarget(
        target_kind="edge",
        target_ids=target_ids,
        target_ts=target_ts,
        pos_src=pos_src,
        pos_dst=pos_dst,
        negative_pool=negative_pool,
        edge_ids=target_ids if edge_ids is None else edge_ids,
    )


def node_sampling_root_target(
    *,
    target_ids: Tensor,
    target_ts: Tensor | None = None,
    node_ids: Tensor | None = None,
    label: Tensor | None = None,
    pos_src: Tensor | None = None,
    pos_dst: Tensor | None = None,
    edge_ids: Tensor | None = None,
) -> TaskTarget:
    nodes = target_ids if node_ids is None else node_ids
    return TaskTarget(
        target_kind="node",
        target_ids=target_ids,
        target_ts=target_ts,
        node_ids=nodes,
        label=label,
        pos_src=pos_src,
        pos_dst=pos_dst,
        edge_ids=edge_ids,
    )


def with_negative_samples(
    target: TaskTarget,
    *,
    num_negatives: int,
    generator: torch.Generator | None = None,
) -> TaskTarget:
    return materialize_negative_samples(
        target,
        num_negatives=int(num_negatives),
        generator=generator,
    )


def event_node_target(
    *,
    target_ids: Tensor,
    target_nodes: Tensor,
    target_rows: Tensor,
    target_owner: Tensor,
    target_ts: Tensor | None = None,
    label: Tensor | None = None,
    pos_src: Tensor | None = None,
    pos_dst: Tensor | None = None,
    pos_src_rows: Tensor | None = None,
    pos_dst_rows: Tensor | None = None,
    edge_ids: Tensor | None = None,
) -> TaskTarget:
    return TaskTarget(
        target_kind="node",
        target_ids=target_ids,
        target_ts=target_ts,
        target_owner=target_owner,
        label=label,
        pos_src=pos_src,
        pos_dst=pos_dst,
        target_route=TargetRoute(
            target_rows=target_rows,
            pos_src_rows=pos_src_rows,
            pos_dst_rows=pos_dst_rows,
        ),
        node_ids=target_nodes,
        edge_ids=edge_ids,
    )


def event_edge_target(
    *,
    target_ids: Tensor,
    target_ts: Tensor | None,
    target_owner: Tensor,
    label: Tensor | None,
    pos_src: Tensor,
    pos_dst: Tensor,
    neg_src: Tensor | None,
    neg_dst: Tensor | None,
    neg_loss_weight: Tensor | None,
    negative_pool: NegativeSamplePool | None,
    target_route: TargetRoute | None,
    edge_ids: Tensor,
) -> TaskTarget:
    return TaskTarget(
        target_kind="edge",
        target_ids=target_ids,
        target_ts=target_ts,
        target_owner=target_owner,
        label=label,
        pos_src=pos_src,
        pos_dst=pos_dst,
        neg_src=neg_src,
        neg_dst=neg_dst,
        neg_loss_weight=neg_loss_weight,
        negative_pool=None if neg_dst is not None else negative_pool,
        target_route=target_route,
        edge_ids=edge_ids,
    )


def event_runtime_target(
    *,
    window_id: int,
    edge_ids: Tensor,
    sampled_edge_ids: Tensor,
    src: Tensor,
    dst: Tensor,
    sampled_target_overlap: int = 0,
    neg_dst: Tensor | None = None,
    neg_src: Tensor | None = None,
    ts: Tensor | None = None,
    node_ids: Tensor | None = None,
    state_write_mask: Tensor | None = None,
) -> dict[str, Any]:
    runtime: dict[str, Any] = {
        "event_window_id": torch.tensor(int(window_id), dtype=torch.long),
        "edge_ids": edge_ids,
        "sampled_edge_ids": sampled_edge_ids,
        "src": src,
        "dst": dst,
    }
    if int(sampled_target_overlap):
        runtime["sampled_target_edge_overlap"] = torch.tensor(int(sampled_target_overlap), dtype=torch.long)
    if neg_dst is not None:
        runtime["neg_dst"] = neg_dst
    if neg_src is not None:
        runtime["neg_src"] = neg_src
    if ts is not None:
        runtime["ts"] = ts
    if node_ids is not None:
        runtime["node_ids"] = node_ids
    if state_write_mask is not None:
        runtime["state_write_mask"] = state_write_mask
    return runtime


def snapshot_node_target(
    *,
    target_ids: Tensor,
    target_owner: Tensor,
    target_ts: Tensor | None = None,
    label: Tensor | None = None,
    negative_pool: NegativeSamplePool | None = None,
    target_rows: Tensor | None = None,
    node_ids: Tensor | None = None,
) -> TaskTarget:
    return TaskTarget(
        target_kind="node",
        target_ids=target_ids,
        target_ts=target_ts,
        target_owner=target_owner,
        label=label,
        negative_pool=negative_pool,
        target_route=TargetRoute(target_rows=target_rows),
        node_ids=target_ids if node_ids is None else node_ids,
    )


def snapshot_edge_target(
    *,
    target_ids: Tensor,
    pos_src: Tensor,
    pos_dst: Tensor,
    target_owner: Tensor,
    target_ts: Tensor | None = None,
    label: Tensor | None = None,
    neg_src: Tensor | None = None,
    neg_dst: Tensor | None = None,
    neg_loss_weight: Tensor | None = None,
    negative_pool: NegativeSamplePool | None = None,
    num_negatives: int = 0,
    generator: torch.Generator | None = None,
    target_route: TargetRoute | None = None,
) -> TaskTarget:
    target = TaskTarget(
        target_kind="edge",
        target_ids=target_ids,
        target_ts=target_ts,
        target_owner=target_owner,
        label=label,
        pos_src=pos_src,
        pos_dst=pos_dst,
        neg_src=neg_src,
        neg_dst=neg_dst,
        neg_loss_weight=neg_loss_weight,
        negative_pool=negative_pool,
        edge_ids=target_ids,
    )
    if int(num_negatives) > 0:
        target = materialize_negative_samples(
            target,
            num_negatives=int(num_negatives),
            generator=generator,
        )
    return TaskTarget(
        target_kind=target.target_kind,
        target_ids=target.target_ids,
        target_ts=target.target_ts,
        target_owner=target.target_owner,
        label=target.label,
        pos_src=target.pos_src,
        pos_dst=target.pos_dst,
        neg_src=target.neg_src,
        neg_dst=target.neg_dst,
        neg_loss_weight=target.neg_loss_weight,
        negative_pool=None if target.neg_dst is not None else target.negative_pool,
        target_route=target_route,
        edge_ids=target.edge_ids,
    )


def snapshot_runtime_target(
    *,
    snapshot_id: int,
    chunk_limit: Tensor,
    edge_ids: Tensor,
    dst_nodes: Tensor,
    ts: Tensor | None = None,
    window_snapshot_ids: Tensor | None = None,
    window_chunk_limits: Tensor | None = None,
    target_snapshot_id: Tensor | None = None,
    sampled_edge_ids: Tensor | None = None,
) -> dict[str, Any]:
    runtime: dict[str, Any] = {
        "snapshot_id": torch.tensor(int(snapshot_id), dtype=torch.long),
        "chunk_limit": chunk_limit,
        "edge_ids": edge_ids,
        "dst_nodes": dst_nodes,
    }
    if sampled_edge_ids is not None:
        runtime["sampled_edge_ids"] = sampled_edge_ids
    if ts is not None:
        runtime["ts"] = ts
    if window_snapshot_ids is not None:
        runtime["window_snapshot_ids"] = window_snapshot_ids
    if window_chunk_limits is not None:
        runtime["window_chunk_limits"] = window_chunk_limits
    if target_snapshot_id is not None:
        runtime["target_snapshot_id"] = target_snapshot_id
    return runtime


def snapshot_negative_dst_pool(
    *,
    local_dst_ids: Tensor,
    global_dst_ids: Tensor,
    split: str,
    options: Mapping[str, Any],
) -> NegativeSamplePool:
    split_name = str(split).strip().lower()
    if split_name == "train":
        local_prob = float(options.get("negative_local_prob", 0.9))
        global_prob = float(options.get("negative_global_prob", 0.1))
    else:
        pool_name = str(options.get("eval_negative_dst_pool", options.get("negative_eval_dst_pool", "global_dst"))).strip().lower()
        if pool_name in {"local", "local_dst"}:
            local_prob, global_prob = 1.0, 0.0
        else:
            local_prob, global_prob = 0.0, 1.0
    total = float(local_prob) + float(global_prob)
    if total <= 0.0:
        local_prob, global_prob = 1.0, 0.0
    else:
        local_prob, global_prob = float(local_prob) / total, float(global_prob) / total
    return NegativeSamplePool(
        mode="dst",
        local_dst_ids=local_dst_ids,
        global_dst_ids=global_dst_ids,
        local_prob=local_prob,
        global_prob=global_prob,
    )


__all__ = [
    "event_edge_target",
    "event_node_target",
    "event_runtime_target",
    "edge_sampling_root_target",
    "node_sampling_root_target",
    "snapshot_edge_target",
    "snapshot_negative_dst_pool",
    "snapshot_node_target",
    "snapshot_runtime_target",
    "with_negative_samples",
]
