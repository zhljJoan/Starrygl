from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

import torch

from torch import Tensor


TargetKind = Literal["node", "edge"]
NegativeMode = Literal["dst", "src_dst"]


@dataclass(frozen=True)
class NegativeSamplePool:
    mode: NegativeMode
    local_node_ids: Tensor | None = None
    global_node_ids: Tensor | None = None
    local_src_ids: Tensor | None = None
    global_src_ids: Tensor | None = None
    local_dst_ids: Tensor | None = None
    global_dst_ids: Tensor | None = None
    local_prob: float = 1.0
    global_prob: float = 0.0
    local_loss_weight: float | Tensor = 1.0
    global_loss_weight: float | Tensor = 1.0
    local_membership_map: Tensor | None = None
    exclude_edge_ids: Tensor | None = None

    @property
    def node_ids(self) -> Tensor | None:
        return self.local_node_ids

    @property
    def src_ids(self) -> Tensor | None:
        return self.local_src_ids

    @property
    def dst_ids(self) -> Tensor | None:
        return self.local_dst_ids


@dataclass(frozen=True)
class EndpointCollectRoute:
    """Route metadata for collecting endpoint embeddings on edge owners."""

    num_endpoints: int
    groups: Mapping[str, tuple[int, int]]
    local_endpoint_rows: Tensor | None = None
    local_embedding_rows: Tensor | None = None
    remote_endpoint_nodes: Tensor | None = None
    remote_endpoint_rows: Tensor | None = None
    node_dist_index: Tensor | None = None
    route: Any | None = None
    recv_endpoint_rows: Tensor | None = None


@dataclass(frozen=True)
class TargetRoute:
    target_rows: Tensor | None = None
    edge_rows: Tensor | None = None
    pos_src_rows: Tensor | None = None
    pos_dst_rows: Tensor | None = None
    neg_src_rows: Tensor | None = None
    neg_dst_rows: Tensor | None = None
    endpoint_collect: EndpointCollectRoute | None = None


@dataclass(frozen=True)
class TaskTarget:
    target_kind: TargetKind
    target_ids: Tensor
    target_ts: Tensor | None = None
    target_owner: Tensor | None = None
    label: Tensor | None = None
    pos_src: Tensor | None = None
    pos_dst: Tensor | None = None
    neg_src: Tensor | None = None
    neg_dst: Tensor | None = None
    neg_loss_weight: Tensor | None = None
    negative_pool: NegativeSamplePool | None = None
    target_route: TargetRoute | None = None
    node_ids: Tensor | None = None
    edge_ids: Tensor | None = None


@dataclass(frozen=True)
class SamplingRoot:
    node_ids: Tensor
    ts: Tensor | None = None
    groups: Mapping[str, tuple[int, int]] | None = None


def sampling_roots_from_target(target: TaskTarget, *, include_negative: bool = True) -> SamplingRoot:
    if target.target_kind == "node":
        nodes = target.node_ids if target.node_ids is not None else target.target_ids
        pieces = [nodes.long()]
        groups = {"target": (0, int(nodes.numel()))}
        ts_pieces = [_align_ts(target.target_ts, int(nodes.numel()))]
        cursor = int(nodes.numel())
        edge_ts = target.target_ts
        if target.pos_src is not None and target.pos_dst is not None:
            pos_src = target.pos_src.long()
            pos_dst = target.pos_dst.long()
            pieces.extend((pos_src, pos_dst))
            groups["pos_src"] = (cursor, cursor + int(pos_src.numel()))
            cursor += int(pos_src.numel())
            groups["pos_dst"] = (cursor, cursor + int(pos_dst.numel()))
            repeated = _repeat_edge_ts(edge_ts, [pos_src, pos_dst])
            if repeated is not None:
                ts_pieces.extend((repeated[: int(pos_src.numel())], repeated[int(pos_src.numel()) :]))
            else:
                ts_pieces.extend((None, None))
        ts = _cat_optional_ts(ts_pieces)
        return SamplingRoot(node_ids=torch.cat(pieces, dim=0), ts=ts, groups=groups)
    if target.pos_src is None or target.pos_dst is None:
        raise ValueError("edge sampling roots require TaskTarget.pos_src and pos_dst")
    pieces = [target.pos_src.long(), target.pos_dst.long()]
    groups = {
        "pos_src": (0, int(target.pos_src.numel())),
        "pos_dst": (int(target.pos_src.numel()), int(target.pos_src.numel()) + int(target.pos_dst.numel())),
    }
    cursor = int(target.pos_src.numel()) + int(target.pos_dst.numel())
    if include_negative and target.neg_src is not None:
        pieces.append(target.neg_src.long())
        groups["neg_src"] = (cursor, cursor + int(target.neg_src.numel()))
        cursor += int(target.neg_src.numel())
    if include_negative and target.neg_dst is not None:
        pieces.append(target.neg_dst.long())
        groups["neg_dst"] = (cursor, cursor + int(target.neg_dst.numel()))
    nodes = torch.cat(pieces, dim=0)
    return SamplingRoot(node_ids=nodes, ts=_repeat_edge_ts(target.target_ts, pieces), groups=groups)


def _align_ts(ts: Tensor | None, count: int) -> Tensor | None:
    if ts is None:
        return None
    if int(ts.numel()) == int(count):
        return ts
    if int(ts.numel()) == 1:
        return ts.reshape(1).expand(int(count)).clone()
    return ts[: int(count)]


def _repeat_edge_ts(ts: Tensor | None, pieces: list[Tensor]) -> Tensor | None:
    if ts is None:
        return None
    out = []
    base_count = max(1, int(ts.numel()))
    for piece in pieces:
        repeats = max(1, (int(piece.numel()) + base_count - 1) // base_count)
        out.append(ts.repeat_interleave(repeats)[: int(piece.numel())])
    return torch.cat(out, dim=0) if out else ts.new_empty((0,))


def _cat_optional_ts(pieces: list[Tensor | None]) -> Tensor | None:
    if not pieces or any(piece is None for piece in pieces):
        return None
    return torch.cat([piece for piece in pieces if piece is not None], dim=0)


__all__ = [
    "NegativeMode",
    "NegativeSamplePool",
    "EndpointCollectRoute",
    "SamplingRoot",
    "TargetKind",
    "TargetRoute",
    "TaskTarget",
    "sampling_roots_from_target",
]
