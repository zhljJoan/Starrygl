from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace

import torch
from torch import Tensor

from starrygl.batch import DatasetBatch
from starrygl.spec import NegativeSampler

from .target import NegativeSamplePool, TaskTarget


@dataclass(frozen=True)
class NegativeSampleRequest:
    src: Tensor
    dst: Tensor
    ratio: int
    mode: str = "dst"
    split: str = "train"
    local_dst_pool: Tensor | None = None
    global_dst_pool: Tensor | None = None


@dataclass(frozen=True)
class NegativeSampleResult:
    neg_dst: Tensor
    neg_weight: Tensor | None = None
    neg_src: Tensor | None = None


class SharedHotNegativeSample:
    def __init__(self, *, beta: float = 0.5, test_policy: str = "rank_local") -> None:
        self.beta = float(beta)
        self.test_policy = str(test_policy)

    def __call__(self, request: NegativeSampleRequest, *, generator: torch.Generator | None = None) -> NegativeSampleResult:
        pool = _request_pool(request, use_local=request.split != "train" and self.test_policy == "rank_local")
        count = int(request.dst.numel()) * int(request.ratio)
        neg_dst = _draw_values(pool, count=count, like=request.dst, generator=generator)
        return NegativeSampleResult(neg_dst=neg_dst, neg_weight=torch.ones(count, dtype=torch.float32, device=neg_dst.device))


class EdgePredictionRootBuilder:
    def __init__(
        self,
        *,
        negative_sampler: NegativeSampler,
        global_dst_pool: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        self.negative_sampler = negative_sampler
        self.global_dst_pool = global_dst_pool
        self.generator = generator

    def __call__(self, batch: DatasetBatch) -> DatasetBatch:
        values = dict(batch.values)
        pos_src = values["pos_src"].long()
        pos_dst = values["pos_dst"].long()
        request = NegativeSampleRequest(
            src=pos_src,
            dst=pos_dst,
            ratio=int(self.negative_sampler.ratio),
            mode=str(self.negative_sampler.mode),
            split=batch.window.split if batch.window is not None else "train",
            local_dst_pool=values.get("local_dst_pool"),
            global_dst_pool=self.global_dst_pool,
        )
        result = _call_negative_sampler(self.negative_sampler, request, self.generator)
        if bool(self.negative_sampler.filter_positive) and result.neg_dst is not None:
            result = _filter_positive_dst(result, request, self.generator)

        out = dict(values)
        out["neg_dst"] = result.neg_dst
        if result.neg_src is not None:
            out["neg_src"] = result.neg_src
        if result.neg_weight is not None:
            out["neg_weight"] = result.neg_weight
        out.update(_roots(values=out, mode=str(self.negative_sampler.mode)))
        return DatasetBatch(values=out, window=batch.window, meta=batch.meta)


def materialize_negative_samples(
    target: TaskTarget,
    *,
    num_negatives: int,
    generator: torch.Generator | None = None,
) -> TaskTarget:
    if int(num_negatives) < 1:
        return replace(target, neg_src=_empty_like_ids(target.target_ids), neg_dst=_empty_like_ids(target.target_ids), neg_loss_weight=None)
    pool = target.negative_pool
    if pool is None:
        raise ValueError("TaskTarget requires negative_pool")
    if pool.mode != "dst":
        raise NotImplementedError("only mode='dst' negative sampling is supported")
    if target.pos_src is None:
        raise ValueError("dst negative sampling requires pos_src")
    neg_dst, neg_weight = _sample_dst_pool(
        pool,
        count=int(target.pos_src.numel()) * int(num_negatives),
        like=target.pos_src,
        generator=generator,
    )
    return replace(target, neg_src=None, neg_dst=neg_dst, neg_loss_weight=neg_weight)


def _call_negative_sampler(
    sampler: NegativeSampler,
    request: NegativeSampleRequest,
    generator: torch.Generator | None,
) -> NegativeSampleResult:
    if sampler.sample_fn is not None:
        return sampler.sample_fn(request, generator=generator)
    return SharedHotNegativeSample()(request, generator=generator)


def _filter_positive_dst(
    result: NegativeSampleResult,
    request: NegativeSampleRequest,
    generator: torch.Generator | None,
) -> NegativeSampleResult:
    neg_dst = result.neg_dst.clone()
    aligned = request.dst.repeat_interleave(int(request.ratio))[: int(neg_dst.numel())]
    collision = neg_dst == aligned
    if bool(collision.any().item()):
        pool = _request_pool(request, use_local=False)
        for idx in collision.nonzero(as_tuple=True)[0].tolist():
            candidates = pool[pool != aligned[int(idx)]]
            if int(candidates.numel()) == 0:
                candidates = pool
            neg_dst[int(idx)] = _draw_values(candidates, count=1, like=neg_dst, generator=generator)[0]
    return NegativeSampleResult(neg_dst=neg_dst, neg_weight=result.neg_weight, neg_src=result.neg_src)


def _roots(*, values: dict, mode: str) -> dict:
    pos_src = values["pos_src"].long()
    pos_dst = values["pos_dst"].long()
    pieces = [pos_src, pos_dst]
    groups = {
        "pos_src": (0, int(pos_src.numel())),
        "pos_dst": (int(pos_src.numel()), int(pos_src.numel()) + int(pos_dst.numel())),
    }
    cursor = int(pos_src.numel()) + int(pos_dst.numel())
    if mode == "src_dst" and "neg_src" in values:
        neg_src = values["neg_src"].long()
        pieces.append(neg_src)
        groups["neg_src"] = (cursor, cursor + int(neg_src.numel()))
        cursor += int(neg_src.numel())
    neg_dst = values["neg_dst"].long()
    pieces.append(neg_dst)
    groups["neg_dst"] = (cursor, cursor + int(neg_dst.numel()))

    out = {"root_nodes": torch.cat(pieces, dim=0), "root_groups": groups}
    if "pos_ts" in values:
        pos_ts = values["pos_ts"]
        root_ts = [pos_ts, pos_ts]
        if mode == "src_dst" and "neg_src" in values:
            root_ts.append(pos_ts.repeat_interleave(max(1, int(values["neg_src"].numel()) // max(1, int(pos_ts.numel())))))
        root_ts.append(pos_ts.repeat_interleave(max(1, int(neg_dst.numel()) // max(1, int(pos_ts.numel())))))
        out["root_ts"] = torch.cat(root_ts, dim=0)[: int(out["root_nodes"].numel())]
    return out


def _request_pool(request: NegativeSampleRequest, *, use_local: bool) -> Tensor:
    if use_local and request.local_dst_pool is not None and int(request.local_dst_pool.numel()) > 0:
        return request.local_dst_pool
    if request.global_dst_pool is not None and int(request.global_dst_pool.numel()) > 0:
        return request.global_dst_pool
    if request.local_dst_pool is not None and int(request.local_dst_pool.numel()) > 0:
        return request.local_dst_pool
    return torch.unique(request.dst, sorted=True)


def _draw_values(values: Tensor, *, count: int, like: Tensor, generator: torch.Generator | None) -> Tensor:
    values = values.to(device=like.device, dtype=like.dtype).flatten()
    index = torch.randint(int(values.numel()), (int(count),), generator=generator, device=values.device)
    return values.index_select(0, index)


def _sample_dst_pool(
    pool: NegativeSamplePool,
    *,
    count: int,
    like: Tensor,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    local = _dst_candidates(pool.local_dst_ids, pool.local_node_ids, like)
    global_ = _dst_candidates(pool.global_dst_ids, pool.global_node_ids, like)
    if int(local.numel()) == 0 and int(global_.numel()) == 0:
        raise ValueError("negative pool is empty")
    if int(global_.numel()) == 0 or float(pool.global_prob) <= 0.0:
        return _draw(local, count=count, weight=pool.local_loss_weight, generator=generator)
    if int(local.numel()) == 0 or float(pool.local_prob) <= 0.0:
        return _draw(global_, count=count, weight=pool.global_loss_weight, generator=generator)

    global_mask = torch.rand(count, generator=generator) < _global_probability(pool)
    out = torch.empty(count, dtype=local.dtype)
    weight = _weight_tensor(pool.local_loss_weight, count=count)
    local_count = int((~global_mask).sum().item())
    global_count = int(global_mask.sum().item())
    if local_count:
        out[~global_mask], weight[~global_mask] = _draw(local, count=local_count, weight=pool.local_loss_weight, generator=generator)
    if global_count:
        global_values, global_weight = _draw(global_, count=global_count, weight=pool.global_loss_weight, generator=generator)
        out[global_mask] = global_values
        weight[global_mask] = global_weight
    return out, weight


def _dst_candidates(primary: Tensor | None, fallback: Tensor | None, like: Tensor) -> Tensor:
    values = primary if primary is not None else fallback
    if values is None:
        return like.new_empty((0,))
    return values.to(dtype=like.dtype, device=like.device).flatten()


def _draw(candidates: Tensor, *, count: int, weight: float | Tensor, generator: torch.Generator | None) -> tuple[Tensor, Tensor]:
    if int(candidates.numel()) == 0:
        raise ValueError("negative pool is empty")
    index = torch.randint(int(candidates.numel()), (int(count),), generator=generator, device=candidates.device)
    return candidates.index_select(0, index), _weight_tensor(weight, count=count)


def _weight_tensor(weight: float | Tensor, *, count: int) -> Tensor:
    if isinstance(weight, Tensor):
        if int(weight.numel()) == 1:
            return weight.reshape(1).expand(int(count)).clone()
        if int(weight.numel()) == int(count):
            return weight.clone()
        raise ValueError("negative pool loss weight must be scalar or match sample count")
    return torch.full((int(count),), float(weight), dtype=torch.float32)


def _global_probability(pool: NegativeSamplePool) -> float:
    total = max(0.0, float(pool.local_prob)) + max(0.0, float(pool.global_prob))
    if total == 0.0:
        return 0.0
    return max(0.0, float(pool.global_prob)) / total


def _empty_like_ids(ids: Tensor) -> Tensor:
    return ids.new_empty((0,))


__all__ = [
    "EdgePredictionRootBuilder",
    "NegativeSampleRequest",
    "NegativeSampleResult",
    "SharedHotNegativeSample",
    "materialize_negative_samples",
]
