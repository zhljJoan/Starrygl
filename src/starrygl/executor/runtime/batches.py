from __future__ import annotations

from typing import Any, Iterator, Literal, Mapping, Sequence

from torch import Tensor

from starrygl.batch import BatchWindow
from starrygl.store import StoreBundle

from starrygl.executor.runtime.comm import CommScheduler
from .event import iter_event_windows
from .plan import InputKind, RuntimeBatchPlan
from .snapshot import SnapshotPolicy, iter_snapshot_windows


BatchMode = InputKind


def iter_batches(
    store: StoreBundle,
    *,
    mode: BatchMode = "snapshot",
    split: str = "train",
    policy: SnapshotPolicy = "full_snapshot",
    chunk_decay: Sequence[int] | Tensor | None = None,
    num_full_snapshots: int = 1,
    num_layers: int = 1,
    fanouts: Sequence[int] | Tensor | None = None,
    sampler_options: Mapping[str, Any] | None = None,
    num_negatives: int = 0,
    generator: object | None = None,
    comm: CommScheduler | None = None,
) -> Iterator[BatchWindow]:
    if mode == "event":
        policy = "event_window" if policy == "full_snapshot" else policy
        if policy not in {"event_window", "neighbor_sample"}:
            raise ValueError(f"unsupported event materialize policy: {policy}")
        yield from iter_event_windows(
            store,
            split=split,
            policy=policy,
            num_layers=num_layers,
            fanouts=None if fanouts is None else tuple(int(v) for v in fanouts),
            sampler_options=sampler_options,
            num_negatives=int(num_negatives),
            generator=generator,
            comm=comm,
        )
    elif mode == "snapshot":
        yield from iter_snapshot_windows(
            store,
            split=split,
            policy=policy,
            chunk_decay=chunk_decay,
            num_full_snapshots=num_full_snapshots,
            num_layers=num_layers,
            fanouts=fanouts,
            sampler_options=sampler_options,
            num_negatives=int(num_negatives),
            generator=generator,
            comm=comm,
        )
    else:
        raise ValueError(f"unsupported batch mode: {mode}")


__all__ = ["BatchMode", "RuntimeBatchPlan", "iter_batches"]
