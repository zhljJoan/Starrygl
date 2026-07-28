from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import torch

from starrygl.model import StarryModel
from starrygl.executor.runtime.batches import BatchMode, iter_batches
from starrygl.executor.runtime.access import AccessScheduler
from starrygl.executor.runtime.comm import CommScheduler
from starrygl.executor.runtime.loop import (
    EpochResult,
    _accumulate,
    _move_batch,
    _prepare_supervision,
    _result,
    _sum_scalar,
    _sync_gradients,
    _sync_model_parameters,
    _with_epoch_chunk_order,
    _with_materialize_device,
    _with_model_snapshot_options,
    _with_task_name,
)
from starrygl.executor.runtime.model_exec import encode_model
from starrygl.executor.runtime.snapshot import SnapshotPolicy
from starrygl.store import StoreBundle
from starrygl.task import StarryTask


def fit_prepacked_snapshot_epoch(
    *,
    store: StoreBundle,
    model: StarryModel,
    task: StarryTask,
    optimizer: torch.optim.Optimizer | None,
    mode: BatchMode,
    split: str,
    policy: SnapshotPolicy,
    chunk_decay: Sequence[int] | torch.Tensor | None,
    num_full_snapshots: int,
    num_layers: int,
    fanouts: Sequence[int] | torch.Tensor | None,
    sampler_options: Mapping[str, Any] | None,
    num_negatives: int,
    generator: torch.Generator | None,
    comm: CommScheduler | None,
    device: str | torch.device | None,
    compute_metrics: bool,
    gradient_sync: str | None,
) -> tuple[EpochResult, float, float]:
    """Internal Flare-style snapshot chain experiment.

    This path keeps the model-facing ``Batch`` contract unchanged, but separates
    epoch window materialization from the compute loop. It is intentionally
    narrow and should only be selected by runtime lowering for non-coupled
    snapshot workloads.
    """

    model.train()
    _sync_model_parameters(model, gradient_sync)
    scheduler = comm if comm is not None else CommScheduler()
    access_scheduler = AccessScheduler()
    options = _with_task_name(_with_materialize_device(sampler_options, device), task)
    options = _with_epoch_chunk_order(store, options, split=split, generator=generator)
    options = _with_model_snapshot_options(options, model)
    if device is not None and bool((options or {}).get("feature_cache_on_device", False)):
        store.features.to(device)

    prepack_start = time.perf_counter()
    windows = list(
        iter_batches(
            store,
            mode=mode,
            split=split,
            policy=policy,
            chunk_decay=chunk_decay,
            num_full_snapshots=num_full_snapshots,
            num_layers=num_layers,
            fanouts=fanouts,
            sampler_options=options,
            num_negatives=num_negatives,
            generator=generator,
            comm=scheduler,
        )
    )
    prepack_seconds = time.perf_counter() - prepack_start

    train_start = time.perf_counter()
    total_loss: torch.Tensor | float = 0.0
    total_steps = 0
    metric_sums: dict[str, torch.Tensor | float] = {}
    for batch_window in windows:
        for batch in batch_window:
            batch = _move_batch(batch, device)
            access_ticket = access_scheduler.submit(batch)
            batch = access_scheduler.complete(access_ticket, device=device)
            access_scheduler.release(access_ticket)
            batch = _prepare_supervision(task.supervision(batch), num_negatives=num_negatives, generator=generator)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            output = encode_model(model, batch)
            loss = task.compute_loss(output, batch)
            loss.backward()
            if optimizer is not None:
                _sync_gradients(model, gradient_sync)
                optimizer.step()
            total_loss = _sum_scalar(total_loss, loss.detach())
            total_steps += 1
            if bool(compute_metrics):
                _accumulate(metric_sums, task.compute_metrics(output, batch))
    train_seconds = time.perf_counter() - train_start
    return _result(total_loss=total_loss, total_steps=total_steps, metric_sums=metric_sums), prepack_seconds, train_seconds


__all__ = ["fit_prepacked_snapshot_epoch"]
