from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from starrygl.batch import Batch, BatchMeta, BatchWindow, WindowContext
from starrygl.executor.runtime.comm import Route
from starrygl.executor.runtime.exchange import PendingNodeFeatureFetch
from starrygl.model import ModelOutput, StarryModel
import starrygl.executor.runtime.loop as runtime_loop
from starrygl.view import GraphBlock


class _RecordingModel(StarryModel):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.events = events

    def encode(self, batch: Batch) -> ModelOutput:
        self.events.append(f"encode:{batch.meta.step}")
        return ModelOutput(embeddings=self.weight.reshape(1, 1))


class _Task:
    name = "edge_prediction"

    def supervision(self, batch: Batch) -> Batch:
        batch.targets = {"task": object()}
        return batch

    def compute_loss(self, output: ModelOutput, batch: Batch) -> torch.Tensor:
        del batch
        return output.embeddings.sum()

    def compute_metrics(self, output: ModelOutput, batch: Batch):
        del output, batch
        return {}


def _window(step: int) -> BatchWindow:
    empty = torch.empty(0, dtype=torch.long)
    block = GraphBlock(
        src_nodes=torch.tensor([0]),
        dst_nodes=torch.tensor([0]),
        edge_ids=empty,
        format="coo",
        row=empty,
        col=empty,
        num_src=1,
        num_dst=1,
    )
    context = WindowContext(split="train", window_id=step)
    batch = Batch(
        mode="event",
        graph=block,
        window=context,
        meta=BatchMeta(rank=0, step=step),
    )
    return BatchWindow(elements=(batch,), context=context)


def _run_epoch(
    monkeypatch,
    *,
    events: list[str],
    max_batches: int = 0,
) -> None:
    windows = tuple(_window(step) for step in range(3))
    store = SimpleNamespace(
        graph=SimpleNamespace(rank=0),
        features=SimpleNamespace(node_features={}, edge_features={}),
    )

    monkeypatch.setattr(runtime_loop, "_dist_world_size", lambda: 2)
    monkeypatch.setattr(
        runtime_loop,
        "iter_batches",
        lambda *args, **kwargs: iter(windows),
    )

    def launch_features(batch, *args, **kwargs):
        del args, kwargs
        events.append(f"feature:{batch.meta.step}")
        return batch

    def submit_state(batch, state_manager):
        del state_manager
        events.append(f"state:{batch.meta.step}")
        return []

    monkeypatch.setattr(
        runtime_loop,
        "launch_deferred_event_feature_fetches",
        launch_features,
    )
    monkeypatch.setattr(runtime_loop, "_submit_hydrate_state", submit_state)

    runtime_loop.fit_epoch(
        store=store,
        model=_RecordingModel(events),
        task=_Task(),
        optimizer=None,
        mode="event",
        state_manager=object(),
        sampler_options={
            "access_pipeline_launched_queue": True,
            "access_pipeline_stage_state_hydrate": True,
            "defer_event_feature_launch": True,
            "defer_state_hydrate": True,
            "max_batches_per_epoch": max_batches,
        },
        compute_metrics=False,
    )


def test_double_buffer_launches_one_feature_window_ahead_without_state_lookahead(
    monkeypatch,
) -> None:
    events: list[str] = []

    _run_epoch(monkeypatch, events=events)

    assert events == [
        "feature:0",
        "feature:1",
        "state:0",
        "encode:0",
        "feature:2",
        "state:1",
        "encode:1",
        "state:2",
        "encode:2",
    ]


def test_double_buffer_does_not_launch_beyond_max_batches(monkeypatch) -> None:
    events: list[str] = []

    _run_epoch(monkeypatch, events=events, max_batches=1)

    assert events == ["feature:0", "state:0", "encode:0"]


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="requires torchrun with at least two ranks",
)
def test_distributed_double_buffer_preserves_collective_order(monkeypatch) -> None:
    created_group = not dist.is_initialized()
    if created_group:
        dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size == 2
        events: list[str] = []
        windows = tuple(_window(step) for step in range(3))
        store = SimpleNamespace(
            graph=SimpleNamespace(rank=rank),
            features=SimpleNamespace(node_features={}, edge_features={}),
        )
        monkeypatch.setattr(
            runtime_loop,
            "iter_batches",
            lambda *args, **kwargs: iter(windows),
        )

        def launch_features(batch, store, *, comm, sampler_options):
            del store, sampler_options
            step = int(batch.meta.step)
            events.append(f"feature:{step}")
            payload = torch.tensor(
                [[step * 100 + rank * 10 + dst] for dst in range(world_size)],
                dtype=torch.float32,
            )
            route = Route(
                send_sizes=(1,) * world_size,
                recv_sizes=(1,) * world_size,
            )
            handle = comm.launch_push(route, payload, name=f"double_buffer:{step}")
            pending = PendingNodeFeatureFetch(
                keys=("node",),
                out={"node": torch.zeros(world_size, 1)},
                remote=True,
                missing_pos=torch.arange(world_size),
                order=torch.arange(world_size),
                response_handles={"node": handle},
                scheduler=comm,
            )
            values = dict(batch.meta.values)
            values["_pending_node_feature_fetches"] = ({"pending": pending},)
            batch.meta = replace(batch.meta, values=values)
            return batch

        class _DistributedModel(_RecordingModel):
            def encode(self, batch: Batch) -> ModelOutput:
                step = int(batch.meta.step)
                expected = torch.tensor(
                    [[step * 100 + src * 10 + rank] for src in range(world_size)],
                    dtype=torch.float32,
                )
                assert torch.equal(batch.features["node"], expected)
                return super().encode(batch)

        monkeypatch.setattr(
            runtime_loop,
            "launch_deferred_event_feature_fetches",
            launch_features,
        )

        result = runtime_loop.fit_epoch(
            store=store,
            model=_DistributedModel(events),
            task=_Task(),
            optimizer=None,
            mode="event",
            sampler_options={
                "access_pipeline_launched_queue": True,
                "defer_event_feature_launch": True,
            },
            compute_metrics=False,
        )

        assert result.steps == 3
        assert events == [
            "feature:0",
            "feature:1",
            "encode:0",
            "feature:2",
            "encode:1",
            "encode:2",
        ]
        dist.barrier()
    finally:
        if created_group and dist.is_initialized():
            dist.destroy_process_group()
