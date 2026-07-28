from __future__ import annotations

import pytest
import torch

from starrygl.batch import Batch, BatchMeta
from starrygl.executor.runtime.access import AccessScheduler
from starrygl.executor.runtime.exchange import PendingNodeFeatureFetch
from starrygl.executor.runtime.state_access import submit_hydrate_state
from starrygl.store.state import StateManager
from starrygl.view import GraphBlock


def _batch(*, pending_features: bool = False) -> Batch:
    empty = torch.empty(0, dtype=torch.long)
    block = GraphBlock(
        src_nodes=torch.tensor([2, 1, 2]),
        dst_nodes=torch.tensor([2, 1]),
        edge_ids=empty,
        format="coo",
        row=empty,
        col=empty,
        num_src=3,
        num_dst=2,
    )
    values = {}
    if pending_features:
        pending = PendingNodeFeatureFetch(
            keys=("node",),
            out={"node": torch.tensor([[2.0], [1.0], [2.0]])},
        )
        values["_pending_node_feature_fetches"] = ({"pending": pending},)
    return Batch(
        mode="event",
        graph=block,
        meta=BatchMeta(values=values),
    )


def _state_manager() -> StateManager:
    return StateManager(
        values=torch.tensor([[10.0], [20.0], [30.0]]),
        timestamps=torch.tensor([1.0, 2.0, 3.0]),
        versions=torch.tensor([4, 5, 6]),
        kind="node_memory",
    )


def test_access_scheduler_seals_tickets_in_submission_order() -> None:
    scheduler = AccessScheduler()
    first = scheduler.submit(_batch())
    second = scheduler.submit(_batch())

    with pytest.raises(RuntimeError, match="submission order"):
        scheduler.complete(second)

    scheduler.complete(first)
    scheduler.release(first)
    scheduler.complete(second)
    scheduler.release(second)

    assert scheduler.launch_count == 0
    assert scheduler.pending_count == 0
    assert scheduler.ready_count == 0


def test_access_scheduler_awaits_features_then_state() -> None:
    scheduler = AccessScheduler()
    batch = _batch(pending_features=True)
    pending_state = submit_hydrate_state(batch, _state_manager())
    ticket = scheduler.submit(batch, state_pending=pending_state)

    batch = scheduler.await_features(ticket)

    assert torch.equal(batch.features["node"], torch.tensor([[2.0], [1.0], [2.0]]))
    assert "_pending_node_feature_fetches" not in batch.meta.values
    assert scheduler.pending_count == 1
    assert scheduler.ready_count == 0

    supervised = _batch()
    supervised.features = batch.features
    scheduler.update_batch(ticket, supervised)
    hydrated = scheduler.await_state(ticket)

    assert hydrated is supervised
    assert torch.equal(hydrated.state["node_memory_node_ids"], torch.tensor([1, 2]))
    assert torch.equal(hydrated.state["node_memory"], torch.tensor([[20.0], [30.0]]))
    assert scheduler.pending_count == 0
    assert scheduler.ready_count == 1

    scheduler.release(ticket)
    assert ticket.released
    assert scheduler.ready_count == 0


def test_access_scheduler_drain_finishes_unconsumed_reads() -> None:
    scheduler = AccessScheduler()
    batches = [_batch(pending_features=True), _batch(pending_features=True)]
    tickets = [scheduler.submit(batch) for batch in batches]

    scheduler.drain()

    assert all(ticket.released for ticket in tickets)
    assert all("node" in batch.features for batch in batches)
    assert scheduler.launch_count == 0
    assert scheduler.pending_count == 0
    assert scheduler.ready_count == 0


def test_access_scheduler_does_not_claim_reschedule_semantics() -> None:
    with pytest.raises(NotImplementedError, match="wait_policy='block'"):
        AccessScheduler(wait_policy="reschedule")
