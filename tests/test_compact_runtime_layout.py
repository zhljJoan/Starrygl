from __future__ import annotations

import torch

from starrygl.batch import Batch
from starrygl.executor.runtime.state_access import (
    _compact_state_query,
    _store_hydrated_read,
    finish_hydrate_state,
    submit_hydrate_state,
)
from starrygl.model.tgn import _state_tensor, _state_value_for_layout
from starrygl.store.state import StateManager, StateRead
from starrygl.utils.index import compact_lookup_rows
from starrygl.view import GraphBlock


class _BatchState:
    def __init__(self) -> None:
        self.state: dict[str, torch.Tensor] = {}


def test_compact_lookup_rows_supports_sparse_large_ids_and_duplicates() -> None:
    base = 1 << 60
    source = torch.tensor([base + 9, base + 3, base + 9, base + 5])
    query = torch.tensor([base + 3, base + 9, base + 7])

    rows = compact_lookup_rows(source, query)

    assert torch.equal(rows, torch.tensor([1, 2, -1]))


def test_state_query_compaction_preserves_large_integer_node_time_keys() -> None:
    base = 1 << 60
    nodes = torch.tensor([base + 1, base + 2, base + 1, base + 1])
    timestamps = torch.tensor([1.0, 1.0, 1.0, 2.0])

    compact, inverse = _compact_state_query(nodes, timestamps)

    assert torch.equal(compact, torch.tensor([base + 1, base + 1, base + 2]))
    assert torch.equal(inverse, torch.tensor([0, 2, 0, 1]))


def test_node_memory_stays_compact_until_model_layout_is_requested() -> None:
    state: dict[str, torch.Tensor] = {}
    nodes = torch.tensor([9, 10, 9])
    compact_nodes = torch.tensor([9, 10])
    inverse = torch.tensor([0, 1, 0])
    read = StateRead(
        node_ids=compact_nodes,
        values=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        versions=torch.tensor([5, 6]),
        timestamps=torch.tensor([7.0, 8.0]),
    )

    _store_hydrated_read(
        state,
        kind="node_memory",
        read=read,
        nodes=nodes,
        compact_nodes=compact_nodes,
        inverse=inverse,
    )

    assert state["node_memory"].shape == (2, 2)
    assert torch.equal(state["node_memory_node_ids"], compact_nodes)
    assert torch.equal(state["node_memory_layout_inverse"], inverse)

    batch = _BatchState()
    batch.state = state
    like = torch.zeros(3, 2)
    expanded = _state_tensor(batch, "node_memory", like, 2)
    timestamps = _state_value_for_layout(batch, "node_memory_ts", 3)

    assert torch.equal(expanded, torch.tensor([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]]))
    assert timestamps is not None
    assert torch.equal(timestamps, torch.tensor([7.0, 8.0, 7.0]))


def test_non_memory_recurrent_state_keeps_existing_expanded_layout() -> None:
    state: dict[str, torch.Tensor] = {}
    nodes = torch.tensor([9, 10, 9])
    compact_nodes = torch.tensor([9, 10])
    inverse = torch.tensor([0, 1, 0])
    read = StateRead(
        node_ids=compact_nodes,
        values=torch.tensor([[1.0], [2.0]]),
        versions=torch.tensor([3, 4]),
    )

    _store_hydrated_read(
        state,
        kind="neighbor_recurrent",
        read=read,
        nodes=nodes,
        compact_nodes=compact_nodes,
        inverse=inverse,
    )

    assert torch.equal(state["neighbor_recurrent"], torch.tensor([[1.0], [2.0], [1.0]]))
    assert "neighbor_recurrent_layout_inverse" not in state


def test_submit_and_finish_hydrate_state_keep_compact_memory() -> None:
    nodes = torch.tensor([2, 1, 2])
    empty = torch.empty(0, dtype=torch.long)
    block = GraphBlock(
        src_nodes=nodes,
        dst_nodes=torch.tensor([2, 1]),
        edge_ids=empty,
        format="coo",
        row=empty,
        col=empty,
        num_src=3,
        num_dst=2,
    )
    batch = Batch(mode="event", graph=block)
    manager = StateManager(
        values=torch.tensor([[10.0], [20.0], [30.0]]),
        timestamps=torch.tensor([1.0, 2.0, 3.0]),
        versions=torch.tensor([4, 5, 6]),
        kind="node_memory",
    )

    pending = submit_hydrate_state(batch, manager)
    hydrated = finish_hydrate_state(batch, pending)

    assert len(pending) == 1
    assert torch.equal(hydrated.state["node_memory_node_ids"], torch.tensor([1, 2]))
    assert torch.equal(hydrated.state["node_memory"], torch.tensor([[20.0], [30.0]]))
    assert torch.equal(hydrated.state["node_memory_layout_inverse"], torch.tensor([1, 0, 1]))
