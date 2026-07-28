import torch

from starrygl.executor.runtime import memory as runtime_memory
from starrygl.model import StateDelta


class _Manager:
    kind = "node_memory"

    def __init__(self) -> None:
        self.values = torch.zeros(3, 2)
        self.timestamps = torch.zeros(3)
        self.async_owner_collective = False
        self.commits = []
        self.calls = []

    def commit(self, delta: StateDelta) -> None:
        self.commits.append(delta)

    def handle_owner_async(self) -> None:
        self.calls.append("owner")

    def launch_shared(self) -> None:
        self.calls.append("launch_shared")

    def handle_last_async(self) -> None:
        self.calls.append("last")

    def finish_shared_async(self) -> None:
        self.calls.append("finish_shared")

    def finish_shared_ready(self) -> None:
        self.calls.append("poll_shared")


def test_commit_state_delta_dispatches_by_kind() -> None:
    memory = _Manager()
    mailbox = _Manager()
    mailbox.kind = "mailbox"
    delta = StateDelta(
        kind="mailbox",
        node_ids=torch.tensor([1]),
        values=torch.ones(1, 2),
    )

    runtime_memory.commit_state_delta({"node_memory": memory, "mailbox": mailbox}, delta)

    assert memory.commits == []
    assert mailbox.commits == [delta]


def test_commit_empty_state_delta_submits_empty_collective_delta(monkeypatch) -> None:
    manager = _Manager()
    manager.async_owner_collective = True
    monkeypatch.setattr(runtime_memory.dist, "is_available", lambda: True)
    monkeypatch.setattr(runtime_memory.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(runtime_memory.dist, "get_world_size", lambda: 2)

    runtime_memory.commit_state_delta(manager, None)

    assert len(manager.commits) == 1
    delta = manager.commits[0]
    assert delta.kind == "node_memory"
    assert delta.node_ids.numel() == 0
    assert delta.values.shape == (0, 2)
    assert delta.timestamps is not None
    assert delta.timestamps.numel() == 0


def test_state_commit_queue_helpers_call_manager_boundaries() -> None:
    first = _Manager()
    second = _Manager()
    managers = {"a": first, "b": second}

    runtime_memory.flush_pending_state(managers)
    runtime_memory.launch_pending_shared_state(managers)
    runtime_memory.poll_shared_state(managers)
    runtime_memory.finish_shared_state(managers)
    runtime_memory.flush_pending_state(managers, shared=True)

    assert first.calls == [
        "owner",
        "launch_shared",
        "launch_shared",
        "poll_shared",
        "finish_shared",
        "last",
    ]
    assert second.calls == first.calls
