from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from torch import Tensor


@dataclass(frozen=True)
class PartitionContext:
    graph: Any
    num_parts: int = 1
    share_nodes: bool = True
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.num_parts < 1:
            raise ValueError("num_parts must be >= 1")


@dataclass(frozen=True)
class ReplicaMap:
    owner: Tensor
    replicas: Mapping[int, Tensor] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "owner": _tensor_summary(self.owner),
            "replicas": {int(rank): _tensor_summary(nodes) for rank, nodes in self.replicas.items()},
        }


@dataclass(frozen=True)
class ChunkTable:
    node_ids: Tensor | None = None
    time_ptr: Tensor | None = None
    chunk_ids: Tensor | None = None
    values: Mapping[str, Tensor] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_ids": None if self.node_ids is None else _tensor_summary(self.node_ids),
            "time_ptr": None if self.time_ptr is None else _tensor_summary(self.time_ptr),
            "chunk_ids": None if self.chunk_ids is None else _tensor_summary(self.chunk_ids),
            "values": {name: _tensor_summary(value) for name, value in self.values.items()},
        }


@dataclass(frozen=True)
class RouteTable:
    send: Mapping[int, Tensor] = field(default_factory=dict)
    recv: Mapping[int, Tensor] = field(default_factory=dict)
    values: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "send": {int(rank): _tensor_summary(nodes) for rank, nodes in self.send.items()},
            "recv": {int(rank): _tensor_summary(nodes) for rank, nodes in self.recv.items()},
            "values": {
                name: _tensor_summary(value) if isinstance(value, Tensor) else value
                for name, value in self.values.items()
            },
        }


@dataclass(frozen=True)
class PartitionPlan:
    node_master: Tensor | None = None
    edge_master: Tensor | None = None
    node_replicas: ReplicaMap | None = None
    edge_replicas: ReplicaMap | None = None
    shared_nodes: Tensor | None = None
    chunk_table: ChunkTable = field(default_factory=ChunkTable)
    route_table: RouteTable = field(default_factory=RouteTable)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def explain(self) -> str:
        node_count = 0 if self.node_master is None else int(self.node_master.numel())
        edge_count = 0 if self.edge_master is None else int(self.edge_master.numel())
        shared = "enabled" if self.shared_nodes is not None else "disabled"
        edge_replica = "enabled" if self.edge_replicas is not None else "disabled"
        return (
            "PartitionPlan("
            f"nodes={node_count}, edges={edge_count}, "
            f"shared_nodes={shared}, edge_replicas={edge_replica})"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "summary": self.explain(),
            "node_master": None if self.node_master is None else _tensor_summary(self.node_master),
            "edge_master": None if self.edge_master is None else _tensor_summary(self.edge_master),
            "node_replicas": None if self.node_replicas is None else self.node_replicas.as_dict(),
            "edge_replicas": None if self.edge_replicas is None else self.edge_replicas.as_dict(),
            "shared_nodes": None if self.shared_nodes is None else _tensor_summary(self.shared_nodes),
            "chunk_table": self.chunk_table.as_dict(),
            "route_table": self.route_table.as_dict(),
            "metadata": dict(self.metadata),
        }


def _tensor_summary(value: Tensor, *, value_limit: int = 32) -> dict[str, Any]:
    flat = value.detach().cpu().reshape(-1)
    result: dict[str, Any] = {
        "shape": list(value.shape),
        "dtype": str(value.dtype).removeprefix("torch."),
        "device": str(value.device),
        "numel": int(value.numel()),
    }
    if int(flat.numel()) <= value_limit:
        result["values"] = flat.tolist()
    else:
        result["head"] = flat[:value_limit].tolist()
    return result


__all__ = [
    "ChunkTable",
    "PartitionContext",
    "PartitionPlan",
    "ReplicaMap",
    "RouteTable",
]
