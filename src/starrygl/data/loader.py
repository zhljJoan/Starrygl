from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from starrygl.data.labels import flatten_tgb_node_label_dict
from starrygl.store import FeatureManager, GraphStore


@dataclass(frozen=True)
class NodeOwnerIndex:
    owner: Tensor
    local_row: Tensor


def _load_artifact(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


class DatasetLoader:
    """Read lightweight StarryGL `graph.pt` artifact directories."""

    def __init__(self, artifact_dir: str | Path) -> None:
        self.artifact_dir = Path(artifact_dir)
        self._graph_data: dict[str, Any] | None = None
        self._dist_data: dict[str, Any] | None = None
        self._graph_store_cache: dict[str, GraphStore] = {}

    def load_graph(self) -> dict[str, Any]:
        if self._graph_data is None:
            self._graph_data = _load_artifact(self.artifact_dir / "graph.pt")
        return self._graph_data

    def load_dist(self) -> dict[str, Any]:
        if self._dist_data is None:
            self._dist_data = _load_artifact(self.artifact_dir / "dist.pt")
        return self._dist_data

    def load_rank(self, rank: int) -> dict[str, Any]:
        return _load_artifact(self.artifact_dir / f"rank_{int(rank):03d}.pt")

    def load_feature(self, rank: int) -> dict[str, Any]:
        path = self.artifact_dir / f"feature_{int(rank):03d}.pt"
        if not path.exists():
            return {}
        return _load_artifact(path)

    def get_graph_store(self, device: str | torch.device = "cpu") -> GraphStore:
        key = str(torch.device(device))
        cached = self._graph_store_cache.get(key)
        if cached is not None:
            return cached
        graph = self.load_graph()
        src = torch.as_tensor(graph.get("src", torch.empty(0, dtype=torch.long)), dtype=torch.long, device=device)
        dst = torch.as_tensor(graph.get("dst", torch.empty(0, dtype=torch.long)), dtype=torch.long, device=device)
        edge_ids = graph.get("edge_ids")
        if edge_ids is None:
            edge_ids = torch.arange(int(src.numel()), dtype=torch.long)
        store = GraphStore(
            num_nodes=int(graph["num_nodes"]),
            src=src,
            dst=dst,
            edge_ids=torch.as_tensor(edge_ids, dtype=torch.long, device=device),
            timestamps=_optional_tensor(graph.get("ts"), device=device),
            snapshot_ptr=_optional_tensor(graph.get("snapshot_ptr"), dtype=torch.long, device=device),
            edge_weight=_optional_tensor(graph.get("edge_weight"), device=device),
        )
        self._graph_store_cache[key] = store
        return store

    def get_feature_manager(self, rank: int = 0, device: str | torch.device = "cpu") -> FeatureManager:
        graph = self.load_graph()
        feature = self.load_feature(int(rank))
        node_feat = graph.get("node_feat", feature.get("node_feat"))
        edge_feat = graph.get("edge_feat", feature.get("edge_feat"))

        node_features: dict[str, Tensor] = {}
        node_row_map = None
        if node_feat is not None:
            node_features["feat"] = torch.as_tensor(node_feat, device=device)
            if graph.get("node_feat") is None:
                node_row_map = _feature_row_map(feature.get("node_ids"), size=self.get_num_nodes(), device=device)

        edge_features: dict[str, Tensor] = {}
        edge_row_map = None
        if edge_feat is not None:
            edge_features["feat"] = torch.as_tensor(edge_feat, device=device)
            if graph.get("edge_feat") is None:
                edge_row_map = _feature_row_map(feature.get("edge_ids"), size=self.get_num_edges(), device=device)

        return FeatureManager(
            node_features=node_features,
            edge_features=edge_features,
            node_row_map=node_row_map,
            edge_row_map=edge_row_map,
        )

    def get_split_node_labels(
        self,
        split: str,
        device: str | torch.device = "cpu",
    ) -> tuple[Tensor, Tensor, Tensor]:
        graph = self.load_graph()
        labels = graph.get("node_label")
        if labels is None and graph.get("node_label_dict") is not None:
            graph.update(
                flatten_tgb_node_label_dict(
                    graph.get("node_label_dict"),
                    edge_ts=graph.get("ts"),
                    edge_split=graph.get("split"),
                )
            )
            labels = graph.get("node_label")
        if labels is None:
            raise ValueError("node_label not found in graph data")
        labels_t = torch.as_tensor(labels)
        nodes = torch.as_tensor(
            graph.get("node_label_nodes", torch.arange(int(labels_t.shape[0]), dtype=torch.long)),
            dtype=torch.long,
        )
        ts = torch.as_tensor(graph.get("node_label_ts", torch.zeros(int(nodes.numel()), dtype=torch.float32)))
        split_ids = torch.as_tensor(graph.get("node_label_split", torch.zeros(int(nodes.numel()), dtype=torch.uint8)), dtype=torch.uint8)
        _validate_node_label_alignment(labels=labels_t, nodes=nodes, timestamps=ts, split_ids=split_ids)
        split_value = {"train": 0, "val": 1, "test": 2}[split]
        pos = (split_ids == split_value).nonzero(as_tuple=True)[0].long()
        return (
            nodes.index_select(0, pos).to(device=device),
            ts.index_select(0, pos).to(device=device),
            labels_t.index_select(0, pos).to(device=device),
        )

    def get_num_nodes(self) -> int:
        return int(self.load_graph()["num_nodes"])

    def get_num_edges(self) -> int:
        graph = self.load_graph()
        return int(torch.as_tensor(graph.get("src", torch.empty(0))).numel())

    def get_local_node_ids(self, rank: int, *, device: str | torch.device = "cpu") -> Tensor:
        dist_path = self.artifact_dir / "dist.pt"
        if not dist_path.exists():
            return torch.arange(self.get_num_nodes(), dtype=torch.long, device=device)
        dist = self.load_dist()
        owner = dist.get("node_master", dist.get("node_owner"))
        owner_t = None if owner is None else torch.as_tensor(owner, dtype=torch.long).cpu().reshape(-1)
        parts = dist.get("local_node_ids_by_part")
        if not isinstance(parts, list) or not (0 <= int(rank) < len(parts)):
            if owner_t is not None and int(owner_t.numel()) == self.get_num_nodes():
                return (owner_t == int(rank)).nonzero(as_tuple=True)[0].to(device=device)
            return torch.arange(self.get_num_nodes(), dtype=torch.long, device=device)
        nodes = _local_node_ids_with_missing_owned(
            parts,
            rank=int(rank),
            owner=owner_t,
            num_nodes=self.get_num_nodes(),
        )
        return nodes.to(device=device).reshape(-1).contiguous()

    def get_node_owner_index(
        self,
        *,
        world_size: int,
        device: str | torch.device = "cpu",
        owner_key: str = "node_master",
    ) -> NodeOwnerIndex:
        num_nodes = self.get_num_nodes()
        dist = self.load_dist() if (self.artifact_dir / "dist.pt").exists() else None
        owner = None if dist is None else dist.get(owner_key, dist.get("node_owner"))
        if owner is None:
            owner = torch.arange(num_nodes, dtype=torch.long) % int(world_size)
        owner_t = torch.as_tensor(owner, dtype=torch.long, device=device).reshape(-1)
        if int(owner_t.numel()) != num_nodes:
            raise ValueError("node owner index must have one row per node")
        local_row = self._owner_local_rows_from_rank_artifacts(
            owner=owner_t,
            num_nodes=num_nodes,
            world_size=int(world_size),
            device=device,
        )
        if local_row is None:
            local_row = _owner_local_rows_from_dist(dist, owner=owner_t, num_nodes=num_nodes, device=device)
        return NodeOwnerIndex(owner=owner_t, local_row=local_row)

    def _owner_local_rows_from_rank_artifacts(
        self,
        *,
        owner: Tensor,
        num_nodes: int,
        world_size: int,
        device: str | torch.device,
    ) -> Tensor | None:
        local_row = torch.full((int(num_nodes),), -1, dtype=torch.long, device=device)
        owner_cpu = owner.to(device="cpu", dtype=torch.long).reshape(-1)
        for rank in range(int(world_size)):
            rank_path = self.artifact_dir / f"rank_{rank:03d}.pt"
            if not rank_path.exists():
                return None
            rank_data = self.load_rank(rank)
            if int(rank_data.get("replica_count", 0)) > 0:
                return None
            node_ids = rank_data.get("local_node_ids")
            if node_ids is None:
                return None
            nodes = torch.as_tensor(node_ids, dtype=torch.long).reshape(-1).cpu()
            if int(nodes.numel()) == 0:
                continue
            owned = nodes[owner_cpu.index_select(0, nodes) == int(rank)]
            if int(owned.numel()) == 0:
                continue
            source_pos = torch.arange(int(nodes.numel()), dtype=torch.long)
            row_map = torch.full((int(num_nodes),), -1, dtype=torch.long)
            row_map.index_copy_(0, nodes, source_pos)
            local_row.index_copy_(0, owned.to(device=device), row_map.index_select(0, owned).to(device=device))
        if bool((local_row < 0).any().item()):
            return None
        return local_row


def load_dataset(artifact_dir: str | Path) -> DatasetLoader:
    return DatasetLoader(artifact_dir)


def _optional_tensor(
    value: Any,
    *,
    dtype: torch.dtype | None = None,
    device: str | torch.device = "cpu",
) -> Tensor | None:
    if value is None:
        return None
    return torch.as_tensor(value, dtype=dtype, device=device)


def _feature_row_map(ids: Any, *, size: int, device: str | torch.device) -> Tensor | None:
    if ids is None:
        return None
    ids_t = torch.as_tensor(ids, dtype=torch.long, device=device).reshape(-1)
    row_map = torch.full((int(size),), -1, dtype=torch.long, device=device)
    if int(ids_t.numel()) > 0:
        row_map.index_copy_(0, ids_t, torch.arange(int(ids_t.numel()), dtype=torch.long, device=device))
    return row_map


def _validate_node_label_alignment(
    *,
    labels: Tensor,
    nodes: Tensor,
    timestamps: Tensor,
    split_ids: Tensor,
) -> None:
    row_count = int(labels.shape[0]) if labels.dim() > 0 else 1
    if int(nodes.reshape(-1).numel()) != row_count:
        raise ValueError("node_label_nodes must have one row per node_label")
    if int(timestamps.reshape(-1).numel()) != row_count:
        raise ValueError("node_label_ts must have one row per node_label")
    if int(split_ids.reshape(-1).numel()) != row_count:
        raise ValueError("node_label_split must have one row per node_label")


def _local_node_ids_with_missing_owned(
    parts: list[Any],
    *,
    rank: int,
    owner: Tensor | None,
    num_nodes: int,
) -> Tensor:
    base = torch.empty(0, dtype=torch.long)
    if 0 <= int(rank) < len(parts):
        base = torch.as_tensor(parts[int(rank)], dtype=torch.long).reshape(-1).cpu()
    if owner is None or int(owner.numel()) != int(num_nodes):
        return base.contiguous()
    owner_cpu = owner.to(dtype=torch.long).reshape(-1).cpu()
    if int(base.numel()) > 0:
        base = base[owner_cpu.index_select(0, base) == int(rank)]
    owned = (owner_cpu == int(rank)).nonzero(as_tuple=True)[0]
    if int(owned.numel()) == 0:
        return base.contiguous()
    if int(base.numel()) == 0:
        return owned.contiguous()
    covered = torch.zeros(int(num_nodes), dtype=torch.bool)
    covered[base] = True
    missing = owned[~covered.index_select(0, owned)]
    if int(missing.numel()) == 0:
        return base.contiguous()
    return torch.cat((base, missing), dim=0).contiguous()


def _owner_local_rows_from_dist(
    dist: dict[str, Any] | None,
    *,
    owner: Tensor,
    num_nodes: int,
    device: str | torch.device,
) -> Tensor:
    fallback = _owner_compact_local_rows(owner=owner, num_nodes=num_nodes, device=device)
    if dist is None:
        return fallback
    parts = dist.get("local_node_ids_by_part")
    if not isinstance(parts, list):
        return fallback
    local_row = torch.full((int(num_nodes),), -1, dtype=torch.long, device=device)
    owner_cpu = owner.to(device="cpu", dtype=torch.long)
    num_ranks = max(len(parts), int(owner_cpu.max().item()) + 1 if int(owner_cpu.numel()) else 0)
    for rank in range(num_ranks):
        node_ids = _local_node_ids_with_missing_owned(
            parts,
            rank=rank,
            owner=owner_cpu,
            num_nodes=num_nodes,
        )
        if int(node_ids.numel()) == 0:
            continue
        pos = torch.arange(int(node_ids.numel()), dtype=torch.long, device=device)
        local_row[node_ids.to(device=device)] = pos
    if bool((local_row < 0).any().item()):
        return fallback
    return local_row


def _owner_compact_local_rows(*, owner: Tensor, num_nodes: int, device: str | torch.device) -> Tensor:
    local_row = torch.full((int(num_nodes),), -1, dtype=torch.long, device=device)
    owner_cpu = owner.to(device="cpu", dtype=torch.long).reshape(-1)
    num_ranks = int(owner_cpu.max().item()) + 1 if int(owner_cpu.numel()) else 0
    for rank in range(num_ranks):
        nodes = (owner_cpu == int(rank)).nonzero(as_tuple=True)[0]
        if int(nodes.numel()) == 0:
            continue
        local_row.index_copy_(
            0,
            nodes.to(device=device),
            torch.arange(int(nodes.numel()), dtype=torch.long, device=device),
        )
    if bool((local_row < 0).any().item()):
        return torch.arange(int(num_nodes), dtype=torch.long, device=device)
    return local_row


__all__ = ["DatasetLoader", "NodeOwnerIndex", "load_dataset"]
