from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .graph import FeatureManager, GraphStore, LabelStore, StoreBundle


def load_starrygl_store(
    root: str | Path,
    *,
    rank: int = 0,
    map_location: str | torch.device = "cpu",
    mmap: bool = False,
    feature_mmap: bool | None = None,
    require_label: bool = False,
    load_temporal_csr: bool = True,
) -> StoreBundle:
    path = Path(root)
    feature_mmap = bool(mmap) if feature_mmap is None else bool(feature_mmap)
    prepare = _load_pt(path / "prepare.pt", map_location=map_location, mmap=bool(mmap))
    prepare = _merge_graph_shard(
        prepare,
        _load_optional_graph_shard(path, rank=int(rank), map_location=map_location, mmap=bool(mmap), slim=not bool(load_temporal_csr)),
        rank=int(rank),
        root=path,
        map_location=map_location,
        mmap=bool(mmap),
        load_temporal_csr=bool(load_temporal_csr),
    )
    feature = _load_pt(path / f"feature_{int(rank):03d}.pt", map_location=map_location, mmap=bool(feature_mmap))
    label_path = path / f"label_{int(rank):03d}.pt"
    if label_path.exists():
        label = _load_pt(label_path, map_location=map_location, mmap=bool(mmap))
    elif require_label:
        raise FileNotFoundError(label_path)
    else:
        label = None
    return StoreBundle(
        graph=GraphStore.from_prepare(prepare, rank=int(rank)),
        features=FeatureManager.from_shard(feature),
        labels=LabelStore.from_shard(label),
    )


def _load_pt(path: Path, *, map_location: str | torch.device, mmap: bool) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(
        str(path) if mmap else path,
        map_location=map_location,
        weights_only=False,
        mmap=bool(mmap),
    )


def _load_optional_pt(path: Path, *, map_location: str | torch.device, mmap: bool) -> Any | None:
    if not path.exists():
        return None
    return _load_pt(path, map_location=map_location, mmap=bool(mmap))


def _load_optional_graph_shard(
    root: Path,
    *,
    rank: int,
    map_location: str | torch.device,
    mmap: bool,
    slim: bool,
) -> Any | None:
    if slim:
        for name in (f"graph_{int(rank):03d}.event.pt", f"graph_{int(rank):03d}.slim.pt"):
            value = _load_optional_pt(root / name, map_location=map_location, mmap=bool(mmap))
            if value is not None:
                return value
    return _load_optional_pt(root / f"graph_{int(rank):03d}.pt", map_location=map_location, mmap=bool(mmap))


def _merge_graph_shard(
    prepare: Any,
    shard: Any | None,
    *,
    rank: int,
    root: Path,
    map_location: str | torch.device,
    mmap: bool,
    load_temporal_csr: bool,
) -> Any:
    if shard is None or not isinstance(prepare, dict) or not isinstance(shard, dict):
        return prepare
    out = dict(prepare)
    world_size = int(out.get("meta", {}).get("world_size", int(rank) + 1))
    event_views = [{} for _ in range(max(world_size, int(rank) + 1))]
    snapshot_views = [{} for _ in range(max(world_size, int(rank) + 1))]
    event_views[int(rank)] = shard.get("event_view", {})
    snapshot_views[int(rank)] = _restore_snapshot_view(shard.get("snapshot_csc_view", {}))
    out["event_views"] = event_views
    out["snapshot_csc_views"] = snapshot_views
    if bool(load_temporal_csr):
        temporal_csr = shard.get("temporal_csr_view", out.get("temporal_csr_view", {}))
        if not temporal_csr:
            standalone = _load_optional_pt(root / "temporal_csr.pt", map_location=map_location, mmap=bool(mmap))
            if isinstance(standalone, dict):
                temporal_csr = standalone.get("temporal_csr_view", standalone)
        if not temporal_csr and int(rank) != 0:
            graph0 = _load_optional_graph_shard(root, rank=0, map_location=map_location, mmap=bool(mmap), slim=False)
            if isinstance(graph0, dict):
                temporal_csr = graph0.get("temporal_csr_view", temporal_csr)
        out["temporal_csr_view"] = temporal_csr
    else:
        out["temporal_csr_view"] = {}
    return out


def _restore_snapshot_view(view: Any) -> Any:
    if not isinstance(view, dict):
        return view
    if view.get("slice_format") == "columnar_v1":
        view = _unpack_snapshot_slices(view)
    dst_nodes = view.get("dst_nodes")
    dst_node_chunk = view.get("dst_node_chunk")
    dst_feature_row = view.get("dst_feature_row")
    if dst_nodes is None:
        return view
    out = dict(view)
    restored = []
    for item in out.get("slices", []) or []:
        if not isinstance(item, dict):
            restored.append(item)
            continue
        row = dict(item)
        extra_src = row.pop("extra_src_nodes", None)
        row["dst_nodes"] = dst_nodes
        row["src_nodes"] = (
            torch.cat((dst_nodes, extra_src.long()), dim=0)
            if isinstance(extra_src, torch.Tensor) and int(extra_src.numel()) > 0
            else dst_nodes
        )
        extra_chunk = row.pop("extra_node_chunk", None)
        if isinstance(dst_node_chunk, torch.Tensor):
            row["node_chunk"] = (
                torch.cat((dst_node_chunk, extra_chunk.long()), dim=0)
                if isinstance(extra_chunk, torch.Tensor) and int(extra_chunk.numel()) > 0
                else dst_node_chunk
            )
        extra_feature_row = row.pop("extra_src_feature_row", None)
        if isinstance(dst_feature_row, torch.Tensor):
            row["src_feature_row"] = (
                torch.cat((dst_feature_row, extra_feature_row.long()), dim=0)
                if isinstance(extra_feature_row, torch.Tensor) and int(extra_feature_row.numel()) > 0
                else dst_feature_row
            )
        restored.append(row)
    out["slices"] = restored
    return out


def _unpack_snapshot_slices(view: dict[str, Any]) -> dict[str, Any]:
    out = dict(view)
    count = int(out.get("slice_count", torch.tensor(0)).item())
    snapshot_ids = out.get("snapshot_ids")
    tensors = out.get("slice_tensors", {})
    ptrs = out.get("slice_ptrs", {})
    routes = out.get("slice_routes")
    rows = []
    for idx in range(count):
        row: dict[str, Any] = {
            "snapshot_id": int(snapshot_ids[idx].item()) if isinstance(snapshot_ids, torch.Tensor) else idx
        }
        if isinstance(tensors, dict) and isinstance(ptrs, dict):
            for field, values in tensors.items():
                ptr = ptrs.get(field)
                if not isinstance(values, torch.Tensor) or not isinstance(ptr, torch.Tensor):
                    continue
                begin = int(ptr[idx].item())
                end = int(ptr[idx + 1].item())
                row[field] = values[begin:end]
        if isinstance(routes, dict):
            row["route"] = _unpack_snapshot_route(routes, idx)
        rows.append(row)
    out["slices"] = rows
    out.pop("slice_format", None)
    out.pop("slice_count", None)
    out.pop("snapshot_ids", None)
    out.pop("slice_tensors", None)
    out.pop("slice_ptrs", None)
    out.pop("slice_routes", None)
    return out


def _unpack_snapshot_route(routes: dict[str, Any], idx: int) -> dict[str, Any]:
    send_sizes = routes.get("send_sizes")
    recv_sizes = routes.get("recv_sizes")
    ticket = routes.get("ticket")
    send_index = _slice_route_tensor(routes.get("send_index"), routes.get("send_index_ptr"), idx)
    recv_src_row = _slice_route_tensor(routes.get("recv_src_row"), routes.get("recv_src_row_ptr"), idx)
    ticket_value = int(ticket[idx].item()) if isinstance(ticket, torch.Tensor) and int(ticket[idx].item()) >= 0 else None
    return {
        "send_sizes": send_sizes[idx].tolist() if isinstance(send_sizes, torch.Tensor) else [],
        "recv_sizes": recv_sizes[idx].tolist() if isinstance(recv_sizes, torch.Tensor) else [],
        "send_index": send_index,
        "recv_src_row": recv_src_row,
        "ticket": ticket_value,
    }


def _slice_route_tensor(values: Any, ptr: Any, idx: int) -> torch.Tensor | None:
    if not isinstance(values, torch.Tensor) or not isinstance(ptr, torch.Tensor):
        return None
    begin = int(ptr[idx].item())
    end = int(ptr[idx + 1].item())
    if begin == end:
        return None
    return values[begin:end]


__all__ = ["load_starrygl_store"]
