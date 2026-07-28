from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor


_SPLIT_TO_ID = {"train": 0, "val": 1, "test": 2}


def flatten_tgb_node_label_dict(
    node_label_dict: Mapping[Any, Mapping[Any, Any]] | None,
    *,
    edge_ts: Any | None = None,
    edge_split: Any | None = None,
) -> dict[str, Tensor]:
    """Convert timestamp keyed node-label events into StarryGL label tensors."""

    if not isinstance(node_label_dict, Mapping) or not node_label_dict:
        return {}
    times: list[float] = []
    nodes: list[int] = []
    labels: list[Tensor] = []
    for raw_time in sorted(node_label_dict.keys(), key=lambda value: float(value)):
        node_map = node_label_dict[raw_time]
        if not isinstance(node_map, Mapping):
            continue
        for raw_node, raw_label in node_map.items():
            times.append(float(raw_time))
            nodes.append(int(raw_node))
            labels.append(torch.as_tensor(raw_label).detach().cpu())
    if not labels:
        return {}
    label = _stack_labels(labels)
    ts = torch.tensor(times, dtype=torch.float32)
    out = {
        "node_label_nodes": torch.tensor(nodes, dtype=torch.long),
        "node_label_ts": ts,
        "node_label": label,
    }
    split = _infer_tgb_node_label_split(ts, edge_ts=edge_ts, edge_split=edge_split)
    if split is not None:
        out["node_label_split"] = split
    return out


def _stack_labels(labels: list[Tensor]) -> Tensor:
    normalized = [label.reshape(()) if label.ndim == 0 else label.reshape(-1) for label in labels]
    first_shape = tuple(normalized[0].shape)
    if not all(tuple(label.shape) == first_shape for label in normalized):
        raise ValueError("node_label_dict contains labels with inconsistent shapes")
    stacked = torch.stack(normalized, dim=0).contiguous()
    if first_shape == ():
        return stacked.reshape(-1)
    return stacked


def _infer_tgb_node_label_split(
    node_ts: Tensor,
    *,
    edge_ts: Any | None,
    edge_split: Any | None,
) -> Tensor | None:
    if edge_ts is None or edge_split is None:
        return None
    edge_ts_t = torch.as_tensor(edge_ts, dtype=torch.float32).reshape(-1).cpu()
    edge_split_t = torch.as_tensor(edge_split, dtype=torch.long).reshape(-1).cpu()
    if int(edge_ts_t.numel()) == 0 or int(edge_ts_t.numel()) != int(edge_split_t.numel()):
        return None
    split_ids = torch.full((int(node_ts.numel()),), 255, dtype=torch.uint8)
    node_ts = node_ts.to(dtype=torch.float32).reshape(-1).cpu()
    for split_id in _SPLIT_TO_ID.values():
        mask = edge_split_t == int(split_id)
        if not bool(mask.any().item()):
            continue
        split_edge_ts = edge_ts_t.index_select(0, mask.nonzero(as_tuple=True)[0])
        start = float(split_edge_ts.min().item())
        end = float(split_edge_ts.max().item())
        node_mask = (node_ts >= start - 1.0) & (node_ts < end)
        split_ids[node_mask] = int(split_id)
    assigned = split_ids != 255
    if not bool(assigned.any().item()):
        return None
    split_ids[~assigned] = 2
    return split_ids


__all__ = ["flatten_tgb_node_label_dict"]
