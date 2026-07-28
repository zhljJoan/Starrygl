from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

from .build_part_graph import PrepareConfig, PreparedViews, prepare_graph_views


@dataclass(frozen=True)
class GraphData:
    src: Tensor
    dst: Tensor
    ts: Tensor
    edge_ids: Tensor
    num_nodes: int
    time_ptr_2: Tensor | None = None
    node_feat: Tensor | None = None
    edge_feat: Tensor | None = None
    node_label: Tensor | None = None
    node_label_nodes: Tensor | None = None
    node_label_ts: Tensor | None = None
    node_label_split: Tensor | None = None
    edge_label: Tensor | None = None
    split_labels: Tensor | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


def load_graph_data(data: Mapping[str, Any] | str | Path) -> GraphData:
    """Load the minimal graph tensors needed by the target prepare path."""

    graph = _load_graph_like(data)
    src = _required_long(graph, "src")
    dst = _required_long(graph, "dst")
    if int(src.numel()) != int(dst.numel()):
        raise ValueError("src and dst must have the same length")
    ts = _optional_tensor(graph.get("ts"), dtype=torch.float32)
    if ts is None:
        ts = torch.arange(int(src.numel()), dtype=torch.float32)
    if int(ts.numel()) != int(src.numel()):
        raise ValueError("ts must have one value per edge")
    edge_ids = _optional_tensor(graph.get("edge_ids"), dtype=torch.long)
    if edge_ids is None:
        edge_ids = torch.arange(int(src.numel()), dtype=torch.long)
    if int(edge_ids.numel()) != int(src.numel()):
        raise ValueError("edge_ids must have one value per edge")

    order = torch.argsort(ts, stable=True)
    src = src.index_select(0, order)
    dst = dst.index_select(0, order)
    ts = ts.index_select(0, order)
    edge_ids = edge_ids.index_select(0, order)
    edge_feat = _reorder_edge_aligned_optional(graph.get("edge_feat"), order=order, edge_ids=edge_ids, preserve_dtype=True)
    edge_label = _reorder_edge_aligned_optional(graph.get("edge_label"), order=order, edge_ids=edge_ids, preserve_dtype=False)
    if edge_label is None:
        edge_label = _reorder_edge_aligned_optional(graph.get("edge_weight"), order=order, edge_ids=edge_ids, preserve_dtype=False)
    split_labels = _reorder_optional_long(graph.get("split_labels"), order)

    max_events = graph.get("max_events")
    if max_events is not None:
        limit = max(0, min(int(max_events), int(src.numel())))
        src = src[:limit].contiguous()
        dst = dst[:limit].contiguous()
        ts = ts[:limit].contiguous()
        edge_ids = edge_ids[:limit].contiguous()
        edge_feat = None if edge_feat is None else edge_feat[:limit].contiguous()
        edge_label = None if edge_label is None else edge_label[:limit].contiguous()
        split_labels = None if split_labels is None else split_labels[:limit].contiguous()

    if bool(graph.get("compact_nodes", False)):
        nodes, inverse = torch.unique(torch.cat((src, dst), dim=0), sorted=True, return_inverse=True)
        src = inverse[: int(src.numel())].long().contiguous()
        dst = inverse[int(src.numel()) :].long().contiguous()
        graph["num_nodes"] = int(nodes.numel())

    time_ptr_2 = _optional_tensor(graph.get("time_ptr_2"), dtype=torch.long)
    node_feat = _optional_tensor(graph.get("node_feat"), dtype=None)
    node_label = _optional_tensor(graph.get("node_label"), dtype=None)
    node_label_nodes = _optional_tensor(graph.get("node_label_nodes"), dtype=torch.long)
    node_label_ts = _optional_tensor(graph.get("node_label_ts"), dtype=torch.float32)
    node_label_split = _optional_tensor(graph.get("node_label_split"), dtype=torch.uint8)
    num_nodes = int(graph.get("num_nodes", _infer_num_nodes(src=src, dst=dst)))
    if node_label_nodes is not None and int(node_label_nodes.numel()) > 0:
        num_nodes = max(num_nodes, int(node_label_nodes.max().item()) + 1)
    if node_feat is not None and node_feat.dim() > 0:
        num_nodes = max(num_nodes, int(node_feat.shape[0]))
    if node_label is not None and node_label.dim() == 2 and time_ptr_2 is not None and int(node_label.shape[0]) == int(time_ptr_2.shape[0]):
        node_label = node_label.unsqueeze(-1).contiguous()
    node_feat_source = str(graph.get("node_feat_source", "")).strip().lower()
    node_label_source = str(graph.get("node_label_source", "")).strip().lower()
    if (
        time_ptr_2 is None
        and "event_snapshot_bins" in graph
        and node_feat is None
        and node_feat_source in {"snapshot_degree", "snapshot_log_degree"}
        and int(graph.get("event_snapshot_lags", graph.get("lags", 1))) > 1
    ):
        weighted = bool(graph.get("degree_xy", False))
        weight = edge_label.reshape(-1) if weighted and edge_label is not None else None
        web = _flare_web_snapshot_tensors(
            src=src,
            dst=dst,
            ts=ts,
            edge_ids=edge_ids,
            edge_feat=edge_feat,
            edge_label=edge_label,
            weight=weight,
            num_nodes=num_nodes,
            bins=int(graph.get("event_snapshot_bins", 1)),
            lags=int(graph.get("event_snapshot_lags", graph.get("lags", 1))),
            skiptime=int(graph.get("event_snapshot_skiptime", graph.get("skiptime", 1))),
            log_feature=node_feat_source == "snapshot_log_degree",
            log_label=node_label_source in {"snapshot_next_log_in_degree", "log_snapshot_next_in_degree"},
        )
        src = web["src"]
        dst = web["dst"]
        ts = web["ts"]
        edge_ids = web["edge_ids"]
        edge_feat = web["edge_feat"]
        edge_label = web["edge_label"]
        time_ptr_2 = web["time_ptr_2"]
        node_feat = web["node_feat"]
        node_label = web["node_label"]
    if time_ptr_2 is None and "event_snapshot_bins" in graph:
        time_ptr_2 = _event_snapshot_time_ptr_2(
            edge_count=int(src.numel()),
            bins=int(graph.get("event_snapshot_bins", 1)),
            lags=int(graph.get("event_snapshot_lags", graph.get("lags", 1))),
        )
    if node_feat is None and node_feat_source in {"snapshot_degree", "snapshot_log_degree"}:
        base_ptr = _base_snapshot_ptr(time_ptr_2)
        weighted = bool(graph.get("degree_xy", False))
        weight = edge_label.reshape(-1) if weighted and edge_label is not None else None
        snapshot_degree = _snapshot_degree_features(
            src=src,
            dst=dst,
            ptr=base_ptr,
            num_nodes=num_nodes,
            weight=weight,
        )
        feature_degree = torch.log1p(snapshot_degree) if node_feat_source == "snapshot_log_degree" else snapshot_degree
        node_feat = _lagged_snapshot_features(feature_degree, time_ptr_2=time_ptr_2, base_ptr=base_ptr)
        if node_label is None:
            label = _next_snapshot_in_degree(snapshot_degree[..., :1])
            node_label = torch.log1p(label) if node_label_source in {"snapshot_next_log_in_degree", "log_snapshot_next_in_degree"} else label
    return GraphData(
        src=src,
        dst=dst,
        ts=ts,
        edge_ids=edge_ids,
        num_nodes=num_nodes,
        time_ptr_2=time_ptr_2,
        node_feat=node_feat,
        edge_feat=edge_feat,
        node_label=node_label,
        node_label_nodes=node_label_nodes,
        node_label_ts=node_label_ts,
        node_label_split=node_label_split,
        edge_label=edge_label,
        split_labels=split_labels,
        meta={k: v for k, v in graph.items() if k not in _TENSOR_KEYS},
    )


def prepare_graph_data(
    data: GraphData | Mapping[str, Any] | str | Path,
    *,
    config: PrepareConfig,
    node_master: Tensor | None = None,
    edge_master: Tensor | None = None,
    hot_node_ids: Tensor | None = None,
) -> PreparedViews:
    graph = data if isinstance(data, GraphData) else load_graph_data(data)
    if config.time_ptr_2 is None and graph.time_ptr_2 is not None:
        config = PrepareConfig(
            world_size=config.world_size,
            chunks_per_rank=config.chunks_per_rank,
            num_time_slices=config.num_time_slices,
            time_ptr_2=graph.time_ptr_2,
            time_split=config.time_split,
            target_batch_size=config.target_batch_size,
            partition_backend=config.partition_backend,
            speed_partition_beta=config.speed_partition_beta,
            speed_partition_topk_ratio=config.speed_partition_topk_ratio,
            speed_partition_topk_type=config.speed_partition_topk_type,
            temporal_csr_bidirectional=config.temporal_csr_bidirectional,
            temporal_csr_shared=config.temporal_csr_shared,
            split_ratios=config.split_ratios,
            include_state_write_routes=config.include_state_write_routes,
            include_event_view=config.include_event_view,
            include_temporal_csr=config.include_temporal_csr,
            include_snapshot_csc=config.include_snapshot_csc,
            profile_prepare=config.profile_prepare,
        )
    return prepare_graph_views(
        src=graph.src,
        dst=graph.dst,
        ts=graph.ts,
        num_nodes=graph.num_nodes,
        config=config,
        edge_ids=graph.edge_ids,
        split_labels=graph.split_labels,
        node_master=node_master,
        edge_master=edge_master,
        hot_node_ids=hot_node_ids,
    )


def _load_graph_like(data: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(data, Mapping):
        row = dict(data)
        source = row.get("source", row.get("path", row.get("data")))
        if source is not None:
            graph = _load_graph_like(source)
            graph.update({k: v for k, v in row.items() if k not in {"source", "path", "data"}})
            return _normalize_keys(graph)
        return _normalize_keys(row)
    path = Path(data).expanduser()
    if path.is_dir():
        return _load_graph_dir(path)
    if path.suffix in {".pt", ".pth"}:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(obj, Mapping):
            raise ValueError("torch graph payload must be a mapping")
        return _normalize_keys(dict(obj))
    if path.suffix == ".csv":
        return _read_edge_table(path, delimiter=",")
    if path.suffix == ".edges" or path.name == "edges.txt":
        return _read_edge_table(path, delimiter=None)
    raise ValueError(f"unsupported graph data source: {path}")


def _load_graph_dir(path: Path) -> dict[str, Any]:
    graph_path = path / "graph.pt"
    if graph_path.exists():
        obj = torch.load(graph_path, map_location="cpu", weights_only=False)
        if not isinstance(obj, Mapping):
            raise ValueError(f"graph.pt payload must be a mapping: {graph_path}")
        graph = _normalize_keys(dict(obj))
        _load_sidecar_tensors(path, graph)
        return graph
    edge_path = path / "edges.csv"
    delimiter = ","
    if not edge_path.exists():
        matches = sorted(path.glob("*.edges"))
        if not matches:
            txt = path / "edges.txt"
            if not txt.exists():
                raise ValueError(f"graph directory must contain edges.csv, *.edges, or edges.txt: {path}")
            edge_path = txt
            delimiter = None
        else:
            edge_path = matches[0]
            delimiter = None
    graph = _read_edge_table(edge_path, delimiter=delimiter)
    _load_sidecar_tensors(path, graph)
    _load_node_label_table(path, graph)
    return graph


def _load_sidecar_tensors(path: Path, graph: dict[str, Any]) -> None:
    for key, names in {
        "node_feat": ("node_features.pt", "node_feat.pt", "nodes.pt"),
        "edge_feat": ("edge_features.pt", "edge_feat.pt"),
        "node_label": ("node_labels.pt", "node_label.pt"),
        "edge_label": ("edge_labels.pt", "edge_label.pt"),
    }.items():
        value = _load_first_tensor(path, names)
        if value is not None:
            graph[key] = value


def _normalize_keys(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data.get("dataset", data)) if isinstance(data.get("dataset"), Mapping) else dict(data)
    edge_index = out.get("edge_index")
    if edge_index is not None and ("src" not in out or "dst" not in out):
        edges = torch.as_tensor(edge_index)
        if edges.dim() != 2:
            raise ValueError("edge_index must be a rank-2 tensor")
        if int(edges.size(0)) < 2 and int(edges.size(1)) >= 2:
            edges = edges.t()
        out["src"] = edges[0]
        out["dst"] = edges[1]
        if "ts" not in out and int(edges.size(0)) >= 3:
            out["ts"] = edges[2]
    aliases = {
        "u": "src",
        "i": "dst",
        "time": "ts",
        "eid": "edge_ids",
        "edge_id": "edge_ids",
        "ext_roll": "split_labels",
        "x": "node_feat",
        "efeat": "edge_feat",
        "y": "node_label",
    }
    for src_key, dst_key in aliases.items():
        if dst_key not in out and src_key in out:
            out[dst_key] = out[src_key]
    return out


def _read_edge_table(path: Path, *, delimiter: str | None) -> dict[str, Tensor]:
    if delimiter == ",":
        graph = _read_edge_table_pandas(path)
        if graph is not None:
            return graph
    with path.open("r", encoding="utf-8", newline="") as f:
        if delimiter is None:
            rows = _read_whitespace_rows(f)
            return _edge_table_from_rows(rows)
        else:
            reader = csv.reader(f, delimiter=delimiter)
            return _edge_table_from_reader(reader)


def _read_edge_table_pandas(path: Path) -> dict[str, Tensor] | None:
    try:
        import pandas as pd  # type: ignore
    except Exception:
        return None
    try:
        header = list(pd.read_csv(path, nrows=0).columns)
        names = {str(name).strip().lower(): str(name) for name in header}
        src = names.get("src", names.get("u"))
        dst = names.get("dst", names.get("i"))
        ts = names.get("ts", names.get("time"))
        if src is None or dst is None:
            return None
        usecols = [src, dst]
        if ts is not None:
            usecols.append(ts)
        split = names.get("split", names.get("split_label", names.get("split_labels", names.get("ext_roll"))))
        if split is not None:
            usecols.append(split)
        eid = names.get("edge_id", names.get("eid"))
        if eid is not None:
            usecols.append(eid)
        label = names.get("label", names.get("weight", names.get("rating")))
        if label is not None:
            usecols.append(label)
        kwargs = {"usecols": usecols}
        if "on_bad_lines" in pd.read_csv.__code__.co_varnames:
            kwargs["on_bad_lines"] = "skip"
        df = pd.read_csv(path, **kwargs)
        df = df.dropna(subset=[src, dst] + ([ts] if ts is not None else []))
        graph = {
            "src": torch.from_numpy(df[src].to_numpy(dtype="int64", copy=True)),
            "dst": torch.from_numpy(df[dst].to_numpy(dtype="int64", copy=True)),
            "ts": torch.from_numpy(df[ts].to_numpy(dtype="float32", copy=True)) if ts is not None else torch.arange(len(df), dtype=torch.float32),
        }
        if split is not None:
            graph["split_labels"] = torch.from_numpy(df[split].fillna(0).to_numpy(dtype="int64", copy=True))
        if eid is not None:
            graph["edge_ids"] = torch.from_numpy(df[eid].fillna(0).to_numpy(dtype="int64", copy=True))
        if label is not None:
            graph["edge_label"] = torch.from_numpy(df[label].fillna(0).to_numpy(dtype="float32", copy=True))
        return graph
    except Exception:
        return None


def _edge_table_from_reader(reader: Any) -> dict[str, Tensor]:
    first: list[str] | None = None
    for row in reader:
        if row and not row[0].lstrip().startswith("#"):
            first = row
            break
    if first is None:
        return {
            "src": torch.empty(0, dtype=torch.long),
            "dst": torch.empty(0, dtype=torch.long),
            "ts": torch.empty(0, dtype=torch.float32),
        }
    header = first if _looks_like_header(first) else None
    first_data = None if header is not None else first
    columns = _edge_columns(header, width=len(first))
    required_width = max(int(idx) for idx in columns.values()) + 1
    values: dict[str, list[str]] = {name: [] for name in columns}

    def append(row: list[str]) -> None:
        if len(row) < required_width:
            return
        for name, idx in columns.items():
            values[name].append(row[idx])

    if first_data is not None:
        append(first_data)
    for row in reader:
        if row and not row[0].lstrip().startswith("#"):
            append(row)
    return _edge_table_from_column_values(values)


def _edge_table_from_rows(rows: list[list[str]]) -> dict[str, Tensor]:
    header = rows.pop(0) if rows and _looks_like_header(rows[0]) else None
    if not rows:
        return {
            "src": torch.empty(0, dtype=torch.long),
            "dst": torch.empty(0, dtype=torch.long),
            "ts": torch.empty(0, dtype=torch.float32),
        }
    columns = _edge_columns(header, width=len(rows[0]))
    required_width = max(int(idx) for idx in columns.values()) + 1
    if any(len(row) < required_width for row in rows):
        rows = [row for row in rows if len(row) >= required_width]
    values = {name: [row[idx] for row in rows] for name, idx in columns.items()}
    return _edge_table_from_column_values(values)


def _edge_table_from_column_values(values: Mapping[str, list[str]]) -> dict[str, Tensor]:
    graph = {
        "src": _column(values["src"], dtype=torch.long),
        "dst": _column(values["dst"], dtype=torch.long),
        "ts": _column(values["ts"], dtype=torch.float32),
    }
    if "edge_label" in values:
        graph["edge_label"] = _column(values["edge_label"], dtype=torch.float32)
    if "edge_ids" in values:
        graph["edge_ids"] = _column(values["edge_ids"], dtype=torch.long)
    if "split_labels" in values:
        graph["split_labels"] = _column(values["split_labels"], dtype=torch.long)
    return graph


def _read_whitespace_rows(f: Any) -> list[list[str]]:
    rows = []
    for line in f:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("%"):
            continue
        rows.append(stripped.split())
    return rows


def _looks_like_header(row: list[str]) -> bool:
    return any(any(ch.isalpha() for ch in str(field)) for field in row)


def _edge_columns(header: list[str] | None, *, width: int) -> dict[str, int]:
    if header is None:
        if width < 2:
            raise ValueError("edge table must have at least src and dst columns")
        return {"src": 0, "dst": 1, "ts": width - 1, **({"edge_label": width - 2} if width >= 4 else {})}
    cols = {name.strip().lower(): idx for idx, name in enumerate(header)}
    src = cols.get("src", cols.get("u"))
    dst = cols.get("dst", cols.get("i"))
    ts = cols.get("ts", cols.get("time"))
    if src is None or dst is None:
        raise ValueError("edge table header must include src/dst columns")
    out = {"src": int(src), "dst": int(dst), "ts": int(ts) if ts is not None else width - 1}
    label = cols.get("label", cols.get("weight", cols.get("rating")))
    eid = cols.get("edge_id", cols.get("eid"))
    split = cols.get("split", cols.get("split_label", cols.get("split_labels", cols.get("ext_roll"))))
    if label is not None:
        out["edge_label"] = int(label)
    if eid is not None:
        out["edge_ids"] = int(eid)
    if split is not None:
        out["split_labels"] = int(split)
    return out


def _column(values: tuple[str, ...], *, dtype: torch.dtype) -> Tensor:
    if dtype == torch.long:
        return torch.tensor([int(float(value)) for value in values], dtype=torch.long)
    return torch.tensor([float(value) for value in values], dtype=dtype)


def _column_from_rows(rows: list[list[str]], idx: int, *, dtype: torch.dtype) -> Tensor:
    if dtype == torch.long:
        return torch.tensor([int(float(row[idx])) for row in rows], dtype=torch.long)
    return torch.tensor([float(row[idx]) for row in rows], dtype=dtype)


def _load_first_tensor(path: Path, names: tuple[str, ...]) -> Tensor | None:
    for name in names:
        candidate = path / name
        if candidate.exists():
            try:
                value = torch.load(str(candidate), map_location="cpu", mmap=True, weights_only=False)
            except TypeError:
                value = torch.load(candidate, map_location="cpu", weights_only=False)
            if isinstance(value, Mapping):
                for key in ("feat", "features", "data", "x", "y"):
                    if key in value:
                        value = value[key]
                        break
            return torch.as_tensor(value).cpu()
    return None


def _load_node_label_table(path: Path, graph: dict[str, Any]) -> None:
    label_path = path / "labels.csv"
    if not label_path.exists() or "node_label" in graph:
        return
    if _load_node_label_table_pandas(label_path, graph):
        return
    with label_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header = [name.strip().lower() for name in rows.pop(0)] if rows and _looks_like_header(rows[0]) else []
    if not rows:
        return
    cols = {name: idx for idx, name in enumerate(header)}
    node_col = cols.get("node", cols.get("nid", cols.get("id")))
    label_col = cols.get("label", cols.get("y"))
    ts_col = cols.get("time", cols.get("ts"))
    split_col = cols.get("ext_roll", cols.get("split", cols.get("role")))
    if node_col is None or label_col is None:
        return
    graph["node_label_nodes"] = torch.tensor([int(float(row[node_col])) for row in rows], dtype=torch.long)
    graph["node_label"] = torch.tensor([int(float(row[label_col])) for row in rows], dtype=torch.long)
    if ts_col is not None:
        graph["node_label_ts"] = torch.tensor([float(row[ts_col]) for row in rows], dtype=torch.float32)
    if split_col is not None:
        split = torch.tensor([int(float(row[split_col])) for row in rows], dtype=torch.long).clamp(0, 2)
        graph["node_label_split"] = split.to(dtype=torch.uint8)


def _load_node_label_table_pandas(path: Path, graph: dict[str, Any]) -> bool:
    try:
        import pandas as pd  # type: ignore
    except Exception:
        return False
    try:
        header = list(pd.read_csv(path, nrows=0).columns)
        names = {str(name).strip().lower(): str(name) for name in header}
        node = names.get("node", names.get("nid", names.get("id")))
        label = names.get("label", names.get("y"))
        if node is None or label is None:
            return False
        ts = names.get("time", names.get("ts"))
        split = names.get("ext_roll", names.get("split", names.get("role")))
        usecols = [node, label] + ([ts] if ts is not None else []) + ([split] if split is not None else [])
        kwargs = {"usecols": usecols}
        if "on_bad_lines" in pd.read_csv.__code__.co_varnames:
            kwargs["on_bad_lines"] = "skip"
        df = pd.read_csv(path, **kwargs).dropna(subset=[node, label])
        graph["node_label_nodes"] = torch.from_numpy(df[node].to_numpy(dtype="int64", copy=True))
        graph["node_label"] = torch.from_numpy(df[label].to_numpy(dtype="int64", copy=True))
        if ts is not None:
            graph["node_label_ts"] = torch.from_numpy(df[ts].fillna(0).to_numpy(dtype="float32", copy=True))
        if split is not None:
            split_tensor = torch.from_numpy(df[split].fillna(0).to_numpy(dtype="int64", copy=True)).clamp(0, 2)
            graph["node_label_split"] = split_tensor.to(dtype=torch.uint8)
        return True
    except Exception:
        return False


def _required_long(graph: Mapping[str, Any], key: str) -> Tensor:
    if key not in graph:
        raise ValueError(f"graph data missing required field {key!r}")
    return torch.as_tensor(graph[key], dtype=torch.long).cpu().contiguous()


def _optional_tensor(value: Any, *, dtype: torch.dtype | None) -> Tensor | None:
    if value is None:
        return None
    tensor = torch.as_tensor(value).cpu().contiguous()
    if dtype is not None:
        tensor = tensor.to(dtype)
    elif tensor.dtype == torch.bool or not tensor.dtype.is_floating_point:
        tensor = tensor.float()
    return tensor


def _reorder_optional(value: Any, order: Tensor) -> Tensor | None:
    tensor = _optional_tensor(value, dtype=None)
    if tensor is None:
        return None
    if int(tensor.size(0)) != int(order.numel()):
        raise ValueError("edge-aligned tensors must have one row per edge")
    return tensor.index_select(0, order).contiguous()


def _reorder_edge_aligned_optional(value: Any, *, order: Tensor, edge_ids: Tensor, preserve_dtype: bool = False) -> Tensor | None:
    tensor = torch.as_tensor(value).cpu() if bool(preserve_dtype) and value is not None else _optional_tensor(value, dtype=None)
    if tensor is None:
        return None
    rows = int(tensor.size(0))
    edge_count = int(order.numel())
    if rows == edge_count:
        return tensor.index_select(0, order).contiguous()
    if int(edge_ids.numel()) == edge_count and edge_count > 0:
        max_id = int(edge_ids.max().item())
        if rows > max_id:
            sorted_edge_ids = edge_ids.index_select(0, order).long()
            return tensor.index_select(0, sorted_edge_ids).contiguous()
    raise ValueError(
        "edge-aligned tensors must either have one row per loaded edge or be "
        "indexable by edge_ids"
    )


def _reorder_optional_long(value: Any, order: Tensor) -> Tensor | None:
    if value is None:
        return None
    tensor = torch.as_tensor(value, dtype=torch.long).cpu().contiguous()
    if int(tensor.size(0)) != int(order.numel()):
        raise ValueError("edge-aligned tensors must have one row per edge")
    return tensor.index_select(0, order).contiguous()


def _infer_num_nodes(*, src: Tensor, dst: Tensor) -> int:
    if int(src.numel()) == 0:
        return 0
    return int(torch.cat((src, dst)).max().item()) + 1


def _event_snapshot_time_ptr_2(*, edge_count: int, bins: int, lags: int) -> Tensor:
    del lags
    edge_count = int(edge_count)
    if edge_count <= 0:
        return torch.empty((0, 2), dtype=torch.long)
    bins = max(1, min(int(bins), edge_count))
    bounds = torch.linspace(0, edge_count, steps=bins + 1).round().long()
    bounds = torch.unique_consecutive(bounds)
    if int(bounds[-1].item()) != edge_count:
        bounds = torch.cat((bounds, torch.tensor([edge_count], dtype=torch.long)), dim=0)
    rows = [(int(left), int(right)) for left, right in zip(bounds[:-1].tolist(), bounds[1:].tolist()) if int(right) > int(left)]
    return torch.tensor(rows, dtype=torch.long) if rows else torch.empty((0, 2), dtype=torch.long)


def _flare_web_snapshot_tensors(
    *,
    src: Tensor,
    dst: Tensor,
    ts: Tensor,
    edge_ids: Tensor,
    edge_feat: Tensor | None,
    edge_label: Tensor | None,
    weight: Tensor | None,
    num_nodes: int,
    bins: int,
    lags: int,
    skiptime: int,
    log_feature: bool,
    log_label: bool,
) -> dict[str, Tensor | None]:
    windows = _flare_web_window_ranges(ts=ts, bins=int(bins), lags=int(lags), skiptime=int(skiptime))
    if int(windows.numel()) == 0:
        empty_long = torch.empty(0, dtype=torch.long)
        return {
            "src": empty_long,
            "dst": empty_long,
            "ts": torch.empty(0, dtype=torch.float32),
            "edge_ids": empty_long,
            "edge_feat": None if edge_feat is None else edge_feat[:0].contiguous(),
            "edge_label": None if edge_label is None else edge_label[:0].contiguous(),
            "time_ptr_2": torch.empty((0, 2), dtype=torch.long),
            "node_feat": torch.empty((0, int(num_nodes), 2), dtype=torch.float32),
            "node_label": torch.empty((0, int(num_nodes), 1), dtype=torch.float32),
        }
    feats: list[Tensor] = []
    labels: list[Tensor] = []
    for begin, end in windows.tolist():
        begin = int(begin)
        end = int(end)
        src_win = src[begin:end].long()
        dst_win = dst[begin:end].long()
        edge_weight = (
            torch.ones(end - begin, dtype=torch.float32)
            if weight is None
            else weight[begin:end].to(dtype=torch.long).to(dtype=torch.float32).contiguous()
        )
        in_degree = torch.zeros(int(num_nodes), dtype=torch.float32)
        out_degree = torch.zeros(int(num_nodes), dtype=torch.float32)
        in_degree.scatter_add_(0, dst_win, edge_weight)
        out_degree.scatter_add_(0, src_win, edge_weight)
        feature = torch.stack((in_degree, out_degree), dim=1)
        feats.append(torch.log1p(feature) if bool(log_feature) else feature)
        labels.append(torch.log1p(in_degree) if bool(log_label) else in_degree)
    node_label = torch.stack(labels[1:] + [torch.full_like(labels[0], float("nan"))], dim=0).unsqueeze(-1).contiguous()
    return {
        "src": src,
        "dst": dst,
        "ts": ts,
        "edge_ids": edge_ids,
        "edge_feat": None if edge_feat is None else _web_edge_payload(edge_feat),
        "edge_label": None if edge_label is None else _web_edge_payload(edge_label),
        "time_ptr_2": windows.long().contiguous(),
        "node_feat": torch.stack(feats, dim=0).contiguous(),
        "node_label": node_label,
    }


def _flare_web_window_ranges(*, ts: Tensor, bins: int, lags: int, skiptime: int) -> Tensor:
    uniq = torch.unique(ts, sorted=True)[max(0, int(skiptime)) :]
    if int(uniq.numel()) == 0:
        return torch.empty((0, 2), dtype=torch.long)
    start = float(uniq[0].item())
    end = float(uniq[-1].item())
    step = (end - start) / float(max(1, int(bins)))
    rows: list[tuple[int, int]] = []
    ts_float = ts.float().contiguous()
    for i in range(max(0, int(bins) - int(lags))):
        left = start + float(i) * step
        right = start + float(i + int(lags) + 1) * step
        begin = int(torch.searchsorted(ts_float, torch.tensor(left, dtype=ts_float.dtype), right=False).item())
        finish = int(torch.searchsorted(ts_float, torch.tensor(right, dtype=ts_float.dtype), right=False).item())
        if finish - begin > 50:
            rows.append((begin, finish))
    return torch.tensor(rows, dtype=torch.long) if rows else torch.empty((0, 2), dtype=torch.long)


def _web_edge_payload(value: Tensor) -> Tensor:
    if value.dtype.is_floating_point:
        return value.to(dtype=torch.long).to(dtype=torch.float32).contiguous()
    return value.contiguous()


def _base_snapshot_ptr(time_ptr_2: Tensor | None) -> Tensor:
    if time_ptr_2 is None or int(time_ptr_2.numel()) == 0:
        return torch.tensor([0, 0], dtype=torch.long)
    ends = time_ptr_2[:, 1].long().contiguous()
    first = int(time_ptr_2[0, 0].item())
    return torch.cat((torch.tensor([first], dtype=torch.long), ends), dim=0)


def _snapshot_degree_features(
    *,
    src: Tensor,
    dst: Tensor,
    ptr: Tensor,
    num_nodes: int,
    weight: Tensor | None,
) -> Tensor:
    values = []
    for begin, end in zip(ptr[:-1].tolist(), ptr[1:].tolist()):
        begin = int(begin)
        end = int(end)
        if end <= begin:
            values.append(torch.zeros((int(num_nodes), 2), dtype=torch.float32))
            continue
        edge_weight = (
            torch.ones(end - begin, dtype=torch.float32)
            if weight is None
            else weight[begin:end].to(dtype=torch.float32).contiguous()
        )
        in_degree = torch.bincount(dst[begin:end], weights=edge_weight, minlength=int(num_nodes))
        out_degree = torch.bincount(src[begin:end], weights=edge_weight, minlength=int(num_nodes))
        values.append(torch.stack((in_degree, out_degree), dim=1))
    return torch.stack(values, dim=0) if values else torch.empty((0, int(num_nodes), 2), dtype=torch.float32)


def _lagged_snapshot_features(base: Tensor, *, time_ptr_2: Tensor, base_ptr: Tensor) -> Tensor:
    if int(base.numel()) == 0:
        return base
    rows = []
    starts = base_ptr[:-1].long().contiguous()
    ends = base_ptr[1:].long().contiguous()
    for begin, end in time_ptr_2.long().tolist():
        mask = (starts >= int(begin)) & (ends <= int(end))
        ids = torch.nonzero(mask, as_tuple=True)[0]
        if int(ids.numel()) == 0:
            rows.append(base.new_zeros(base.shape[1:]))
        else:
            rows.append(base.index_select(0, ids).sum(dim=0))
    return torch.stack(rows, dim=0)


def _next_snapshot_in_degree(in_degree: Tensor) -> Tensor:
    if int(in_degree.numel()) == 0:
        return in_degree
    out = torch.zeros_like(in_degree)
    if int(in_degree.shape[0]) > 1:
        out[:-1] = in_degree[1:]
    return out


_TENSOR_KEYS = {
    "src",
    "dst",
    "ts",
    "edge_ids",
    "time_ptr_2",
    "node_feat",
    "edge_feat",
    "node_label",
    "node_label_nodes",
    "node_label_ts",
    "node_label_split",
    "edge_label",
    "edge_weight",
    "split_labels",
}


__all__ = ["GraphData", "load_graph_data", "prepare_graph_data"]
