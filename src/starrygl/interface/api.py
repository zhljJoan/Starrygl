from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from torch import nn

from starrygl.interface.plan import ChunkBindingPlanner
from starrygl.executor.runtime.trainer import Trainer, maybe_build_model_from_config
from starrygl.interface.spec import (
    DataSource,
    ExecutionOverride,
    ModelBackbone,
    StarrySpec,
    TaskSegment,
    TaskDeclaration,
    normalize_backbone,
    normalize_data_source,
    normalize_override,
    normalize_spec,
    normalize_task,
)
from starrygl.store import PartitionPlan


def compile(
    *,
    data_source: DataSource | Mapping[str, Any] | str | None = None,
    backbone: ModelBackbone | Mapping[str, Any] | str | None = None,
    task_segment: TaskSegment | Mapping[str, Any] | str | None = None,
    graph: Mapping[str, Any] | None = None,
    model: Mapping[str, Any] | nn.Module | str | None = None,
    task: TaskDeclaration | None = None,
    spec: StarrySpec | Mapping[str, Any] | None = None,
    partition_plan: PartitionPlan | None = None,
    override: ExecutionOverride | Mapping[str, Any] | None = None,
    artifact_root: str | Path | None = None,
    train: Mapping[str, Any] | None = None,
    runtime: Mapping[str, Any] | None = None,
    preprocess: Mapping[str, Any] | None = None,
    **metadata: Any,
) -> Trainer:
    """Compile semantic declarations into an observable trainer shell."""

    graph_cfg = _resolve_data_source(data_source=data_source, graph=graph)
    model_cfg, model_obj = _resolve_backbone(backbone=backbone, model=model)
    task_cfg = _resolve_task_segment(task_segment=task_segment, task=task)
    spec_obj = normalize_spec(_derive_spec_from_semantics(spec=spec, graph=graph_cfg, model=model_cfg))
    override_obj = normalize_override(override)
    plan = ChunkBindingPlanner().compile(
        spec=spec_obj,
        task=task_cfg,
        model=model_cfg,
        partition_plan=partition_plan,
        override=override_obj,
    )
    return Trainer(
        graph=graph_cfg,
        model_config=model_cfg,
        model=model_obj,
        task=task_cfg,
        spec=spec_obj,
        plan=plan,
        artifact_root=artifact_root,
        override=override_obj,
        train_config=_mapping_or_empty(train),
        runtime_config=_mapping_or_empty(runtime),
        preprocess_config=_mapping_or_empty(preprocess),
        metadata=dict(metadata),
    )


def from_config(
    config_or_path: Mapping[str, Any] | str | Path,
    *,
    artifact_root: str | Path | None = None,
    override: ExecutionOverride | Mapping[str, Any] | None = None,
) -> Trainer:
    cfg = _load_config(config_or_path)
    config_artifact_root = cfg.get("artifact_root")
    if config_artifact_root is not None and not isinstance(config_artifact_root, (str, Path)):
        raise TypeError("top-level artifact_root must be a string path")
    model = _model_section(cfg)
    runtime = _runtime_section(cfg)
    return compile(
        graph=_section(cfg, "graph"),
        model=model,
        task=_section(cfg, "task"),
        spec=_spec_section(cfg, model=model),
        artifact_root=artifact_root if artifact_root is not None else config_artifact_root,
        override=override,
        train=_section(cfg, "train"),
        runtime=runtime,
        preprocess=_section(cfg, "preprocess"),
    )


def _load_config(config_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(config_or_path, Mapping):
        return _expand_config(dict(config_or_path))
    path = Path(config_or_path).expanduser()
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, Mapping):
        raise ValueError("config must be a JSON object")
    return _expand_config(dict(data))


def _section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"config section {name!r} must be a mapping")
    return dict(value)


def _runtime_section(config: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _section(config, "runtime")
    if "artifact_root" in runtime:
        raise ValueError("artifact_root belongs at config top level, not under runtime")
    gnn = _section(config, "gnn")
    sampling = gnn.get("sampling")
    if isinstance(sampling, Mapping) and "sampling" not in runtime:
        runtime["sampling"] = dict(sampling)
    if isinstance(sampling, Mapping) and sampling and "policy" not in runtime and "materialize_policy" not in runtime:
        runtime["policy"] = "neighbor_sample"
    slice_config = gnn.get("slice_config")
    if isinstance(slice_config, Mapping):
        for key in ("chunk_decay", "num_full_snapshots"):
            if key in slice_config and key not in runtime:
                runtime[key] = slice_config[key]
    full_graph = gnn.get("full_graph")
    if isinstance(full_graph, Mapping):
        for key in ("chunk_order",):
            if key in full_graph and key not in runtime:
                runtime[key] = full_graph[key]
    if "snaps_count" not in runtime and "history" in gnn:
        runtime["snaps_count"] = gnn["history"]
    return runtime


def _spec_section(config: Mapping[str, Any], *, model: Mapping[str, Any]) -> dict[str, Any]:
    spec = _section(config, "spec")
    execution = _section(config, "execution")
    exact = execution.get("exact")
    if exact is not None:
        if not isinstance(exact, bool):
            raise TypeError("execution.exact must be a boolean")
        desired_consistency = "exact" if exact else "bounded_stale"
        if spec.get("consistency") not in (None, desired_consistency):
            raise ValueError("execution.exact conflicts with spec.consistency")
        spec = dict(spec)
        spec["consistency"] = desired_consistency
        spec["max_staleness"] = 0 if exact else int(execution.get("max_staleness", spec.get("max_staleness", 1)))
        if not exact and "approximation" in execution and "approximation" not in spec:
            spec["approximation"] = execution["approximation"]
    if spec:
        return spec
    name = str(model.get("name", "")).strip().lower().replace("-", "_")
    if name in _PERSISTENT_STATE_MODELS:
        return {
            "temporal": "event",
            "state": "persistent",
            "scope": "sampled",
        }
    if name in {"tgcn", "dcrnn", "mpnn_lstm", "mpnnlstm", "evolvegcn", "evolve_gcn"}:
        return {
            "temporal": "snapshot",
            "state": "snapshot_recurrent",
            "scope": "full_graph",
        }
    if name in _STATELESS_MODELS:
        return {
            "temporal": "event",
            "state": "stateless",
            "scope": "sampled",
        }
    return {}


def _model_section(config: Mapping[str, Any]) -> dict[str, Any]:
    model = _section(config, "model")
    gnn = _section(config, "gnn")
    if "num_layers" not in model and "gcn_layers" in gnn:
        model["num_layers"] = gnn["gcn_layers"]
    return model


def _mapping_or_empty(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("expected a mapping")
    return dict(value)


def _normalize_model(model: Mapping[str, Any] | nn.Module | str | None) -> tuple[dict[str, Any], Any]:
    if model is None:
        return {}, None
    if isinstance(model, str):
        return {"name": model}, None
    if isinstance(model, nn.Module):
        semantics = getattr(model, "backbone_semantics", None)
        if semantics is None:
            return {"name": type(model).__name__}, model
        config = normalize_backbone(semantics)
        config.setdefault("name", type(model).__name__)
        return config, model
    if isinstance(model, Mapping):
        config = dict(model)
        return config, maybe_build_model_from_config(config)
    raise TypeError("model must be a mapping, module, string, or None")


def _resolve_data_source(
    *,
    data_source: DataSource | Mapping[str, Any] | str | None,
    graph: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if data_source is not None and graph is not None:
        raise ValueError("use either data_source or graph, not both")
    return normalize_data_source(data_source) if data_source is not None else _mapping_or_empty(graph)


def _resolve_backbone(
    *,
    backbone: ModelBackbone | Mapping[str, Any] | str | None,
    model: Mapping[str, Any] | nn.Module | str | None,
) -> tuple[dict[str, Any], Any]:
    if backbone is not None and model is not None:
        raise ValueError("use either backbone or model, not both")
    if backbone is not None:
        model_cfg = normalize_backbone(backbone)
        return model_cfg, maybe_build_model_from_config(model_cfg)
    return _normalize_model(model)


def _resolve_task_segment(
    *,
    task_segment: TaskSegment | Mapping[str, Any] | str | None,
    task: TaskDeclaration | None,
) -> dict[str, Any]:
    if task_segment is not None and task is not None:
        raise ValueError("use either task_segment or task, not both")
    return normalize_task(task_segment) if task_segment is not None else normalize_task(task)


def _derive_spec_from_semantics(
    *,
    spec: StarrySpec | Mapping[str, Any] | None,
    graph: Mapping[str, Any],
    model: Mapping[str, Any],
) -> StarrySpec | Mapping[str, Any] | None:
    if spec is not None:
        return spec
    name = _model_name(model)
    temporal = _temporal_from_semantics(graph.get("temporal_representation") or model.get("temporal_representation"))
    temporal = temporal or _default_temporal_for_model(name)
    scope = _scope_from_semantics(model.get("spatial_aggregation"))
    state = str(model.get("state", "")).strip().lower()
    coupling = str(model.get("coupling", "")).strip().lower()
    requires_temporal_state = _requires_temporal_state(model, name)
    if not state:
        if requires_temporal_state is False:
            state = "stateless"
        elif requires_temporal_state is True and temporal == "snapshot":
            state = "snapshot_recurrent"
        elif requires_temporal_state is True:
            state = "persistent"
        elif temporal == "snapshot" and name in _SNAPSHOT_RECURRENT_MODELS:
            state = "snapshot_recurrent"
        elif coupling == "coupled" or name in _PERSISTENT_STATE_MODELS:
            state = "persistent"
        elif name in _STATELESS_MODELS:
            state = "stateless"
        else:
            state = "stateless"
    if temporal is None and scope is None and not coupling and not model.get("state") and requires_temporal_state is None:
        return None
    return {
        "temporal": temporal or "event",
        "state": state,
        "scope": scope or "sampled",
    }


def _temporal_from_semantics(value: object) -> str | None:
    normalized = str(value or "").strip().lower()
    if normalized in {"event_stream", "event", "ctdg"}:
        return "event"
    if normalized in {"snapshot_sequence", "snapshot", "dtdg"}:
        return "snapshot"
    return None


def _scope_from_semantics(value: object) -> str | None:
    normalized = str(value or "").strip().lower()
    if normalized in {"sampled_neighbor", "sampled", "neighbor"}:
        return "sampled"
    if normalized in {"full_neighbor", "full_graph", "full"}:
        return "full_graph"
    return None


def _model_name(model: Mapping[str, Any]) -> str:
    return str(model.get("name", model.get("model", ""))).strip().lower().replace("-", "_")


def _requires_temporal_state(model: Mapping[str, Any], name: str) -> bool | None:
    if "requires_temporal_state" in model:
        return bool(model["requires_temporal_state"])
    state_key = model.get("state_key")
    if state_key is not None:
        return str(state_key).strip() == "s"
    if name in _PERSISTENT_STATE_MODELS or name in _SNAPSHOT_RECURRENT_MODELS:
        return True
    if name in _STATELESS_MODELS:
        return False
    return None


def _default_temporal_for_model(name: str) -> str | None:
    if name in _SNAPSHOT_RECURRENT_MODELS:
        return "snapshot"
    if name in _PERSISTENT_STATE_MODELS or name in _STATELESS_MODELS:
        return "event"
    return None


def _expand_config(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand_config(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_expand_config(item) for item in value)
    if isinstance(value, Mapping):
        return {key: _expand_config(item) for key, item in value.items()}
    return value


__all__ = ["compile", "from_config"]


_PERSISTENT_STATE_MODELS = frozenset({"tgn", "jodie", "apan"})
_SNAPSHOT_RECURRENT_MODELS = frozenset({"dcrnn", "tgcn", "mpnn_lstm", "mpnnlstm", "evolvegcn", "evolve_gcn"})
_STATELESS_MODELS = frozenset({"tgat"})
