from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Union


TemporalMode = Literal["event", "snapshot"]
StateMode = Literal["persistent", "stateless", "snapshot_recurrent"]
ScopeMode = Literal["sampled", "full_graph"]
ConsistencyMode = Literal["exact", "bounded_stale"]
ApproximationMode = Literal["none", "time_decay", "snapshot_decay"]
TemporalRepresentation = Literal["event_stream", "snapshot_sequence"]
SpatialAggregation = Literal["sampled_neighbor", "full_neighbor"]
CouplingMode = Literal["coupled", "decoupled"]


@dataclass(frozen=True)
class StarrySpec:
    """User-facing execution semantics, independent of backend names."""

    temporal: TemporalMode
    state: StateMode
    scope: ScopeMode
    consistency: ConsistencyMode = "exact"
    max_staleness: int = 0
    approximation: ApproximationMode = "none"

    def __post_init__(self) -> None:
        if self.max_staleness < 0:
            raise ValueError("max_staleness must be >= 0")


@dataclass(frozen=True)
class DataSource:
    """Semantic input data declaration for the open-source compile surface."""

    source: str | None = None
    temporal_representation: TemporalRepresentation | None = None
    name: str | None = None
    options: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ModelBackbone:
    """Model backbone semantics used to lower storage and execution choices."""

    name: str
    temporal_representation: TemporalRepresentation | None = None
    spatial_aggregation: SpatialAggregation | None = None
    coupling: CouplingMode | None = None
    state: StateMode | None = None
    state_key: str | None = None
    aggregate_key: str | None = None
    requires_temporal_state: bool | None = None
    dependency_sources: tuple[str, ...] = ()
    remote_dependency: str | None = None
    options: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class TaskSegment:
    """Downstream task semantics decoupled from distributed orchestration."""

    name: str
    ownership: Literal["edge", "node"] | None = None
    negative_sampler: NegativeSampler | None = None
    options: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class NegativeSampler:
    """Minimal negative-sampling declaration.

    The sampling implementation is a task service and is intentionally not part
    of this first contract extraction.
    """

    ratio: int = 1
    mode: Literal["dst", "src_dst"] = "dst"
    policy: str = "random"
    sample_kwargs: Mapping[str, Any] | None = None
    sample_fn: Any | None = None
    filter_positive: bool = False

    def __post_init__(self) -> None:
        if self.ratio < 1:
            raise ValueError("negative sampling ratio must be >= 1")


@dataclass(frozen=True)
class EdgePrediction:
    negative_sampler: NegativeSampler | None = None
    ownership: Literal["edge", "node"] = "edge"
    name: str = "edge_prediction"


@dataclass(frozen=True)
class NodeClassification:
    ownership: Literal["node"] = "node"
    name: str = "node_prediction"


@dataclass(frozen=True)
class NodeRegression:
    ownership: Literal["node"] = "node"
    name: str = "node_regression"


TaskDeclaration = Union[EdgePrediction, NodeClassification, NodeRegression, TaskSegment, Mapping[str, Any], str]


@dataclass(frozen=True)
class ExecutionOverride:
    storage_view: str | None = None
    schedule_policy: str | None = None
    cache_policy: str | None = None
    freshness_policy: str | None = None
    wait_policy: str | None = None
    owner_policy: str | None = None
    fetch_policy: str | None = None
    placement_policy: str | None = None


def normalize_spec(value: StarrySpec | Mapping[str, Any] | None) -> StarrySpec:
    if isinstance(value, StarrySpec):
        return value
    data = {} if value is None else dict(value)
    _apply_exact_alias(data)
    temporal = str(data.get("temporal", "event")).strip().lower()
    state = str(data.get("state", "stateless")).strip().lower()
    scope = str(data.get("scope", "sampled")).strip().lower()
    return StarrySpec(
        temporal=_checked(temporal, {"event", "snapshot"}, "temporal"),
        state=_checked(state, {"persistent", "stateless", "snapshot_recurrent"}, "state"),
        scope=_checked(scope, {"sampled", "full_graph"}, "scope"),
        consistency=_checked(
            str(data.get("consistency", "exact")).strip().lower(),
            {"exact", "bounded_stale"},
            "consistency",
        ),
        max_staleness=int(data.get("max_staleness", 0)),
        approximation=_checked(
            str(data.get("approximation", "none")).strip().lower(),
            {"none", "time_decay", "snapshot_decay"},
            "approximation",
        ),
    )


def normalize_data_source(value: DataSource | Mapping[str, Any] | str | None) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        return {"source": value}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, DataSource):
        result = dict(value.options or {})
        if value.source is not None:
            result["source"] = value.source
        if value.name is not None:
            result["name"] = value.name
        if value.temporal_representation is not None:
            result["temporal_representation"] = value.temporal_representation
        return result
    raise TypeError("data_source must be a DataSource, mapping, string, or None")


def normalize_backbone(value: ModelBackbone | Mapping[str, Any] | str | None) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        return {"name": value}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, ModelBackbone):
        result = dict(value.options or {})
        result["name"] = value.name
        if value.temporal_representation is not None:
            result["temporal_representation"] = value.temporal_representation
        if value.spatial_aggregation is not None:
            result["spatial_aggregation"] = value.spatial_aggregation
        if value.coupling is not None:
            result["coupling"] = value.coupling
        if value.state is not None:
            result["state"] = value.state
        if value.state_key is not None:
            result["state_key"] = value.state_key
        if value.aggregate_key is not None:
            result["aggregate_key"] = value.aggregate_key
        if value.requires_temporal_state is not None:
            result["requires_temporal_state"] = value.requires_temporal_state
        if value.dependency_sources:
            result["dependency_sources"] = list(value.dependency_sources)
        if value.remote_dependency is not None:
            result["remote_dependency"] = value.remote_dependency
        return result
    raise TypeError("backbone must be a ModelBackbone, mapping, string, or None")


def normalize_task(task: TaskDeclaration | None) -> dict[str, Any]:
    if task is None:
        return {"name": "edge_prediction", "ownership": "edge"}
    if isinstance(task, str):
        return {"name": task}
    if isinstance(task, Mapping):
        return dict(task)
    if isinstance(task, EdgePrediction):
        result: dict[str, Any] = {"name": task.name, "ownership": task.ownership}
        if task.negative_sampler is not None:
            result["services"] = {
                "negative_sampling": {
                    "ratio": task.negative_sampler.ratio,
                    "mode": task.negative_sampler.mode,
                    "policy": task.negative_sampler.policy,
                    "sample_kwargs": dict(task.negative_sampler.sample_kwargs or {}),
                }
            }
        return result
    if isinstance(task, TaskSegment):
        result = dict(task.options or {})
        result["name"] = task.name
        if task.ownership is not None:
            result["ownership"] = task.ownership
        if task.negative_sampler is not None:
            result["services"] = {
                "negative_sampling": {
                    "ratio": task.negative_sampler.ratio,
                    "mode": task.negative_sampler.mode,
                    "policy": task.negative_sampler.policy,
                    "sample_kwargs": dict(task.negative_sampler.sample_kwargs or {}),
                }
            }
        return result
    if isinstance(task, (NodeClassification, NodeRegression)):
        return {"name": task.name, "ownership": task.ownership}
    raise TypeError("task must be a task declaration, mapping, string, or None")


def normalize_override(value: ExecutionOverride | Mapping[str, Any] | None) -> ExecutionOverride | None:
    if value is None or isinstance(value, ExecutionOverride):
        return value
    return ExecutionOverride(**dict(value))


def _checked(value: str, choices: set[str], field_name: str) -> Any:
    if value not in choices:
        raise ValueError(f"unknown {field_name}: {value!r}")
    return value


def _apply_exact_alias(data: dict[str, Any]) -> None:
    if "exact" not in data:
        return
    exact = data.pop("exact")
    if not isinstance(exact, bool):
        raise TypeError("exact must be a boolean")
    consistency = "exact" if exact else "bounded_stale"
    existing = str(data.get("consistency", consistency)).strip().lower()
    if existing != consistency:
        raise ValueError("exact conflicts with consistency")
    data["consistency"] = consistency
    if exact:
        data["max_staleness"] = 0
    elif "max_staleness" not in data:
        data["max_staleness"] = 1


__all__ = [
    "ApproximationMode",
    "ConsistencyMode",
    "CouplingMode",
    "DataSource",
    "EdgePrediction",
    "ExecutionOverride",
    "NegativeSampler",
    "NodeClassification",
    "NodeRegression",
    "ScopeMode",
    "StarrySpec",
    "StateMode",
    "ModelBackbone",
    "SpatialAggregation",
    "TaskSegment",
    "TaskDeclaration",
    "TemporalMode",
    "TemporalRepresentation",
    "normalize_backbone",
    "normalize_data_source",
    "normalize_override",
    "normalize_spec",
    "normalize_task",
]
