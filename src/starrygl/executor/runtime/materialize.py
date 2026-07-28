from __future__ import annotations

from typing import Any, Mapping, Sequence

from starrygl.batch import Batch, BatchMeta, WindowContext
from starrygl.view import GraphBlock


def build_dependency_sources(
    *,
    features: Mapping[str, Any] | None = None,
    targets: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    requires_node_exchange: bool = False,
    pending_node_features: Any | None = None,
    pending_edge_features: Any | None = None,
    deferred_feature_launch: bool = False,
) -> tuple[str, ...]:
    sources: list[str] = []
    feature_keys = set((features or {}).keys())
    target_keys = set((targets or {}).keys())
    state_keys = set((state or {}).keys())
    if "x" in feature_keys or pending_node_features is not None or bool(deferred_feature_launch):
        sources.append("node_feature")
    if bool(requires_node_exchange) or pending_node_features is not None:
        sources.append("node_feature_remote")
    if any(key in feature_keys for key in ("edge_feat", "edge", "e")) or pending_edge_features is not None:
        sources.append("edge_feature")
    if pending_edge_features is not None:
        sources.append("edge_feature_remote")
    if "pos_edge_feat" in feature_keys:
        sources.append("positive_edge_feature")
    if state_keys:
        sources.append("state")
    if "task" in target_keys:
        sources.append("task_target")
    return tuple(dict.fromkeys(sources))


def with_dependency_sources(
    meta_values: Mapping[str, Any] | None,
    *,
    features: Mapping[str, Any] | None = None,
    targets: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    requires_node_exchange: bool = False,
    pending_node_features: Any | None = None,
    pending_edge_features: Any | None = None,
    deferred_feature_launch: bool = False,
) -> dict[str, Any]:
    values = dict(meta_values or {})
    values["dependency_sources"] = build_dependency_sources(
        features=features,
        targets=targets,
        state=state,
        requires_node_exchange=requires_node_exchange,
        pending_node_features=pending_node_features,
        pending_edge_features=pending_edge_features,
        deferred_feature_launch=deferred_feature_launch,
    )
    return values


def materialized_batch(
    *,
    mode: str,
    features: Mapping[str, Any],
    targets: Mapping[str, Any],
    mfgs: Sequence[Sequence[GraphBlock]] | None = None,
    graph: GraphBlock | None = None,
    num_layers: int = 1,
    window: WindowContext | None = None,
    rank: int | None = None,
    step: int | None = None,
    meta_values: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    requires_node_exchange: bool = False,
    pending_node_features: Any | None = None,
    pending_edge_features: Any | None = None,
    deferred_feature_launch: bool = False,
) -> Batch:
    values = with_dependency_sources(
        meta_values,
        features=features,
        targets=targets,
        state=state,
        requires_node_exchange=requires_node_exchange,
        pending_node_features=pending_node_features,
        pending_edge_features=pending_edge_features,
        deferred_feature_launch=deferred_feature_launch,
    )
    return Batch(
        mode=mode,  # type: ignore[arg-type]
        features=features,
        targets=targets,
        state={} if state is None else state,
        mfgs=mfgs,
        graph=graph,
        num_layers=int(num_layers),
        window=window,
        meta=BatchMeta(rank=rank, step=step, values=values),
    )


__all__ = [
    "build_dependency_sources",
    "materialized_batch",
    "with_dependency_sources",
]
