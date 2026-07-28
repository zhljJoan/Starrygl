from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from starrygl.interface.spec import ExecutionOverride, StarrySpec
from starrygl.store import PartitionPlan


@dataclass(frozen=True)
class AwaitDependency:
    """Observable dependency lowered from semantic graph execution."""

    name: str
    kind: str
    stage: str
    freshness_policy: str
    cache_policy: str
    wait_policy: str
    fulfillment: str
    owner_policy: str
    max_staleness: int = 0
    approximation: str = "none"

    def explain(self) -> str:
        return (
            "AwaitDependency("
            f"name={self.name!r}, kind={self.kind!r}, stage={self.stage!r}, "
            f"freshness={self.freshness_policy!r}, cache={self.cache_policy!r}, "
            f"wait={self.wait_policy!r}, fulfillment={self.fulfillment!r}, "
            f"owner={self.owner_policy!r}, max_staleness={self.max_staleness!r}, "
            f"approximation={self.approximation!r})"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "stage": self.stage,
            "freshness_policy": self.freshness_policy,
            "cache_policy": self.cache_policy,
            "wait_policy": self.wait_policy,
            "fulfillment": self.fulfillment,
            "owner_policy": self.owner_policy,
            "max_staleness": self.max_staleness,
            "approximation": self.approximation,
        }


@dataclass(frozen=True)
class ExecutionPlan:
    partition_plan: PartitionPlan | None
    storage_view: str
    layout_format: str
    schedule_policy: str
    cache_policy: str
    freshness_policy: str
    wait_policy: str
    comm_mode: str
    owner_policy: str
    temporal: str
    state: str
    scope: str
    task: str
    execution_spine: str
    coupling: str
    execution_order: tuple[str, ...]
    state_commit_policy: str
    max_staleness: int = 0
    approximation: str = "none"
    await_dependencies: tuple[AwaitDependency, ...] = ()
    model_state_key: str | None = None
    model_aggregate_key: str | None = None
    requires_temporal_state: bool = False

    @property
    def placement_policy(self) -> str:
        return self.owner_policy

    @property
    def runtime_execution_plan(self) -> str:
        return self.execution_spine

    @property
    def store_view(self) -> str:
        return self.storage_view

    @property
    def coupling_mode(self) -> str:
        if self.coupling in {"coupled", "window_coupled"}:
            return "coupled"
        return "decoupled"

    @property
    def D_remote(self) -> str:
        if not self.await_dependencies:
            return "none"
        fulfillments = {dep.fulfillment for dep in self.await_dependencies}
        if "collective_epoch" in fulfillments:
            return "collective_epoch"
        if "owner_fetch" in fulfillments:
            return "owner_fetch"
        if "shared_hot_cache" in fulfillments:
            return "shared_hot_cache"
        if "local_cache" in fulfillments:
            return "local_cache"
        return sorted(fulfillments)[0]

    @property
    def dependency_sources(self) -> tuple[str, ...]:
        return tuple(dep.kind for dep in self.await_dependencies)

    @property
    def remote_dependency_sources(self) -> tuple[str, ...]:
        return self.dependency_sources

    @property
    def feature_dependencies(self) -> tuple[AwaitDependency, ...]:
        return tuple(dep for dep in self.await_dependencies if dep.kind in _FEATURE_DEPENDENCY_KINDS)

    @property
    def state_dependencies(self) -> tuple[AwaitDependency, ...]:
        return tuple(dep for dep in self.await_dependencies if dep.kind in _STATE_DEPENDENCY_KINDS)

    @property
    def task_dependencies(self) -> tuple[AwaitDependency, ...]:
        return tuple(dep for dep in self.await_dependencies if dep.kind in _TASK_DEPENDENCY_KINDS)

    @property
    def temporal_representation(self) -> str:
        return "event_stream" if self.temporal == "event" else "snapshot_sequence"

    @property
    def spatial_aggregation(self) -> str:
        return "sampled_neighbor" if self.scope == "sampled" else "full_neighbor"

    @property
    def batch_surface(self) -> str:
        if self.storage_view == "temporal_sampling_view":
            return "Batch.blocks"
        return "Batch.graph"

    @property
    def collective_ordering(self) -> str:
        if self.comm_mode == "collective_epoch":
            return "global_comm_plan"
        return "unscheduled"

    @property
    def comm_scheduler(self) -> str:
        if self.comm_mode == "collective_epoch":
            return "CommPlan/CommScheduler"
        return "none"

    def explain(self) -> str:
        return (
            "ExecutionPlan(\n"
            "    semantic='graph/model/task/spec',\n"
            "    physical='partition/store/view/batch/fetch/model/task/state',\n"
            f"    storage_view={self.storage_view!r},\n"
            f"    layout_format={self.layout_format!r},\n"
            f"    schedule_policy={self.schedule_policy!r},\n"
            f"    cache_policy={self.cache_policy!r},\n"
            f"    freshness_policy={self.freshness_policy!r},\n"
            f"    wait_policy={self.wait_policy!r},\n"
            f"    comm_mode={self.comm_mode!r},\n"
            f"    comm_scheduler={self.comm_scheduler!r},\n"
            f"    collective_ordering={self.collective_ordering!r},\n"
            f"    owner_policy={self.owner_policy!r},\n"
            f"    store_view={self.store_view!r},\n"
            f"    temporal_representation={self.temporal_representation!r},\n"
            f"    spatial_aggregation={self.spatial_aggregation!r},\n"
            f"    coupling_mode={self.coupling_mode!r},\n"
            f"    D_remote={self.D_remote!r},\n"
            f"    dependency_sources={self.dependency_sources!r},\n"
            f"    remote_dependency_sources={self.remote_dependency_sources!r},\n"
            f"    execution_spine={self.execution_spine!r},\n"
            f"    batch_surface={self.batch_surface!r},\n"
            f"    coupling={self.coupling!r},\n"
            f"    execution_order={self.execution_order!r},\n"
            f"    state_commit_policy={self.state_commit_policy!r},\n"
            f"    model_state_key={self.model_state_key!r},\n"
            f"    model_aggregate_key={self.model_aggregate_key!r},\n"
            f"    requires_temporal_state={self.requires_temporal_state!r},\n"
            f"    max_staleness={self.max_staleness!r},\n"
            f"    approximation={self.approximation!r},\n"
            f"    await_dependencies={tuple(dep.explain() for dep in self.await_dependencies)!r},\n"
            ")"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "partition_plan": None if self.partition_plan is None else self.partition_plan.as_dict(),
            "storage_view": self.storage_view,
            "layout_format": self.layout_format,
            "schedule_policy": self.schedule_policy,
            "cache_policy": self.cache_policy,
            "freshness_policy": self.freshness_policy,
            "wait_policy": self.wait_policy,
            "comm_mode": self.comm_mode,
            "comm_scheduler": self.comm_scheduler,
            "collective_ordering": self.collective_ordering,
            "owner_policy": self.owner_policy,
            "store_view": self.store_view,
            "temporal_representation": self.temporal_representation,
            "spatial_aggregation": self.spatial_aggregation,
            "coupling_mode": self.coupling_mode,
            "D_remote": self.D_remote,
            "dependency_sources": list(self.dependency_sources),
            "remote_dependency_sources": list(self.remote_dependency_sources),
            "temporal": self.temporal,
            "state": self.state,
            "scope": self.scope,
            "task": self.task,
            "execution_spine": self.execution_spine,
            "batch_surface": self.batch_surface,
            "coupling": self.coupling,
            "execution_order": list(self.execution_order),
            "state_commit_policy": self.state_commit_policy,
            "model_state_key": self.model_state_key,
            "model_aggregate_key": self.model_aggregate_key,
            "requires_temporal_state": self.requires_temporal_state,
            "max_staleness": self.max_staleness,
            "approximation": self.approximation,
            "await_dependencies": [dep.as_dict() for dep in self.await_dependencies],
        }


class ChunkBindingPlanner:
    """Bind semantic declarations to the first observable execution plan."""

    def compile(
        self,
        *,
        spec: StarrySpec,
        task: Mapping[str, Any],
        model: Mapping[str, Any] | None = None,
        partition_plan: PartitionPlan | None = None,
        override: ExecutionOverride | None = None,
    ) -> ExecutionPlan:
        storage_view = _storage_view(spec)
        schedule_policy = _schedule_policy(spec)
        cache_policy = _cache_policy(spec)
        freshness_policy = spec.consistency
        wait_policy = _wait_policy(spec)
        owner_policy = _owner_policy(task)
        if override is not None:
            storage_view = override.storage_view or storage_view
            schedule_policy = override.schedule_policy or schedule_policy
            cache_policy = override.cache_policy or override.fetch_policy or cache_policy
            freshness_policy = override.freshness_policy or freshness_policy
            wait_policy = override.wait_policy or wait_policy
            owner_policy = override.owner_policy or override.placement_policy or owner_policy
        coupling = _coupling(spec, model)
        backbone_semantics = _model_backbone_semantics(model, spec)
        return ExecutionPlan(
            partition_plan=partition_plan,
            storage_view=storage_view,
            layout_format="csc",
            schedule_policy=schedule_policy,
            cache_policy=cache_policy,
            freshness_policy=freshness_policy,
            wait_policy=wait_policy,
            comm_mode="collective_epoch",
            owner_policy=owner_policy,
            temporal=spec.temporal,
            state=spec.state,
            scope=spec.scope,
            task=str(task.get("name", "")),
            execution_spine=_execution_spine(spec, storage_view),
            coupling=coupling,
            execution_order=_execution_order(spec, coupling),
            state_commit_policy=_state_commit_policy(spec, coupling),
            max_staleness=int(spec.max_staleness),
            approximation=spec.approximation,
            await_dependencies=_await_dependencies(
                spec=spec,
                task=task,
                model=model,
                cache_policy=cache_policy,
                freshness_policy=freshness_policy,
                wait_policy=wait_policy,
                owner_policy=owner_policy,
                coupling=coupling,
            ),
            model_state_key=backbone_semantics["state_key"],
            model_aggregate_key=backbone_semantics["aggregate_key"],
            requires_temporal_state=bool(backbone_semantics["requires_temporal_state"]),
        )


def _storage_view(spec: StarrySpec) -> str:
    if spec.scope == "sampled":
        return "temporal_sampling_view"
    if spec.temporal == "snapshot":
        return "snapshot_block_view"
    return "event_view"

def _schedule_policy(spec: StarrySpec) -> str:
    if spec.state == "persistent":
        return "spatial"
    if spec.temporal == "snapshot" and spec.scope == "full_graph":
        return "spatiotemporal_pipeline"
    return "temporal_pipeline"


def _cache_policy(spec: StarrySpec) -> str:
    if spec.consistency == "bounded_stale":
        return "local"
    return "none"


def _wait_policy(spec: StarrySpec) -> str:
    if spec.consistency == "bounded_stale":
        return "reschedule"
    if spec.state in {"persistent", "snapshot_recurrent"}:
        return "block"
    return "reschedule"


def _coupling(spec: StarrySpec, model: Mapping[str, Any] | None = None) -> str:
    explicit = _explicit_coupling(model)
    if explicit == "coupled":
        if spec.state == "snapshot_recurrent":
            return "window_coupled"
        return "coupled"
    if explicit == "decoupled":
        if spec.state == "snapshot_recurrent":
            return "decoupled_recurrent"
        return "decoupled"
    if spec.state == "persistent":
        return "coupled"
    if spec.state == "snapshot_recurrent" and _model_reads_neighbor_state(model):
        return "window_coupled"
    if spec.state == "snapshot_recurrent":
        return "decoupled_recurrent"
    return "decoupled"


def _model_reads_neighbor_state(model: Mapping[str, Any] | None) -> bool:
    if model is None:
        return False
    if "reads_neighbor_state" in model:
        return bool(model["reads_neighbor_state"])
    name = str(model.get("name", model.get("model", ""))).strip().lower().replace("-", "_")
    return name == "dcrnn"


def _explicit_coupling(model: Mapping[str, Any] | None) -> str | None:
    if model is None:
        return None
    coupling = str(model.get("coupling", "")).strip().lower()
    if coupling in {"coupled", "decoupled"}:
        return coupling
    return None


def _execution_order(spec: StarrySpec, coupling: str) -> tuple[str, ...]:
    if spec.temporal == "snapshot" and spec.scope == "sampled":
        return (
            "build_snapshot_window",
            "sample_snapshot_mfgs",
            "materialize_temporal_sampling_view",
            "execute_model",
            "compute_task_loss",
        )
    if coupling == "coupled":
        return (
            "build_chunk_window",
            "materialize_temporal_sampling_view",
            "fetch_state_with_consistency",
            "execute_model",
            "compute_task_loss",
            "commit_state_to_master",
        )
    if coupling == "window_coupled":
        return (
            "build_snapshot_window",
            "materialize_snapshot_block_view",
            "fetch_state_with_consistency",
            "execute_model",
            "compute_task_loss",
            "carry_window_state",
        )
    if coupling == "decoupled_recurrent":
        return (
            "build_snapshot_window",
            "materialize_snapshot_block_view",
            "execute_gcn_windows",
            "scan_recurrent_state",
            "compute_task_loss",
            "carry_window_state",
        )
    return ("build_window", "materialize_view", "execute_model", "compute_task_loss")


def _state_commit_policy(spec: StarrySpec, coupling: str) -> str:
    if coupling == "coupled":
        if spec.consistency == "bounded_stale":
            return "master_commit_with_bounded_stale_reads"
        return "master_commit_after_optimizer_step"
    if coupling == "window_coupled":
        return "carry_recurrent_window_state"
    if coupling == "decoupled_recurrent":
        return "carry_recurrent_window_state"
    return "none"


def _await_dependencies(
    *,
    spec: StarrySpec,
    task: Mapping[str, Any],
    model: Mapping[str, Any] | None,
    cache_policy: str,
    freshness_policy: str,
    wait_policy: str,
    owner_policy: str,
    coupling: str,
) -> tuple[AwaitDependency, ...]:
    del model
    deps: list[AwaitDependency] = []
    deps.extend(_feature_dependencies(spec=spec, task=task, wait_policy=wait_policy))
    deps.extend(
        _state_dependencies(
            spec=spec,
            cache_policy=cache_policy,
            freshness_policy=freshness_policy,
            wait_policy=wait_policy,
            coupling=coupling,
        )
    )
    deps.extend(_task_dependencies(spec=spec, task=task, wait_policy=wait_policy, owner_policy=owner_policy))
    return tuple(deps)


def _feature_dependencies(
    *,
    spec: StarrySpec,
    task: Mapping[str, Any],
    wait_policy: str,
) -> tuple[AwaitDependency, ...]:
    del spec
    deps = [
        _await("x", "before_gcn", "exact", "none", wait_policy, "collective_epoch", "node_owner", max_staleness=0),
    ]
    if _is_edge_task(task):
        deps.append(
            _await("edge_feat", "before_message", "exact", "none", wait_policy, "collective_epoch", "edge_owner", max_staleness=0)
        )
    return tuple(deps)


def _state_dependencies(
    *,
    spec: StarrySpec,
    cache_policy: str,
    freshness_policy: str,
    wait_policy: str,
    coupling: str,
) -> tuple[AwaitDependency, ...]:
    deps: list[AwaitDependency] = []
    fulfillment = _await_fulfillment(cache_policy=cache_policy, freshness_policy=freshness_policy)
    if spec.state == "persistent":
        deps.append(_await("node_memory", "before_gcn", freshness_policy, cache_policy, wait_policy, fulfillment, "node_owner", spec=spec))
        deps.append(_await("mailbox", "before_rnn", freshness_policy, cache_policy, wait_policy, fulfillment, "node_owner", spec=spec))
    elif spec.state == "snapshot_recurrent":
        if coupling == "window_coupled":
            deps.append(_await("neighbor_recurrent", "before_gcn", freshness_policy, cache_policy, wait_policy, fulfillment, "node_owner", spec=spec))
        else:
            deps.append(_await("node_recurrent", "before_rnn", freshness_policy, cache_policy, wait_policy, fulfillment, "node_owner", spec=spec))
    return tuple(deps)


def _task_dependencies(
    *,
    spec: StarrySpec,
    task: Mapping[str, Any],
    wait_policy: str,
    owner_policy: str,
) -> tuple[AwaitDependency, ...]:
    del spec
    deps: list[AwaitDependency] = []
    if _is_edge_task(task):
        deps.append(
            _await(
                "endpoint_embedding",
                "before_task",
                "exact",
                "none",
                wait_policy,
                "collective_epoch",
                owner_policy,
                max_staleness=0,
            )
        )
        if _has_negative_sampling(task):
            deps.append(
                _await(
                    "negative_target",
                    "before_sample",
                    "exact",
                    "none",
                    wait_policy,
                    "collective_epoch",
                    owner_policy,
                    max_staleness=0,
                )
            )
    deps.append(_await("label", "before_loss", "exact", "none", wait_policy, "collective_epoch", owner_policy, max_staleness=0))
    return tuple(deps)


def _await(
    kind: str,
    stage: str,
    freshness_policy: str,
    cache_policy: str,
    wait_policy: str,
    fulfillment: str,
    owner_policy: str,
    spec: StarrySpec | None = None,
    max_staleness: int | None = None,
    approximation: str | None = None,
) -> AwaitDependency:
    return AwaitDependency(
        name=kind,
        kind=kind,
        stage=stage,
        freshness_policy=freshness_policy,
        cache_policy=cache_policy,
        wait_policy=wait_policy,
        fulfillment=fulfillment,
        owner_policy=owner_policy,
        max_staleness=int(spec.max_staleness if max_staleness is None and spec is not None else (max_staleness or 0)),
        approximation=spec.approximation if approximation is None and spec is not None else (approximation or "none"),
    )


def _owner_policy(task: Mapping[str, Any]) -> str:
    ownership = str(task.get("ownership", "")).strip().lower()
    name = str(task.get("name", "")).strip().lower()
    if ownership == "edge" or name in {"edge_prediction", "edge_predict", "link_prediction", "edge_label_prediction", "edge_label_regression"}:
        return "edge_owner"
    return "node_owner"


def _is_edge_task(task: Mapping[str, Any]) -> bool:
    ownership = str(task.get("ownership", "")).strip().lower()
    name = str(task.get("name", "")).strip().lower()
    return ownership == "edge" or name in {"edge_prediction", "edge_predict", "link_prediction", "edge_label_prediction", "edge_label_regression"}


def _has_negative_sampling(task: Mapping[str, Any]) -> bool:
    services = task.get("services")
    if isinstance(services, Mapping) and "negative_sampling" in services:
        return True
    return any(key in task for key in ("negative_sampling", "negative_sampler", "negative_target"))


def _execution_spine(spec: StarrySpec, storage_view: str) -> str:
    if spec.temporal == "snapshot" and spec.scope == "sampled":
        return "sampled_snapshot"
    if storage_view == "snapshot_block_view":
        return "snapshot_full_graph"
    if spec.scope == "sampled":
        return "temporal_sampling"
    return "event"


def _await_fulfillment(*, cache_policy: str, freshness_policy: str) -> str:
    if cache_policy == "shared_hot":
        return "shared_hot_cache"
    if cache_policy == "local":
        return "local_cache"
    if freshness_policy == "exact":
        return "collective_epoch"
    return "owner_fetch"


def _model_backbone_semantics(model: Mapping[str, Any] | None, spec: StarrySpec) -> dict[str, Any]:
    model = {} if model is None else model
    state_key = model.get("state_key")
    requires = model.get("requires_temporal_state")
    if requires is None:
        requires = spec.state != "stateless" or state_key == "s"
    return {
        "state_key": state_key if state_key is not None else ("s" if requires else None),
        "aggregate_key": model.get("aggregate_key", "h"),
        "requires_temporal_state": bool(requires),
    }


_FEATURE_DEPENDENCY_KINDS = frozenset({"x", "edge_feat"})
_STATE_DEPENDENCY_KINDS = frozenset({"node_memory", "mailbox", "node_recurrent", "neighbor_recurrent", "model_recurrent"})
_TASK_DEPENDENCY_KINDS = frozenset({"endpoint_embedding", "label", "negative_target"})


__all__ = ["AwaitDependency", "ChunkBindingPlanner", "ExecutionPlan"]
