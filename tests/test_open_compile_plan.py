import starrygl as sg


def test_event_sampled_compile_exposes_observable_plan() -> None:
    trainer = sg.compile(
        graph={"source": "wiki"},
        model={"name": "tgn"},
        task=sg.EdgePrediction(),
        spec=sg.StarrySpec(temporal="event", state="persistent", scope="sampled"),
    )

    plan = trainer.plan
    explain = plan.explain()

    assert isinstance(plan, sg.ExecutionPlan)
    assert plan.execution_spine == "temporal_sampling"
    assert plan.storage_view == "temporal_sampling_view"
    assert plan.store_view == "temporal_sampling_view"
    assert plan.batch_surface == "Batch.blocks"
    assert plan.temporal_representation == "event_stream"
    assert plan.spatial_aggregation == "sampled_neighbor"
    assert plan.owner_policy == "edge_owner"
    assert plan.comm_scheduler == "CommPlan/CommScheduler"
    assert plan.collective_ordering == "global_comm_plan"
    assert plan.dependency_sources == ("x", "edge_feat", "node_memory", "mailbox", "endpoint_embedding", "label")
    assert plan.remote_dependency_sources == plan.dependency_sources
    assert plan.D_remote == "collective_epoch"
    assert "semantic='graph/model/task/spec'" in explain
    assert "physical='partition/store/view/batch/fetch/model/task/state'" in explain
    assert "batch_surface='Batch.blocks'" in explain
    assert "AwaitDependency" in explain


def test_plan_explain_keeps_internal_runtime_strategy_names_private() -> None:
    trainer = sg.compile(
        graph={"source": "wiki"},
        model={"name": "tgn"},
        task=sg.EdgePrediction(),
        spec=sg.StarrySpec(
            temporal="event",
            state="persistent",
            scope="sampled",
            consistency="bounded_stale",
            max_staleness=1,
            approximation="time_decay",
        ),
        override=sg.ExecutionOverride(cache_policy="shared_hot"),
    )

    explain = trainer.plan.explain()

    assert trainer.plan.freshness_policy == "bounded_stale"
    assert trainer.plan.approximation == "time_decay"
    assert trainer.plan.dependency_sources == ("x", "edge_feat", "node_memory", "mailbox", "endpoint_embedding", "label")
    assert trainer.plan.D_remote == "collective_epoch"
    assert "stale_increment" not in explain
    assert "timestamp_increment" not in explain
    assert "layerwise" not in explain
    assert "memshare" not in explain


def test_exact_and_approximate_state_dependencies_lower_to_public_consistency() -> None:
    exact = sg.compile(
        graph={"source": "wiki"},
        model={"name": "tgn"},
        task=sg.EdgePrediction(),
        spec=sg.StarrySpec(temporal="event", state="persistent", scope="sampled", consistency="exact"),
    )
    approximate = sg.compile(
        graph={"source": "wiki"},
        model={"name": "tgn"},
        task=sg.EdgePrediction(),
        spec=sg.StarrySpec(
            temporal="event",
            state="persistent",
            scope="sampled",
            consistency="bounded_stale",
            max_staleness=2,
            approximation="time_decay",
        ),
    )

    exact_deps = {dep.kind: dep for dep in exact.plan.await_dependencies}
    approximate_deps = {dep.kind: dep for dep in approximate.plan.await_dependencies}

    assert exact.plan.freshness_policy == "exact"
    assert exact.plan.max_staleness == 0
    assert exact_deps["node_memory"].freshness_policy == "exact"
    assert exact_deps["mailbox"].freshness_policy == "exact"
    assert exact_deps["x"].freshness_policy == "exact"
    assert exact_deps["edge_feat"].freshness_policy == "exact"
    assert exact_deps["endpoint_embedding"].freshness_policy == "exact"
    assert exact_deps["label"].freshness_policy == "exact"
    assert exact_deps["node_memory"].stage == "before_gcn"
    assert exact_deps["mailbox"].stage == "before_rnn"
    assert exact.plan.D_remote == "collective_epoch"

    assert approximate.plan.freshness_policy == "bounded_stale"
    assert approximate.plan.max_staleness == 2
    assert approximate.plan.approximation == "time_decay"
    assert approximate_deps["node_memory"].freshness_policy == "bounded_stale"
    assert approximate_deps["mailbox"].freshness_policy == "bounded_stale"
    assert approximate_deps["x"].freshness_policy == "exact"
    assert approximate_deps["edge_feat"].freshness_policy == "exact"
    assert approximate_deps["endpoint_embedding"].freshness_policy == "exact"
    assert approximate_deps["label"].freshness_policy == "exact"
    assert approximate_deps["node_memory"].max_staleness == 2
    assert approximate_deps["mailbox"].max_staleness == 2
    assert approximate_deps["node_memory"].approximation == "time_decay"
    assert approximate_deps["x"].max_staleness == 0
    assert approximate_deps["endpoint_embedding"].max_staleness == 0
    assert approximate_deps["label"].max_staleness == 0
    assert approximate.plan.D_remote == "collective_epoch"


def test_backbone_semantics_require_s_without_exposing_read_stage() -> None:
    temporal = sg.compile(
        graph={"source": "custom"},
        backbone=sg.ModelBackbone(
            name="custom_temporal",
            state_key="s",
            aggregate_key="h",
            requires_temporal_state=True,
        ),
        task=sg.EdgePrediction(),
    )
    stateless = sg.compile(
        graph={"source": "custom"},
        backbone=sg.ModelBackbone(
            name="custom_stateless",
            aggregate_key="h",
            requires_temporal_state=False,
        ),
        task=sg.EdgePrediction(),
    )

    temporal_explain = temporal.plan.explain()

    assert temporal.spec.state == "persistent"
    assert temporal.plan.model_state_key == "s"
    assert temporal.plan.model_aggregate_key == "h"
    assert temporal.plan.requires_temporal_state is True
    assert {dep.kind for dep in temporal.plan.state_dependencies} == {"node_memory", "mailbox"}
    assert "model_state_key='s'" in temporal_explain
    assert "model_aggregate_key='h'" in temporal_explain
    assert "requires_temporal_state=True" in temporal_explain
    assert "state_read_stage" not in temporal_explain

    assert stateless.spec.state == "stateless"
    assert stateless.plan.model_state_key is None
    assert stateless.plan.model_aggregate_key == "h"
    assert stateless.plan.requires_temporal_state is False
    assert stateless.plan.state_dependencies == ()


def test_model_name_defaults_are_backbone_semantics_not_runtime_strategy() -> None:
    tgat = sg.compile(graph={"source": "wiki"}, model={"name": "tgat"}, task=sg.EdgePrediction())
    tgn = sg.compile(graph={"source": "wiki"}, model={"name": "tgn"}, task=sg.EdgePrediction())
    apan = sg.compile(graph={"source": "wiki"}, model={"name": "apan"}, task=sg.EdgePrediction())
    dcrnn = sg.compile(graph={"source": "snapshots"}, model={"name": "dcrnn"}, task=sg.EdgePrediction())
    tgcn = sg.compile(graph={"source": "snapshots"}, model={"name": "tgcn"}, task=sg.NodeRegression())
    mpnn = sg.compile(graph={"source": "snapshots"}, model={"name": "mpnn_lstm"}, task=sg.NodeRegression())

    assert tgat.spec.state == "stateless"
    assert tgat.plan.requires_temporal_state is False
    assert tgat.plan.state_dependencies == ()

    assert tgn.spec.state == "persistent"
    assert {dep.kind for dep in tgn.plan.state_dependencies} == {"node_memory", "mailbox"}
    assert apan.spec.state == "persistent"
    assert {dep.kind for dep in apan.plan.state_dependencies} == {"node_memory", "mailbox"}

    assert dcrnn.spec.temporal == "snapshot"
    assert dcrnn.plan.coupling_mode == "coupled"
    assert [dep.kind for dep in dcrnn.plan.state_dependencies] == ["neighbor_recurrent"]

    assert tgcn.spec.temporal == "snapshot"
    assert tgcn.plan.coupling_mode == "decoupled"
    assert [dep.kind for dep in tgcn.plan.state_dependencies] == ["node_recurrent"]
    assert mpnn.spec.temporal == "snapshot"
    assert mpnn.plan.coupling_mode == "decoupled"
    assert [dep.kind for dep in mpnn.plan.state_dependencies] == ["node_recurrent"]


def test_snapshot_full_graph_compile_exposes_batch_graph_and_recurrent_await() -> None:
    trainer = sg.compile(
        graph={"source": "snapshots"},
        model={"name": "tgcn"},
        task=sg.NodeRegression(),
        spec=sg.StarrySpec(
            temporal="snapshot",
            state="snapshot_recurrent",
            scope="full_graph",
            consistency="bounded_stale",
            max_staleness=2,
        ),
    )

    plan = trainer.plan

    assert plan.execution_spine == "snapshot_full_graph"
    assert plan.storage_view == "snapshot_block_view"
    assert plan.batch_surface == "Batch.graph"
    assert plan.temporal_representation == "snapshot_sequence"
    assert plan.spatial_aggregation == "full_neighbor"
    assert plan.owner_policy == "node_owner"
    assert plan.cache_policy == "local"
    assert plan.freshness_policy == "bounded_stale"
    assert plan.wait_policy == "reschedule"
    assert plan.max_staleness == 2
    assert "materialize_snapshot_block_view" in plan.execution_order
    assert len(plan.await_dependencies) == 3
    assert plan.dependency_sources == ("x", "node_recurrent", "label")
    dep = {dep.kind: dep for dep in plan.await_dependencies}["node_recurrent"]
    assert dep.kind == "node_recurrent"
    assert dep.stage == "before_rnn"
    assert dep.owner_policy == "node_owner"
    assert dep.cache_policy == "local"
    assert dep.freshness_policy == "bounded_stale"
    assert dep.wait_policy == "reschedule"
    assert dep.fulfillment == "local_cache"


def test_sampled_snapshot_compile_uses_blocks_not_full_graph_view() -> None:
    trainer = sg.compile(
        graph={"source": "snapshots"},
        model={"name": "dcrnn"},
        task=sg.EdgePrediction(),
        spec=sg.StarrySpec(temporal="snapshot", state="snapshot_recurrent", scope="sampled"),
    )

    plan = trainer.plan

    assert plan.execution_spine == "sampled_snapshot"
    assert plan.storage_view == "temporal_sampling_view"
    assert plan.batch_surface == "Batch.blocks"
    assert plan.temporal_representation == "snapshot_sequence"
    assert plan.spatial_aggregation == "sampled_neighbor"
    assert plan.coupling_mode == "coupled"
    assert "sample_snapshot_mfgs" in plan.execution_order
    assert "materialize_temporal_sampling_view" in plan.execution_order
    assert "materialize_snapshot_block_view" not in plan.execution_order
    assert plan.dependency_sources == ("x", "edge_feat", "neighbor_recurrent", "endpoint_embedding", "label")
    assert {dep.fulfillment for dep in plan.await_dependencies} == {"collective_epoch"}


def test_cache_none_reschedule_keeps_owner_or_collective_await() -> None:
    trainer = sg.compile(
        graph={"source": "wiki"},
        model={"name": "tgn"},
        task=sg.EdgePrediction(),
        spec=sg.StarrySpec(temporal="event", state="persistent", scope="sampled"),
        override=sg.ExecutionOverride(cache_policy="none", wait_policy="reschedule"),
    )

    plan = trainer.plan

    assert plan.cache_policy == "none"
    assert plan.wait_policy == "reschedule"
    assert {dep.cache_policy for dep in plan.await_dependencies} == {"none"}
    assert {dep.wait_policy for dep in plan.await_dependencies} == {"reschedule"}
    assert {dep.fulfillment for dep in plan.await_dependencies} == {"collective_epoch"}
    assert {"local_cache", "shared_hot_cache"}.isdisjoint({dep.fulfillment for dep in plan.await_dependencies})


def test_shared_hot_cache_does_not_change_task_owner_plane() -> None:
    edge_trainer = sg.compile(
        graph={"source": "wiki"},
        model={"name": "tgn"},
        task=sg.EdgePrediction(),
        spec=sg.StarrySpec(
            temporal="event",
            state="persistent",
            scope="sampled",
            consistency="bounded_stale",
            max_staleness=1,
            approximation="time_decay",
        ),
        override=sg.ExecutionOverride(cache_policy="shared_hot"),
    )
    node_trainer = sg.compile(
        graph={"source": "wiki"},
        model={"name": "tgn"},
        task=sg.NodeClassification(),
        spec=sg.StarrySpec(
            temporal="event",
            state="persistent",
            scope="sampled",
            consistency="bounded_stale",
            max_staleness=1,
            approximation="time_decay",
        ),
        override=sg.ExecutionOverride(cache_policy="shared_hot"),
    )

    edge_plan = edge_trainer.plan
    node_plan = node_trainer.plan

    assert edge_plan.cache_policy == "shared_hot"
    assert edge_plan.owner_policy == "edge_owner"
    assert edge_plan.placement_policy == "edge_owner"
    assert node_plan.cache_policy == "shared_hot"
    assert node_plan.owner_policy == "node_owner"
    assert node_plan.placement_policy == "node_owner"
    assert {dep.cache_policy for dep in edge_plan.state_dependencies} == {"shared_hot"}
    assert {dep.fulfillment for dep in edge_plan.state_dependencies} == {"shared_hot_cache"}
    assert {dep.freshness_policy for dep in edge_plan.feature_dependencies} == {"exact"}
    assert {dep.freshness_policy for dep in edge_plan.task_dependencies} == {"exact"}
    edge_deps = {dep.kind: dep for dep in edge_plan.await_dependencies}
    assert edge_deps["node_memory"].owner_policy == "node_owner"
    assert edge_deps["mailbox"].owner_policy == "node_owner"
    assert edge_deps["endpoint_embedding"].owner_policy == "edge_owner"
    assert {dep.owner_policy for dep in node_plan.state_dependencies} == {"node_owner"}


def test_canonical_runtime_await_policy_lowers_plan_without_override() -> None:
    trainer = sg.compile(
        graph={"source": "snapshots"},
        model={"name": "dcrnn"},
        task=sg.NodeRegression(),
        spec=sg.StarrySpec(
            temporal="snapshot",
            state="snapshot_recurrent",
            scope="full_graph",
            consistency="bounded_stale",
            max_staleness=1,
            approximation="time_decay",
        ),
        override=sg.ExecutionOverride(
            cache_policy="shared_hot",
            freshness_policy="bounded_stale",
            wait_policy="reschedule",
        ),
    )

    plan = trainer.plan

    assert plan.cache_policy == "shared_hot"
    assert plan.freshness_policy == "bounded_stale"
    assert plan.wait_policy == "reschedule"
    assert plan.max_staleness == 1
    assert plan.approximation == "time_decay"
    state_dep = plan.state_dependencies[0]
    assert state_dep.cache_policy == "shared_hot"
    assert state_dep.freshness_policy == "bounded_stale"
    assert state_dep.wait_policy == "reschedule"
    assert state_dep.fulfillment == "shared_hot_cache"
    assert {dep.freshness_policy for dep in plan.feature_dependencies} == {"exact"}
    assert {dep.freshness_policy for dep in plan.task_dependencies} == {"exact"}
