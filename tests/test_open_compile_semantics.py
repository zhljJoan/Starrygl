import json

import starrygl as sg
import starrygl.api as legacy_api
import starrygl.interface.api as interface_api
import starrygl.interface.plan as interface_plan
import starrygl.interface.spec as interface_spec
import starrygl.plan as legacy_plan
import starrygl.spec as legacy_spec


def test_public_api_reexports_single_interface_implementation() -> None:
    assert sg.compile is interface_api.compile
    assert legacy_api.compile is interface_api.compile
    assert sg.from_config is interface_api.from_config
    assert legacy_api.from_config is interface_api.from_config
    assert sg.DataSource is interface_spec.DataSource
    assert legacy_spec.DataSource is interface_spec.DataSource
    assert sg.ModelBackbone is interface_spec.ModelBackbone
    assert sg.TaskSegment is interface_spec.TaskSegment
    assert sg.ExecutionPlan is interface_plan.ExecutionPlan
    assert legacy_plan.ExecutionPlan is interface_plan.ExecutionPlan


def test_method_layout_paths_reexport_canonical_implementations() -> None:
    import starrygl.batch as batch
    import starrygl.cli.dtdg_benchmark as cli_benchmark
    import starrygl.cli.commands.dtdg_benchmark as cli_command_benchmark
    import starrygl.cli.gdelt_edge_predict as cli_edge_predict
    import starrygl.cli.gdelt_node_predict as cli_node_predict
    import starrygl.executor.runtime.access as executor_access
    import starrygl.executor.runtime.comm as executor_comm
    import starrygl.executor.runtime.exchange as executor_exchange
    import starrygl.executor.runtime.layerwise as executor_layerwise
    import starrygl.executor.runtime.sampling as executor_sampling
    import starrygl.executor.runtime.state_access as executor_state_access
    import starrygl.executor.runtime as executor_runtime
    import starrygl.executor.runtime.trainer as executor_trainer
    import starrygl.model as model
    import starrygl.model.backbone as backbone
    import starrygl.model.backbone.tgn as backbone_tgn
    import starrygl.model.tgn as model_tgn
    import starrygl.native as native
    import starrygl.native.kernels as native_kernels
    import starrygl.runtime as runtime
    import starrygl.runtime.comm as runtime_comm
    import starrygl.runtime.exchange as runtime_exchange
    import starrygl.runtime.layerwise as runtime_layerwise
    import starrygl.runtime.loop as runtime_loop
    import starrygl.runtime.sampling as runtime_sampling
    import starrygl.runtime.trainer as runtime_trainer
    import starrygl.store as store
    import starrygl.store.core as store_core
    import starrygl.task as task
    import starrygl.task.segment as task_segment
    import starrygl.utils as utils
    import starrygl.utils.common as common_utils
    import starrygl.view as view
    import starrygl.store.view as store_view
    import starrygl.batch.source as batch_source
    import starrygl.store.batch.source as store_batch_source

    assert executor_runtime.Trainer is runtime.Trainer
    assert executor_trainer.Trainer is runtime_trainer.Trainer
    assert executor_trainer.build_task_from_config is runtime_trainer.build_task_from_config
    assert executor_comm.CommScheduler is runtime_comm.CommScheduler
    assert executor_comm.__file__.replace("\\", "/").endswith("starrygl/executor/runtime/comm.py")
    assert executor_access._finish_pending_feature_fetches is runtime_loop._finish_pending_feature_fetches
    assert executor_access.__file__.replace("\\", "/").endswith("starrygl/executor/runtime/access.py")
    assert executor_runtime.AccessScheduler is executor_access.AccessScheduler
    assert executor_exchange.launch_node_feature_fetch is runtime_exchange.launch_node_feature_fetch
    assert executor_exchange.__file__.replace("\\", "/").endswith("starrygl/executor/runtime/exchange.py")
    assert executor_layerwise.materialize_embedding_src_async is runtime_layerwise.materialize_embedding_src_async
    assert executor_layerwise.__file__.replace("\\", "/").endswith("starrygl/executor/runtime/layerwise.py")
    assert executor_sampling.build_native_event_sampler is runtime_sampling.build_native_event_sampler
    assert executor_sampling.__file__.replace("\\", "/").endswith("starrygl/executor/runtime/sampling.py")
    assert executor_state_access._hydrate_state is runtime_loop._hydrate_state
    assert executor_state_access.__file__.replace("\\", "/").endswith("starrygl/executor/runtime/state_access.py")
    assert executor_runtime.hydrate_state is executor_state_access.hydrate_state
    assert backbone.StarryModel is model.StarryModel
    assert backbone_tgn.TGNModel is model_tgn.TGNModel
    assert task_segment.StarryTask is task.StarryTask
    assert store_core.GraphStore is store.GraphStore
    assert store_view.GraphBlock is view.GraphBlock
    assert store_batch_source.Batch is batch_source.Batch
    assert native_kernels.NativeTemporalSampler is native.NativeTemporalSampler
    assert common_utils.RouteBook is utils.RouteBook
    assert cli_command_benchmark.main is cli_benchmark.main
    assert callable(cli_edge_predict.main)
    assert callable(cli_node_predict.main)
    assert batch.Batch is batch_source.Batch


def test_from_config_expands_environment_variables(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("STARRYGL_DATA_ROOT", "/datasets")
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "graph": {"source": "${STARRYGL_DATA_ROOT}/TGL-DATA/WIKI"},
                "model": {"name": "tgn"},
                "task": {"name": "edge_prediction"},
                "spec": {"temporal": "event", "state": "persistent", "scope": "sampled"},
            }
        )
    )

    trainer = sg.from_config(path)

    assert trainer.graph["source"] == "/datasets/TGL-DATA/WIKI"


def test_compile_accepts_data_source_backbone_task_segment_semantics() -> None:
    trainer = sg.compile(
        data_source=sg.DataSource(
            source="wiki",
            temporal_representation="event_stream",
        ),
        backbone=sg.ModelBackbone(
            name="tgn",
            temporal_representation="event_stream",
            spatial_aggregation="sampled_neighbor",
            coupling="coupled",
            dependency_sources=("node_memory", "mailbox", "endpoint_embedding"),
        ),
        task_segment=sg.TaskSegment(
            name="edge_prediction",
            ownership="edge",
            negative_sampler=sg.NegativeSampler(ratio=1),
        ),
    )

    plan = trainer.plan

    assert trainer.graph["source"] == "wiki"
    assert trainer.model_config["name"] == "tgn"
    assert trainer.task["name"] == "edge_prediction"
    assert plan.store_view == "temporal_sampling_view"
    assert plan.temporal_representation == "event_stream"
    assert plan.spatial_aggregation == "sampled_neighbor"
    assert plan.coupling_mode == "coupled"
    assert plan.D_remote == "collective_epoch"
    assert plan.dependency_sources == (
        "x",
        "edge_feat",
        "node_memory",
        "mailbox",
        "endpoint_embedding",
        "negative_target",
        "label",
    )
    assert plan.remote_dependency_sources == plan.dependency_sources
    assert plan.as_dict()["store_view"] == "temporal_sampling_view"
    assert "D_remote='collective_epoch'" in plan.explain()


def test_compile_rejects_mixed_old_and_new_semantic_arguments() -> None:
    try:
        sg.compile(data_source=sg.DataSource(source="wiki"), graph={"source": "wiki"})
    except ValueError as exc:
        assert "data_source or graph" in str(exc)
    else:
        raise AssertionError("mixed data_source and graph arguments were accepted")
