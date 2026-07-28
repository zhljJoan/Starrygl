import torch
import pytest

import starrygl as sg


def test_core_skeleton_compile_exposes_observable_plan() -> None:
    trainer = sg.compile(
        graph={"source": "wiki"},
        model={"name": "tgn"},
        task=sg.EdgePrediction(),
        spec=sg.StarrySpec(temporal="event", state="persistent", scope="sampled"),
    )

    assert isinstance(trainer.plan, sg.ExecutionPlan)
    assert trainer.plan.batch_surface == "Batch.blocks"
    assert trainer.plan.owner_policy == "edge_owner"
    assert trainer.plan.comm_scheduler == "CommPlan/CommScheduler"
    assert "semantic='graph/model/task/spec'" in trainer.plan.explain()
    assert "AwaitDependency" in trainer.plan.explain()


def test_snapshot_full_graph_defaults_to_csc_layout() -> None:
    trainer = sg.compile(
        graph={"source": "snapshots"},
        model={"name": "tgcn"},
        task=sg.NodeRegression(),
        spec=sg.StarrySpec(
            temporal="snapshot",
            state="snapshot_recurrent",
            scope="full_graph",
        ),
    )

    assert trainer.plan.storage_view == "snapshot_block_view"
    assert trainer.plan.batch_surface == "Batch.graph"
    assert trainer.plan.layout_format == "csc"


def test_event_full_graph_defaults_to_csc_layout() -> None:
    trainer = sg.compile(
        graph={"source": "events"},
        model={"name": "stateless_gnn"},
        task=sg.NodeClassification(),
        spec=sg.StarrySpec(
            temporal="event",
            state="stateless",
            scope="full_graph",
        ),
    )

    assert trainer.plan.storage_view == "event_view"
    assert trainer.plan.batch_surface == "Batch.graph"
    assert trainer.plan.layout_format == "csc"


def test_core_skeleton_batch_and_graph_block_contract() -> None:
    block = sg.GraphBlock(
        src_nodes=torch.tensor([0, 1]),
        dst_nodes=torch.tensor([1]),
        edge_ids=torch.tensor([10]),
        format="csc",
        indptr=torch.tensor([0, 1]),
        indices=torch.tensor([0]),
    )
    batch = sg.Batch(mode="sampled", blocks=[block], features={"x": torch.ones(2, 4)})

    assert block.num_edges == 1
    assert list(batch.layer_blocks()) == [block]


def test_batch_window_groups_model_input_elements() -> None:
    mfg0 = sg.GraphBlock(
        src_nodes=torch.tensor([0, 1]),
        dst_nodes=torch.tensor([1]),
        edge_ids=torch.tensor([10]),
        format="csc",
    )
    mfg1 = sg.GraphBlock(
        src_nodes=torch.tensor([1, 2]),
        dst_nodes=torch.tensor([2]),
        edge_ids=torch.tensor([11]),
        format="csc",
    )
    full_graph = sg.GraphBlock(
        src_nodes=torch.tensor([0, 1, 2]),
        dst_nodes=torch.tensor([0, 1, 2]),
        edge_ids=torch.tensor([20, 21]),
        format="csc",
    )

    sampled_element = sg.Batch(mode="sampled", blocks=[mfg0, mfg1], num_layers=2)
    full_graph_element = sg.Batch(mode="snapshot", graph=full_graph, num_layers=2)
    window = sg.BatchWindow(
        elements=[sampled_element, full_graph_element],
        context=sg.WindowContext(split="train", window_id=3),
    )

    assert len(window) == 2
    assert list(window) == [sampled_element, full_graph_element]
    assert list(sampled_element.layer_blocks()) == [mfg0, mfg1]
    assert list(full_graph_element.layer_blocks()) == [full_graph, full_graph]


def test_core_skeleton_model_contract_consumes_batch() -> None:
    class ToyModel(sg.StarryModel):
        def encode(self, batch: sg.Batch) -> sg.ModelOutput:
            return sg.ModelOutput(embeddings=batch.features["x"] + 1)

    block = sg.GraphBlock(
        src_nodes=torch.tensor([0]),
        dst_nodes=torch.tensor([0]),
        edge_ids=torch.tensor([0]),
        format="csr",
    )
    batch = sg.Batch(mode="snapshot", graph=block, features={"x": torch.ones(1, 2)})
    output = ToyModel().encode(batch)

    assert torch.equal(output.embeddings, torch.full((1, 2), 2.0))
    assert output.commit_embeddings is output.embeddings


def test_from_config_uses_top_level_artifact_root_not_runtime() -> None:
    trainer = sg.from_config(
        {
            "graph": {"source": "wiki"},
            "model": {"name": "tgn"},
            "task": {"name": "edge_prediction"},
            "spec": {"temporal": "event", "state": "persistent", "scope": "sampled"},
            "runtime": {"device": "cuda", "profile": False},
            "artifact_root": "logs/artifacts/wiki",
        }
    )

    assert str(trainer.artifact_root) == "logs/artifacts/wiki"
    assert trainer.runtime_config == {"device": "cuda", "profile": False}
    assert trainer.to_config()["artifact_root"] == "logs/artifacts/wiki"
    assert "artifact_root" not in trainer.to_config()["runtime"]


def test_from_config_rejects_runtime_artifact_root() -> None:
    with pytest.raises(ValueError, match="artifact_root belongs at config top level"):
        sg.from_config(
            {
                "spec": {"temporal": "event", "state": "stateless", "scope": "sampled"},
                "runtime": {"artifact_root": "logs/artifacts/wiki"},
            }
        )
