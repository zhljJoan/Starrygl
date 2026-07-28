import torch

from starrygl.batch import WindowContext
from starrygl.executor.runtime.materialize import build_dependency_sources, materialized_batch, with_dependency_sources
from starrygl.view import GraphBlock


def _block() -> GraphBlock:
    return GraphBlock(
        src_nodes=torch.tensor([0, 1]),
        dst_nodes=torch.tensor([1]),
        edge_ids=torch.tensor([0]),
        format="coo",
        row=torch.tensor([0]),
        col=torch.tensor([0]),
        num_src=2,
        num_dst=1,
    )


def test_materialized_batch_records_dependency_sources() -> None:
    graph = _block()
    pending_node = object()
    pending_edge = object()

    batch = materialized_batch(
        mode="event",
        features={
            "x": (torch.ones(2, 3),),
            "pos_edge_feat": (torch.ones(1, 2),),
        },
        targets={"task": object(), "runtime": {}},
        state={"node_memory": torch.zeros(2, 4)},
        mfgs=((graph,),),
        graph=graph,
        window=WindowContext(split="train", window_id=7),
        rank=0,
        step=7,
        meta_values={"runtime_plan": "plan"},
        requires_node_exchange=True,
        pending_node_features=pending_node,
        pending_edge_features=pending_edge,
    )

    assert batch.meta is not None
    assert batch.meta.values["runtime_plan"] == "plan"
    assert batch.meta.values["dependency_sources"] == (
        "node_feature",
        "node_feature_remote",
        "edge_feature",
        "edge_feature_remote",
        "positive_edge_feature",
        "state",
        "task_target",
    )


def test_with_dependency_sources_preserves_existing_meta_values() -> None:
    values = with_dependency_sources(
        {"policy": "neighbor", "_pending_node_feature_fetches": ("pending",)},
        features={"x": torch.ones(2, 1)},
        targets={"runtime": {}},
        deferred_feature_launch=True,
    )

    assert values["policy"] == "neighbor"
    assert values["_pending_node_feature_fetches"] == ("pending",)
    assert values["dependency_sources"] == ("node_feature",)


def test_build_dependency_sources_is_stable_and_deduplicated() -> None:
    assert build_dependency_sources(
        features={"x": torch.ones(1, 1), "edge": torch.ones(1, 1)},
        targets={"task": object()},
        requires_node_exchange=True,
        pending_node_features=object(),
    ) == ("node_feature", "node_feature_remote", "edge_feature", "task_target")
