from __future__ import annotations

import torch

from starrygl.executor.runtime.exchange import (
    finish_node_feature_fetch,
    launch_node_feature_fetch,
    materialize_edge_features,
    materialize_node_features,
    stage_node_feature_fetch,
)
from starrygl.store import FeatureManager, GraphStore, LabelStore, StoreBundle


def _store() -> StoreBundle:
    return StoreBundle(
        graph=GraphStore(num_nodes=4),
        features=FeatureManager(
            node_features={
                "x": torch.tensor(
                    [
                        [0.0, 1.0],
                        [2.0, 3.0],
                        [4.0, 5.0],
                        [6.0, 7.0],
                    ]
                )
            },
            edge_features={"edge": torch.tensor([[10.0], [11.0], [12.0], [13.0]])},
        ),
        labels=LabelStore(),
    )


def test_local_node_fetch_compacts_and_restores_duplicate_ids() -> None:
    values, remote = materialize_node_features(
        _store(),
        torch.tensor([2, 1, 2]),
        assume_unique=False,
    )

    assert remote is False
    assert torch.equal(
        values["x"],
        torch.tensor(
            [
                [4.0, 5.0],
                [2.0, 3.0],
                [4.0, 5.0],
            ]
        ),
    )


def test_local_edge_fetch_compacts_and_restores_duplicate_ids() -> None:
    values, remote = materialize_edge_features(
        _store(),
        torch.tensor([3, 0, 3]),
        assume_unique=False,
    )

    assert remote is False
    assert torch.equal(values["edge"], torch.tensor([[13.0], [10.0], [13.0]]))


def test_staged_node_fetch_preserves_requested_layout() -> None:
    store = _store()
    node_ids = torch.tensor([3, 0])
    staged = stage_node_feature_fetch(
        store,
        node_ids,
        assume_unique=True,
        output_device=None,
    )

    assert staged is not None
    pending = launch_node_feature_fetch(
        store,
        node_ids,
        assume_unique=True,
        staged=staged,
    )
    values = finish_node_feature_fetch(pending)

    assert pending.remote is False
    assert torch.equal(values["x"], torch.tensor([[6.0, 7.0], [0.0, 1.0]]))


def test_empty_node_fetch_returns_shaped_feature_tensor() -> None:
    values, remote = materialize_node_features(
        _store(),
        torch.empty(0, dtype=torch.long),
        assume_unique=True,
    )

    assert remote is False
    assert values["x"].shape == (0, 2)
