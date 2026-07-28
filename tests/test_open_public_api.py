import json
import os
import subprocess
import sys
import textwrap

import torch

import starrygl as sg
from starrygl.data import DatasetLoader
from starrygl.runtime import ArtifactBundle, artifact_bundle
from starrygl.spec import MemShareNegativeSample, SharedHotNegativeSample


def test_open_api_exposes_shared_hot_without_top_level_memshare_alias() -> None:
    assert MemShareNegativeSample is SharedHotNegativeSample
    assert sg.SharedHotNegativeSample is SharedHotNegativeSample
    assert not hasattr(sg, "MemShareNegativeSample")
    assert "SharedHotNegativeSample" in sg.__all__
    assert "MemShareNegativeSample" not in sg.__all__


def test_runtime_artifact_bundle_indexes_lightweight_artifacts(tmp_path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    graph_path = root / "graph.pt"
    rank_path = root / "rank_000.pt"
    graph_path.write_bytes(b"graph")
    rank_path.write_bytes(b"rank")

    bundle = artifact_bundle(root, graph_mode="ctdg", world_size=1)

    assert isinstance(bundle, ArtifactBundle)
    assert bundle.root == root
    assert bundle.graph_mode == "ctdg"
    assert bundle.require("graph") == graph_path
    assert bundle.files["rank_000"] == rank_path


def test_runtime_artifact_bundle_import_is_legacy_clean(tmp_path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "graph.pt").write_bytes(b"graph")
    env_code = textwrap.dedent(
        f"""
        import sys
        from starrygl.runtime import ArtifactBundle, artifact_bundle
        bundle = artifact_bundle({str(root)!r}, graph_mode="event", world_size=1)
        assert isinstance(bundle, ArtifactBundle)
        assert "starrygl.runtime" in sys.modules
        """
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    subprocess.run([sys.executable, "-c", env_code], check=True, env=env)


def test_dataset_loader_and_snapshot_view_read_open_artifacts(tmp_path) -> None:
    torch.save(
        {
            "num_nodes": 3,
            "src": torch.tensor([0, 1], dtype=torch.long),
            "dst": torch.tensor([1, 2], dtype=torch.long),
            "ts": torch.tensor([0.0, 1.0], dtype=torch.float32),
            "edge_ids": torch.tensor([10, 11], dtype=torch.long),
            "snapshot_ptr": torch.tensor([0, 1, 2], dtype=torch.long),
            "node_label_dict": {
                -0.5: {0: torch.tensor([1.0, 0.0])},
                1: {1: torch.tensor([0.0, 1.0])},
            },
            "split": torch.tensor([0, 2], dtype=torch.uint8),
        },
        tmp_path / "graph.pt",
    )
    torch.save({"node_master": torch.tensor([0, 1, 0], dtype=torch.long)}, tmp_path / "dist.pt")
    torch.save({"local_node_ids": torch.tensor([0, 2], dtype=torch.long)}, tmp_path / "rank_000.pt")
    torch.save({"local_node_ids": torch.tensor([1], dtype=torch.long)}, tmp_path / "rank_001.pt")

    loader = DatasetLoader(tmp_path)
    train_nodes, _train_ts, train_labels = loader.get_split_node_labels("train")
    owner_index = loader.get_node_owner_index(world_size=2)
    view = sg.SnapshotBlockView.from_store(loader.get_graph_store(), snapshot_index=1, materialize_coo=False)

    assert torch.equal(train_nodes, torch.tensor([0]))
    assert torch.equal(train_labels, torch.tensor([[1.0, 0.0]]))
    assert torch.equal(owner_index.owner, torch.tensor([0, 1, 0]))
    assert torch.equal(owner_index.local_row, torch.tensor([0, 0, 1]))
    assert view.graph.format == "csr"
    assert view.graph.num_edges == 1


def test_open_compile_and_config_entrypoints_roundtrip(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "graph": {"source": "events", "mode": "ctdg"},
                "model": {"name": "tgn", "in_dim": 2, "hidden_dim": 4, "out_dim": 4},
                "task": {"name": "edge_prediction"},
                "spec": {"temporal": "event", "state": "persistent", "scope": "sampled"},
            }
        ),
        encoding="utf-8",
    )

    trainer = sg.from_config(path)

    assert isinstance(trainer.model, sg.TGNModel)
    assert trainer.plan.storage_view == "temporal_sampling_view"
    assert "Batch.blocks" in trainer.plan.explain()


def test_from_config_lowers_execution_exact_without_exposing_stale_strategy(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "graph": {"source": "events", "temporal_representation": "event_stream"},
                "model": {"name": "tgn", "coupling": "coupled"},
                "task": {"name": "edge_prediction"},
                "spec": {"temporal": "event", "state": "persistent", "scope": "sampled"},
                "execution": {"exact": False, "max_staleness": 2, "approximation": "time_decay"},
            }
        ),
        encoding="utf-8",
    )

    trainer = sg.from_config(path)
    deps = {dep.kind: dep for dep in trainer.plan.await_dependencies}
    explain = trainer.plan.explain()

    assert trainer.spec.consistency == "bounded_stale"
    assert trainer.spec.max_staleness == 2
    assert trainer.spec.approximation == "time_decay"
    assert deps["node_memory"].freshness_policy == "bounded_stale"
    assert deps["mailbox"].freshness_policy == "bounded_stale"
    assert deps["x"].freshness_policy == "exact"
    assert deps["edge_feat"].freshness_policy == "exact"
    assert deps["endpoint_embedding"].freshness_policy == "exact"
    assert deps["label"].freshness_policy == "exact"
    assert "stale_increment" not in explain
    assert "layerwise" not in explain


def test_from_config_rejects_conflicting_execution_exact_and_spec_consistency() -> None:
    try:
        sg.from_config(
            {
                "model": {"name": "tgn"},
                "task": {"name": "edge_prediction"},
                "spec": {"temporal": "event", "state": "persistent", "scope": "sampled", "consistency": "exact"},
                "execution": {"exact": False},
            }
        )
    except ValueError as exc:
        assert "execution.exact conflicts" in str(exc)
    else:
        raise AssertionError("conflicting execution.exact and spec.consistency was accepted")
