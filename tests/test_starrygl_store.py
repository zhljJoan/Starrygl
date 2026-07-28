import torch

import starrygl as sg


def test_graph_store_reads_edges_by_id() -> None:
    store = sg.GraphStore.from_mapping(
        {
            "num_nodes": 4,
            "src": torch.tensor([0, 1, 2]),
            "dst": torch.tensor([1, 2, 3]),
        }
    )

    src, dst = store.edges(torch.tensor([2, 0]))

    assert store.num_nodes == 4
    assert store.num_edges == 3
    assert torch.equal(src, torch.tensor([2, 0]))
    assert torch.equal(dst, torch.tensor([3, 1]))


def test_feature_manager_reads_node_and_edge_features() -> None:
    manager = sg.FeatureManager(
        node_features={"x": torch.arange(12, dtype=torch.float32).reshape(4, 3)},
        edge_features={"w": torch.arange(3, dtype=torch.float32).reshape(3, 1)},
    )

    node = manager.read_nodes(torch.tensor([3, 1]), names=("x",))
    edge = manager.read_edges(torch.tensor([2, 0]), names=("w",))

    assert torch.equal(node["x"], torch.tensor([[9.0, 10.0, 11.0], [3.0, 4.0, 5.0]]))
    assert torch.equal(edge["w"], torch.tensor([[2.0], [0.0]]))


def test_feature_manager_row_map_reads_logical_node_and_edge_ids() -> None:
    manager = sg.FeatureManager(
        node_features={"x": torch.tensor([[10.0], [20.0]], dtype=torch.float32)},
        edge_features={"w": torch.tensor([[30.0], [40.0]], dtype=torch.float32)},
        node_row_map=torch.tensor([-1, 1, -1, 0], dtype=torch.long),
        edge_row_map=torch.tensor([1, -1, -1, 0], dtype=torch.long),
    )

    node = manager.read_nodes(torch.tensor([3, 1]), names=("x",))
    edge = manager.read_edges(torch.tensor([3, 0]), names=("w",))

    assert torch.equal(node["x"], torch.tensor([[10.0], [20.0]]))
    assert torch.equal(edge["w"], torch.tensor([[30.0], [40.0]]))


def test_build_static_feature_shards_include_hot_and_owned_features_by_default() -> None:
    prepared = sg.prepare_graph_views(
        src=torch.tensor([2, 1]),
        dst=torch.tensor([0, 2]),
        num_nodes=3,
        config=sg.PrepareConfig(world_size=2, chunks_per_rank=1, time_ptr_2=torch.tensor([[0, 2]])),
        node_master=torch.tensor([0, 0, 1]),
        edge_master=torch.tensor([0, 1]),
        hot_node_ids=torch.tensor([2]),
    )
    node_feat = torch.tensor([[0.0], [10.0], [20.0]])
    edge_feat = torch.tensor([[100.0], [200.0]])

    shards = sg.build_static_feature_shards(
        prepared=prepared,
        node_feat=node_feat,
        edge_feat=edge_feat,
    )

    rank0, rank1 = shards
    assert rank0["node_ids"].tolist() == [2, 0, 1]
    assert rank0["node_row_map"].tolist() == [1, 2, 0]
    assert rank0["node_feat"].tolist() == [[20.0], [0.0], [10.0]]
    assert rank0["edge_ids"].tolist() == [0]
    assert rank0["edge_row_map"].tolist() == [0, -1]
    assert rank0["edge_feat"].tolist() == [[100.0]]
    assert rank1["node_ids"].tolist() == [2]
    assert rank1["node_row_map"].tolist() == [-1, -1, 0]
    assert rank1["node_feat"].tolist() == [[20.0]]
    assert rank1["edge_ids"].tolist() == [1]
    assert rank1["edge_row_map"].tolist() == [-1, 0]
    assert rank1["edge_feat"].tolist() == [[200.0]]


def test_build_static_feature_shards_can_include_static_one_hop_nodes() -> None:
    prepared = sg.prepare_graph_views(
        src=torch.tensor([2, 1]),
        dst=torch.tensor([0, 2]),
        num_nodes=3,
        config=sg.PrepareConfig(world_size=2, chunks_per_rank=1, time_ptr_2=torch.tensor([[0, 2]])),
        node_master=torch.tensor([0, 0, 1]),
        edge_master=torch.tensor([0, 1]),
        hot_node_ids=torch.tensor([2]),
    )

    shards = sg.build_static_feature_shards(
        prepared=prepared,
        include_static_one_hop=True,
    )

    assert shards[0]["node_ids"].tolist() == [2, 0, 1]
    assert shards[0]["node_row_map"].tolist() == [1, 2, 0]
    assert shards[1]["node_ids"].tolist() == [2, 1]
    assert shards[1]["node_row_map"].tolist() == [-1, 1, 0]


def test_build_label_shards_write_labels_by_owner_loc() -> None:
    prepared = sg.prepare_graph_views(
        src=torch.tensor([0, 1]),
        dst=torch.tensor([1, 2]),
        num_nodes=3,
        config=sg.PrepareConfig(world_size=2, chunks_per_rank=1, time_ptr_2=torch.tensor([[0, 2]])),
        node_master=torch.tensor([0, 0, 1]),
        edge_master=torch.tensor([0, 1]),
        hot_node_ids=torch.tensor([2]),
    )
    node_label = torch.tensor([[0.0], [10.0], [20.0]])
    edge_label = torch.tensor([[100.0], [200.0]])

    shards = sg.build_label_shards(
        prepared=prepared,
        node_label=node_label,
        edge_label=edge_label,
    )

    rank0, rank1 = shards
    assert rank0["node_label_ids"].tolist() == [0, 1]
    assert rank0["node_label"].tolist() == [[0.0], [0.0], [10.0]]
    assert rank0["edge_label_ids"].tolist() == [0]
    assert rank0["edge_label"].tolist() == [[100.0]]
    assert rank1["node_label_ids"].tolist() == [2]
    assert rank1["node_label"].tolist() == [[20.0]]
    assert rank1["edge_label_ids"].tolist() == [1]
    assert rank1["edge_label"].tolist() == [[200.0]]


def test_load_starrygl_store_reads_rank_shards(tmp_path) -> None:
    prepared = sg.prepare_graph_views(
        src=torch.tensor([0, 1]),
        dst=torch.tensor([1, 2]),
        ts=torch.tensor([1.0, 2.0]),
        num_nodes=3,
        config=sg.PrepareConfig(world_size=2, chunks_per_rank=1, time_ptr_2=torch.tensor([[0, 2]])),
        node_master=torch.tensor([0, 0, 1]),
        edge_master=torch.tensor([0, 1]),
        hot_node_ids=torch.tensor([2]),
    )
    feature_shards = sg.build_static_feature_shards(
        prepared=prepared,
        node_feat=torch.tensor([[0.0], [10.0], [20.0]]),
        edge_feat=torch.tensor([[100.0], [200.0]]),
    )
    label_shards = sg.build_label_shards(
        prepared=prepared,
        node_label=torch.tensor([[0.0], [1.0], [2.0]]),
        edge_label=torch.tensor([[3.0], [4.0]]),
    )
    sg.write_prepare_artifacts(
        tmp_path,
        prepared=prepared,
        feature_shards=feature_shards,
        label_shards=label_shards,
    )

    bundle = sg.load_starrygl_store(tmp_path, rank=1)

    assert bundle.graph.rank == 1
    assert bundle.graph.world_size == 2
    assert bundle.graph.time_ptr_2.tolist() == [[0, 2]]
    assert bundle.graph.split_time_ptr_2["train"].tolist() == [[0, 2]]
    assert bundle.graph.event_view["edge_ids"].tolist() == [1]
    assert bundle.graph.snapshot_csc_view["rank"] == 1
    assert bundle.features.node_ids.tolist() == [2]
    assert bundle.features.read_nodes(torch.tensor([2]))["x"].tolist() == [[20.0]]
    assert bundle.features.edge_ids.tolist() == [1]
    assert bundle.features.read_edges(torch.tensor([1]))["edge"].tolist() == [[200.0]]
    assert bundle.labels.read_node_rows(torch.tensor([0])).tolist() == [[2.0]]
    assert bundle.labels.read_edge_rows(torch.tensor([0])).tolist() == [[4.0]]


def test_state_manager_reads_and_commits_state_delta() -> None:
    manager = sg.StateManager(values=torch.zeros(4, 2))

    manager.commit(
        sg.StateDelta(
            node_ids=torch.tensor([1, 3]),
            values=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            timestamps=torch.tensor([10.0, 30.0]),
        )
    )
    read = manager.read(torch.tensor([3, 1]), freshness="exact", min_version=1)

    assert torch.equal(read.values, torch.tensor([[3.0, 4.0], [1.0, 2.0]]))
    assert torch.equal(read.versions, torch.tensor([1, 1]))
    assert read.timestamps is not None
    assert torch.equal(read.timestamps, torch.tensor([30.0, 10.0]))


def test_state_manager_row_map_reads_and_commits_logical_node_ids() -> None:
    manager = sg.StateManager(
        values=torch.zeros(2, 1),
        timestamps=torch.zeros(2),
        row_map=torch.tensor([-1, 1, -1, 0], dtype=torch.long),
    )

    manager.commit(
        sg.StateDelta(
            node_ids=torch.tensor([1, 3]),
            values=torch.tensor([[2.0], [4.0]]),
            timestamps=torch.tensor([5.0, 7.0]),
        )
    )
    read = manager.read(torch.tensor([3, 1]))

    assert torch.equal(read.values, torch.tensor([[4.0], [2.0]]))
    assert read.timestamps is not None
    assert torch.equal(read.timestamps, torch.tensor([7.0, 5.0]))


def test_mailbox_manager_row_map_reads_and_appends_logical_node_ids() -> None:
    manager = sg.MailboxManager(
        values=torch.zeros(2, 1, 2),
        row_map=torch.tensor([-1, 1, -1, 0], dtype=torch.long),
    )

    manager.append(
        torch.tensor([1, 3]),
        torch.tensor([[2.0, 2.5], [4.0, 4.5]]),
        torch.tensor([5.0, 7.0]),
    )
    read = manager.read(torch.tensor([3, 1]))

    assert torch.equal(read.values[:, 0], torch.tensor([[4.0, 4.5], [2.0, 2.5]]))
    assert torch.equal(read.timestamps[:, 0], torch.tensor([7.0, 5.0]))


def test_state_manager_reset_clears_values_versions_and_timestamps() -> None:
    manager = sg.StateManager(values=torch.ones(3, 2))
    manager.commit(
        sg.StateDelta(
            node_ids=torch.tensor([0, 2]),
            values=torch.tensor([[3.0, 4.0], [5.0, 6.0]]),
            timestamps=torch.tensor([1.0, 2.0]),
        )
    )

    manager.reset()

    assert torch.equal(manager.values, torch.zeros(3, 2))
    assert manager.versions is not None
    assert torch.equal(manager.versions, torch.zeros(3, dtype=torch.long))
    assert manager.timestamps is not None
    assert torch.equal(manager.timestamps, torch.zeros(3))


def test_state_manager_enforces_exact_and_bounded_stale_versions() -> None:
    manager = sg.StateManager(
        values=torch.zeros(3, 2),
        versions=torch.tensor([3, 2, 1]),
    )

    manager.read(torch.tensor([0, 1]), freshness="exact", min_version=torch.tensor([3, 2]))
    manager.read(torch.tensor([1, 2]), freshness="bounded_stale", min_version=3, max_staleness=2)

    try:
        manager.read(torch.tensor([2]), freshness="exact", min_version=2)
    except RuntimeError as exc:
        assert "freshness" in str(exc)
    else:
        raise AssertionError("exact freshness should reject stale state")
