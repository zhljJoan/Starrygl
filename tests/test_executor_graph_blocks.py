import torch

from starrygl.executor.runtime.graph_blocks import (
    event_rows_to_graph_block,
    normalize_mfg_blocks,
    root_nodes_to_graph_block,
    sampled_edge_ids,
    sampled_feature_graph,
    snapshot_row_to_graph_block,
)
from starrygl.view import GraphBlock


def test_root_nodes_to_graph_block_deduplicates_and_keeps_latest_ts() -> None:
    block = root_nodes_to_graph_block(
        torch.tensor([3, 1, 3, 2]),
        torch.tensor([0.1, 0.2, 0.9, 0.4]),
    )

    assert torch.equal(block.src_nodes, torch.tensor([1, 2, 3]))
    assert torch.equal(block.dst_nodes, torch.tensor([1, 2, 3]))
    assert torch.allclose(block.srcdata["ts"], torch.tensor([0.2, 0.4, 0.9]))
    assert block.exec_mode == "LOCAL_EVENT"


def test_event_rows_to_graph_block_adds_extra_nodes_and_event_ts() -> None:
    view = {
        "src": torch.tensor([0, 1, 2]),
        "dst": torch.tensor([1, 2, 3]),
        "edge_ids": torch.tensor([10, 11, 12]),
        "ts": torch.tensor([1.0, 2.0, 3.0]),
    }

    block = event_rows_to_graph_block(view, torch.tensor([1, 2]), extra_nodes=torch.tensor([5]))

    assert torch.equal(block.src_nodes, torch.tensor([1, 2, 3, 5]))
    assert torch.equal(block.edge_ids, torch.tensor([11, 12]))
    assert torch.equal(block.row, torch.tensor([0, 1]))
    assert torch.equal(block.col, torch.tensor([1, 2]))
    assert torch.allclose(block.edata["ts"], torch.tensor([2.0, 3.0]))


def test_snapshot_row_to_graph_block_attaches_cache_and_reverse_buffers() -> None:
    row = {
        "src_nodes": torch.tensor([0, 1, 2]),
        "dst_nodes": torch.tensor([0, 1]),
        "edge_ids": torch.tensor([20, 21]),
        "indptr": torch.tensor([0, 1, 2]),
        "indices": torch.tensor([1, 2]),
        "ts": torch.tensor([4.0, 5.0]),
        "src_feature_row": torch.tensor([10, 11, 12]),
        "dst_feature_row": torch.tensor([10, 11]),
        "route": {"send_sizes": [0, 1]},
    }

    block = snapshot_row_to_graph_block(row, precompute_edge_rows=True)

    assert block.format == "csc"
    assert block.exec_mode == "DISTRIBUTED_FULL"
    assert torch.equal(block.row, torch.tensor([1, 2]))
    assert torch.equal(block.col, torch.tensor([0, 1]))
    assert torch.equal(block.cache["src_state_rows"], torch.tensor([10, 11, 12]))
    assert torch.equal(block.cache["dst_state_rows"], torch.tensor([10, 11]))
    assert torch.equal(block.cache["reverse_row"], torch.tensor([0]))
    assert torch.equal(block.cache["reverse_col"], torch.tensor([1]))


def test_normalize_mfg_blocks_orders_chain_and_drops_trailing_empty() -> None:
    first = GraphBlock(
        src_nodes=torch.tensor([0, 1, 2]),
        dst_nodes=torch.tensor([1, 2]),
        edge_ids=torch.tensor([0, 1]),
        format="csc",
    )
    second = GraphBlock(
        src_nodes=torch.tensor([1, 2]),
        dst_nodes=torch.tensor([2]),
        edge_ids=torch.tensor([2]),
        format="csc",
    )
    empty_tail = GraphBlock(
        src_nodes=torch.tensor([], dtype=torch.long),
        dst_nodes=torch.tensor([], dtype=torch.long),
        edge_ids=torch.tensor([], dtype=torch.long),
        format="csc",
    )

    assert normalize_mfg_blocks((second, first)) == (first, second)
    assert normalize_mfg_blocks((first, second, empty_tail)) == (first, second)


def test_sampled_feature_graph_uses_all_mfg_source_nodes_and_unique_edges() -> None:
    first = GraphBlock(
        src_nodes=torch.tensor([0, 1, 2]),
        dst_nodes=torch.tensor([1, 2]),
        edge_ids=torch.tensor([3, 1]),
        format="csc",
    )
    second = GraphBlock(
        src_nodes=torch.tensor([1, 2, 4]),
        dst_nodes=torch.tensor([2, 4]),
        edge_ids=torch.tensor([3, 2]),
        format="csc",
    )

    feature_graph = sampled_feature_graph((first, second))

    assert torch.equal(feature_graph.src_nodes, torch.tensor([0, 1, 2, 4]))
    assert feature_graph.exec_mode == "LOCAL_SAMPLE_FEATURE_TABLE"
    assert torch.equal(sampled_edge_ids((first, second)), torch.tensor([1, 2, 3]))
