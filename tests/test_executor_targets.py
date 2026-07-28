import torch

from starrygl.executor.runtime.targets import (
    edge_sampling_root_target,
    event_runtime_target,
    node_sampling_root_target,
    snapshot_edge_target,
    snapshot_negative_dst_pool,
    snapshot_node_target,
    with_negative_samples,
)
from starrygl.task import NegativeSamplePool, TargetRoute


def test_event_runtime_target_keeps_optional_supervision_fields() -> None:
    runtime = event_runtime_target(
        window_id=3,
        edge_ids=torch.tensor([10, 11]),
        sampled_edge_ids=torch.tensor([10, 11, 12]),
        src=torch.tensor([0, 1]),
        dst=torch.tensor([1, 2]),
        sampled_target_overlap=2,
        neg_dst=torch.tensor([3, 4]),
        ts=torch.tensor([0.5, 1.5]),
        state_write_mask=torch.tensor([1, 2], dtype=torch.uint8),
    )

    assert runtime["event_window_id"].item() == 3
    assert torch.equal(runtime["sampled_target_edge_overlap"], torch.tensor(2))
    assert torch.equal(runtime["neg_dst"], torch.tensor([3, 4]))
    assert torch.equal(runtime["state_write_mask"], torch.tensor([1, 2], dtype=torch.uint8))


def test_snapshot_node_target_uses_node_master_route_rows() -> None:
    target = snapshot_node_target(
        target_ids=torch.tensor([2, 5]),
        target_ts=torch.tensor([7.0, 7.0]),
        target_owner=torch.tensor([0, 0]),
        label=torch.tensor([1, 0]),
        negative_pool=NegativeSamplePool(mode="dst", local_node_ids=torch.tensor([2, 5])),
        target_rows=torch.tensor([0, 1]),
    )

    assert target.target_kind == "node"
    assert torch.equal(target.node_ids, torch.tensor([2, 5]))
    assert target.target_route is not None
    assert torch.equal(target.target_route.target_rows, torch.tensor([0, 1]))


def test_snapshot_edge_target_materializes_negatives_and_preserves_route() -> None:
    generator = torch.Generator().manual_seed(1)
    route = TargetRoute(pos_src_rows=torch.tensor([0, 1]), pos_dst_rows=torch.tensor([1, 2]))
    target = snapshot_edge_target(
        target_ids=torch.tensor([20, 21]),
        target_ts=torch.tensor([1.0, 2.0]),
        target_owner=torch.tensor([0, 0]),
        label=torch.tensor([1.0, 1.0]),
        pos_src=torch.tensor([0, 1]),
        pos_dst=torch.tensor([1, 2]),
        negative_pool=NegativeSamplePool(mode="dst", local_dst_ids=torch.tensor([3, 4, 5])),
        num_negatives=2,
        generator=generator,
        target_route=route,
    )

    assert target.target_kind == "edge"
    assert target.neg_src is None
    assert target.neg_dst is not None
    assert target.neg_dst.shape == (4,)
    assert target.negative_pool is None
    assert target.target_route is route


def test_snapshot_negative_dst_pool_normalizes_train_mix() -> None:
    pool = snapshot_negative_dst_pool(
        local_dst_ids=torch.tensor([1, 2]),
        global_dst_ids=torch.tensor([3, 4]),
        split="train",
        options={"negative_local_prob": 2.0, "negative_global_prob": 1.0},
    )

    assert pool.mode == "dst"
    assert abs(pool.local_prob - (2.0 / 3.0)) < 1e-6
    assert abs(pool.global_prob - (1.0 / 3.0)) < 1e-6


def test_sampling_root_targets_feed_negative_materialization() -> None:
    root = edge_sampling_root_target(
        target_ids=torch.tensor([7, 8]),
        target_ts=torch.tensor([1.0, 2.0]),
        pos_src=torch.tensor([0, 1]),
        pos_dst=torch.tensor([1, 2]),
        negative_pool=NegativeSamplePool(mode="dst", local_dst_ids=torch.tensor([3, 4])),
    )

    sampled = with_negative_samples(
        root,
        num_negatives=1,
        generator=torch.Generator().manual_seed(0),
    )

    assert sampled.target_kind == "edge"
    assert sampled.neg_dst is not None
    assert sampled.neg_dst.shape == (2,)
    assert sampled.negative_pool is root.negative_pool


def test_node_sampling_root_target_preserves_positive_context() -> None:
    root = node_sampling_root_target(
        target_ids=torch.tensor([2]),
        target_ts=torch.tensor([5.0]),
        label=torch.tensor([1]),
        pos_src=torch.tensor([0, 1]),
        pos_dst=torch.tensor([1, 2]),
        edge_ids=torch.tensor([10, 11]),
    )

    assert root.target_kind == "node"
    assert torch.equal(root.node_ids, torch.tensor([2]))
    assert torch.equal(root.pos_src, torch.tensor([0, 1]))
    assert torch.equal(root.edge_ids, torch.tensor([10, 11]))
