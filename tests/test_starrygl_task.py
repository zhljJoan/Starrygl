import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

import starrygl as sg


def _batch(targets):
    graph = sg.graph_block_from_coo(
        src=torch.tensor([0]),
        dst=torch.tensor([1]),
        edge_ids=torch.tensor([0]),
        num_nodes=2,
        format="csr",
    )
    return sg.Batch(mode="snapshot", graph=graph, targets=targets)


def test_node_prediction_task_uses_node_master_owner_and_cross_entropy() -> None:
    task = sg.NodePredictionTask()
    output = sg.ModelOutput(
        embeddings=torch.empty(2, 2),
        logits=torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
    )
    batch = _batch({"label": torch.tensor([0, 1])})

    loss = task.compute_loss(output, batch)
    metrics = task.compute_metrics(output, batch)

    assert task.target_owner == "node_master"
    assert task.output_owner == "node_master"
    assert torch.allclose(loss, F.cross_entropy(output.logits, batch.targets["label"]))
    assert torch.equal(metrics["accuracy"], torch.tensor(1.0))


def test_node_prediction_task_supports_mse() -> None:
    task = sg.NodePredictionTask(loss="mse")
    output = sg.ModelOutput(
        embeddings=torch.tensor([[1.0], [3.0]]),
        predictions=torch.tensor([[1.0], [3.0]]),
    )
    batch = _batch({"label": torch.tensor([[2.0], [1.0]])})

    loss = task.compute_loss(output, batch)

    assert torch.allclose(loss, torch.tensor(2.5))


def test_node_prediction_task_expands_duplicate_root_labels_via_root_lids() -> None:
    task = sg.NodePredictionTask()
    output = sg.ModelOutput(
        embeddings=torch.empty(2, 2),
        logits=torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
    )
    batch = _batch(
        {
            "label": torch.tensor([0, 1, 0]),
            "root_lids": torch.tensor([0, 1, 0]),
        }
    )

    loss = task.compute_loss(output, batch)
    metrics = task.compute_metrics(output, batch)
    expanded = output.logits.index_select(0, batch.targets["root_lids"])

    assert torch.allclose(loss, F.cross_entropy(expanded, batch.targets["label"]))
    assert torch.equal(metrics["accuracy"], torch.tensor(1.0))


def test_node_prediction_task_accepts_one_hot_labels() -> None:
    task = sg.NodePredictionTask()
    output = sg.ModelOutput(
        embeddings=torch.empty(2, 2),
        logits=torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
    )
    label = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    batch = _batch({"label": label})

    loss = task.compute_loss(output, batch)
    metrics = task.compute_metrics(output, batch)

    assert torch.allclose(loss, F.cross_entropy(output.logits, label))
    assert torch.equal(metrics["accuracy"], torch.tensor(1.0))


def test_node_prediction_task_reads_task_target_label() -> None:
    task = sg.NodePredictionTask()
    output = sg.ModelOutput(
        embeddings=torch.empty(2, 2),
        logits=torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
    )
    target = sg.TaskTarget(
        target_kind="node",
        target_ids=torch.tensor([0, 1]),
        label=torch.tensor([0, 1]),
    )
    batch = _batch({"task": target})

    loss = task.compute_loss(output, batch)

    assert torch.allclose(loss, F.cross_entropy(output.logits, target.label))


def test_edge_prediction_task_consumes_negative_loss_weight() -> None:
    task = sg.EdgePredictionTask()
    output = sg.ModelOutput(
        embeddings=torch.empty(1, 1),
        aux={
            "pos_score": torch.tensor([2.0]),
            "neg_score": torch.tensor([0.0, 0.0]),
        },
    )
    batch = _batch({"neg_weight": torch.tensor([1.0, 3.0])})

    loss = task.compute_loss(output, batch)
    expected_pos = F.binary_cross_entropy_with_logits(
        torch.tensor([2.0]),
        torch.ones(1),
    )
    expected_neg = F.binary_cross_entropy_with_logits(
        torch.tensor([0.0, 0.0]),
        torch.zeros(2),
        weight=torch.tensor([1.0, 3.0]),
    )
    expected = expected_pos + expected_neg

    assert task.target_owner == "edge_master"
    assert task.output_owner == "edge_master"
    assert torch.allclose(loss, expected)


def test_edge_prediction_task_reads_task_target_negative_weight() -> None:
    task = sg.EdgePredictionTask()
    output = sg.ModelOutput(
        embeddings=torch.empty(1, 1),
        aux={
            "pos_score": torch.tensor([2.0]),
            "neg_score": torch.tensor([0.0, 0.0]),
        },
    )
    target = sg.TaskTarget(
        target_kind="edge",
        target_ids=torch.tensor([0]),
        neg_loss_weight=torch.tensor([2.0, 4.0]),
    )
    batch = _batch({"task": target})

    loss = task.compute_loss(output, batch)
    expected = F.binary_cross_entropy_with_logits(torch.tensor([2.0]), torch.ones(1)) + F.binary_cross_entropy_with_logits(
        torch.tensor([0.0, 0.0]),
        torch.zeros(2),
        weight=target.neg_loss_weight,
    )

    assert torch.allclose(loss, expected)


def test_edge_prediction_task_supports_memshare_softmax_loss() -> None:
    task = sg.EdgePredictionTask(loss="softmax")
    output = sg.ModelOutput(
        aux={
            "pos_score": torch.tensor([2.0, 1.0]),
            "neg_score": torch.tensor([0.5, -1.0]),
        }
    )
    batch = _batch({})

    loss = task.compute_loss(output, batch)
    expected = F.cross_entropy(torch.tensor([[2.0, 0.5], [1.0, -1.0]]), torch.zeros(2, dtype=torch.long))

    assert torch.allclose(loss, expected)


def test_materialize_negative_samples_uses_local_dst_pool_and_weight() -> None:
    target = sg.TaskTarget(
        target_kind="edge",
        target_ids=torch.tensor([0, 1]),
        pos_src=torch.tensor([10, 11]),
        pos_dst=torch.tensor([2, 3]),
        negative_pool=sg.NegativeSamplePool(
            mode="dst",
            local_node_ids=torch.tensor([4, 5]),
            local_loss_weight=2.5,
        ),
    )
    generator = torch.Generator().manual_seed(1)

    out = sg.materialize_negative_samples(target, num_negatives=2, generator=generator)

    assert out.neg_src is None
    assert out.neg_dst is not None
    assert torch.isin(out.neg_dst, torch.tensor([4, 5])).all()
    assert out.neg_loss_weight is not None
    assert torch.equal(out.neg_loss_weight, torch.full((4,), 2.5))


def test_materialize_negative_samples_uses_global_dst_pool_when_local_disabled() -> None:
    target = sg.TaskTarget(
        target_kind="edge",
        target_ids=torch.tensor([0]),
        pos_src=torch.tensor([7]),
        pos_dst=torch.tensor([2]),
        negative_pool=sg.NegativeSamplePool(
            mode="dst",
            local_node_ids=torch.tensor([4]),
            global_node_ids=torch.tensor([8, 9]),
            local_prob=0.0,
            global_prob=1.0,
            global_loss_weight=3.0,
        ),
    )

    out = sg.materialize_negative_samples(target, num_negatives=3, generator=torch.Generator().manual_seed(2))

    assert out.neg_dst is not None
    assert torch.isin(out.neg_dst, torch.tensor([8, 9])).all()
    assert out.neg_loss_weight is not None
    assert torch.equal(out.neg_loss_weight, torch.full((3,), 3.0))


def test_materialize_negative_samples_mixes_local_and_global_weights() -> None:
    target = sg.TaskTarget(
        target_kind="edge",
        target_ids=torch.tensor([0, 1]),
        pos_src=torch.tensor([1, 2]),
        pos_dst=torch.tensor([3, 4]),
        negative_pool=sg.NegativeSamplePool(
            mode="dst",
            local_node_ids=torch.tensor([5]),
            global_node_ids=torch.tensor([9]),
            local_prob=0.5,
            global_prob=0.5,
            local_loss_weight=1.0,
            global_loss_weight=4.0,
        ),
    )

    out = sg.materialize_negative_samples(target, num_negatives=4, generator=torch.Generator().manual_seed(4))

    assert out.neg_dst is not None
    assert out.neg_loss_weight is not None
    assert torch.isin(out.neg_dst, torch.tensor([5, 9])).all()
    assert torch.equal(out.neg_loss_weight[out.neg_dst == 5], torch.ones_like(out.neg_loss_weight[out.neg_dst == 5]))
    assert torch.equal(out.neg_loss_weight[out.neg_dst == 9], torch.full_like(out.neg_loss_weight[out.neg_dst == 9], 4.0))


def test_materialize_negative_samples_weights_by_sampling_branch() -> None:
    target = sg.TaskTarget(
        target_kind="edge",
        target_ids=torch.tensor([0, 1]),
        pos_src=torch.tensor([10, 11]),
        pos_dst=torch.tensor([2, 3]),
        negative_pool=sg.NegativeSamplePool(
            mode="dst",
            local_dst_ids=torch.tensor([5, 6]),
            global_dst_ids=torch.tensor([5, 6, 7, 8]),
            local_prob=0.0,
            global_prob=1.0,
            local_loss_weight=2.0,
            global_loss_weight=5.0,
        ),
    )

    out = sg.materialize_negative_samples(target, num_negatives=20, generator=torch.Generator().manual_seed(3))

    assert out.neg_dst is not None
    assert out.neg_loss_weight is not None
    assert bool(torch.isin(out.neg_dst, torch.tensor([5, 6])).any().item())
    assert torch.equal(out.neg_loss_weight, torch.full_like(out.neg_loss_weight, 5.0))


def test_edge_prediction_task_reports_ap_auc_for_pos_neg_scores() -> None:
    task = sg.EdgePredictionTask()
    output = sg.ModelOutput(
        embeddings=torch.empty(1, 1),
        aux={
            "pos_score": torch.tensor([3.0, 2.0]),
            "neg_score": torch.tensor([1.0, 0.0]),
        },
    )
    batch = _batch({})

    metrics = task.compute_metrics(output, batch)

    assert torch.allclose(metrics["margin"], torch.tensor(2.0))
    assert torch.allclose(metrics["ap"], torch.tensor(1.0))
    assert torch.allclose(metrics["auc"], torch.tensor(1.0))


def test_edge_prediction_task_matches_memshare_sklearn_ap_auc() -> None:
    task = sg.EdgePredictionTask()
    pos = torch.tensor([0.2, 0.7, 0.5])
    neg = torch.tensor([0.6, 0.1, 0.4])
    output = sg.ModelOutput(
        embeddings=torch.empty(1, 1),
        aux={
            "pos_score": pos,
            "neg_score": neg,
        },
    )
    y_pred = torch.cat((pos.view(-1), neg.view(-1))).numpy()
    y_true = torch.cat((torch.ones(pos.numel()), torch.zeros(neg.numel()))).numpy()

    metrics = task.compute_metrics(output, _batch({}))

    assert torch.allclose(metrics["ap"], torch.tensor(average_precision_score(y_true, y_pred), dtype=metrics["ap"].dtype))
    assert torch.allclose(metrics["auc"], torch.tensor(roc_auc_score(y_true, y_pred), dtype=metrics["auc"].dtype))


def test_edge_prediction_torch_rank_metrics_match_sklearn_with_ties() -> None:
    from starrygl.task.prediction import _torch_binary_label_metrics

    scores = torch.tensor([0.2, 0.7, 0.5, 0.6, 0.1, 0.4, 0.4, 0.6])
    labels = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    metrics = _torch_binary_label_metrics(scores=scores, labels=labels)

    assert torch.allclose(metrics["ap"], torch.tensor(average_precision_score(labels.numpy(), scores.numpy()), dtype=metrics["ap"].dtype))
    assert torch.allclose(metrics["auc"], torch.tensor(roc_auc_score(labels.numpy(), scores.numpy()), dtype=metrics["auc"].dtype))


def test_edge_prediction_torch_rank_metrics_match_sklearn_without_ties() -> None:
    from starrygl.task.prediction import _torch_binary_label_metrics

    scores = torch.tensor([0.2, 0.7, 0.5, 0.6, 0.1, 0.3])
    labels = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    metrics = _torch_binary_label_metrics(scores=scores, labels=labels)

    assert torch.allclose(metrics["ap"], torch.tensor(average_precision_score(labels.numpy(), scores.numpy()), dtype=metrics["ap"].dtype))
    assert torch.allclose(metrics["auc"], torch.tensor(roc_auc_score(labels.numpy(), scores.numpy()), dtype=metrics["auc"].dtype))


def test_edge_prediction_task_supports_binary_logits() -> None:
    task = sg.EdgePredictionTask()
    output = sg.ModelOutput(
        embeddings=torch.empty(3),
        logits=torch.tensor([2.0, -2.0, 0.0]),
    )
    batch = _batch(
        {
            "label": torch.tensor([1.0, 0.0, 1.0]),
            "weight": torch.tensor([1.0, 1.0, 2.0]),
        }
    )

    loss = task.compute_loss(output, batch)
    metrics = task.compute_metrics(output, batch)
    expected = (
        F.binary_cross_entropy_with_logits(
            output.logits,
            batch.targets["label"],
            reduction="none",
        )
        * batch.targets["weight"]
    ).mean()

    assert torch.allclose(loss, expected)
    assert torch.allclose(metrics["accuracy"], torch.tensor(1.0))
    assert torch.allclose(metrics["ap"], torch.tensor(1.0))
    assert torch.allclose(metrics["auc"], torch.tensor(1.0))


def test_edge_label_prediction_task_uses_pos_scores_without_negative_sampling() -> None:
    task = sg.EdgeLabelPredictionTask()
    output = sg.ModelOutput(
        embeddings=torch.empty(2, 1),
        aux={"pos_score": torch.tensor([2.0, -2.0])},
    )
    batch = _batch({"label": torch.tensor([1.0, 0.0])})

    loss = task.compute_loss(output, batch)
    metrics = task.compute_metrics(output, batch)

    assert task.target_owner == "edge_master"
    assert task.output_owner == "edge_master"
    assert torch.allclose(loss, F.binary_cross_entropy_with_logits(output.aux["pos_score"], batch.targets["label"]))
    assert torch.allclose(metrics["accuracy"], torch.tensor(1.0))
    assert torch.allclose(metrics["ap"], torch.tensor(1.0))
    assert torch.allclose(metrics["auc"], torch.tensor(1.0))


def test_edge_label_prediction_task_supports_mse() -> None:
    task = sg.EdgeLabelPredictionTask(loss="mse")
    output = sg.ModelOutput(
        embeddings=torch.empty(2, 1),
        aux={"pos_score": torch.tensor([2.0, 4.0])},
    )
    batch = _batch({"label": torch.tensor([1.0, 1.0])})

    loss = task.compute_loss(output, batch)
    metrics = task.compute_metrics(output, batch)

    assert torch.allclose(loss, torch.tensor(5.0))
    assert torch.allclose(metrics["mse"], torch.tensor(5.0))


def test_edge_prediction_root_builder_attaches_dst_negative_roots() -> None:
    builder = sg.EdgePredictionRootBuilder(
        negative_sampler=sg.NegativeSampler(
            ratio=2,
            mode="dst",
            sample_fn=_fixed_dst_negatives,
        )
    )
    batch = builder(
        sg.DatasetBatch(
            values={
                "pos_src": torch.tensor([0, 1]),
                "pos_dst": torch.tensor([2, 3]),
                "pos_ts": torch.tensor([5, 6]),
            }
        )
    )

    assert torch.equal(batch.values["root_nodes"], torch.tensor([0, 1, 2, 3, 7, 8, 9, 10]))
    assert batch.values["root_groups"] == {
        "pos_src": (0, 2),
        "pos_dst": (2, 4),
        "neg_dst": (4, 8),
    }
    assert torch.equal(batch.values["neg_weight"], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.equal(batch.values["root_ts"], torch.tensor([5, 6, 5, 6, 5, 5, 6, 6]))


def test_edge_prediction_root_builder_filters_current_positive_dst() -> None:
    generator = torch.Generator().manual_seed(7)
    builder = sg.EdgePredictionRootBuilder(
        negative_sampler=sg.NegativeSampler(
            ratio=2,
            mode="dst",
            filter_positive=True,
            sample_fn=_colliding_dst_negatives,
        ),
        global_dst_pool=torch.tensor([4, 5]),
        generator=generator,
    )
    batch = builder(
        sg.DatasetBatch(
            values={
                "pos_src": torch.tensor([0, 1]),
                "pos_dst": torch.tensor([2, 3]),
            }
        )
    )

    aligned_pos_dst = torch.tensor([2, 2, 3, 3])
    assert not bool((batch.values["neg_dst"] == aligned_pos_dst).any().item())
    assert torch.equal(batch.values["neg_weight"], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.equal(batch.values["root_nodes"][:4], torch.tensor([0, 1, 2, 3]))


def test_edge_prediction_root_builder_passes_window_split_to_negative_sampler() -> None:
    builder = sg.EdgePredictionRootBuilder(
        negative_sampler=sg.NegativeSampler(
            ratio=1,
            mode="dst",
            sample_fn=_assert_val_split_negatives,
        )
    )

    batch = builder(
        sg.DatasetBatch(
            values={
                "pos_src": torch.tensor([0]),
                "pos_dst": torch.tensor([1]),
            },
            window=sg.WindowContext(split="val", window_id=0),
        )
    )

    assert torch.equal(batch.values["neg_dst"], torch.tensor([2]))


def test_shared_hot_negative_sampler_uses_test_policy_outside_train() -> None:
    request = sg.NegativeSampleRequest(
        src=torch.tensor([0, 1, 2, 3]),
        dst=torch.tensor([1, 2, 3, 4]),
        ratio=8,
        split="test",
        local_dst_pool=torch.tensor([10, 11]),
        global_dst_pool=torch.tensor([20, 21]),
    )
    generator = torch.Generator().manual_seed(7)

    result = sg.SharedHotNegativeSample(beta=1.0, test_policy="rank_local")(
        request,
        generator=generator,
    )

    assert torch.isin(result.neg_dst, request.local_dst_pool).all()


def test_edge_prediction_root_builder_attaches_src_dst_negative_roots() -> None:
    builder = sg.EdgePredictionRootBuilder(
        negative_sampler=sg.NegativeSampler(
            ratio=1,
            mode="src_dst",
            sample_fn=_fixed_src_dst_negatives,
        )
    )
    batch = builder(
        sg.DatasetBatch(
            values={
                "pos_src": torch.tensor([0, 1]),
                "pos_dst": torch.tensor([2, 3]),
            }
        )
    )

    assert torch.equal(batch.values["root_nodes"], torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]))
    assert batch.values["root_groups"] == {
        "pos_src": (0, 2),
        "pos_dst": (2, 4),
        "neg_src": (4, 6),
        "neg_dst": (6, 8),
    }
    assert torch.equal(batch.values["neg_src"], torch.tensor([4, 5]))
    assert torch.equal(batch.values["neg_dst"], torch.tensor([6, 7]))


def _fixed_dst_negatives(req, **kwargs):
    del kwargs
    assert req.mode == "dst"
    assert req.ratio == 2
    return sg.NegativeSampleResult(
        neg_dst=torch.tensor([7, 8, 9, 10]),
        neg_weight=torch.tensor([1.0, 2.0, 3.0, 4.0]),
    )


def _colliding_dst_negatives(req, **kwargs):
    del kwargs
    assert req.mode == "dst"
    assert req.ratio == 2
    return sg.NegativeSampleResult(
        neg_dst=torch.tensor([2, 4, 3, 5]),
        neg_weight=torch.tensor([1.0, 2.0, 3.0, 4.0]),
    )


def _assert_val_split_negatives(req, **kwargs):
    del kwargs
    assert req.split == "val"
    return sg.NegativeSampleResult(
        neg_dst=torch.tensor([2]),
        neg_weight=torch.ones(1),
    )


def _fixed_src_dst_negatives(req, **kwargs):
    del kwargs
    assert req.mode == "src_dst"
    return sg.NegativeSampleResult(
        neg_src=torch.tensor([4, 5]),
        neg_dst=torch.tensor([6, 7]),
        neg_weight=torch.ones(2),
    )
