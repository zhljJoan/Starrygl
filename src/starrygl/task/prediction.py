from __future__ import annotations

import os
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor
from sklearn.metrics import average_precision_score, roc_auc_score

from starrygl.batch import Batch
from starrygl.model import ModelOutput

from .base import StarryTask
from .target import TaskTarget


class NodePredictionTask(StarryTask):
    target_owner = "node_master"
    output_owner = "node_master"
    name = "node_prediction"

    def __init__(self, *, loss: str = "cross_entropy") -> None:
        self.loss = loss

    def compute_loss(self, output: ModelOutput, batch: Batch) -> Tensor:
        label = _label(batch)
        if self.loss == "mse":
            pred = _required(output.predictions if output.predictions is not None else output.logits, "predictions")
            pred, label = _select_node_supervision(pred, label, batch)
            if int(pred.shape[0]) == 0:
                return pred.sum() * 0.0
            return F.mse_loss(pred, label)
        logits = _required(output.logits, "logits")
        logits, label = _select_node_supervision(logits, label, batch)
        if int(logits.shape[0]) == 0:
            return logits.sum() * 0.0
        target = label.argmax(dim=-1) if label.dim() == logits.dim() else label.long()
        return F.cross_entropy(logits, target)

    def compute_metrics(self, output: ModelOutput, batch: Batch) -> Mapping[str, Tensor]:
        label = _label(batch)
        if self.loss == "mse":
            pred = _required(output.predictions if output.predictions is not None else output.logits, "predictions")
            pred, label = _select_node_supervision(pred, label, batch)
            if int(pred.shape[0]) == 0:
                return {}
            return {"mse": F.mse_loss(pred, label)}
        logits = _required(output.logits, "logits")
        logits, label = _select_node_supervision(logits, label, batch)
        if int(logits.shape[0]) == 0:
            return {}
        pred = logits.argmax(dim=-1)
        truth = label.argmax(dim=-1) if label.dim() == logits.dim() else label.long()
        correct = (pred == truth).float().sum()
        count = torch.tensor(float(int(truth.numel())), dtype=correct.dtype, device=correct.device)
        score = correct / count.clamp_min(1.0)
        return {"accuracy": score, "f1_micro": score, "num_examples": count}


class EdgePredictionTask(StarryTask):
    target_owner = "edge_master"
    output_owner = "edge_master"
    name = "edge_prediction"

    def __init__(self, *, loss: str = "bce") -> None:
        self.loss = str(loss)

    def compute_loss(self, output: ModelOutput, batch: Batch) -> Tensor:
        if "precomputed_loss" in output.aux:
            return output.aux["precomputed_loss"]
        if "pos_score" in output.aux and "neg_score" in output.aux:
            pos = output.aux["pos_score"]
            neg = output.aux["neg_score"]
            if self.loss in {"softmax", "cross_entropy", "ranking"}:
                logits = _ranking_logits(pos, neg)
                return F.cross_entropy(logits, torch.zeros(int(logits.shape[0]), dtype=torch.long, device=logits.device))
            pos_loss = F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos))
            neg_loss = F.binary_cross_entropy_with_logits(
                neg,
                torch.zeros_like(neg),
                weight=_neg_weight(batch, neg),
            )
            return pos_loss + neg_loss
        logits = _required(output.logits, "logits")
        label = _label(batch).to(dtype=logits.dtype, device=logits.device)
        weight = _maybe_tensor(batch, "weight", device=logits.device)
        loss = F.binary_cross_entropy_with_logits(logits, label, reduction="none")
        return (loss * weight).mean() if weight is not None else loss.mean()

    def compute_metrics(self, output: ModelOutput, batch: Batch) -> Mapping[str, Tensor]:
        if "precomputed_metrics" in output.aux:
            return output.aux["precomputed_metrics"]
        if "pos_score" in output.aux and "neg_score" in output.aux:
            pos = output.aux["pos_score"]
            neg = output.aux["neg_score"]
            metrics = _binary_rank_metrics(pos, neg)
            metrics["margin"] = pos.mean() - neg.mean()
            return metrics
        logits = _required(output.logits, "logits")
        label = _label(batch).to(dtype=logits.dtype, device=logits.device)
        pred = (torch.sigmoid(logits) >= 0.5).to(dtype=label.dtype)
        metrics = _binary_label_metrics(logits, label)
        metrics["accuracy"] = (pred == label).float().mean()
        return metrics


class EdgeLabelPredictionTask(EdgePredictionTask):
    name = "edge_label_prediction"

    def __init__(self, *, loss: str = "bce") -> None:
        self.loss = loss

    def compute_loss(self, output: ModelOutput, batch: Batch) -> Tensor:
        score = output.aux.get("pos_score", output.logits)
        score = _required(score, "pos_score")
        label = _label(batch).to(dtype=score.dtype, device=score.device)
        if self.loss == "mse":
            return F.mse_loss(score, label)
        return F.binary_cross_entropy_with_logits(score, label)

    def compute_metrics(self, output: ModelOutput, batch: Batch) -> Mapping[str, Tensor]:
        score = output.aux.get("pos_score", output.logits)
        score = _required(score, "pos_score")
        label = _label(batch).to(dtype=score.dtype, device=score.device)
        if self.loss == "mse":
            return {"mse": F.mse_loss(score, label)}
        pred = (torch.sigmoid(score) >= 0.5).to(dtype=label.dtype)
        metrics = _binary_label_metrics(score, label)
        metrics["accuracy"] = (pred == label).float().mean()
        return metrics


def _task_target(batch: Batch) -> TaskTarget | None:
    value = batch.targets.get("task") if isinstance(batch.targets, Mapping) else None
    return value if isinstance(value, TaskTarget) else None


def _label(batch: Batch) -> Tensor:
    target = _task_target(batch)
    if target is not None and target.label is not None:
        return target.label
    return batch.targets["label"]


def _neg_weight(batch: Batch, neg: Tensor) -> Tensor | None:
    target = _task_target(batch)
    if target is not None and target.neg_loss_weight is not None:
        return target.neg_loss_weight.to(device=neg.device, dtype=neg.dtype)
    weight = batch.targets.get("neg_weight") if isinstance(batch.targets, Mapping) else None
    return None if weight is None else weight.to(device=neg.device, dtype=neg.dtype)


def _maybe_tensor(batch: Batch, key: str, *, device: torch.device) -> Tensor | None:
    value = batch.targets.get(key) if isinstance(batch.targets, Mapping) else None
    return None if value is None else value.to(device=device)


def _select_roots(value: Tensor, batch: Batch) -> Tensor:
    target = _task_target(batch)
    if target is not None and target.target_route is not None and target.target_route.target_rows is not None:
        return value.index_select(0, target.target_route.target_rows.to(device=value.device).long())
    root_lids = batch.targets.get("root_lids") if isinstance(batch.targets, Mapping) else None
    if root_lids is None:
        return value
    return value.index_select(0, root_lids.to(device=value.device).long())


def _select_node_supervision(value: Tensor, label: Tensor, batch: Batch) -> tuple[Tensor, Tensor]:
    target = _task_target(batch)
    rows = None
    if target is not None and target.target_route is not None:
        rows = target.target_route.target_rows
    if rows is None and isinstance(batch.targets, Mapping):
        rows = batch.targets.get("root_lids")
    if rows is None:
        return value, label
    rows = rows.to(device=value.device).long()
    valid = (rows >= 0) & (rows < int(value.shape[0]))
    if not bool(torch.all(valid).item()):
        keep = valid.nonzero(as_tuple=True)[0]
        rows = rows.index_select(0, keep)
        label = label.index_select(0, keep.to(device=label.device))
    return value.index_select(0, rows), label


def _required(value: Tensor | None, name: str) -> Tensor:
    if value is None:
        raise KeyError(name)
    return value


def _binary_rank_metrics(pos: Tensor, neg: Tensor) -> dict[str, Tensor]:
    scores = torch.cat((pos, neg), dim=0)
    labels = torch.cat((torch.ones_like(pos), torch.zeros_like(neg)), dim=0)
    return _binary_label_metrics(scores, labels)


def _ranking_logits(pos: Tensor, neg: Tensor) -> Tensor:
    pos = pos.reshape(-1)
    neg = neg.reshape(-1)
    if int(pos.numel()) == 0:
        return pos.new_empty((0, 1 + int(neg.numel())))
    neg_samples = max(1, int(neg.numel()) // int(pos.numel()))
    neg = neg[: int(pos.numel()) * neg_samples].reshape(neg_samples, int(pos.numel())).transpose(0, 1)
    return torch.cat((pos.reshape(-1, 1), neg), dim=1)


def _binary_label_metrics(scores: Tensor, labels: Tensor) -> dict[str, Tensor]:
    labels = (labels > 0.5).to(dtype=torch.float32, device=scores.device)
    scores = scores.to(dtype=torch.float32)
    if _use_torch_rank_metrics(scores):
        return _torch_binary_label_metrics(scores=scores, labels=labels)
    ap, auc = _memshare_ap_auc(scores=scores, labels=labels)
    return {
        "ap": scores.new_tensor(ap),
        "auc": scores.new_tensor(auc),
    }


def _use_torch_rank_metrics(scores: Tensor) -> bool:
    if os.environ.get("STARRYGL_CPU_AP_AUC", "").strip().lower() in {"1", "true", "yes"}:
        return False
    count = int(scores.numel())
    minimum = int(os.environ.get("STARRYGL_TORCH_AP_AUC_MIN", "100000"))
    maximum = int(os.environ.get("STARRYGL_TORCH_AP_AUC_MAX", "20000000"))
    return bool(scores.is_cuda and count >= minimum and (maximum <= 0 or count <= maximum))


def _torch_binary_label_metrics(*, scores: Tensor, labels: Tensor) -> dict[str, Tensor]:
    labels = labels.reshape(-1).to(device=scores.device, dtype=torch.float32)
    scores = scores.reshape(-1).to(device=labels.device, dtype=torch.float32)
    pos = labels.sum()
    total = scores.new_tensor(int(scores.numel()), dtype=torch.float32)
    neg = total - pos
    if bool((pos <= 0).item() or (neg <= 0).item()):
        nan = scores.new_tensor(float("nan"))
        return {"ap": nan, "auc": nan}
    desc = torch.argsort(scores, descending=True)
    scores_desc = scores.index_select(0, desc)
    truth_desc = labels.index_select(0, desc)
    counts_desc = torch.unique_consecutive(scores_desc, return_counts=True)[1].long()
    group_end_desc = torch.cumsum(counts_desc, dim=0) - 1
    tps = torch.cumsum(truth_desc, dim=0).index_select(0, group_end_desc)
    total_seen = (group_end_desc + 1).to(dtype=torch.float32)
    precision = tps / total_seen
    recall = tps / pos
    recall_prev = torch.cat((recall.new_zeros((1,)), recall[:-1]), dim=0)
    ap = ((recall - recall_prev) * precision).sum()

    asc = torch.argsort(scores, descending=False)
    scores_asc = scores.index_select(0, asc)
    truth_asc = labels.index_select(0, asc)
    counts_asc = torch.unique_consecutive(scores_asc, return_counts=True)[1].long()
    group_end_asc = torch.cumsum(counts_asc, dim=0)
    group_start_asc = group_end_asc - counts_asc + 1
    avg_rank = (group_start_asc.to(dtype=torch.float32) + group_end_asc.to(dtype=torch.float32)) * 0.5
    group_pos = torch.cumsum(truth_asc, dim=0).index_select(0, group_end_asc - 1)
    group_pos_prev = torch.cat((group_pos.new_zeros((1,)), group_pos[:-1]), dim=0)
    pos_rank_sum = ((group_pos - group_pos_prev) * avg_rank).sum()
    auc = (pos_rank_sum - pos * (pos + 1.0) * 0.5) / (pos * neg)
    return {"ap": ap, "auc": auc}


def _memshare_ap_auc(*, scores: Tensor, labels: Tensor) -> tuple[float, float]:
    y_score = scores.detach().cpu().numpy()
    y_true = labels.detach().cpu().numpy()
    return float(average_precision_score(y_true, y_score)), float(roc_auc_score(y_true, y_score))


__all__ = ["EdgeLabelPredictionTask", "EdgePredictionTask", "NodePredictionTask"]
