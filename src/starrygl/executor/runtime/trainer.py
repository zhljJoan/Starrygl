from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
from torch import nn

from starrygl.model import APANModel, DCRNNModel, EvolveGCNModel, JODIEModel, MPNNLSTMModel, ModelOutput, StarryModel, TGATModel, TGCNModel, TGNModel
from starrygl.plan import ExecutionPlan
from starrygl.prepare import PrepareConfig, PreparedViews, load_graph_data, prepare_graph_data
from starrygl.executor.runtime.batches import BatchMode, iter_batches
from starrygl.executor.runtime.comm import CommScheduler
from starrygl.executor.runtime.state_access import _hydrate_state
from starrygl.executor.runtime.loop import EpochResult, evaluate as evaluate_epoch, fit_epoch
from starrygl.executor.runtime.model_exec import encode_model
from starrygl.executor.runtime.snapshot import SnapshotPolicy
from starrygl.executor.runtime.snapshot_chain import fit_prepacked_snapshot_epoch
from starrygl.spec import ExecutionOverride, StarrySpec
from starrygl.store import StoreBundle, build_label_shards, build_static_feature_shards, load_starrygl_store, write_prepare_artifacts
from starrygl.task import EdgeLabelPredictionTask, EdgePredictionTask, NodePredictionTask, StarryTask


def run_preprocess_pipeline(**_: Any) -> None:
    raise RuntimeError("legacy preprocess pipeline is not available in the open StarryGL runtime")


@dataclass
class Trainer:
    """Compiled StarryGL declaration.

    This is intentionally a thin facade for now. Runtime train/eval behavior
    will be attached after task-to-batch and epoch execution are unified.
    """

    graph: Mapping[str, Any]
    model_config: Mapping[str, Any]
    model: Any
    task: Mapping[str, Any]
    spec: StarrySpec
    plan: ExecutionPlan
    artifact_root: str | Path | None = None
    override: ExecutionOverride | None = None
    train_config: Mapping[str, Any] = field(default_factory=dict)
    runtime_config: Mapping[str, Any] = field(default_factory=dict)
    preprocess_config: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def prepare(
        self,
        *,
        graph: Any | None = None,
        world_size: int | None = None,
        chunks_per_rank: int | None = None,
        node_master: Any | None = None,
        edge_master: Any | None = None,
        hot_node_ids: Any | None = None,
        save: bool = False,
        artifact_root: str | Path | None = None,
        include_static_one_hop: bool | None = None,
    ) -> PreparedViews:
        """Prepare graph views through the target StarryGL prepare path."""

        data = self._prepare_source(graph)
        if node_master is None:
            node_master = self._config_tensor("node_master_source")
        if edge_master is None:
            edge_master = self._config_tensor("edge_master_source")
        if hot_node_ids is None:
            hot_node_ids = self._config_tensor("hot_node_ids_source")
        cfg = PrepareConfig(
            world_size=int(world_size if world_size is not None else self._config_int("world_size", 1)),
            chunks_per_rank=int(
                chunks_per_rank if chunks_per_rank is not None else self._config_int("chunks_per_rank", 1)
            ),
            time_split=self._config_str("time_split", "equal_edges"),
            target_batch_size=self._config_optional_int("target_batch_size"),
            partition_backend=_prepare_partition_backend(
                self._config_str("partition_backend", self._config_str("partition_algorithm", "speed_partition"))
            ),
            speed_partition_beta=self._config_float(
                "speed_partition_beta",
                self._config_float("speed_beta", 0.1),
            ),
            speed_partition_topk_ratio=self._config_float(
                "speed_partition_topk_ratio",
                self._config_float("hot_ratio", 0.01),
            ),
            speed_partition_topk_type=self._config_str(
                "speed_partition_topk_type",
                self._config_str("speed_topk_type", "degree"),
            ),
            temporal_csr_bidirectional=self._config_bool("temporal_csr_bidirectional", False),
            temporal_csr_shared=self._config_bool("temporal_csr_shared", False),
            split_ratios=self._config_split_ratios(),
            include_state_write_routes=self._config_bool("include_state_write_routes", True),
            include_event_view=self._config_bool("include_event_view", True),
            include_temporal_csr=self._config_bool("include_temporal_csr", True),
            include_snapshot_csc=self._config_bool("include_snapshot_csc", True),
            profile_prepare=self._config_bool("profile_prepare", False),
        )
        graph_data = _with_config_random_features(load_graph_data(data))
        prepared = prepare_graph_data(
            graph_data,
            config=cfg,
            node_master=node_master,
            edge_master=edge_master,
            hot_node_ids=hot_node_ids,
        )
        if save:
            root = artifact_root if artifact_root is not None else self.artifact_root
            if root is None:
                raise ValueError("Trainer.prepare(save=True) requires artifact_root")
            feature_shards = build_static_feature_shards(
                prepared=prepared,
                node_feat=graph_data.node_feat,
                edge_feat=graph_data.edge_feat,
                include_static_one_hop=(
                    self._include_static_one_hop_default(include_snapshot_csc=cfg.include_snapshot_csc)
                    if include_static_one_hop is None
                    else bool(include_static_one_hop)
                ),
            )
            label_shards = build_label_shards(
                prepared=prepared,
                node_label=graph_data.node_label,
                node_label_nodes=graph_data.node_label_nodes,
                node_label_ts=graph_data.node_label_ts,
                node_label_split=graph_data.node_label_split,
                edge_label=graph_data.edge_label,
                node_label_source=graph_data.meta.get("node_label_source"),
            )
            write_prepare_artifacts(
                root,
                prepared=prepared,
                feature_shards=feature_shards,
                label_shards=label_shards,
            )
        return prepared

    def prepare_artifacts(
        self,
        *,
        artifact_root: str | Path | None = None,
        world_size: int = 1,
        force: bool = False,
    ) -> Path:
        root = Path(artifact_root if artifact_root is not None else self.artifact_root or "artifacts").resolve()
        if not bool(force) and self._artifacts_ready(root, world_size=int(world_size)):
            return root
        root.mkdir(parents=True, exist_ok=True)
        if self._prepare_artifact_mode() == "snapshot":
            self._prepare_snapshot_artifacts(root=root, world_size=int(world_size))
        else:
            self._prepare_event_artifacts(root=root, world_size=int(world_size))
        return root

    def _artifacts_ready(self, root: str | Path, *, world_size: int = 1) -> bool:
        path = Path(root)
        if not (path / "graph.pt").exists():
            return False
        if not (path / "dist.pt").exists():
            return False
        for rank in range(int(world_size)):
            if not (path / f"rank_{rank:03d}.pt").exists():
                return False
            if not (path / f"feature_{rank:03d}.pt").exists():
                return False
        if bool(self.preprocess_config.get("build_partition_data", True)):
            for rank in range(int(world_size)):
                if not (path / f"partition_data_{rank:03d}.pt").exists():
                    return False
        return True

    def _prepare_artifact_mode(self) -> str:
        graph_mode = str(self.graph.get("mode", "")).strip().lower()
        if self.spec.temporal == "snapshot" or graph_mode == "dtdg":
            return "snapshot"
        return "event"

    def _prepare_event_artifacts(self, *, root: Path, world_size: int) -> None:
        signature = self._prepare_signature(world_size=int(world_size))
        run_preprocess_pipeline(
            data=str(self.graph.get("source", self.graph.get("path", self.graph.get("data", "")))),
            out_dir=root,
            mode="event",
            algorithm=str(self.preprocess_config.get("partition_algorithm", self.preprocess_config.get("algorithm", "speed_partition"))),
            chunks_per_rank=int(self.preprocess_config.get("chunks_per_rank", 1)),
            batch_size=int(self.preprocess_config.get("batch_size", self.runtime_config.get("batch_size", 1000))),
            random_node_feat_dim=self.graph.get("random_node_feat_dim"),
            preserve_replica_history=_preserve_replica_history(self.runtime_config),
        )
        self._write_prepare_meta(root, signature=signature, extra={})

    def _prepare_snapshot_artifacts(self, *, root: Path, world_size: int) -> None:
        source = _normalize_snapshot_prepare_source(dict(self._prepare_source(None)))
        source.update({k: v for k, v in self.preprocess_config.items() if k not in source})
        source["event_snapshot_lags"] = int(self.preprocess_config.get("lags", source.get("lags", 2) or 2))
        source["lags"] = int(source["event_snapshot_lags"])
        source.setdefault("node_feat_source", "snapshot_degree")
        source.setdefault("node_label_source", "snapshot_next_in_degree")
        load_source = dict(source)
        requested_node_feat_source = str(source.get("node_feat_source", "")).strip().lower()
        requested_node_label_source = str(source.get("node_label_source", "")).strip().lower()
        if requested_node_feat_source in {"snapshot_degree", "snapshot_log_degree"}:
            load_source.pop("node_feat_source", None)
            load_source.pop("node_label_source", None)
        graph_data = load_graph_data(load_source)
        time_ptr_2 = graph_data.time_ptr_2 if "time_ptr_2" in source else None
        if time_ptr_2 is None:
            time_ptr_2 = _event_snapshot_time_ptr_2(
                edge_count=int(graph_data.src.numel()),
                bins=max(1, int(math.ceil(int(graph_data.src.numel()) / max(1, int(source.get("event_snapshot_lags", 2)))))),
            )
        node_feat = graph_data.node_feat
        node_label = graph_data.node_label
        if node_feat is None and requested_node_feat_source in {"snapshot_degree", "snapshot_log_degree"}:
            degree = _snapshot_degree_features(
                src=graph_data.src,
                dst=graph_data.dst,
                weight=None if graph_data.edge_label is None else graph_data.edge_label.reshape(-1),
                ptr=time_ptr_2,
                num_nodes=int(graph_data.num_nodes),
            )
            node_feat = torch.log1p(degree) if requested_node_feat_source == "snapshot_log_degree" else degree
            if node_label is None:
                next_in = torch.zeros((int(degree.shape[0]), int(graph_data.num_nodes), 1), dtype=degree.dtype)
                if int(degree.shape[0]) > 1:
                    next_in[:-1] = degree[1:, :, :1]
                node_label = torch.log1p(next_in) if "log" in requested_node_label_source else next_in
        snapshot_ptr = _snapshot_ptr_from_time_ptr_2(time_ptr_2)
        graph_out: dict[str, Any] = {
            "num_nodes": int(graph_data.num_nodes),
            "src": graph_data.src.cpu().contiguous(),
            "dst": graph_data.dst.cpu().contiguous(),
            "ts": graph_data.ts.cpu().contiguous(),
            "edge_ids": graph_data.edge_ids.cpu().contiguous(),
            "split": _split_from_time_ptr_2(int(graph_data.src.numel()), time_ptr_2),
            "snapshot_ptr": snapshot_ptr.cpu().contiguous(),
            "time_ptr_2": time_ptr_2.cpu().contiguous(),
            "node_feat_source": str(source.get("node_feat_source", "snapshot_degree")),
            "node_label_source": str(source.get("node_label_source", "snapshot_next_in_degree")),
        }
        if node_feat is not None:
            graph_out["node_feat"] = node_feat.cpu().contiguous()
            graph_out["node_feat_time_varying"] = node_feat.dim() >= 3
        if node_label is not None:
            graph_out["node_label"] = node_label.cpu().contiguous()
            graph_out["node_label_time_varying"] = node_label.dim() >= 3
        if graph_data.edge_feat is not None:
            graph_out["edge_feat"] = graph_data.edge_feat.cpu().contiguous()
        if graph_data.edge_label is not None:
            graph_out["edge_label"] = graph_data.edge_label.cpu().contiguous()
        torch.save(graph_out, root / "graph.pt")
        node_master = torch.arange(int(graph_data.num_nodes), dtype=torch.long) % max(1, int(world_size))
        edge_master = torch.arange(int(graph_data.src.numel()), dtype=torch.long) % max(1, int(world_size))
        dist_payload = {
            "world_size": int(world_size),
            "node_master": node_master,
            "node_to_chunk": node_master.clone(),
            "edge_master": edge_master,
            "hot_node_ids": _hot_node_ids(int(graph_data.num_nodes), self.preprocess_config),
        }
        torch.save(dist_payload, root / "dist.pt")
        for rank in range(int(world_size)):
            local_nodes = (node_master == int(rank)).nonzero(as_tuple=True)[0].long()
            local_edges = (edge_master == int(rank)).nonzero(as_tuple=True)[0].long()
            torch.save({"rank": int(rank), "local_node_ids": local_nodes, "local_edge_ids": local_edges}, root / f"rank_{rank:03d}.pt")
            torch.save({}, root / f"feature_{rank:03d}.pt")
            if bool(self.preprocess_config.get("build_partition_data", True)):
                torch.save({}, root / f"partition_data_{rank:03d}.pt")
        self._write_prepare_meta(
            root,
            signature=self._prepare_signature(world_size=int(world_size)),
            extra={"native_snapshot_artifacts": True, "world_size": int(world_size)},
        )

    def _prepare_signature(self, *, world_size: int) -> dict[str, Any]:
        return {
            "version": 1,
            "world_size": int(world_size),
            "batch_size": int(self.preprocess_config.get("batch_size", self.runtime_config.get("batch_size", 1000))),
            "adaptive_split": bool(self.preprocess_config.get("adaptive_split", True)),
        }

    def _write_prepare_meta(self, root: Path, *, signature: Mapping[str, Any], extra: Mapping[str, Any]) -> None:
        meta_path = root / "meta.json"
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        meta.update(dict(extra))
        meta["starrygl_prepare_signature"] = dict(signature)
        meta_path.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")

    def fit(
        self,
        *,
        store: StoreBundle | None = None,
        model: StarryModel | None = None,
        task: StarryTask | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        epochs: int | None = None,
        artifact_root: str | Path | None = None,
        rank: int = 0,
        map_location: str | torch.device = "cpu",
        mmap: bool = False,
        mode: BatchMode | None = None,
        split: str = "train",
        policy: SnapshotPolicy | None = None,
        chunk_decay: Sequence[int] | torch.Tensor | None = None,
        num_full_snapshots: int | None = None,
        num_layers: int | None = None,
        fanouts: Sequence[int] | torch.Tensor | None = None,
        sampler_options: Mapping[str, Any] | None = None,
        num_negatives: int | None = None,
        state_manager: object | Mapping[str, object] | None = None,
        generator: torch.Generator | None = None,
        comm: CommScheduler | None = None,
        device: str | torch.device | None = None,
        compute_metrics: bool | None = None,
        epoch_callback: Any | None = None,
        mid_epoch_step: int = 0,
        mid_epoch_steps: Sequence[int] | None = None,
        mid_epoch_callback: Any | None = None,
    ) -> list[EpochResult]:
        """Run one or more training epochs through the unified batch loop."""

        store_obj = self._store(store, artifact_root=artifact_root, rank=rank, map_location=map_location, mmap=mmap)
        model_obj = self._model(model, store_obj)
        if device is not None and hasattr(model_obj, "to"):
            model_obj = model_obj.to(device)
        task_obj = task if task is not None else build_task_from_config(self.task)
        optimizer_obj = optimizer if optimizer is not None else self._optimizer(model_obj)
        epoch_count = int(epochs if epochs is not None else self.train_config.get("epochs", 1))
        results: list[EpochResult] = []
        train_seconds_cumulative = 0.0
        for epoch in range(1, max(1, epoch_count) + 1):
            _reset_epoch_state(state_manager, model_obj)
            start = time.perf_counter()
            prepack_seconds = None
            train_only_seconds = None
            if self._use_prepacked_snapshot_chain(
                mode=mode,
                policy=policy,
                state_manager=state_manager,
                num_negatives=num_negatives,
            ):
                result, prepack_seconds, train_only_seconds = fit_prepacked_snapshot_epoch(
                    store=store_obj,
                    model=model_obj,
                    task=task_obj,
                    optimizer=optimizer_obj,
                    mode=self._batch_mode(mode),
                    split=split,
                    policy=self._snapshot_policy(policy),
                    chunk_decay=self._chunk_decay(chunk_decay),
                    num_full_snapshots=self._num_full_snapshots(num_full_snapshots),
                    num_layers=self._num_layers(num_layers),
                    fanouts=self._fanouts(fanouts),
                    sampler_options=self._sampler_options(sampler_options, fanouts=fanouts, train=True),
                    num_negatives=self._num_negatives(num_negatives),
                    generator=generator,
                    comm=comm,
                    device=device,
                    compute_metrics=(
                        self._config_bool("train_compute_metrics", True)
                        if compute_metrics is None
                        else bool(compute_metrics)
                    ),
                    gradient_sync=self._gradient_sync(),
                    mid_epoch_step=int(mid_epoch_step or 0),
                    mid_epoch_callback=mid_epoch_callback,
                )
            else:
                result = fit_epoch(
                    store=store_obj,
                    model=model_obj,
                    task=task_obj,
                    optimizer=optimizer_obj,
                    mode=self._batch_mode(mode),
                    split=split,
                    policy=self._snapshot_policy(policy),
                    chunk_decay=self._chunk_decay(chunk_decay),
                    num_full_snapshots=self._num_full_snapshots(num_full_snapshots),
                    num_layers=self._num_layers(num_layers),
                    fanouts=self._fanouts(fanouts),
                    sampler_options=self._sampler_options(sampler_options, fanouts=fanouts, train=True),
                    num_negatives=self._num_negatives(num_negatives),
                    state_manager=state_manager,
                    generator=generator,
                    comm=comm,
                    device=device,
                    compute_metrics=(
                        self._config_bool("train_compute_metrics", True)
                        if compute_metrics is None
                        else bool(compute_metrics)
                    ),
                    gradient_sync=self._gradient_sync(),
                    mid_epoch_step=int(mid_epoch_step or 0),
                    mid_epoch_steps=mid_epoch_steps,
                    mid_epoch_callback=mid_epoch_callback,
                )
            train_seconds = time.perf_counter() - start
            train_seconds_cumulative += train_seconds
            results.append(result)
            if epoch_callback is not None:
                row = {
                    "epoch": int(epoch),
                    "train_seconds": float(train_seconds),
                    "train_seconds_cumulative": float(train_seconds_cumulative),
                    "train": result,
                }
                if prepack_seconds is not None:
                    row["prepack_seconds"] = float(prepack_seconds)
                if train_only_seconds is not None:
                    row["train_compute_seconds"] = float(train_only_seconds)
                epoch_callback(row)
        return results

    def evaluate(
        self,
        *,
        store: StoreBundle | None = None,
        model: StarryModel | None = None,
        task: StarryTask | None = None,
        artifact_root: str | Path | None = None,
        rank: int = 0,
        map_location: str | torch.device = "cpu",
        mmap: bool = False,
        mode: BatchMode | None = None,
        split: str = "val",
        policy: SnapshotPolicy | None = None,
        chunk_decay: Sequence[int] | torch.Tensor | None = None,
        num_full_snapshots: int | None = None,
        num_layers: int | None = None,
        fanouts: Sequence[int] | torch.Tensor | None = None,
        sampler_options: Mapping[str, Any] | None = None,
        num_negatives: int | None = None,
        state_manager: object | Mapping[str, object] | None = None,
        generator: torch.Generator | None = None,
        comm: CommScheduler | None = None,
        device: str | torch.device | None = None,
        commit_state: bool = False,
        compute_metrics: bool = True,
    ) -> EpochResult:
        """Evaluate a compiled model/task on a prepared store split."""

        store_obj = self._store(store, artifact_root=artifact_root, rank=rank, map_location=map_location, mmap=mmap)
        model_obj = self._model(model, store_obj)
        if device is not None and hasattr(model_obj, "to"):
            model_obj = model_obj.to(device)
        return evaluate_epoch(
            store=store_obj,
            model=model_obj,
            task=task if task is not None else build_task_from_config(self.task),
            mode=self._batch_mode(mode),
            split=split,
            policy=self._snapshot_policy(policy),
            chunk_decay=self._chunk_decay(chunk_decay),
            num_full_snapshots=self._num_full_snapshots(num_full_snapshots),
            num_layers=self._num_layers(num_layers),
            fanouts=self._fanouts(fanouts),
            sampler_options=self._sampler_options(sampler_options, fanouts=fanouts, train=False),
            num_negatives=self._num_negatives(num_negatives),
            state_manager=state_manager,
            generator=generator,
            comm=comm,
            device=device,
            commit_state=commit_state,
            compute_metrics=compute_metrics,
        )

    def fit_evaluate(
        self,
        *,
        store: StoreBundle | None = None,
        model: StarryModel | None = None,
        task: StarryTask | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        epochs: int | None = None,
        artifact_root: str | Path | None = None,
        rank: int = 0,
        map_location: str | torch.device = "cpu",
        mmap: bool = False,
        mode: BatchMode | None = None,
        train_split: str = "train",
        eval_split: str = "val",
        policy: SnapshotPolicy | None = None,
        chunk_decay: Sequence[int] | torch.Tensor | None = None,
        num_full_snapshots: int | None = None,
        num_layers: int | None = None,
        fanouts: Sequence[int] | torch.Tensor | None = None,
        sampler_options: Mapping[str, Any] | None = None,
        eval_sampler_options: Mapping[str, Any] | None = None,
        num_negatives: int | None = None,
        state_manager: object | Mapping[str, object] | None = None,
        generator: torch.Generator | None = None,
        eval_generator: torch.Generator | None = None,
        comm: CommScheduler | None = None,
        device: str | torch.device | None = None,
        eval_every: int = 1,
        eval_replay_splits: Sequence[str] | None = None,
        mid_eval: bool = False,
        mid_eval_count: int = 1,
        mid_eval_split: str | None = None,
        mid_eval_replay_splits: Sequence[str] | None = None,
        train_compute_metrics: bool | None = None,
        epoch_callback: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Run training epochs and optional evaluation through one Trainer path."""

        store_obj = self._store(store, artifact_root=artifact_root, rank=rank, map_location=map_location, mmap=mmap)
        model_obj = self._model(model, store_obj)
        task_obj = task if task is not None else build_task_from_config(self.task)
        optimizer_obj = optimizer if optimizer is not None else self._optimizer(model_obj)
        epoch_count = int(epochs if epochs is not None else self.train_config.get("epochs", 1))
        train_sampler_options = _with_task_name_option(sampler_options, task_obj)
        eval_sampler_options = _with_task_name_option(
            sampler_options if eval_sampler_options is None else eval_sampler_options,
            task_obj,
        )
        rows: list[dict[str, Any]] = []
        train_seconds_cumulative = 0.0
        eval_gen = generator if eval_generator is None else eval_generator
        for epoch in range(1, max(1, epoch_count) + 1):
            start = time.perf_counter()
            train_start = time.perf_counter()
            mid_eval_result = None
            mid_eval_results: list[dict[str, Any]] = []
            mid_eval_seconds = 0.0
            mid_steps = (
                _mid_epoch_eval_steps(
                    store_obj,
                    mode=self._batch_mode(mode),
                    split=train_split,
                    sampler_options=train_sampler_options,
                    count=int(mid_eval_count),
                )
                if bool(mid_eval)
                else ()
            )

            def _run_mid_eval(step: int) -> None:
                nonlocal mid_eval_result, mid_eval_seconds
                eval_start = time.perf_counter()
                _fit_eval_progress(train_sampler_options, f"mid_eval_begin epoch={epoch} step={step}")
                _release_train_memory_for_eval(optimizer_obj, device, eval_sampler_options)
                _clear_cuda_cache_for_eval(device, eval_sampler_options)
                with _preserve_state(state_manager):
                    replay_splits = mid_eval_replay_splits if mid_eval_replay_splits is not None else eval_replay_splits or ()
                    for replay_split in replay_splits:
                        _fit_eval_progress(train_sampler_options, f"mid_eval_replay_begin epoch={epoch} split={replay_split}")
                        self.evaluate(
                            store=store_obj,
                            model=model_obj,
                            task=task_obj,
                            mode=mode,
                            split=str(replay_split),
                            policy=policy,
                            chunk_decay=chunk_decay,
                            num_full_snapshots=num_full_snapshots,
                            num_layers=num_layers,
                            fanouts=fanouts,
                            sampler_options=eval_sampler_options,
                            num_negatives=0,
                            state_manager=state_manager,
                            generator=eval_gen,
                            comm=comm,
                            device=device,
                            commit_state=True,
                            compute_metrics=False,
                        )
                        _fit_eval_progress(train_sampler_options, f"mid_eval_replay_end epoch={epoch} split={replay_split}")
                    _fit_eval_progress(train_sampler_options, f"mid_eval_eval_begin epoch={epoch} split={mid_eval_split or eval_split}")
                    result = self.evaluate(
                        store=store_obj,
                        model=model_obj,
                        task=task_obj,
                        mode=mode,
                        split=str(mid_eval_split or eval_split),
                        policy=policy,
                        chunk_decay=chunk_decay,
                        num_full_snapshots=num_full_snapshots,
                        num_layers=num_layers,
                        fanouts=fanouts,
                        sampler_options=eval_sampler_options,
                        num_negatives=num_negatives,
                        state_manager=state_manager,
                        generator=eval_gen,
                        comm=comm,
                        device=device,
                        commit_state=True,
                    )
                    mid_eval_result = result
                    _fit_eval_progress(train_sampler_options, f"mid_eval_eval_end epoch={epoch} split={mid_eval_split or eval_split}")
                elapsed = time.perf_counter() - eval_start
                mid_eval_seconds += elapsed
                mid_eval_results.append(
                    {
                        "step": int(step),
                        "seconds": float(elapsed),
                        "eval": result,
                    }
                )
                _fit_eval_progress(train_sampler_options, f"mid_eval_end epoch={epoch} step={step} seconds={elapsed:.6f}")

            train = self.fit(
                store=store_obj,
                model=model_obj,
                task=task_obj,
                optimizer=optimizer_obj,
                epochs=1,
                mode=mode,
                split=train_split,
                policy=policy,
                chunk_decay=chunk_decay,
                num_full_snapshots=num_full_snapshots,
                num_layers=num_layers,
                fanouts=fanouts,
                sampler_options=train_sampler_options,
                num_negatives=num_negatives,
                state_manager=state_manager,
                generator=generator,
                comm=comm,
                device=device,
                compute_metrics=(
                    self._config_bool("train_compute_metrics", True)
                    if train_compute_metrics is None
                    else bool(train_compute_metrics)
                ),
                mid_epoch_steps=mid_steps,
                mid_epoch_callback=_run_mid_eval if mid_steps else None,
            )[-1]
            train_seconds = time.perf_counter() - train_start
            train_seconds_cumulative += train_seconds
            eval_result = None
            if int(eval_every) > 0 and epoch % int(eval_every) == 0:
                _fit_eval_progress(train_sampler_options, f"epoch_eval_begin epoch={epoch}")
                _release_train_memory_for_eval(optimizer_obj, device, eval_sampler_options)
                _clear_cuda_cache_for_eval(device, eval_sampler_options)
                with _preserve_state(state_manager):
                    for replay_split in eval_replay_splits or ():
                        _fit_eval_progress(train_sampler_options, f"epoch_eval_replay_begin epoch={epoch} split={replay_split}")
                        self.evaluate(
                            store=store_obj,
                            model=model_obj,
                            task=task_obj,
                            mode=mode,
                            split=str(replay_split),
                            policy=policy,
                            chunk_decay=chunk_decay,
                            num_full_snapshots=num_full_snapshots,
                            num_layers=num_layers,
                            fanouts=fanouts,
                            sampler_options=eval_sampler_options,
                            num_negatives=0,
                            state_manager=state_manager,
                            generator=eval_gen,
                            comm=comm,
                            device=device,
                            commit_state=True,
                            compute_metrics=False,
                        )
                        _fit_eval_progress(train_sampler_options, f"epoch_eval_replay_end epoch={epoch} split={replay_split}")
                    _fit_eval_progress(train_sampler_options, f"epoch_eval_eval_begin epoch={epoch} split={eval_split}")
                    eval_result = self.evaluate(
                        store=store_obj,
                        model=model_obj,
                        task=task_obj,
                        mode=mode,
                        split=eval_split,
                        policy=policy,
                        chunk_decay=chunk_decay,
                        num_full_snapshots=num_full_snapshots,
                        num_layers=num_layers,
                        fanouts=fanouts,
                        sampler_options=eval_sampler_options,
                        num_negatives=num_negatives,
                        state_manager=state_manager,
                        generator=eval_gen,
                        comm=comm,
                        device=device,
                        commit_state=True,
                    )
                    _fit_eval_progress(train_sampler_options, f"epoch_eval_eval_end epoch={epoch} split={eval_split}")
                _fit_eval_progress(train_sampler_options, f"epoch_eval_end epoch={epoch}")
            row = {
                "epoch": int(epoch),
                "seconds": time.perf_counter() - start,
                "train_seconds": float(train_seconds),
                "train_seconds_cumulative": float(train_seconds_cumulative),
                "train": train,
                "eval": eval_result,
            }
            if mid_eval_result is not None:
                row["mid_eval"] = mid_eval_result
                row["mid_eval_seconds"] = float(mid_eval_seconds)
                row["mid_evals"] = tuple(mid_eval_results)
            rows.append(row)
            if epoch_callback is not None:
                epoch_callback(row)
        return rows

    @torch.no_grad()
    def predict(
        self,
        *,
        store: StoreBundle | None = None,
        model: StarryModel | None = None,
        artifact_root: str | Path | None = None,
        rank: int = 0,
        map_location: str | torch.device = "cpu",
        mmap: bool = False,
        mode: BatchMode | None = None,
        split: str = "test",
        policy: SnapshotPolicy | None = None,
        chunk_decay: Sequence[int] | torch.Tensor | None = None,
        num_full_snapshots: int | None = None,
        num_layers: int | None = None,
        fanouts: Sequence[int] | torch.Tensor | None = None,
        sampler_options: Mapping[str, Any] | None = None,
        state_manager: object | Mapping[str, object] | None = None,
        comm: CommScheduler | None = None,
    ) -> list[ModelOutput]:
        """Return model outputs for each materialized batch."""

        store_obj = self._store(store, artifact_root=artifact_root, rank=rank, map_location=map_location, mmap=mmap)
        model_obj = self._model(model, store_obj)
        scheduler = comm if comm is not None else CommScheduler()
        _bind_predict_state_comm(state_manager, scheduler)
        model_obj.eval()
        outputs: list[ModelOutput] = []
        for batch_window in iter_batches(
            store_obj,
            mode=self._batch_mode(mode),
            split=split,
            policy=self._snapshot_policy(policy),
            chunk_decay=self._chunk_decay(chunk_decay),
            num_full_snapshots=self._num_full_snapshots(num_full_snapshots),
            num_layers=self._num_layers(num_layers),
            fanouts=self._fanouts(fanouts),
            sampler_options=self._sampler_options(sampler_options, fanouts=fanouts, train=False),
            comm=scheduler,
        ):
            for batch in batch_window:
                batch = _hydrate_state(batch, state_manager)
                outputs.append(encode_model(model_obj, batch))
        return outputs

    def fit_distributed(
        self,
        *,
        prepare: bool = False,
        auto_prepare: bool = True,
        artifact_root: str | Path | None = None,
        device: str | torch.device | None = None,
        shutdown: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        rank, world_size, local_rank = _ensure_dist(backend=self._dist_backend(device))
        root = artifact_root if artifact_root is not None else self.artifact_root
        if root is None:
            raise ValueError("fit_distributed requires artifact_root")
        if int(rank) == 0 and (prepare or (bool(auto_prepare) and not _artifacts_match_world(root, world_size))):
            self.prepare(save=True, artifact_root=root, world_size=world_size)
        _dist_barrier()
        resolved_device = _resolve_dist_device(device, local_rank)
        store = self._store(None, artifact_root=root, rank=rank, map_location="cpu", mmap=bool(kwargs.pop("mmap", False)))
        model = self._model(None, store).to(resolved_device)
        task = build_task_from_config(self.task)
        optimizer = self._optimizer(model)
        epoch_rows: list[Mapping[str, Any]] = []
        user_epoch_callback = kwargs.pop("epoch_callback", None)

        def epoch_callback(row: Mapping[str, Any]) -> None:
            epoch_rows.append(dict(row))
            if user_epoch_callback is not None:
                user_epoch_callback(row)

        epochs = self.fit(
            store=store,
            model=model,
            task=task,
            optimizer=optimizer,
            rank=rank,
            device=resolved_device,
            epoch_callback=epoch_callback,
            **kwargs,
        )
        out = {
            "rank": int(rank),
            "world_size": int(world_size),
            "epochs": [_epoch_result_dict(epoch) for epoch in epochs],
            "epoch_seconds": [float(row.get("train_seconds", 0.0)) for row in epoch_rows],
            "epoch_rows": [_jsonable_epoch_row(row) for row in epoch_rows],
            "plan": self.plan.as_dict(),
        }
        _dist_barrier()
        if shutdown:
            _shutdown_dist()
        return out

    def eval_distributed(
        self,
        *,
        prepare: bool = False,
        auto_prepare: bool = True,
        artifact_root: str | Path | None = None,
        device: str | torch.device | None = None,
        shutdown: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        rank, world_size, local_rank = _ensure_dist(backend=self._dist_backend(device))
        root = artifact_root if artifact_root is not None else self.artifact_root
        if root is None:
            raise ValueError("eval_distributed requires artifact_root")
        if int(rank) == 0 and (prepare or (bool(auto_prepare) and not _artifacts_match_world(root, world_size))):
            self.prepare(save=True, artifact_root=root, world_size=world_size)
        _dist_barrier()
        resolved_device = _resolve_dist_device(device, local_rank)
        store = self._store(None, artifact_root=root, rank=rank, map_location="cpu", mmap=bool(kwargs.pop("mmap", False)))
        result = self.evaluate(
            store=store,
            model=self._model(None, store).to(resolved_device),
            task=build_task_from_config(self.task),
            rank=rank,
            device=resolved_device,
            **kwargs,
        )
        out = {
            "rank": int(rank),
            "world_size": int(world_size),
            "eval": _epoch_result_dict(result),
            "plan": self.plan.as_dict(),
        }
        _dist_barrier()
        if shutdown:
            _shutdown_dist()
        return out

    def fit_evaluate_distributed(
        self,
        *,
        prepare: bool = False,
        auto_prepare: bool = True,
        artifact_root: str | Path | None = None,
        device: str | torch.device | None = None,
        shutdown: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        rank, world_size, local_rank = _ensure_dist(backend=self._dist_backend(device))
        root = artifact_root if artifact_root is not None else self.artifact_root
        if root is None:
            raise ValueError("fit_evaluate_distributed requires artifact_root")
        if int(rank) == 0 and (prepare or (bool(auto_prepare) and not _artifacts_match_world(root, world_size))):
            self.prepare(save=True, artifact_root=root, world_size=world_size)
        _dist_barrier()
        resolved_device = _resolve_dist_device(device, local_rank)
        store = self._store(None, artifact_root=root, rank=rank, map_location="cpu", mmap=bool(kwargs.pop("mmap", False)))
        model = self._model(None, store).to(resolved_device)
        rows = self.fit_evaluate(
            store=store,
            model=model,
            task=build_task_from_config(self.task),
            optimizer=self._optimizer(model),
            rank=rank,
            device=resolved_device,
            **kwargs,
        )
        out = {
            "rank": int(rank),
            "world_size": int(world_size),
            "epochs": [_fit_eval_row_dict(row) for row in rows],
            "eval": _epoch_result_dict(rows[-1]["eval"]) if rows and rows[-1].get("eval") is not None else None,
            "plan": self.plan.as_dict(),
        }
        _dist_barrier()
        if shutdown:
            _shutdown_dist()
        return out

    def to_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {
            "graph": dict(self.graph),
            "model": dict(self.model_config),
            "task": dict(self.task),
            "spec": {
                "temporal": self.spec.temporal,
                "state": self.spec.state,
                "scope": self.spec.scope,
                "consistency": self.spec.consistency,
                "max_staleness": self.spec.max_staleness,
                "approximation": self.spec.approximation,
            },
            "plan": self.plan.as_dict(),
            "train": dict(self.train_config),
            "runtime": dict(self.runtime_config),
            "preprocess": dict(self.preprocess_config),
        }
        if self.artifact_root is not None:
            config["artifact_root"] = str(self.artifact_root)
        return config

    def _prepare_source(self, graph: Any | None) -> Any:
        if graph is not None:
            return graph
        if self.graph and any(key in self.graph for key in ("source", "path", "data")):
            return dict(self.graph)
        for key in ("source", "path", "data"):
            if key in self.graph:
                return self.graph[key]
        if self.graph:
            return dict(self.graph)
        raise ValueError("Trainer.prepare requires graph.source, graph.path, graph.data, or a graph argument")

    def _store(
        self,
        store: StoreBundle | None,
        *,
        artifact_root: str | Path | None,
        rank: int,
        map_location: str | torch.device,
        mmap: bool,
    ) -> StoreBundle:
        if store is not None:
            return store
        root = artifact_root if artifact_root is not None else self.artifact_root
        if root is None:
            for key in ("artifact_root", "store_root"):
                if key in self.graph:
                    root = self.graph[key]
                    break
        if root is None:
            raise ValueError("Trainer.fit/evaluate/predict requires a StoreBundle or artifact_root")
        return load_starrygl_store(root, rank=int(rank), map_location=map_location, mmap=bool(mmap))

    def _model(self, model: StarryModel | None, store: StoreBundle) -> StarryModel:
        if model is not None:
            return model
        if isinstance(self.model, StarryModel):
            return self.model
        if isinstance(self.model, nn.Module):
            return self.model
        self.model = build_model_from_config(self._model_config_for_store(store), store=store)
        return self.model

    def _model_config_for_store(self, store: StoreBundle) -> Mapping[str, Any]:
        config = dict(self.model_config)
        task_name = str(self.task.get("name", "")).strip().lower()
        if task_name not in {"node_prediction", "node_classification", "node_regression"}:
            return config
        if "node_output_dim" not in config:
            task_loss = str(self.task.get("loss", "mse" if task_name == "node_regression" else "cross_entropy")).strip().lower()
            output_dim = _infer_node_output_dim(store, loss=task_loss)
            if output_dim is not None:
                config["node_output_dim"] = int(output_dim)
        return config

    def _optimizer(self, model: StarryModel) -> torch.optim.Optimizer:
        name = str(self.train_config.get("optimizer", "adam")).lower()
        lr = float(self.train_config.get("lr", self.train_config.get("learning_rate", 1e-3)))
        weight_decay = float(self.train_config.get("weight_decay", 0.0))
        if name == "sgd":
            return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
        if name == "adamw":
            return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        if name != "adam":
            raise ValueError(f"unsupported optimizer: {name!r}")
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _batch_mode(self, mode: BatchMode | None) -> BatchMode:
        if mode is not None:
            return mode
        value = self.runtime_config.get("mode", self.runtime_config.get("input_kind", self.spec.temporal))
        return "snapshot" if str(value) == "snapshot" else "event"

    def _snapshot_policy(self, policy: SnapshotPolicy | None) -> SnapshotPolicy:
        if policy is not None:
            return policy
        value = self.runtime_config.get("policy", self.runtime_config.get("materialize_policy"))
        if value is not None:
            return str(value)  # type: ignore[return-value]
        if self.spec.temporal == "snapshot" and self.runtime_config.get("chunk_decay") is not None:
            return "chunk_decay"
        return "full_snapshot" if self.spec.temporal == "snapshot" else "event_window"

    def _chunk_decay(self, value: Sequence[int] | torch.Tensor | str | None) -> Sequence[int] | torch.Tensor | None:
        raw = value if value is not None else self.runtime_config.get("chunk_decay")
        if raw is None:
            return None
        if isinstance(raw, str):
            return _parse_chunk_decay(
                raw,
                chunk_count=self._config_int("chunks_per_rank", 1),
                snaps_count=self._config_int("snaps_count", self._num_full_snapshots(None)),
                fulls_count=self._num_full_snapshots(None),
            )
        return raw

    def _num_layers(self, value: int | None) -> int:
        if value is not None:
            return int(value)
        if "num_layers" in self.runtime_config:
            return int(self.runtime_config["num_layers"])
        if "num_layers" in self.model_config:
            return int(self.model_config["num_layers"])
        return 1

    def _num_full_snapshots(self, value: int | None) -> int:
        if value is not None:
            return int(value)
        return int(self.runtime_config.get("num_full_snapshots", 1))

    def _fanouts(self, value: Sequence[int] | torch.Tensor | None) -> Sequence[int] | torch.Tensor | None:
        if value is not None:
            return value
        for key in ("fanouts", "sampling_fanouts"):
            if key in self.runtime_config:
                return tuple(int(v) for v in self.runtime_config[key])
        sampling = self.runtime_config.get("sampling")
        if isinstance(sampling, Mapping) and "fanouts" in sampling:
            return tuple(int(v) for v in sampling["fanouts"])
        return None

    def _sampler_options(
        self,
        value: Mapping[str, Any] | None,
        *,
        fanouts: Sequence[int] | torch.Tensor | None = None,
        train: bool | None = None,
    ) -> Mapping[str, Any]:
        options: dict[str, Any] = self._negative_sampler_options(train=train)
        sampling = self.runtime_config.get("sampling")
        if isinstance(sampling, Mapping):
            options.update(dict(sampling))
        for key in (
            "sampler_policy",
            "sampler_workers",
            "sampler_output",
            "sample_probability",
            "sampler_seed",
            "max_batches_per_epoch",
            "prefetch_windows",
            "prefetch_move_batch",
            "profile_runtime",
            "profile_batch_topk",
            "profile_output_dir",
            "access_pipeline",
            "access_pipeline_depth",
            "access_pipeline_prelaunch_counts",
            "access_pipeline_stage_state_hydrate",
            "access_pipeline_launched_queue",
            "defer_node_feature_finish",
            "defer_snapshot_feature_launch",
            "defer_state_hydrate",
            "snapshot_materialize_on_device",
            "feature_cache_on_device",
            "snapshot_row_cache_on_device",
            "snapshot_precompute_edge_rows",
            "snapshot_sparse_gcn",
            "snapshot_dgl_gcn",
            "chunk_order",
            "rolling_snapshot_cache",
            "full_snapshot_chunk_limit",
            "snapshot_edge_eval_chunk_size",
            "negative_local_prob",
            "negative_global_prob",
            "negative_global_pool",
            "negative_weight_correction",
            "eval_negative_dst_pool",
            "negative_eval_dst_pool",
        ):
            if key in self.runtime_config:
                options[key.removeprefix("sampler_")] = self.runtime_config[key]
        if "feature_cache_on_device" not in options:
            feature_device = str(self.runtime_config.get("feature_device", "")).strip().lower()
            if feature_device in {"cuda", "gpu"} or feature_device.startswith("cuda:"):
                options["feature_cache_on_device"] = True
        if "chunks_per_rank" not in options:
            options["chunks_per_rank"] = self._config_int("chunks_per_rank", 1)
        if value is not None:
            options.update(dict(value))
        if str(self.task.get("name", "")).strip().lower() == "edge_prediction":
            if "edge_batch_size" not in options and "event_batch_size" not in options:
                batch_size = self.task.get("batch_size", self.preprocess_config.get("batch_size"))
                if batch_size is not None:
                    options["edge_batch_size"] = int(batch_size)
        resolved_fanouts = self._fanouts(fanouts)
        if resolved_fanouts is not None and "fanouts" not in options:
            options["fanouts"] = tuple(int(v) for v in resolved_fanouts)
        return options

    def _negative_sampler_options(self, *, train: bool | None) -> dict[str, Any]:
        if train is None or str(self.task.get("name", "")).strip().lower() != "edge_prediction":
            return {}
        options: dict[str, Any] = {}
        if bool(train):
            remote_prob = self.runtime_config.get("negative_train_remote_dst_prob")
            if remote_prob is not None:
                p_remote = max(0.0, min(1.0, float(remote_prob)))
                options["negative_local_prob"] = 1.0 - p_remote
                options["negative_global_prob"] = p_remote
                options["negative_global_pool"] = "remote_dst"
        else:
            options["negative_local_prob"] = 0.0
            options["negative_global_prob"] = 1.0
            options["negative_global_pool"] = str(
                self.runtime_config.get(
                    "eval_negative_dst_pool",
                    self.runtime_config.get("negative_eval_dst_pool", self.runtime_config.get("negative_dst_pool", "global_dst")),
                )
            )
            options["eval_negative_dst_pool"] = options["negative_global_pool"]
        if "negative_weight_correction" in self.runtime_config:
            options["negative_weight_correction"] = self.runtime_config["negative_weight_correction"]
        return options

    def _num_negatives(self, value: int | None) -> int:
        if value is not None:
            return int(value)
        if "num_negatives" in self.train_config:
            return int(self.train_config["num_negatives"])
        if "num_negatives" in self.runtime_config:
            return int(self.runtime_config["num_negatives"])
        service = self.task.get("services", {}).get("negative_sampling", {}) if isinstance(self.task, Mapping) else {}
        if "ratio" in service:
            return int(service["ratio"])
        return 1 if str(self.task.get("name", "")) == "edge_prediction" else 0

    def _gradient_sync(self) -> str | None:
        value = self.runtime_config.get("gradient_sync")
        if value is None:
            return None
        return str(value)

    def _use_prepacked_snapshot_chain(
        self,
        *,
        mode: BatchMode | None,
        policy: SnapshotPolicy | None,
        state_manager: object | Mapping[str, object] | None,
        num_negatives: int | None,
    ) -> bool:
        chain = str(self.runtime_config.get("_snapshot_execution_chain", "")).strip().lower()
        if chain not in {"prepacked", "chunk_window_prepacked"}:
            return False
        if state_manager is not None:
            return False
        if self._num_negatives(num_negatives) != 0:
            return False
        if self._batch_mode(mode) != "snapshot":
            return False
        if self._snapshot_policy(policy) not in {"chunk_decay", "full_snapshot"}:
            return False
        if str(self.task.get("name", "")).strip().lower() != "node_regression":
            return False
        return True

    def _dist_backend(self, device: str | torch.device | None) -> str | None:
        value = self.runtime_config.get("dist_backend")
        if value is not None:
            return str(value)
        if device is not None and torch.device(device).type == "cpu":
            return "gloo"
        return "nccl" if torch.cuda.is_available() else "gloo"

    def _config_int(self, key: str, default: int) -> int:
        if key in self.preprocess_config:
            return int(self.preprocess_config[key])
        if key in self.runtime_config:
            return int(self.runtime_config[key])
        if key in self.metadata:
            return int(self.metadata[key])
        return int(default)

    def _config_optional_int(self, key: str) -> int | None:
        if key in self.preprocess_config:
            return int(self.preprocess_config[key])
        if key in self.runtime_config:
            return int(self.runtime_config[key])
        if key in self.metadata:
            return int(self.metadata[key])
        return None

    def _config_str(self, key: str, default: str) -> str:
        if key in self.preprocess_config:
            return str(self.preprocess_config[key])
        if key in self.runtime_config:
            return str(self.runtime_config[key])
        if key in self.metadata:
            return str(self.metadata[key])
        return str(default)

    def _config_float(self, key: str, default: float) -> float:
        if key in self.preprocess_config:
            return float(self.preprocess_config[key])
        if key in self.runtime_config:
            return float(self.runtime_config[key])
        if key in self.metadata:
            return float(self.metadata[key])
        return float(default)

    def _config_bool(self, key: str, default: bool) -> bool:
        if key in self.preprocess_config:
            return bool(self.preprocess_config[key])
        if key in self.runtime_config:
            return bool(self.runtime_config[key])
        if key in self.metadata:
            return bool(self.metadata[key])
        return bool(default)

    def _config_tensor(self, key: str) -> torch.Tensor | None:
        value = None
        if key in self.preprocess_config:
            value = self.preprocess_config[key]
        elif key in self.runtime_config:
            value = self.runtime_config[key]
        elif key in self.metadata:
            value = self.metadata[key]
        if value is None:
            return None
        if torch.is_tensor(value):
            return value
        obj = torch.load(Path(str(value)).expanduser(), map_location="cpu", weights_only=False)
        if not torch.is_tensor(obj):
            raise ValueError(f"{key} must point to a tensor payload")
        return obj

    def _include_static_one_hop_default(self, *, include_snapshot_csc: bool) -> bool:
        for config in (self.preprocess_config, self.runtime_config, self.metadata):
            if "include_static_one_hop" in config:
                return bool(config["include_static_one_hop"])
        return bool(include_snapshot_csc)

    def _config_split_ratios(self) -> tuple[float, float, float]:
        if "split_ratios" not in self.preprocess_config and (
            "train_ratio" in self.preprocess_config or "val_ratio" in self.preprocess_config
        ):
            train = float(self.preprocess_config.get("train_ratio", 1.0))
            val = float(self.preprocess_config.get("val_ratio", 0.0))
            return (train, val, max(0.0, 1.0 - train - val))
        value = self.preprocess_config.get("split_ratios", (1.0, 0.0, 0.0))
        if isinstance(value, Mapping):
            return (
                float(value.get("train", 1.0)),
                float(value.get("val", 0.0)),
                float(value.get("test", 0.0)),
            )
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError("preprocess.split_ratios must be a 3-value sequence or train/val/test mapping")
        return (float(value[0]), float(value[1]), float(value[2]))


def build_model_from_config(config: Mapping[str, Any], *, store: StoreBundle | None = None) -> StarryModel:
    data = dict(config)
    name_value = data.pop("name") if "name" in data else data.pop("model", "")
    name = str(name_value).strip().lower()
    if not name:
        raise ValueError("model config requires name")
    if name == "general":
        name = "tgn"
        _normalize_general_tgn_config(data, store=store)
    if "in_dim" in data:
        in_dim = int(data.pop("in_dim"))
    elif "input_dim" in data:
        in_dim = int(data.pop("input_dim"))
    else:
        in_dim = _infer_input_dim(store)
    hidden_dim = int(data.pop("hidden_dim")) if "hidden_dim" in data else int(data.pop("memory_dim", 16))
    out_dim = int(data.pop("out_dim")) if "out_dim" in data else int(data.pop("output_dim", 2))
    if name in {"tgat", "temporal_attention", "tgn", "jodie", "apan"} and "edge_dim" not in data:
        data["edge_dim"] = _infer_edge_dim(store)
    if name in {"tgat", "temporal_attention"}:
        return TGATModel(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, **data)
    if name == "tgn":
        return TGNModel(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, **data)
    if name == "tgcn":
        return TGCNModel(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, **data)
    if name == "dcrnn":
        return DCRNNModel(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, **data)
    if name in {"mpnn_lstm", "mpnn-lstm"}:
        return MPNNLSTMModel(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, **data)
    if name in {"evolve_gcn", "evolvegcn"}:
        return EvolveGCNModel(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, **data)
    if name == "jodie":
        return JODIEModel(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, **data)
    if name == "apan":
        return APANModel(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, **data)
    raise ValueError(f"unsupported model: {name!r}")


def _normalize_general_tgn_config(data: dict[str, Any], *, store: StoreBundle | None) -> None:
    if "layers" in data and "num_layers" not in data:
        data["num_layers"] = data.pop("layers")
    else:
        data.pop("layers", None)
    if "att_head" in data and "num_heads" not in data:
        data["num_heads"] = data.pop("att_head")
    else:
        data.pop("att_head", None)
    if "gnn_dim_time" in data and "time_dim" not in data:
        data["time_dim"] = data.pop("gnn_dim_time")
    elif "memory_dim_time" in data and "time_dim" not in data:
        data["time_dim"] = data.pop("memory_dim_time")
    elif "dim_time" in data and "time_dim" not in data:
        data["time_dim"] = data.pop("dim_time")
    data.pop("dim_time", None)
    data.pop("gnn_arch", None)
    data.pop("memory_history", None)
    data.pop("memory_dim_time", None)
    data.pop("gnn_dim_time", None)
    data.setdefault("edge_dim", _infer_edge_dim(store))


def _ensure_dist(backend: str | None = None) -> tuple[int, int, int]:
    if dist.is_available() and dist.is_initialized():
        rank = int(dist.get_rank())
        world_size = int(dist.get_world_size())
    elif "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        resolved_backend = str(backend) if backend is not None else ("nccl" if torch.cuda.is_available() else "gloo")
        dist.init_process_group(backend=resolved_backend)
        rank = int(dist.get_rank())
        world_size = int(dist.get_world_size())
    else:
        rank = 0
        world_size = 1
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    return rank, world_size, local_rank


def _resolve_dist_device(device: str | torch.device | None, local_rank: int) -> torch.device:
    if device is not None:
        requested = torch.device(device)
        if requested.type == "cuda" and requested.index is None:
            resolved = torch.device("cuda", int(local_rank))
            torch.cuda.set_device(resolved)
            return resolved
        if requested.type == "cuda":
            torch.cuda.set_device(requested)
        return requested
    if torch.cuda.is_available():
        resolved = torch.device("cuda", int(local_rank))
        torch.cuda.set_device(resolved)
        return resolved
    return torch.device("cpu")


def _dist_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _shutdown_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _epoch_result_dict(result: EpochResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "loss": float(result.loss),
        "steps": int(result.steps),
        "metrics": {key: float(value) for key, value in dict(result.metrics).items()},
    }


def _jsonable_epoch_row(row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "epoch": int(row.get("epoch", 0)),
        "train_seconds": float(row.get("train_seconds", 0.0)),
        "train_seconds_cumulative": float(row.get("train_seconds_cumulative", 0.0)),
        "train": _epoch_result_dict(row.get("train")),
    }
    if "prepack_seconds" in row:
        out["prepack_seconds"] = float(row.get("prepack_seconds", 0.0))
    if "train_compute_seconds" in row:
        out["train_compute_seconds"] = float(row.get("train_compute_seconds", 0.0))
    return out


def _fit_eval_row_dict(row: Mapping[str, Any]) -> dict[str, Any]:
    out = {
        "epoch": int(row.get("epoch", 0)),
        "seconds": float(row.get("seconds", 0.0)),
        "train_seconds": float(row.get("train_seconds", 0.0)),
        "train_seconds_cumulative": float(row.get("train_seconds_cumulative", 0.0)),
        "train": _epoch_result_dict(row.get("train")),
        "eval": _epoch_result_dict(row.get("eval")),
    }
    if row.get("mid_eval") is not None:
        out["mid_eval"] = _epoch_result_dict(row.get("mid_eval"))
        out["mid_eval_seconds"] = float(row.get("mid_eval_seconds", 0.0))
    if row.get("mid_evals") is not None:
        out["mid_evals"] = [
            {
                "step": int(item.get("step", 0)),
                "seconds": float(item.get("seconds", 0.0)),
                "eval": _epoch_result_dict(item.get("eval")),
            }
            for item in row.get("mid_evals", ())
        ]
    return out


def _mid_epoch_eval_steps(
    store: StoreBundle,
    *,
    mode: BatchMode | None,
    split: str,
    sampler_options: Mapping[str, Any] | None,
    count: int,
) -> tuple[int, ...]:
    total = _mid_epoch_eval_total_steps(store, mode=mode, split=split, sampler_options=sampler_options)
    if total <= 0:
        return ()
    count = max(1, int(count))
    if count == 1:
        return (max(1, int(total + 1) // 2),)
    steps = [max(1, (total * idx + count - 1) // count) for idx in range(1, count + 1)]
    return tuple(sorted(set(int(v) for v in steps if int(v) > 0)))


def _mid_epoch_eval_step(
    store: StoreBundle,
    *,
    mode: BatchMode | None,
    split: str,
    sampler_options: Mapping[str, Any] | None,
) -> int:
    steps = _mid_epoch_eval_steps(store, mode=mode, split=split, sampler_options=sampler_options, count=2)
    return int(steps[0]) if steps else 0


def _mid_epoch_eval_total_steps(
    store: StoreBundle,
    *,
    mode: BatchMode | None,
    split: str,
    sampler_options: Mapping[str, Any] | None,
) -> int:
    limit = int((sampler_options or {}).get("max_batches_per_epoch", 0) or 0)
    if limit <= 0 and _is_node_prediction_options(sampler_options):
        limit = _node_label_batch_count(store, split=split, sampler_options=sampler_options)
    if limit <= 0 and str(mode or "").strip().lower() == "event":
        view = getattr(store.graph, "event_view", {})
        batch_size = int(
            (sampler_options or {}).get("edge_batch_size", 0)
            or (sampler_options or {}).get("event_batch_size", 0)
            or 0
        )
        if batch_size > 0 and isinstance(view, Mapping):
            from starrygl.executor.runtime.event import _edge_event_split_ptr

            ptr = _edge_event_split_ptr(view, split=split, sampler_options=sampler_options)
            if isinstance(ptr, torch.Tensor) and ptr.dim() == 2 and int(ptr.shape[-1]) == 2:
                lengths = (ptr[:, 1].long() - ptr[:, 0].long()).clamp_min(0)
                local = int(((lengths + batch_size - 1) // batch_size).sum().item())
                limit = _dist_max_int(local)
        ptr = None
        if limit <= 0 and isinstance(view, Mapping):
            ptr = view.get("split_time_ptr_2", {}).get(split)
            if ptr is None:
                ptr = view.get("time_ptr_2")
        if isinstance(ptr, torch.Tensor):
            if ptr.dim() == 2 and int(ptr.shape[-1]) == 2:
                non_empty = ptr[:, 0].long() != ptr[:, 1].long()
                limit = int(non_empty.sum().item())
            else:
                limit = int(ptr.shape[0])
    if limit <= 0:
        return 0
    return int(limit)


def _is_node_prediction_options(sampler_options: Mapping[str, Any] | None) -> bool:
    return str((sampler_options or {}).get("_task_name", "")).strip().lower() == "node_prediction"


def _fit_eval_progress(sampler_options: Mapping[str, Any] | None, message: str) -> None:
    if int((sampler_options or {}).get("progress_every", 0) or 0) <= 0:
        return
    rank = int(dist.get_rank()) if dist.is_available() and dist.is_initialized() else -1
    print(f"[starrygl.fit_evaluate] rank={rank} {message}", flush=True)


def _with_task_name_option(
    sampler_options: Mapping[str, Any] | None,
    task: StarryTask,
) -> Mapping[str, Any] | None:
    name = str(getattr(task, "name", "")).strip()
    if not name:
        return sampler_options
    out = dict(sampler_options or {})
    out.setdefault("_task_name", name)
    return out


def _node_label_batch_count(
    store: StoreBundle,
    *,
    split: str,
    sampler_options: Mapping[str, Any] | None,
) -> int:
    labels = getattr(store, "labels", None)
    split_tensor = getattr(labels, "node_label_split", None)
    if not isinstance(split_tensor, torch.Tensor):
        return 0
    split_id = {"train": 0, "val": 1, "test": 2}.get(str(split).strip().lower())
    if split_id is None:
        return 0
    batch_size = int(
        (sampler_options or {}).get("node_label_batch_size", 0)
        or (sampler_options or {}).get("batch_size", 0)
        or 3000
    )
    local_rows = int((split_tensor == int(split_id)).sum().item())
    local_batches = int(math.ceil(local_rows / max(1, batch_size))) if local_rows > 0 else 0
    return _dist_max_int(local_batches)


def _dist_max_int(value: int) -> int:
    value = int(value)
    if not (dist.is_available() and dist.is_initialized()):
        return max(0, value)
    backend = str(dist.get_backend()).lower()
    if backend == "nccl":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", torch.cuda.current_device())))
    else:
        device = torch.device("cpu")
    tensor = torch.tensor([max(0, value)], dtype=torch.long, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return int(tensor.item())


def _parse_chunk_decay(pattern: str, *, chunk_count: int, snaps_count: int, fulls_count: int) -> tuple[int, ...]:
    chunk_count = int(chunk_count)
    snaps_count = int(snaps_count)
    fulls_count = int(fulls_count)
    if chunk_count < 1:
        raise ValueError("chunks_per_rank must be >= 1 for chunk_decay parsing")
    if fulls_count < 1:
        raise ValueError("num_full_snapshots must be >= 1 for chunk_decay parsing")
    if fulls_count > snaps_count:
        raise ValueError("num_full_snapshots must be <= snaps_count for chunk_decay parsing")
    decay_count = int(snaps_count - fulls_count)
    if decay_count <= 0:
        return ()
    text = str(pattern).strip()
    mode = text.split(":", 1)[0].strip().lower()
    if mode == "auto":
        if ":" not in text:
            raise ValueError("auto chunk_decay must use auto:<ratio>")
        ratio = max(0.0, min(float(text.split(":", 1)[1]), 1.0))
        alpha = ratio ** (1.0 / decay_count)
        return tuple(max(0, min(round(chunk_count * (alpha ** i)), chunk_count)) for i in range(1, decay_count + 1))
    if mode == "half":
        return tuple(max(0, min(round(chunk_count * (0.5 ** i)), chunk_count)) for i in range(1, decay_count + 1))
    values: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        number = float(item)
        if 0.0 <= number <= 1.0 and ("." in item or "e" in item.lower()):
            values.append(max(0, min(round(chunk_count * number), chunk_count)))
        else:
            values.append(max(0, min(int(round(number)), chunk_count)))
    if len(values) != decay_count:
        raise ValueError(f"chunk_decay must provide {decay_count} values for snaps_count={snaps_count}, fulls_count={fulls_count}")
    for left, right in zip(values, values[1:]):
        if left < right:
            raise ValueError("chunk_decay values must be non-increasing")
    return tuple(values)


def maybe_build_model_from_config(config: Mapping[str, Any]) -> StarryModel | None:
    data = dict(config)
    if "name" not in data and "model" not in data:
        return None
    if "in_dim" not in data and "input_dim" not in data:
        return None
    return build_model_from_config(data)


def build_task_from_config(config: Mapping[str, Any]) -> StarryTask:
    data = dict(config)
    name = str(data.get("name", "edge_prediction")).strip().lower()
    if name == "edge_prediction":
        return EdgePredictionTask()
    if name == "edge_label_prediction":
        return EdgeLabelPredictionTask(loss=str(data.get("loss", "bce")))
    if name in {"node_prediction", "node_classification"}:
        return NodePredictionTask(loss=str(data.get("loss", "cross_entropy")))
    if name == "node_regression":
        return NodePredictionTask(loss=str(data.get("loss", "mse")))
    raise ValueError(f"unsupported task: {name!r}")


def _with_config_random_features(graph_data):
    meta = graph_data.meta if isinstance(graph_data.meta, Mapping) else {}
    node_feat = graph_data.node_feat
    edge_feat = graph_data.edge_feat
    node_dim = int(meta.get("random_node_feat_dim", 0) or 0)
    edge_dim = int(meta.get("random_edge_feat_dim", 0) or 0)
    if node_feat is None and node_dim > 0:
        generator = torch.Generator(device="cpu").manual_seed(int(meta.get("random_node_feat_seed", 0) or 0))
        node_feat = torch.randn(int(graph_data.num_nodes), node_dim, generator=generator, dtype=torch.float32)
    if edge_feat is None and edge_dim > 0:
        generator = torch.Generator(device="cpu").manual_seed(int(meta.get("random_edge_feat_seed", 0) or 0))
        edge_feat = torch.randn(int(graph_data.edge_ids.numel()), edge_dim, generator=generator, dtype=torch.float32)
    if node_feat is graph_data.node_feat and edge_feat is graph_data.edge_feat:
        return graph_data
    return replace(graph_data, node_feat=node_feat, edge_feat=edge_feat)


def _event_snapshot_time_ptr_2(*, edge_count: int, bins: int) -> torch.Tensor:
    bins = max(1, int(bins))
    edges = max(0, int(edge_count))
    boundaries = torch.linspace(0, edges, steps=bins + 1).round().long()
    return torch.stack((torch.zeros(bins, dtype=torch.long), boundaries[1:]), dim=1).contiguous()


def _snapshot_ptr_from_time_ptr_2(time_ptr_2: torch.Tensor) -> torch.Tensor:
    ptr = torch.as_tensor(time_ptr_2, dtype=torch.long).reshape(-1, 2)
    if int(ptr.numel()) == 0:
        return torch.tensor([0], dtype=torch.long)
    return torch.cat((ptr[:1, 0], ptr[:, 1]), dim=0).long().contiguous()


def _snapshot_degree_features(
    *,
    src: torch.Tensor,
    dst: torch.Tensor,
    weight: torch.Tensor | None,
    ptr: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    windows = torch.as_tensor(ptr, dtype=torch.long).reshape(-1, 2)
    out = torch.zeros((int(windows.shape[0]), int(num_nodes), 2), dtype=torch.float32)
    edge_weight = torch.ones(int(src.numel()), dtype=torch.float32) if weight is None else weight.to(dtype=torch.float32).cpu()
    src_cpu = src.to(dtype=torch.long).cpu()
    dst_cpu = dst.to(dtype=torch.long).cpu()
    for idx, (begin, end) in enumerate(windows.tolist()):
        if int(end) <= int(begin):
            continue
        rows = torch.arange(int(begin), int(end), dtype=torch.long)
        w = edge_weight.index_select(0, rows)
        out[idx, :, 0].index_add_(0, dst_cpu.index_select(0, rows), w)
        out[idx, :, 1].index_add_(0, src_cpu.index_select(0, rows), w)
    return out


def _split_from_time_ptr_2(edge_count: int, time_ptr_2: torch.Tensor) -> torch.Tensor:
    out = torch.full((int(edge_count),), 2, dtype=torch.uint8)
    ptr = torch.as_tensor(time_ptr_2, dtype=torch.long).reshape(-1, 2)
    if int(ptr.shape[0]) == 0:
        return out
    train_end = max(1, int(math.ceil(float(ptr.shape[0]) * 0.6)))
    val_end = max(train_end, int(math.ceil(float(ptr.shape[0]) * 0.8)))
    for idx, (begin, end) in enumerate(ptr.tolist()):
        split = 0 if idx < train_end else 1 if idx < val_end else 2
        out[int(begin) : int(end)] = int(split)
    return out


def _hot_node_ids(num_nodes: int, config: Mapping[str, Any]) -> torch.Tensor:
    if int(num_nodes) <= 0:
        return torch.empty(0, dtype=torch.long)
    topk = config.get("hot_topk")
    if topk is not None:
        count = min(int(num_nodes), max(0, int(topk)))
    else:
        ratio = float(config.get("hot_ratio", 0.0))
        count = int(math.ceil(float(num_nodes) * max(0.0, min(1.0, ratio))))
    return torch.arange(int(count), dtype=torch.long)


def _preserve_replica_history(runtime: Mapping[str, Any]) -> bool:
    mode = str(runtime.get("memory_sync_mode", "")).strip().lower()
    return "memshare" in mode or "shared_hot" in mode


def _normalize_snapshot_prepare_source(source: dict[str, Any]) -> dict[str, Any]:
    nested = source.get("source")
    if isinstance(nested, Mapping):
        merged = dict(nested)
        merged.update({k: v for k, v in source.items() if k != "source"})
        source = merged
    dataset = source.get("dataset")
    if not isinstance(dataset, list):
        return source
    src_parts: list[torch.Tensor] = []
    dst_parts: list[torch.Tensor] = []
    ts_parts: list[torch.Tensor] = []
    feat_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    cursor = 0
    ptr = [0]
    num_nodes = int(source.get("num_nodes", 0) or 0)
    for snapshot_id, item in enumerate(dataset):
        if not isinstance(item, Mapping):
            continue
        edge_index = torch.as_tensor(item.get("edge_index", torch.empty((2, 0), dtype=torch.long)), dtype=torch.long)
        if edge_index.dim() != 2:
            raise ValueError("snapshot dataset edge_index must be rank-2")
        if int(edge_index.size(0)) < 2 and int(edge_index.size(1)) >= 2:
            edge_index = edge_index.t()
        src = edge_index[0].long().reshape(-1)
        dst = edge_index[1].long().reshape(-1)
        count = int(src.numel())
        src_parts.append(src)
        dst_parts.append(dst)
        ts_parts.append(torch.full((count,), float(snapshot_id), dtype=torch.float32))
        cursor += count
        ptr.append(cursor)
        x = item.get("x")
        y = item.get("y")
        if x is not None:
            feat = torch.as_tensor(x)
            feat_parts.append(feat)
            num_nodes = max(num_nodes, int(feat.shape[0]))
        if y is not None:
            label = torch.as_tensor(y)
            label_parts.append(label)
            num_nodes = max(num_nodes, int(label.shape[0]))
    out = {k: v for k, v in source.items() if k != "dataset"}
    if src_parts:
        out["src"] = torch.cat(src_parts, dim=0).long().contiguous()
        out["dst"] = torch.cat(dst_parts, dim=0).long().contiguous()
        out["ts"] = torch.cat(ts_parts, dim=0).float().contiguous()
        out["edge_ids"] = torch.arange(int(out["src"].numel()), dtype=torch.long)
        out["time_ptr_2"] = torch.tensor([[ptr[i], ptr[i + 1]] for i in range(len(ptr) - 1)], dtype=torch.long)
    else:
        out["src"] = torch.empty(0, dtype=torch.long)
        out["dst"] = torch.empty(0, dtype=torch.long)
        out["ts"] = torch.empty(0, dtype=torch.float32)
        out["edge_ids"] = torch.empty(0, dtype=torch.long)
        out["time_ptr_2"] = torch.empty((0, 2), dtype=torch.long)
    out["num_nodes"] = int(num_nodes)
    if feat_parts:
        out["node_feat"] = torch.stack(feat_parts, dim=0).contiguous()
        out["node_feat_time_varying"] = True
    if label_parts:
        out["node_label"] = torch.stack(label_parts, dim=0).contiguous()
        out["node_label_time_varying"] = True
    return out


def _infer_input_dim(store: StoreBundle | None) -> int:
    if store is None:
        raise ValueError("model config requires in_dim when no store is available")
    feature = store.features.node_features.get("x")
    if feature is None:
        return 0
    return int(feature.shape[-1]) if feature.dim() > 1 else 1


def _infer_edge_dim(store: StoreBundle | None) -> int:
    if store is None:
        return 0
    feature = store.features.edge_features.get("edge")
    if feature is None:
        return 0
    return int(feature.shape[-1]) if feature.dim() > 1 else 1


def _infer_node_output_dim(store: StoreBundle | None, *, loss: str = "cross_entropy") -> int | None:
    if store is None:
        return None
    labels = getattr(store, "labels", None)
    value = getattr(labels, "node_label", None)
    if not isinstance(value, torch.Tensor) or int(value.numel()) == 0:
        return None
    if str(loss).strip().lower() == "mse":
        return int(value.shape[-1]) if value.dim() > 1 else 1
    if value.dim() > 1:
        return int(value.shape[-1])
    return int(value.long().amax().item()) + 1


def _prepare_partition_backend(value: str) -> str:
    name = str(value).strip().lower().replace("-", "_")
    if name in {"speed_partition", "speed"}:
        return "speed_partition"
    if name in {"round_robin", "roundrobin"}:
        return "round_robin"
    if name in {"node_id_chunk_balance", "chunk_balance", "metis", "metis_chunk"}:
        return "speed_partition"
    return name


def _bind_predict_state_comm(state_manager: object | Mapping[str, object] | None, comm: CommScheduler) -> None:
    if state_manager is None:
        return
    managers = state_manager.values() if isinstance(state_manager, Mapping) else (state_manager,)
    for manager in managers:
        if hasattr(manager, "comm") and getattr(manager, "comm") is None:
            setattr(manager, "comm", comm)


def _reset_epoch_state(state_manager: object | Mapping[str, object] | None, model: StarryModel) -> None:
    if state_manager is not None:
        managers = state_manager.values() if isinstance(state_manager, Mapping) else (state_manager,)
        for manager in managers:
            reset = getattr(manager, "reset", None)
            if callable(reset):
                reset()
    clear_filter = getattr(model, "clear_filter", None)
    if callable(clear_filter):
        clear_filter()


@contextmanager
def _preserve_state(state_manager: object | Mapping[str, object] | None):
    snapshot: list[tuple[object, dict[str, Any]]] = []
    managers = state_manager.values() if isinstance(state_manager, Mapping) else (state_manager,)
    seen: set[int] = set()
    if state_manager is not None:
        for manager in managers:
            _collect_state_snapshots(manager, snapshot, seen)
    try:
        yield
    finally:
        for manager, state in reversed(snapshot):
            for name in ("values", "timestamps", "versions", "count", "increment"):
                saved = state.get(name)
                current = getattr(manager, name, None)
                if isinstance(saved, torch.Tensor) and isinstance(current, torch.Tensor):
                    if current.shape == saved.shape:
                        current.copy_(saved.to(device=current.device, dtype=current.dtype))
                    else:
                        setattr(manager, name, saved.to(device=current.device, dtype=current.dtype).clone())
            if "commit_count" in state and hasattr(manager, "commit_count"):
                setattr(manager, "commit_count", int(state["commit_count"]))
            if "pending" in state and isinstance(getattr(manager, "pending", None), list):
                getattr(manager, "pending").clear()
                getattr(manager, "pending").extend(state["pending"])


def _collect_state_snapshots(manager: object | None, out: list[tuple[object, dict[str, Any]]], seen: set[int]) -> None:
    if manager is None or id(manager) in seen:
        return
    seen.add(id(manager))
    state: dict[str, Any] = {}
    for name in ("values", "timestamps", "versions"):
        value = getattr(manager, name, None)
        if isinstance(value, torch.Tensor):
            state[name] = value.detach().clone()
    if hasattr(manager, "commit_count"):
        state["commit_count"] = int(getattr(manager, "commit_count"))
    pending = getattr(manager, "pending", None)
    if isinstance(pending, list):
        state["pending"] = list(pending)
    out.append((manager, state))
    for attr in ("memory_manager", "shared_manager", "mailbox_manager", "shared_mailbox_manager", "change_filter"):
        _collect_state_snapshots(getattr(manager, attr, None), out, seen)
    for name in ("count", "increment"):
        value = getattr(manager, name, None)
        if isinstance(value, torch.Tensor):
            state[name] = value.detach().clone()


def _artifacts_match_world(root: str | Path, world_size: int) -> bool:
    path = Path(root)
    prepare_path = path / "prepare.pt"
    if not prepare_path.exists():
        return False
    for rank in range(int(world_size)):
        if not (path / f"feature_{rank:03d}.pt").exists():
            return False
    try:
        prepare = torch.load(str(prepare_path), map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        return False
    meta = prepare.get("meta", {}) if isinstance(prepare, Mapping) else {}
    if int(meta.get("world_size", 1)) != int(world_size):
        return False
    if bool(meta.get("graph_shards", False)):
        for rank in range(int(world_size)):
            if not (path / f"graph_{rank:03d}.pt").exists():
                return False
        return True
    views = prepare.get("snapshot_csc_views", ()) if isinstance(prepare, Mapping) else ()
    events = prepare.get("event_views", ()) if isinstance(prepare, Mapping) else ()
    return len(views) >= int(world_size) or len(events) >= int(world_size)


def _clear_cuda_cache_for_eval(device: str | torch.device | None, sampler_options: Mapping[str, Any] | None) -> None:
    if not torch.cuda.is_available():
        return
    if not bool((sampler_options or {}).get("clear_cuda_cache_before_eval", True)):
        return
    resolved = torch.device(device) if device is not None else torch.device("cuda")
    if resolved.type == "cuda":
        torch.cuda.empty_cache()


def _release_train_memory_for_eval(
    optimizer: torch.optim.Optimizer | None,
    device: str | torch.device | None,
    sampler_options: Mapping[str, Any] | None,
) -> None:
    if not bool((sampler_options or {}).get("release_train_memory_before_eval", True)):
        return
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    gc.collect()
    if torch.cuda.is_available():
        resolved = torch.device(device) if device is not None else torch.device("cuda")
        if resolved.type == "cuda":
            torch.cuda.synchronize(resolved)


__all__ = ["Trainer", "build_model_from_config", "build_task_from_config", "maybe_build_model_from_config"]
