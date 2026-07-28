from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.distributed as dist

import starrygl as sg
from starrygl.executor.runtime.sampling import build_native_event_sampler
from starrygl.executor.runtime.trainer import build_model_from_config, build_task_from_config
from starrygl.utils.affinity import maybe_bind_local_rank_cpu_affinity

from .dtdg_benchmark import _barrier, _device, _epoch_jsonl_callback, _init_dist, _row_dict, _state_profile
from .gdelt_node_predict import (
    _artifacts_exist,
    _build_ctdg_state_manager,
    _cache_node_features_on_device,
    _cache_edge_features_on_device,
    _enable_edge_feature_read_cache,
    _enable_node_feature_read_cache,
    _edge_dim,
    _feature_cache_on_device,
    _load_config,
    _node_feature_dim,
    _replicate_edge_features_cpu,
    _replicate_node_features_cpu,
    _runtime_sampling_config,
)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if bool(args.prepare_only):
        config = _load_config(args.config)
        trainer = sg.from_config(config, artifact_root=args.artifact_root)
        world_size = int(args.prepare_world_size)
        trainer.prepare(save=True, artifact_root=args.artifact_root, world_size=world_size)
        print(json.dumps({"prepared": {"artifact_root": str(args.artifact_root), "world_size": world_size}}, sort_keys=True), flush=True)
        return 0

    rank, world_size, local_rank = _init_dist(args)
    affinity = maybe_bind_local_rank_cpu_affinity(local_rank=local_rank)
    device = _device(args.device, local_rank)
    print(
        json.dumps(
            {
                "starrygl.gdelt_edge_predict.start": {
                    "rank": int(rank),
                    "world_size": int(world_size),
                    "local_rank": int(local_rank),
                    "device": str(device),
                    "cuda_current_device": int(torch.cuda.current_device()) if device.type == "cuda" else None,
                    "cpu_affinity": affinity,
                }
            },
            sort_keys=True,
        ),
        flush=True,
    )
    torch.manual_seed(int(args.seed) + int(rank))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed) + int(rank))

    stage_t0 = time.perf_counter()
    config = _load_config(args.config)
    stage_t0 = _stage_log("load_config", rank=rank, previous=stage_t0)
    sampling_config = _runtime_sampling_config(config)
    stage_t0 = _stage_log("runtime_sampling_config", rank=rank, previous=stage_t0)
    trainer = sg.from_config(config, artifact_root=args.artifact_root)
    stage_t0 = _stage_log("from_config", rank=rank, previous=stage_t0)
    if int(rank) == 0 and (bool(args.prepare) or not _artifacts_exist(args.artifact_root, world_size)):
        trainer.prepare(save=True, artifact_root=args.artifact_root, world_size=world_size)
    stage_t0 = _stage_log("prepare_check", rank=rank, previous=stage_t0)
    _barrier()
    stage_t0 = _stage_log("post_prepare_barrier", rank=rank, previous=stage_t0)

    store = sg.load_starrygl_store(
        args.artifact_root,
        rank=rank,
        map_location="cpu",
        mmap=bool(args.mmap),
        feature_mmap=bool(args.feature_mmap),
        require_label=False,
        load_temporal_csr=False,
    )
    stage_t0 = _stage_log("load_store", rank=rank, previous=stage_t0)
    if bool(args.replicate_node_features):
        _replicate_node_features_cpu(store, args.artifact_root, world_size=world_size, mmap=bool(args.mmap))
        stage_t0 = _stage_log("replicate_node_features", rank=rank, previous=stage_t0)
    if bool(args.replicate_edge_features):
        _replicate_edge_features_cpu(store, args.artifact_root, world_size=world_size, mmap=bool(args.mmap))
        stage_t0 = _stage_log("replicate_edge_features", rank=rank, previous=stage_t0)
    feature_cache_on_device = _feature_cache_on_device(args, world_size)
    if feature_cache_on_device and bool(args.cache_node_features):
        _cache_node_features_on_device(store, device)
        stage_t0 = _stage_log("cache_node_features_on_device", rank=rank, previous=stage_t0)
    if bool(args.node_feature_read_cache):
        _enable_node_feature_read_cache(store, device)
        stage_t0 = _stage_log("enable_node_feature_read_cache", rank=rank, previous=stage_t0)
    if feature_cache_on_device and bool(args.cache_edge_features):
        _cache_edge_features_on_device(store, device, as_float32=bool(args.edge_feature_float32))
        stage_t0 = _stage_log("cache_edge_features_on_device", rank=rank, previous=stage_t0)
    if bool(args.edge_feature_read_cache):
        _enable_edge_feature_read_cache(store, device, capacity=int(args.edge_feature_read_cache_capacity))
        stage_t0 = _stage_log("enable_edge_feature_read_cache", rank=rank, previous=stage_t0)
    model_cfg = _model_config_for_edge(dict(trainer.model_config), store, shared_hot=bool(args.shared_hot_cache))
    trainer.model_config = model_cfg
    trainer.model = None
    stage_t0 = _stage_log("model_config", rank=rank, previous=stage_t0)
    model = build_model_from_config(model_cfg, store=store).to(device)
    stage_t0 = _stage_log("build_model", rank=rank, previous=stage_t0)
    task = build_task_from_config(trainer.task)
    stage_t0 = _stage_log("build_task", rank=rank, previous=stage_t0)
    optimizer = trainer._optimizer(model)
    stage_t0 = _stage_log("build_optimizer", rank=rank, previous=stage_t0)
    comm = sg.CommScheduler()
    stage_t0 = _stage_log("build_comm", rank=rank, previous=stage_t0)
    state_manager = _build_ctdg_state_manager(
        store,
        model=model,
        device=device,
        comm=comm,
        shared_hot=bool(args.shared_hot_cache),
        shared_flush_interval=int(args.shared_flush_interval),
        shared_cosine_threshold=float(args.shared_cosine_threshold),
        skip_remote_non_hot_owner_commit=bool(args.skip_remote_non_hot_owner_commit),
        epoch_stale_memory=bool(args.epoch_stale_memory),
        stale_miss_fallback=str(args.stale_miss_fallback),
    )
    stage_t0 = _stage_log("build_state_manager", rank=rank, previous=stage_t0)
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed) + int(rank))
    eval_generator = torch.Generator(device="cpu").manual_seed(int(args.eval_seed) + int(rank))
    callback = _epoch_jsonl_callback(args.epoch_jsonl) if int(rank) == 0 and args.epoch_jsonl is not None else None

    event_policy = _resolve_event_policy(args, config, model_cfg)
    sampler_policy = _resolve_sampler_policy(args, sampling_config)
    stage_t0 = _stage_log("resolve_policies", rank=rank, previous=stage_t0)
    train_sampler_options = _sampler_options(
        args,
        train=True,
        sampling_config=sampling_config,
        event_policy=event_policy,
        sampler_policy=sampler_policy,
        model_config=model_cfg,
        world_size=world_size,
    )
    stage_t0 = _stage_log("train_sampler_options", rank=rank, previous=stage_t0)
    eval_sampler_options = _sampler_options(
        args,
        train=False,
        sampling_config=sampling_config,
        event_policy=event_policy,
        sampler_policy=sampler_policy,
        model_config=model_cfg,
        world_size=world_size,
    )
    stage_t0 = _stage_log("eval_sampler_options", rank=rank, previous=stage_t0)
    if bool(args.warm_native_sampler):
        _warm_native_event_sampler(
            store,
            event_policy=event_policy,
            fanouts=tuple(int(v) for v in args.fanouts) if args.fanouts else None,
            num_layers=_num_layers_from_config(config, model_cfg),
            sampler_options=train_sampler_options,
        )
        stage_t0 = _stage_log("warm_native_sampler", rank=rank, previous=stage_t0)
        _barrier()
        stage_t0 = _stage_log("post_warm_barrier", rank=rank, previous=stage_t0)
    stage_t0 = _stage_log("fit_evaluate_start", rank=rank, previous=stage_t0)
    rows = trainer.fit_evaluate(
        store=store,
        model=model,
        task=task,
        optimizer=optimizer,
        epochs=int(args.epochs),
        mode="event",
        train_split=args.train_split,
        eval_split=args.eval_split,
        policy=event_policy,
        fanouts=tuple(int(v) for v in args.fanouts) if args.fanouts else None,
        sampler_options=train_sampler_options,
        eval_sampler_options=eval_sampler_options,
        num_negatives=int(args.num_negatives),
        state_manager=state_manager,
        generator=generator,
        eval_generator=eval_generator,
        comm=comm,
        device=device,
        eval_every=int(args.eval_every),
        eval_replay_splits=tuple(args.eval_replay_splits),
        mid_eval=bool(args.mid_eval_count > 0),
        mid_eval_count=int(args.mid_eval_count),
        mid_eval_split=args.mid_eval_split,
        mid_eval_replay_splits=tuple(args.mid_eval_replay_splits),
        train_compute_metrics=bool(args.train_compute_metrics),
        epoch_callback=callback,
    )
    out = {
        "rank": int(rank),
        "world_size": int(world_size),
        "dataset": "GDELT",
        "model": str(model_cfg.get("name", "")),
        "model_config": {
            "in_dim": int(model_cfg.get("in_dim", 0) or 0),
            "edge_dim": int(model_cfg.get("edge_dim", 0) or 0),
            "hidden_dim": int(model_cfg.get("hidden_dim", 0) or 0),
        },
        "task": str(trainer.task.get("name", "")),
        "policy": str(event_policy),
        "sampler_policy": str(sampler_policy),
        "artifact_root": str(args.artifact_root),
        "epochs": [_row_dict(row) for row in rows],
        "state_profile": _state_profile(state_manager),
    }
    if int(rank) == 0:
        print(json.dumps({"result": out}, sort_keys=True), flush=True)
    _barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    return 0


def _stage_log(name: str, *, rank: int, previous: float) -> float:
    now = time.perf_counter()
    print(
        json.dumps(
            {
                "starrygl.gdelt_edge_predict.stage": {
                    "rank": int(rank),
                    "stage": str(name),
                    "seconds": float(now - previous),
                }
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return now


def _model_config_for_edge(model: dict[str, Any], store: sg.StoreBundle, *, shared_hot: bool = False) -> dict[str, Any]:
    node_dim = _node_feature_dim(store)
    if node_dim > 0 and int(model.get("in_dim", 0) or 0) <= 0:
        model["in_dim"] = int(node_dim)
    edge_dim = _edge_dim(store)
    if edge_dim > 0 and int(model.get("edge_dim", 0) or 0) <= 0:
        model["edge_dim"] = int(edge_dim)
    name = str(model.get("name", model.get("model", ""))).strip().lower()
    if bool(shared_hot) and name in {"tgn", "apan", "jodie"}:
        hot = store.graph.partition.get("hot_node_ids")
        hot_rows = int(hot.numel()) if isinstance(hot, torch.Tensor) else 0
        if hot_rows > 0:
            model.setdefault("memory_filter", True)
            model.setdefault("filter_num_rows", hot_rows)
    return model


_ENDPOINT_MEMORY_EDGE_MODELS = {"apan", "jodie"}


def _model_name(model: Mapping[str, Any]) -> str:
    return str(model.get("name", model.get("model", ""))).strip().lower()


def _resolve_event_policy(args: argparse.Namespace, config: Mapping[str, Any], model: Mapping[str, Any]) -> str:
    if args.policy is not None:
        return str(args.policy)
    if _model_name(model) in _ENDPOINT_MEMORY_EDGE_MODELS:
        return "event_window"
    runtime = config.get("runtime", {})
    if isinstance(runtime, Mapping):
        value = runtime.get("policy", runtime.get("materialize_policy"))
        if value is not None:
            return str(value)
    return "neighbor_sample"


def _resolve_sampler_policy(args: argparse.Namespace, sampling_config: Mapping[str, Any] | None) -> str:
    if args.sampler_policy is not None:
        return str(args.sampler_policy)
    if isinstance(sampling_config, Mapping):
        value = sampling_config.get("sampler_policy", sampling_config.get("policy"))
        if value is not None:
            return str(value)
    return "boundary_uniform_sampling"


def _sampler_options(
    args: argparse.Namespace,
    *,
    train: bool,
    sampling_config: Mapping[str, Any] | None = None,
    event_policy: str,
    sampler_policy: str,
    model_config: Mapping[str, Any],
    world_size: int = 4,
) -> dict[str, Any]:
    limit = int(args.max_batches_per_epoch if train else args.max_eval_batches)
    skip = int(args.skip_batches_per_epoch if train else args.skip_eval_batches)
    out: dict[str, Any] = dict(sampling_config or {})
    out.update(
        {
            "policy": str(sampler_policy),
            "workers": int(args.sampler_workers),
            "negative_local_prob": float(args.train_negative_local_prob if train else 0.0),
            "negative_global_prob": float(args.train_negative_global_prob if train else 1.0),
            "negative_global_pool": "remote_dst" if train else "global_dst",
            "remote_positive_keep_prob": float(args.train_remote_positive_keep_prob if train else 1.0),
            "eval_negative_dst_pool": "global_dst",
            "edge_batch_size": int(args.edge_batch_size),
            "drop_last": bool(args.train_drop_last) if train else False,
            "edge_runtime_split": bool(args.edge_runtime_split),
            "edge_split_train_ratio": float(args.edge_split_train_ratio),
            "edge_split_val_ratio": float(args.edge_split_val_ratio),
            "deduplicate_roots": True,
            "defer_node_feature_finish": bool(args.defer_feature_finish),
            "defer_event_feature_launch": bool(args.defer_event_feature_launch) if train else False,
            "defer_state_hydrate": bool(args.defer_state_hydrate),
            "prefetch_state_hydrate": bool(args.prefetch_state_hydrate),
            "prefetch_move_batch": bool(args.prefetch_move_batch),
            "access_pipeline": bool(args.access_pipeline) if train else False,
            "access_pipeline_depth": int(args.access_pipeline_depth),
            "access_pipeline_prelaunch_counts": bool(args.access_pipeline_prelaunch_counts) if train else False,
            "access_pipeline_stage_state_hydrate": bool(args.access_pipeline_stage_state_hydrate) if train else False,
            "access_pipeline_launched_queue": bool(args.access_pipeline_launched_queue) if train else False,
            "stage_event_feature_reads": bool(args.stage_event_feature_reads) if train else False,
            "stage_event_remote_route": bool(args.stage_event_remote_route) if train else False,
            "stage_pos_edge_features": bool(args.stage_pos_edge_features) if train else False,
            "reuse_sampled_edge_ids_for_features": bool(args.reuse_sampled_edge_ids_for_features),
            "lookahead_feature_counts": bool(args.lookahead_feature_counts) if train else False,
            "feature_cache_on_device": _feature_cache_on_device(args, world_size),
            "final_shared_flush": bool(args.final_shared_flush) if train else True,
            "state_commit_wait_interval": int(args.state_commit_wait_interval if train else 1),
            "prefetch_windows": int(args.prefetch_windows if train else args.eval_prefetch_windows),
            "profile_runtime": bool(args.profile_runtime),
            "workload_summary": bool(args.workload_summary),
            "profile_output_dir": None if args.profile_output_dir is None else str(args.profile_output_dir),
            "profile_batch_topk": int(args.profile_batch_topk),
            "progress_every": int(args.progress_every),
        }
    )
    if str(event_policy) == "event_window":
        out["no_sample"] = True
    if str(args.negative_weight_correction).strip().lower() not in {"", "none"}:
        out["negative_weight_correction"] = str(args.negative_weight_correction)
    if limit > 0:
        out["max_batches_per_epoch"] = limit
    if skip > 0:
        out["skip_batches_per_epoch"] = skip
    return out


def _num_layers_from_config(config: Mapping[str, Any], model_config: Mapping[str, Any]) -> int:
    runtime = config.get("runtime", {})
    if isinstance(runtime, Mapping) and "num_layers" in runtime:
        return int(runtime["num_layers"])
    if "num_layers" in model_config:
        return int(model_config["num_layers"])
    return 1


def _warm_native_event_sampler(
    store: sg.StoreBundle,
    *,
    event_policy: str,
    fanouts: tuple[int, ...] | None,
    num_layers: int,
    sampler_options: Mapping[str, Any],
) -> None:
    if str(event_policy) != "neighbor_sample" or bool(sampler_options.get("no_sample", False)):
        return
    build_native_event_sampler(
        store,
        store.graph.event_view,
        fanouts=fanouts,
        num_layers=int(num_layers),
        options=sampler_options,
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StarryGL distributed GDELT edge prediction.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--prepare", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepare-world-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--sampler-policy", default=None)
    parser.add_argument("--sampler-workers", type=int, default=1)
    parser.add_argument("--fanouts", nargs="*", type=int, default=None)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--eval-replay-splits", nargs="*", default=())
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--mid-eval-count", type=int, default=0)
    parser.add_argument("--mid-eval-split", default=None)
    parser.add_argument("--mid-eval-replay-splits", nargs="*", default=())
    parser.add_argument("--num-negatives", type=int, default=1)
    parser.add_argument("--train-negative-local-prob", type=float, default=0.9)
    parser.add_argument("--train-negative-global-prob", type=float, default=0.1)
    parser.add_argument("--train-remote-positive-keep-prob", type=float, default=1.0)
    parser.add_argument("--negative-weight-correction", default="none")
    parser.add_argument("--edge-batch-size", type=int, default=3000)
    parser.add_argument("--train-drop-last", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--edge-runtime-split", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--edge-split-train-ratio", type=float, default=0.7)
    parser.add_argument("--edge-split-val-ratio", type=float, default=0.15)
    parser.add_argument("--max-batches-per-epoch", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--skip-batches-per-epoch", type=int, default=0)
    parser.add_argument("--skip-eval-batches", type=int, default=0)
    parser.add_argument("--prefetch-windows", type=int, default=1)
    parser.add_argument("--eval-prefetch-windows", type=int, default=1)
    parser.add_argument("--defer-feature-finish", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--defer-event-feature-launch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--defer-state-hydrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prefetch-state-hydrate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--prefetch-move-batch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--access-pipeline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--access-pipeline-depth", type=int, default=2)
    parser.add_argument("--access-pipeline-prelaunch-counts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--access-pipeline-stage-state-hydrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--access-pipeline-launched-queue", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage-event-feature-reads", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage-event-remote-route", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage-pos-edge-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reuse-sampled-edge-ids-for-features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lookahead-feature-counts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--shared-hot-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shared-flush-interval", type=int, default=1)
    parser.add_argument("--state-commit-wait-interval", type=int, default=1)
    parser.add_argument("--shared-cosine-threshold", type=float, default=0.7)
    parser.add_argument("--skip-remote-non-hot-owner-commit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epoch-stale-memory", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stale-miss-fallback", choices=("owner", "zero"), default="owner")
    parser.add_argument("--final-shared-flush", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-compute-metrics", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--profile-runtime", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--workload-summary", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--profile-output-dir", type=Path, default=None)
    parser.add_argument("--profile-batch-topk", type=int, default=20)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dist-backend", default=None)
    parser.add_argument("--mmap", action="store_true")
    parser.add_argument("--feature-mmap", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--replicate-node-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--replicate-edge-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--feature-cache-on-device", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--cache-node-features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--node-feature-read-cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cache-edge-features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--edge-feature-float32", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--edge-feature-read-cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--edge-feature-read-cache-capacity", type=int, default=4_000_000)
    parser.add_argument("--warm-native-sampler", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-seed", type=int, default=10007)
    parser.add_argument("--epoch-jsonl", type=Path, default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    code = main()
    os.sys.stdout.flush()
    os.sys.stderr.flush()
    os._exit(int(code))
