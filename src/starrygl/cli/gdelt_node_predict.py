from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.distributed as dist

import starrygl as sg
from starrygl.executor.runtime.trainer import build_model_from_config, build_task_from_config
from starrygl.utils.affinity import maybe_bind_local_rank_cpu_affinity

from .dtdg_benchmark import _barrier, _device, _epoch_jsonl_callback, _init_dist, _row_dict, _state_profile


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if bool(args.prepare_only):
        config = _load_config(args.config)
        trainer = sg.from_config(config, artifact_root=args.artifact_root)
        world_size = int(args.prepare_world_size)
        trainer.prepare(save=True, artifact_root=args.artifact_root, world_size=world_size)
        print(
            json.dumps(
                {
                    "prepared": {
                        "artifact_root": str(args.artifact_root),
                        "world_size": world_size,
                    }
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0

    rank, world_size, local_rank = _init_dist(args)
    affinity = maybe_bind_local_rank_cpu_affinity(local_rank=local_rank)
    device = _device(args.device, local_rank)
    print(
        json.dumps(
            {
                "starrygl.gdelt_node_predict.start": {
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

    config = _load_config(args.config)
    sampling_config = _runtime_sampling_config(config)
    trainer = sg.from_config(config, artifact_root=args.artifact_root)
    if int(rank) == 0 and (bool(args.prepare) or not _artifacts_exist(args.artifact_root, world_size)):
        trainer.prepare(save=True, artifact_root=args.artifact_root, world_size=world_size)
    _barrier()

    store = sg.load_starrygl_store(
        args.artifact_root,
        rank=rank,
        map_location="cpu",
        mmap=bool(args.mmap),
        require_label=True,
        load_temporal_csr=False,
    )
    if bool(args.replicate_node_features):
        _replicate_node_features_cpu(store, args.artifact_root, world_size=world_size, mmap=bool(args.mmap))
    if bool(args.replicate_edge_features):
        _replicate_edge_features_cpu(store, args.artifact_root, world_size=world_size, mmap=bool(args.mmap))
    feature_cache_on_device = _feature_cache_on_device(args, world_size)
    if feature_cache_on_device and bool(args.cache_node_features):
        _cache_node_features_on_device(store, device)
    if bool(args.node_feature_read_cache):
        _enable_node_feature_read_cache(store, device)
    if feature_cache_on_device and bool(args.cache_edge_features):
        _cache_edge_features_on_device(store, device, as_float32=bool(args.edge_feature_float32))
    model_cfg = _model_config_with_label_dim(dict(trainer.model_config), store, device=device, shared_hot=bool(args.shared_hot_cache))
    trainer.model_config = model_cfg
    trainer.model = None
    model = build_model_from_config(model_cfg, store=store).to(device)
    task = build_task_from_config(trainer.task)
    optimizer = trainer._optimizer(model)
    comm = sg.CommScheduler()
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
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed) + int(rank))
    eval_generator = torch.Generator(device="cpu").manual_seed(int(args.eval_seed) + int(rank))
    callback = _epoch_jsonl_callback(args.epoch_jsonl) if int(rank) == 0 and args.epoch_jsonl is not None else None

    rows = trainer.fit_evaluate(
        store=store,
        model=model,
        task=task,
        optimizer=optimizer,
        epochs=int(args.epochs),
        mode="event",
        train_split=args.train_split,
        eval_split=args.eval_split,
        policy=args.policy,
        fanouts=tuple(int(v) for v in args.fanouts) if args.fanouts else None,
        sampler_options=_sampler_options(args, train=True, sampling_config=sampling_config, world_size=world_size),
        eval_sampler_options=_sampler_options(args, train=False, sampling_config=sampling_config, world_size=world_size),
        num_negatives=0,
        state_manager=state_manager,
        generator=generator,
        eval_generator=eval_generator,
        comm=comm,
        device=device,
        eval_every=int(args.eval_every),
        eval_replay_splits=tuple(args.eval_replay_splits),
        mid_eval=bool(args.mid_eval),
        mid_eval_split=args.mid_eval_split,
        mid_eval_replay_splits=tuple(args.mid_eval_replay_splits) if args.mid_eval_replay_splits is not None else None,
        train_compute_metrics=bool(args.train_compute_metrics),
        epoch_callback=callback,
    )
    out = {
        "rank": int(rank),
        "world_size": int(world_size),
        "dataset": "GDELT",
        "model": str(model_cfg.get("name", "")),
        "task": str(trainer.task.get("name", "")),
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


def _build_ctdg_state_manager(
    store: sg.StoreBundle,
    *,
    model: sg.StarryModel,
    device: torch.device,
    comm: sg.CommScheduler,
    shared_hot: bool,
    shared_flush_interval: int,
    shared_cosine_threshold: float = 0.7,
    skip_remote_non_hot_owner_commit: bool = False,
    epoch_stale_memory: bool = False,
    stale_miss_fallback: str = "owner",
) -> Mapping[str, object] | None:
    if not _uses_ctdg_memory(model):
        return None
    hidden_dim = int(getattr(model, "hidden_dim", 0) or 0)
    if hidden_dim <= 0:
        return None
    edge_dim = int(getattr(model, "edge_dim", _edge_dim(store)) or 0)
    mailbox_size = max(1, int(getattr(model, "mailbox_size", 1) or 1))
    count = int(store.features.node_ids.numel()) if store.features.node_ids is not None else int(store.graph.num_nodes)
    row_map = None if store.features.node_row_map is None else store.features.node_row_map.to(device=device)
    node_dist_index = _node_dist_index(store, device)
    memory = sg.StateManager(
        values=torch.zeros(count, hidden_dim, device=device),
        timestamps=torch.zeros(count, device=device),
        row_map=row_map,
        node_dist_index=node_dist_index,
        kind="node_memory",
        comm=comm,
        fetch_versions=False,
    )
    mailbox = sg.MailboxManager(
        values=torch.zeros(count, mailbox_size, 2 * hidden_dim + edge_dim, device=device),
        timestamps=torch.zeros(count, mailbox_size, device=device),
        row_map=row_map,
        node_dist_index=node_dist_index,
        comm=comm,
        fetch_versions=False,
    )
    shared_memory = None
    shared_mailbox = None
    change_filter = None
    if bool(shared_hot):
        hot = store.graph.partition.get("hot_node_ids", torch.empty(0, dtype=torch.long)).long().to(device=device)
        if int(hot.numel()) > 0:
            hot_row = torch.full((int(store.graph.num_nodes),), -1, dtype=torch.long, device=device)
            hot_row.index_copy_(0, hot, torch.arange(int(hot.numel()), dtype=torch.long, device=device))
            shared_memory = sg.StateManager(
                values=torch.zeros(int(hot.numel()), hidden_dim, device=device),
                timestamps=torch.zeros(int(hot.numel()), device=device),
                row_map=hot_row,
                node_dist_index=node_dist_index,
                kind="node_memory",
                comm=comm,
                fetch_versions=False,
            )
            shared_mailbox = sg.MailboxManager(
                values=torch.zeros(int(hot.numel()), mailbox_size, 2 * hidden_dim + edge_dim, device=device),
                timestamps=torch.zeros(int(hot.numel()), mailbox_size, device=device),
                row_map=hot_row,
                node_dist_index=node_dist_index,
                comm=comm,
                fetch_versions=False,
            )
            change_filter = sg.MemoryChangeRateFilter(
                dim=hidden_dim,
                num_rows=int(hot.numel()),
                min_cosine_distance=max(0.0, 1.0 - float(shared_cosine_threshold)),
            )
    return {
        "node_memory": sg.AsyncMemoryCommitter(
            memory,
            shared_manager=shared_memory,
            mailbox_manager=mailbox,
            shared_mailbox_manager=shared_mailbox,
            change_filter=change_filter,
            staged_shared=True,
            background_owner=True,
            shared_flush_interval=int(shared_flush_interval),
            epoch_stale_reads=bool(epoch_stale_memory),
            stale_miss_fallback=str(stale_miss_fallback),
            skip_remote_non_hot_owner_commit=bool(skip_remote_non_hot_owner_commit),
        )
    }


def _uses_ctdg_memory(model: sg.StarryModel) -> bool:
    return str(type(model).__name__).lower() in {"tgnmodel", "apanmodel", "jodiemodel"}


def _model_config_with_label_dim(
    model: dict[str, Any],
    store: sg.StoreBundle,
    *,
    device: torch.device | None = None,
    shared_hot: bool = False,
) -> dict[str, Any]:
    node_dim = _node_feature_dim(store)
    if node_dim > 0 and int(model.get("in_dim", 0) or 0) <= 0:
        model["in_dim"] = int(node_dim)
    edge_dim = _edge_dim(store)
    if edge_dim > 0 and int(model.get("edge_dim", 0) or 0) <= 0:
        model["edge_dim"] = int(edge_dim)
    if "node_output_dim" not in model or model.get("node_output_dim") is None:
        label = store.labels.node_label
        if label is not None and label.numel() > 0:
            if label.dtype.is_floating_point and label.dim() > 1 and int(label.shape[-1]) > 1:
                dim = int(label.shape[-1])
            else:
                dim = int(label.long().max().item()) + 1
        else:
            dim = 0
        if dist.is_available() and dist.is_initialized():
            reduce_device = device if device is not None and torch.device(device).type == "cuda" else torch.device("cpu")
            value = torch.tensor(dim, dtype=torch.long, device=reduce_device)
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
            dim = int(value.item())
        if dim <= 0:
            raise ValueError("node_prediction requires at least one node label to infer node_output_dim")
        model["node_output_dim"] = int(dim)
    name = str(model.get("name", model.get("model", ""))).strip().lower()
    if bool(shared_hot) and name in {"tgn", "apan", "jodie"}:
        hot = store.graph.partition.get("hot_node_ids")
        hot_rows = int(hot.numel()) if isinstance(hot, torch.Tensor) else 0
        if hot_rows > 0:
            model.setdefault("memory_filter", True)
            model.setdefault("filter_num_rows", hot_rows)
    return model


def _sampler_options(
    args: argparse.Namespace,
    *,
    train: bool,
    sampling_config: Mapping[str, Any] | None = None,
    world_size: int = 4,
) -> dict[str, Any]:
    limit = int(args.max_batches_per_epoch if train else args.max_eval_batches)
    label_batch_size = int(args.node_label_batch_size)
    if not train and int(args.eval_node_label_batch_size) > 0:
        label_batch_size = int(args.eval_node_label_batch_size)
    out: dict[str, Any] = dict(sampling_config or {})
    out.update({
        "policy": "boundary_decay_sampling",
        "workers": int(args.sampler_workers),
        "node_label_batch_size": int(label_batch_size),
        "deduplicate_roots": True,
        "defer_node_feature_finish": bool(args.defer_feature_finish),
        "defer_state_hydrate": bool(args.defer_state_hydrate),
        "prefetch_state_hydrate": bool(args.prefetch_state_hydrate),
        "access_pipeline": bool(args.access_pipeline) if train else False,
        "access_pipeline_depth": int(args.access_pipeline_depth),
        "access_pipeline_prelaunch_counts": bool(args.access_pipeline_prelaunch_counts) if train else False,
        "access_pipeline_stage_state_hydrate": bool(args.access_pipeline_stage_state_hydrate) if train else False,
        "access_pipeline_launched_queue": bool(args.access_pipeline_launched_queue) if train else False,
        "stage_event_feature_reads": bool(args.stage_event_feature_reads) if train else False,
        "stage_event_remote_route": bool(args.stage_event_remote_route) if train else False,
        "stage_pos_edge_features": bool(args.stage_pos_edge_features) if train else False,
        "lookahead_feature_counts": bool(args.lookahead_feature_counts) if train else False,
        "feature_cache_on_device": _feature_cache_on_device(args, world_size),
        "final_shared_flush": bool(args.final_shared_flush) if train else True,
        "state_commit_wait_interval": int(args.state_commit_wait_interval if train else 1),
        "prefetch_windows": int(args.prefetch_windows if train else args.eval_prefetch_windows),
        "profile_runtime": bool(args.profile_runtime),
        "profile_output_dir": None if getattr(args, "profile_output_dir", None) is None else str(args.profile_output_dir),
        "profile_batch_topk": int(args.profile_batch_topk),
        "progress_every": int(args.progress_every),
    })
    if limit > 0:
        out["max_batches_per_epoch"] = limit
    return out


def _runtime_sampling_config(config: Mapping[str, Any]) -> dict[str, Any]:
    runtime = config.get("runtime", {})
    if not isinstance(runtime, Mapping):
        return {}
    sampling = runtime.get("sampling", {})
    return dict(sampling) if isinstance(sampling, Mapping) else {}


def _edge_dim(store: sg.StoreBundle) -> int:
    edge = store.features.edge_features.get("edge")
    if edge is None:
        return 0
    return int(edge.shape[-1]) if edge.dim() > 1 else 1


def _node_feature_dim(store: sg.StoreBundle) -> int:
    x = store.features.node_features.get("x")
    if x is None:
        return 0
    return int(x.shape[-1]) if x.dim() > 1 else 1


def _node_dist_index(store: sg.StoreBundle, device: torch.device) -> torch.Tensor | None:
    value = store.graph.partition.get("node_dist_index")
    return None if value is None else value.long().to(device=device)


def _replicate_node_features_cpu(store: sg.StoreBundle, root: Path, *, world_size: int, mmap: bool = True) -> None:
    features = store.features.node_features
    if not features or "x" not in features:
        return
    ids_parts: list[torch.Tensor] = []
    feat_parts: list[torch.Tensor] = []
    root = Path(root)
    for rank in range(int(world_size)):
        path = root / f"feature_{rank:03d}.pt"
        if not path.exists():
            return
        try:
            shard = torch.load(str(path), map_location="cpu", mmap=bool(mmap), weights_only=False)
        except TypeError:
            shard = torch.load(path, map_location="cpu")
        ids = shard.get("node_ids")
        feat = shard.get("node_feat")
        if not isinstance(ids, torch.Tensor) or not isinstance(feat, torch.Tensor):
            return
        ids_parts.append(ids.long().cpu())
        feat_parts.append(feat.cpu())
        del shard
    all_ids = torch.cat(ids_parts, dim=0).long()
    all_feat = torch.cat(feat_parts, dim=0).contiguous()
    unique_ids, inverse = torch.unique(all_ids, sorted=True, return_inverse=True)
    row_size = max(int(store.graph.num_nodes), int(unique_ids.max().item()) + 1 if int(unique_ids.numel()) else 0)
    dense_global = (
        int(unique_ids.numel()) == int(row_size)
        and (
            int(row_size) == 0
            or torch.equal(unique_ids.long(), torch.arange(int(row_size), dtype=torch.long))
        )
    )
    if bool(dense_global):
        full_feat = all_feat.new_empty((int(row_size), *all_feat.shape[1:]))
        full_feat.index_copy_(0, all_ids.long(), all_feat)
        row_map = None
        node_ids = None
    else:
        full_feat = all_feat.new_empty((int(unique_ids.numel()), *all_feat.shape[1:]))
        full_feat.index_copy_(0, inverse.long(), all_feat)
        row_map = torch.full((row_size,), -1, dtype=torch.long)
        if int(unique_ids.numel()) > 0:
            row_map.index_copy_(0, unique_ids.long(), torch.arange(int(unique_ids.numel()), dtype=torch.long))
        node_ids = unique_ids.long()
    store.features.node_features = {"x": full_feat}
    store.features.node_ids = node_ids
    store.features.node_row_map = row_map
    store.features.node_features_replicated = True
    store.features.node_row_map_is_identity = bool(dense_global)


def _replicate_edge_features_cpu(store: sg.StoreBundle, root: Path, *, world_size: int, mmap: bool = True) -> None:
    features = store.features.edge_features
    if not features or "edge" not in features:
        return
    root = Path(root)
    num_edges = int(store.graph.num_edges)
    full_feat: torch.Tensor | None = None
    filled = 0
    for rank in range(int(world_size)):
        path = root / f"feature_{rank:03d}.pt"
        if not path.exists():
            return
        try:
            shard = torch.load(str(path), map_location="cpu", mmap=bool(mmap), weights_only=False)
        except TypeError:
            shard = torch.load(path, map_location="cpu")
        ids = shard.get("edge_ids")
        feat = shard.get("edge_feat")
        if not isinstance(ids, torch.Tensor) or not isinstance(feat, torch.Tensor):
            return
        ids = ids.long().cpu()
        feat = feat.cpu()
        if full_feat is None:
            if num_edges <= 0:
                num_edges = int(ids.max().item()) + 1 if int(ids.numel()) else 0
            full_feat = feat.new_empty((num_edges, *feat.shape[1:]))
        full_feat.index_copy_(0, ids, feat)
        filled += int(ids.numel())
        del shard
    if full_feat is None:
        return
    if num_edges > 0 and filled < num_edges:
        return
    store.features.edge_features = {"edge": full_feat}
    store.features.edge_ids = None
    store.features.edge_row_map = None
    store.features.edge_row_map_is_identity = False


def _cache_node_features_on_device(store: sg.StoreBundle, device: torch.device) -> None:
    if torch.device(device).type != "cuda":
        return
    try:
        moved_features = {
            name: value.to(device=device, non_blocking=True)
            for name, value in store.features.node_features.items()
        }
        moved_row_map = (
            store.features.node_row_map.to(device=device, non_blocking=True)
            if store.features.node_row_map is not None
            else None
        )
        moved_ids = (
            store.features.node_ids.to(device=device, non_blocking=True)
            if store.features.node_ids is not None
            else None
        )
        torch.cuda.synchronize(device)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        print("[starrygl.warn] node feature shard does not fit on GPU; keeping CPU shard", file=sys.stderr, flush=True)
        return
    store.features.node_features = moved_features
    store.features.node_row_map = moved_row_map
    store.features.node_ids = moved_ids


def _enable_node_feature_read_cache(store: sg.StoreBundle, device: torch.device) -> None:
    if not store.features.node_features:
        return
    target = torch.device(device) if torch.device(device).type == "cuda" else next(iter(store.features.node_features.values())).device
    size = int(store.graph.num_nodes)
    cache_values = {
        name: torch.empty((size, *value.shape[1:]), dtype=value.dtype, device=target)
        for name, value in store.features.node_features.items()
    }
    cache_mask = torch.zeros(size, dtype=torch.bool, device=target)
    node_ids = store.features.node_ids
    if node_ids is not None and int(node_ids.numel()) > 0:
        ids = node_ids.long().to(device=target)
        for name, value in store.features.node_features.items():
            cache_values[name].index_copy_(0, ids, value.to(device=target, dtype=cache_values[name].dtype))
        cache_mask.index_fill_(0, ids, True)
    store.features.node_feature_cache_enabled = True
    store.features.node_feature_cache_values = cache_values
    store.features.node_feature_cache_mask = cache_mask


def _enable_edge_feature_read_cache(store: sg.StoreBundle, device: torch.device, *, capacity: int = 4_000_000) -> None:
    if not store.features.edge_features:
        return
    capacity = int(capacity)
    if capacity <= 0:
        return
    target = torch.device(device) if torch.device(device).type == "cuda" else next(iter(store.features.edge_features.values())).device
    cache_values = {
        name: torch.empty((capacity, *value.shape[1:]), dtype=value.dtype, device=target)
        for name, value in store.features.edge_features.items()
    }
    cache_ids = torch.full((capacity,), -1, dtype=torch.long, device=target)
    store.features.edge_feature_cache_enabled = True
    store.features.edge_feature_cache_values = cache_values
    store.features.edge_feature_cache_ids = cache_ids


def _cache_edge_features_on_device(store: sg.StoreBundle, device: torch.device, *, as_float32: bool = False) -> None:
    if torch.device(device).type != "cuda":
        return
    try:
        moved_features = {}
        for name, value in store.features.edge_features.items():
            dtype = torch.float32 if bool(as_float32) else value.dtype
            moved_features[name] = value.to(device=device, dtype=dtype, non_blocking=True)
        moved_row_map = (
            store.features.edge_row_map.to(device=device, non_blocking=True)
            if store.features.edge_row_map is not None
            else None
        )
        moved_ids = (
            store.features.edge_ids.to(device=device, non_blocking=True)
            if store.features.edge_ids is not None
            else None
        )
        torch.cuda.synchronize(device)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        print("[starrygl.warn] edge feature shard does not fit on GPU; keeping CPU shard", file=sys.stderr, flush=True)
        return
    store.features.edge_features = moved_features
    store.features.edge_row_map = moved_row_map
    store.features.edge_ids = moved_ids


def _feature_cache_on_device(args: argparse.Namespace, world_size: int) -> bool:
    value = getattr(args, "feature_cache_on_device", None)
    if value is not None:
        return bool(value)
    return int(world_size) != 4


def _artifacts_exist(root: Path, world_size: int) -> bool:
    root = Path(root)
    return (root / "prepare.pt").exists() and all((root / f"graph_{rank:03d}.pt").exists() for rank in range(int(world_size)))


def _load_config(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StarryGL distributed GDELT node label prediction.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--prepare", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepare-world-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--policy", default="neighbor_sample")
    parser.add_argument("--sampler-workers", type=int, default=1)
    parser.add_argument("--fanouts", nargs="*", type=int, default=None)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--eval-replay-splits", nargs="*", default=("val",))
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--mid-eval", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mid-eval-split", default="test")
    parser.add_argument("--mid-eval-replay-splits", nargs="*", default=None)
    parser.add_argument("--max-batches-per-epoch", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--node-label-batch-size", type=int, default=3000)
    parser.add_argument("--eval-node-label-batch-size", type=int, default=0)
    parser.add_argument("--prefetch-windows", type=int, default=1)
    parser.add_argument("--eval-prefetch-windows", type=int, default=1)
    parser.add_argument("--defer-feature-finish", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--defer-state-hydrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prefetch-state-hydrate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--access-pipeline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--access-pipeline-depth", type=int, default=2)
    parser.add_argument("--access-pipeline-prelaunch-counts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--access-pipeline-stage-state-hydrate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--access-pipeline-launched-queue", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage-event-feature-reads", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage-event-remote-route", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stage-pos-edge-features", action=argparse.BooleanOptionalAction, default=False)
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
    parser.add_argument("--profile-output-dir", type=Path, default=None)
    parser.add_argument("--profile-batch-topk", type=int, default=20)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dist-backend", default=None)
    parser.add_argument("--mmap", action="store_true")
    parser.add_argument("--replicate-node-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--replicate-edge-features", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--feature-cache-on-device", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--cache-node-features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--node-feature-read-cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cache-edge-features", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--edge-feature-float32", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-seed", type=int, default=10007)
    parser.add_argument("--epoch-jsonl", type=Path, default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    code = main()
    os.sys.stdout.flush()
    os.sys.stderr.flush()
    os._exit(int(code))
