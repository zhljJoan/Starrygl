from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.distributed as dist

import starrygl as sg
from starrygl.executor.runtime.comm import CommScheduler
from starrygl.executor.runtime.trainer import build_task_from_config


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    rank, world_size, local_rank = _init_dist(args)
    device = _device(args.device, local_rank)
    torch.manual_seed(int(args.seed) + int(rank))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed) + int(rank))
    config = _benchmark_config(args.config)
    trainer = sg.from_config(config, artifact_root=args.artifact_root)
    if int(rank) == 0 and (bool(args.prepare) or not _artifacts_exist(args.artifact_root, world_size)):
        trainer.prepare(save=True, artifact_root=args.artifact_root, world_size=world_size)
    _barrier()

    store = sg.load_starrygl_store(args.artifact_root, rank=rank, map_location="cpu", mmap=bool(args.mmap))
    model = trainer._model(None, store).to(device)
    task = build_task_from_config(trainer.task)
    optimizer = trainer._optimizer(model)
    state_manager = build_dtdg_state_manager(
        store,
        model=model,
        state_mode=args.state_mode,
        device=device,
        stale_miss_fallback=args.stale_miss_fallback,
    )
    comm = CommScheduler()
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed) + int(rank))
    eval_generator = torch.Generator(device="cpu").manual_seed(int(args.eval_seed) + int(rank))
    epoch_callback = _epoch_jsonl_callback(args.epoch_jsonl) if int(rank) == 0 and args.epoch_jsonl is not None else None
    rows = trainer.fit_evaluate(
        store=store,
        model=model,
        task=task,
        optimizer=optimizer,
        epochs=int(args.epochs),
        mode="snapshot",
        train_split=args.train_split,
        eval_split=args.eval_split,
        policy=args.policy,
        sampler_options=_train_sampler_options(args),
        eval_sampler_options=_eval_sampler_options(args),
        num_negatives=args.num_negatives,
        state_manager=state_manager,
        generator=generator,
        eval_generator=eval_generator,
        comm=comm,
        device=device,
        eval_every=int(args.eval_every),
        eval_replay_splits=tuple(args.eval_replay_splits),
        train_compute_metrics=bool(args.train_compute_metrics),
        epoch_callback=epoch_callback,
    )
    out = {
        "rank": int(rank),
        "world_size": int(world_size),
        "model": str(trainer.model_config.get("name", "")),
        "task": str(trainer.task.get("name", "")),
        "state_mode": str(args.state_mode),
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


def build_dtdg_state_manager(
    store: sg.StoreBundle,
    *,
    model: sg.StarryModel,
    state_mode: str,
    device: torch.device,
    stale_miss_fallback: str = "owner",
) -> Mapping[str, object] | None:
    name = type(model).__name__.lower()
    hidden_dim = int(getattr(model, "hidden_dim", 0) or 0)
    if hidden_dim <= 0:
        return None
    if "dcrnn" in name:
        owner = _node_state(store, dim=hidden_dim, kind="neighbor_recurrent", device=device)
        if str(state_mode) != "stale":
            return {"neighbor_recurrent": owner}
        shared = _shared_hot_state(store, dim=hidden_dim, kind="neighbor_recurrent", device=device)
        return {
            "neighbor_recurrent": sg.AsyncMemoryCommitter(
                owner,
                shared_manager=shared,
                bounded_stale_reads=True,
                stale_miss_fallback=stale_miss_fallback,
            )
        }
    if "mpnnlstm" in name:
        return {"node_recurrent": _node_state(store, dim=4 * hidden_dim, kind="node_recurrent", device=device)}
    if "tgcn" in name:
        return {"node_recurrent": _node_state(store, dim=hidden_dim, kind="node_recurrent", device=device)}
    if "evolvegcn" in name:
        if not bool(getattr(model, "persist_state", False)):
            return None
        state_dim = int(getattr(model, "state_dim", hidden_dim * hidden_dim))
        return {
            "model_recurrent": sg.StateManager(
                values=torch.zeros(1, state_dim, device=device),
                kind="model_recurrent",
            )
        }
    return None


def _node_state(store: sg.StoreBundle, *, dim: int, kind: str, device: torch.device) -> sg.StateManager:
    count = int(store.features.node_ids.numel()) if store.features.node_ids is not None else int(store.graph.num_nodes)
    row_map = None if store.features.node_row_map is None else store.features.node_row_map.to(device=device)
    node_dist_index = _node_dist_index(store, device)
    return sg.StateManager(
        values=torch.zeros(count, int(dim), device=device),
        timestamps=torch.zeros(count, device=device),
        row_map=row_map,
        node_dist_index=node_dist_index,
        kind=kind,
        fetch_versions=False,
    )


def _shared_hot_state(store: sg.StoreBundle, *, dim: int, kind: str, device: torch.device) -> sg.StateManager | None:
    hot = store.graph.partition.get("hot_node_ids", torch.empty(0, dtype=torch.long)).long().to(device=device)
    if int(hot.numel()) == 0:
        return None
    row_map = torch.full((int(store.graph.num_nodes),), -1, dtype=torch.long, device=device)
    row_map.index_copy_(0, hot, torch.arange(int(hot.numel()), dtype=torch.long, device=device))
    return sg.StateManager(
        values=torch.zeros(int(hot.numel()), int(dim), device=device),
        timestamps=torch.zeros(int(hot.numel()), device=device),
        row_map=row_map,
        node_dist_index=_node_dist_index(store, device),
        kind=kind,
        fetch_versions=False,
    )


def _node_dist_index(store: sg.StoreBundle, device: torch.device) -> torch.Tensor | None:
    value = store.graph.partition.get("node_dist_index")
    return None if value is None else value.long().to(device=device)


def _benchmark_config(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        config = json.load(f)
    model = dict(config.get("model", {}))
    name = str(model.get("name", "")).strip().lower().replace("-", "_")
    if name in {"tgcn", "mpnn_lstm", "dcrnn"}:
        model["persist_state"] = True
    elif name in {"evolvegcn", "evolve_gcn"}:
        model.setdefault("persist_state", False)
    config["model"] = model
    return config


def _train_sampler_options(args: argparse.Namespace) -> dict[str, Any]:
    out = {
        "negative_local_prob": float(args.train_negative_local_prob),
        "negative_global_prob": float(args.train_negative_global_prob),
        "eval_negative_dst_pool": "global_dst",
        "access_pipeline": bool(args.access_pipeline),
        "access_pipeline_depth": int(args.access_pipeline_depth),
        "access_pipeline_prelaunch_counts": bool(args.access_pipeline_prelaunch_counts),
        "access_pipeline_stage_state_hydrate": bool(args.access_pipeline_stage_state_hydrate),
        "access_pipeline_launched_queue": bool(args.access_pipeline_launched_queue),
        "defer_node_feature_finish": bool(args.defer_feature_finish),
        "defer_snapshot_feature_launch": bool(args.defer_snapshot_feature_launch),
        "snapshot_threaded_materialize_prefetch": bool(args.snapshot_threaded_materialize_prefetch),
        "defer_state_hydrate": bool(args.defer_state_hydrate),
        "prefetch_windows": int(args.prefetch_windows),
        "profile_runtime": bool(args.profile_runtime),
        "progress_every": int(args.progress_every),
    }
    if int(args.max_batches_per_epoch) > 0:
        out["max_batches_per_epoch"] = int(args.max_batches_per_epoch)
    return out


def _eval_sampler_options(args: argparse.Namespace) -> dict[str, Any]:
    out = {
        "negative_local_prob": 0.0,
        "negative_global_prob": 1.0,
        "eval_negative_dst_pool": "global_dst",
        "defer_node_feature_finish": bool(args.eval_defer_feature_finish),
        "defer_snapshot_feature_launch": bool(args.eval_defer_snapshot_feature_launch),
        "defer_state_hydrate": bool(args.eval_defer_state_hydrate),
        "prefetch_windows": int(args.eval_prefetch_windows),
        "progress_every": int(args.progress_every),
    }
    if int(args.max_eval_batches) > 0:
        out["max_batches_per_epoch"] = int(args.max_eval_batches)
    if int(args.eval_full_snapshot_chunk_limit) >= 0:
        out["full_snapshot_chunk_limit"] = int(args.eval_full_snapshot_chunk_limit)
    if int(args.eval_snapshot_edge_chunk_size) > 0:
        out["snapshot_edge_eval_chunk_size"] = int(args.eval_snapshot_edge_chunk_size)
    if str(args.eval_autocast_dtype).strip().lower() not in {"", "none", "off", "false"}:
        out["eval_autocast_dtype"] = str(args.eval_autocast_dtype)
    return out


def _row_dict(row: Mapping[str, Any]) -> dict[str, Any]:
    out = {
        "epoch": int(row.get("epoch", 0)),
        "seconds": float(row.get("seconds", 0.0)),
        "train_seconds": float(row.get("train_seconds", 0.0)),
        "train_seconds_cumulative": float(row.get("train_seconds_cumulative", 0.0)),
        "train": _epoch_dict(row.get("train")),
        "eval": _epoch_dict(row.get("eval")),
    }
    if row.get("mid_eval") is not None:
        out["mid_eval"] = _epoch_dict(row.get("mid_eval"))
        out["mid_eval_seconds"] = float(row.get("mid_eval_seconds", 0.0))
    if row.get("mid_evals") is not None:
        out["mid_evals"] = [
            {
                "step": int(item.get("step", 0)),
                "seconds": float(item.get("seconds", 0.0)),
                "eval": _epoch_dict(item.get("eval")),
            }
            for item in row.get("mid_evals", ())
        ]
    return out


def _epoch_jsonl_callback(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    def callback(row: Mapping[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_row_dict(row), sort_keys=True) + "\n")

    return callback


def _epoch_dict(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    return {
        "loss": float(value.loss),
        "steps": int(value.steps),
        "metrics": {str(k): float(v) for k, v in dict(value.metrics).items()},
    }


def _state_profile(state_manager: object | Mapping[str, object] | None) -> dict[str, int]:
    if state_manager is None:
        return {}
    managers = state_manager.values() if isinstance(state_manager, Mapping) else (state_manager,)
    out: dict[str, int] = {}
    for manager in managers:
        profile = getattr(manager, "profile_counters", None)
        if callable(profile):
            for key, value in profile().items():
                out[str(key)] = out.get(str(key), 0) + int(value)
    return out


def _artifacts_exist(root: Path, world_size: int) -> bool:
    root = Path(root)
    if not (root / "prepare.pt").exists():
        return False
    return all((root / f"graph_{rank:03d}.pt").exists() for rank in range(int(world_size)))


def _init_dist(args: argparse.Namespace) -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        backend = args.dist_backend or ("nccl" if torch.cuda.is_available() else "gloo")
        dist.init_process_group(backend=str(backend))
        rank = int(dist.get_rank())
        world = int(dist.get_world_size())
    else:
        rank, world = 0, 1
    return rank, world, int(os.environ.get("LOCAL_RANK", rank))


def _device(value: str | None, local_rank: int) -> torch.device:
    if value is not None:
        device = torch.device(value)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", int(local_rank))
    elif torch.cuda.is_available():
        device = torch.device("cuda", int(local_rank))
    else:
        device = torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return device


def _barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StarryGL DTDG benchmark with explicit state managers.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--prepare", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--policy", default="chunk_decay")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--max-batches-per-epoch", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--eval-full-snapshot-chunk-limit", type=int, default=-1)
    parser.add_argument("--eval-snapshot-edge-chunk-size", type=int, default=0)
    parser.add_argument("--eval-autocast-dtype", default="none")
    parser.add_argument("--eval-replay-splits", nargs="*", default=())
    parser.add_argument("--num-negatives", type=int, default=None)
    parser.add_argument("--state-mode", choices=("exact", "stale"), default="exact")
    parser.add_argument("--stale-miss-fallback", choices=("owner", "zero"), default="owner")
    parser.add_argument("--train-negative-local-prob", type=float, default=0.9)
    parser.add_argument("--train-negative-global-prob", type=float, default=0.1)
    parser.add_argument("--access-pipeline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--access-pipeline-depth", type=int, default=2)
    parser.add_argument("--access-pipeline-prelaunch-counts", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--access-pipeline-stage-state-hydrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--access-pipeline-launched-queue", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--defer-feature-finish", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--defer-snapshot-feature-launch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--snapshot-threaded-materialize-prefetch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--defer-state-hydrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-defer-feature-finish", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-defer-snapshot-feature-launch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-defer-state-hydrate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--prefetch-windows", type=int, default=2)
    parser.add_argument("--eval-prefetch-windows", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--profile-runtime", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train-compute-metrics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dist-backend", default=None)
    parser.add_argument("--mmap", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-seed", type=int, default=10007)
    parser.add_argument("--epoch-jsonl", type=Path, default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    code = main()
    os.sys.stdout.flush()
    os.sys.stderr.flush()
    os._exit(int(code))
