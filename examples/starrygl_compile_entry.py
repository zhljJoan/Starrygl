from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import starrygl as sg


def main() -> None:
    args = parse_args()
    trainer = build_trainer(args)

    print(trainer.plan.explain())
    print(json.dumps(trainer.to_config(), indent=2, sort_keys=True))

    if args.prepare:
        trainer.prepare(
            artifact_root=args.artifact_root,
            rank=args.rank,
            world_size=args.world_size,
            device=args.device,
        )

    if args.fit:
        if args.distributed:
            result = trainer.fit_distributed(
                epochs=args.epochs,
                prepare=not args.no_prepare,
                artifact_root=args.artifact_root,
                device=args.device,
            )
        else:
            result = trainer.fit(
                epochs=args.epochs,
                prepare=not args.no_prepare,
                artifact_root=args.artifact_root,
                device=args.device,
            )
        print(json.dumps(result, indent=2, sort_keys=True))


def build_trainer(args: argparse.Namespace) -> sg.Trainer:
    if args.mode == "event-edge":
        return sg.compile(
            graph={
                "source": args.graph_source,
                "format": args.graph_format,
            },
            model={
                "name": args.model,
                "hidden_dim": args.hidden_dim,
                "memory_history": args.memory_history,
            },
            task=sg.EdgePrediction(
                negative_sampler=sg.NegativeSampler(
                    policy=args.negative_policy,
                    ratio=args.negative_ratio,
                    scope="chunk",
                    filter_positive=True,
                )
            ),
            spec=sg.StarrySpec(
                temporal="event",
                state="persistent",
                scope="sampled",
                consistency=args.consistency,
                max_staleness=args.max_staleness,
                approximation=args.approximation,
            ),
            artifact_root=args.artifact_root,
            train={"epochs": args.epochs, "lr": args.lr},
            runtime={
                "device": args.device,
                "batch_size": args.batch_size,
                "build_sampler": True,
            },
            preprocess={
                "num_parts": args.world_size,
                "batch_size": args.batch_size,
            },
            gnn={
                "sampling": {
                    "fanouts": parse_int_list(args.fanouts),
                    "policy": args.sampling_policy,
                }
            },
        )

    return sg.compile(
        graph={
            "source": args.graph_source,
            "format": args.graph_format,
        },
        model={
            "name": args.model,
            "hidden_dim": args.hidden_dim,
        },
        task=sg.NodeRegression(),
        spec=sg.StarrySpec(
            temporal="snapshot",
            state="snapshot_recurrent",
            scope="full_graph",
            consistency="exact",
            approximation=args.approximation,
        ),
        artifact_root=args.artifact_root,
        train={"epochs": args.epochs, "lr": args.lr},
        runtime={
            "device": args.device,
            "batch_size": args.batch_size,
        },
        preprocess={
            "num_parts": args.world_size,
            "batch_size": args.batch_size,
        },
        gnn={
            "full_graph": {
                "num_full_snapshots": args.num_full_snapshots,
                "chunk_decay": args.chunk_decay,
            }
        },
    )


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StarryGL public API entry example.")
    parser.add_argument(
        "--mode",
        choices=("event-edge", "snapshot-node"),
        default="event-edge",
        help="Example semantic workload to compile.",
    )
    parser.add_argument("--graph-source", default="wiki", help="Dataset name or input path.")
    parser.add_argument("--graph-format", default="auto", help="Input format consumed by the preprocess backend.")
    parser.add_argument("--artifact-root", type=Path, default=Path("/tmp/starrygl_example_artifacts"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=12000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--hidden-dim", type=int, default=100)
    parser.add_argument("--prepare", action="store_true", help="Run preprocess after compiling the trainer.")
    parser.add_argument("--fit", action="store_true", help="Run training after compiling the trainer.")
    parser.add_argument("--distributed", action="store_true", help="Use the torchrun-compatible distributed trainer entry.")
    parser.add_argument("--no-prepare", action="store_true", help="Do not prepare artifacts before --fit.")

    parser.add_argument("--model", default="general", help="Model name for event-edge mode; use tgcn for snapshot-node.")
    parser.add_argument("--fanouts", default="10", help="Comma-separated sampled fanouts.")
    parser.add_argument("--sampling-policy", default="recent")
    parser.add_argument("--memory-history", type=int, default=1)
    parser.add_argument("--negative-policy", default="random")
    parser.add_argument("--negative-ratio", type=int, default=1)
    parser.add_argument("--consistency", choices=("exact", "bounded_stale"), default="exact")
    parser.add_argument("--max-staleness", type=int, default=0)
    parser.add_argument("--approximation", choices=("none", "time_decay", "snapshot_decay"), default="none")

    parser.add_argument("--num-full-snapshots", type=int, default=4)
    parser.add_argument("--chunk-decay", type=float, default=1.0)
    args = parser.parse_args()

    if args.mode == "snapshot-node" and args.model == "general":
        args.model = "tgcn"
    if args.mode == "snapshot-node" and args.approximation == "none":
        args.approximation = "snapshot_decay"
    return args


if __name__ == "__main__":
    main()
