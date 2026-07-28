from .trainer import Trainer
from .artifact import ArtifactBundle, artifact_bundle
from .batches import RuntimeBatchPlan, iter_batches
from starrygl.executor.runtime.comm import CommScheduler, Route as CommRoute, RouteHandle
from .event import build_event_window_plans, iter_event_windows
from .loop import EpochResult, evaluate, fit_epoch
from .memory import AsyncMemoryCommitHandle, AsyncMemoryCommitter, MemoryChangeRateFilter
from .snapshot import SnapshotPolicy, SnapshotWindowPlan, build_snapshot_window_plans, iter_snapshot_windows
from .window_scan import BatchLocalRecurrentCell, CoupledRecurrentCell, CoupledStateMaterialization, WindowScanResult, materialize_coupled_neighbor_state, run_batch_local_window_scan, run_coupled_window_scan, run_decoupled_window_dag_scan
from starrygl.prepare import PREPARE_FORMAT, PrepareConfig, PreparedViews, Route, prepare_graph_views


def compile(*args, **kwargs):
    from starrygl.api import compile as _compile

    return _compile(*args, **kwargs)


def from_config(*args, **kwargs):
    from starrygl.api import from_config as _from_config

    return _from_config(*args, **kwargs)


__all__ = [
    "PREPARE_FORMAT",
    "PrepareConfig",
    "PreparedViews",
    "Route",
    "ArtifactBundle",
    "CommRoute",
    "CommScheduler",
    "RuntimeBatchPlan",
    "EpochResult",
    "SnapshotPolicy",
    "SnapshotWindowPlan",
    "Trainer",
    "RouteHandle",
    "build_event_window_plans",
    "build_snapshot_window_plans",
    "artifact_bundle",
    "compile",
    "evaluate",
    "fit_epoch",
    "from_config",
    "iter_batches",
    "iter_event_windows",
    "iter_snapshot_windows",
    "prepare_graph_views",
    "BatchLocalRecurrentCell",
    "CoupledRecurrentCell",
    "CoupledStateMaterialization",
    "AsyncMemoryCommitHandle",
    "AsyncMemoryCommitter",
    "WindowScanResult",
    "MemoryChangeRateFilter",
    "materialize_coupled_neighbor_state",
    "run_batch_local_window_scan",
    "run_coupled_window_scan",
    "run_decoupled_window_dag_scan",
]
