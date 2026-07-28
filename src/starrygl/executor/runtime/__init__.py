from .comm import CommScheduler, Route as CommRoute, RouteHandle
from .access import AccessScheduler, AccessTicket, finish_pending_feature_fetches
from .state_access import PendingHydrateRead, finish_hydrate_state, hydrate_state, submit_hydrate_state
from starrygl.executor.runtime.trainer import Trainer
from starrygl.executor.runtime.batches import RuntimeBatchPlan, iter_batches
from starrygl.executor.runtime.event import build_event_window_plans, iter_event_windows
from starrygl.executor.runtime.graph_blocks import (
    event_rows_to_graph_block,
    native_feature_block,
    native_target_block,
    normalize_mfg_blocks,
    root_nodes_to_graph_block,
    snapshot_row_to_graph_block,
)
from starrygl.executor.runtime.loop import EpochResult, evaluate, fit_epoch
from starrygl.executor.runtime.memory import AsyncMemoryCommitHandle, AsyncMemoryCommitter, MemoryChangeRateFilter
from starrygl.executor.runtime.materialize import build_dependency_sources, materialized_batch, with_dependency_sources
from starrygl.executor.runtime.snapshot import SnapshotPolicy, SnapshotWindowPlan, build_snapshot_window_plans, iter_snapshot_windows
from starrygl.executor.runtime.targets import edge_sampling_root_target, event_edge_target, event_node_target, event_runtime_target, node_sampling_root_target, snapshot_edge_target, snapshot_negative_dst_pool, snapshot_node_target, snapshot_runtime_target, with_negative_samples
from starrygl.executor.runtime.window_scan import BatchLocalRecurrentCell, CoupledRecurrentCell, CoupledStateMaterialization, WindowScanResult, materialize_coupled_neighbor_state, run_batch_local_window_scan, run_coupled_window_scan, run_decoupled_window_dag_scan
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
    "CommRoute",
    "CommScheduler",
    "AccessScheduler",
    "AccessTicket",
    "RuntimeBatchPlan",
    "EpochResult",
    "SnapshotPolicy",
    "SnapshotWindowPlan",
    "Trainer",
    "RouteHandle",
    "build_event_window_plans",
    "build_snapshot_window_plans",
    "compile",
    "evaluate",
    "fit_epoch",
    "from_config",
    "edge_sampling_root_target",
    "event_edge_target",
    "event_node_target",
    "event_runtime_target",
    "event_rows_to_graph_block",
    "iter_batches",
    "iter_event_windows",
    "iter_snapshot_windows",
    "node_sampling_root_target",
    "native_feature_block",
    "native_target_block",
    "normalize_mfg_blocks",
    "prepare_graph_views",
    "root_nodes_to_graph_block",
    "snapshot_edge_target",
    "snapshot_negative_dst_pool",
    "snapshot_node_target",
    "snapshot_row_to_graph_block",
    "snapshot_runtime_target",
    "BatchLocalRecurrentCell",
    "CoupledRecurrentCell",
    "CoupledStateMaterialization",
    "AsyncMemoryCommitHandle",
    "AsyncMemoryCommitter",
    "WindowScanResult",
    "MemoryChangeRateFilter",
    "build_dependency_sources",
    "PendingHydrateRead",
    "finish_hydrate_state",
    "finish_pending_feature_fetches",
    "hydrate_state",
    "materialized_batch",
    "materialize_coupled_neighbor_state",
    "run_batch_local_window_scan",
    "run_coupled_window_scan",
    "run_decoupled_window_dag_scan",
    "submit_hydrate_state",
    "with_dependency_sources",
    "with_negative_samples",
]
