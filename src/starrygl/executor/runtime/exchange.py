from __future__ import annotations

from dataclasses import dataclass, field
import os
import time
from typing import Mapping, Sequence

import torch
import torch.distributed as dist
from torch import Tensor

from starrygl.executor.runtime.comm import CommScheduler, Route
from starrygl.store import FeatureManager, StoreBundle
from starrygl.utils.route import dist_part


@dataclass
class NodeAccessRequestContext:
    order: Tensor
    send_counts: Tensor
    recv_counts: Tensor
    recv_nodes: Tensor
    scheduler: CommScheduler


@dataclass
class PendingNodeFeatureFetch:
    keys: tuple[str, ...]
    out: dict[str, Tensor]
    remote: bool = False
    compact: "PendingNodeFeatureFetch | None" = None
    inverse: Tensor | None = None
    missing_pos: Tensor | None = None
    order: Tensor | None = None
    response_handles: dict[str, object] = field(default_factory=dict)
    scheduler: CommScheduler | None = None
    cache_nodes: Tensor | None = None
    feature_manager: FeatureManager | None = None
    cache_kind: str = "node"
    local_rows: Tensor | None = None
    local_pos: Tensor | None = None
    local_read_kind: str | None = None
    profile: dict[str, float] | None = None
    profile_prefix: str = "feature_fetch"
    profile_device: torch.device | None = None
    node_access: NodeAccessRequestContext | None = None


PendingEdgeFeatureFetch = PendingNodeFeatureFetch


@dataclass
class StagedFeatureFetch:
    ids: Tensor
    keys: tuple[str, ...]
    out: dict[str, Tensor]
    missing_ids: Tensor
    missing_pos: Tensor
    remote: bool
    inverse: Tensor | None = None
    event: torch.cuda.Event | None = None
    remote_order: Tensor | None = None
    remote_send_counts: Tensor | None = None
    remote_recv_counts: Tensor | None = None
    remote_count_handle: "CountExchangeHandle | None" = None

    def wait(self) -> None:
        if self.event is not None:
            self.event.synchronize()


@dataclass
class CountExchangeHandle:
    send_counts: Tensor
    recv: Tensor
    work: dist.Work | None = None
    select_rank: int | None = None

    def wait(self) -> Tensor:
        if self.work is not None:
            self.work.wait()
        if self.select_rank is not None:
            return self.recv[:, int(self.select_rank)].contiguous().cpu()
        return self.recv.cpu()


def materialize_node_features(
    store: StoreBundle,
    node_ids: Tensor,
    *,
    names: Sequence[str] | None = None,
    comm: CommScheduler | None = None,
    assume_unique: bool = False,
    profile: dict[str, float] | None = None,
    profile_prefix: str = "node_fetch",
    profile_device: torch.device | None = None,
) -> tuple[dict[str, Tensor], bool]:
    """Return node features aligned to ``node_ids``.

    Missing local rows are fetched from authoritative node owners with ordered
    collective all-to-all. Models only see the materialized tensor.
    """

    pending = launch_node_feature_fetch(
        store,
        node_ids,
        names=names,
        comm=comm,
        assume_unique=assume_unique,
        profile=profile,
        profile_prefix=profile_prefix,
        profile_device=profile_device,
    )
    return finish_node_feature_fetch(pending), bool(pending.remote)


def materialize_edge_features(
    store: StoreBundle,
    edge_ids: Tensor,
    *,
    names: Sequence[str] | None = None,
    comm: CommScheduler | None = None,
    assume_unique: bool = False,
    profile: dict[str, float] | None = None,
    profile_prefix: str = "edge_fetch",
    profile_device: torch.device | None = None,
) -> tuple[dict[str, Tensor], bool]:
    pending = launch_edge_feature_fetch(
        store,
        edge_ids,
        names=names,
        comm=comm,
        assume_unique=assume_unique,
        profile=profile,
        profile_prefix=profile_prefix,
        profile_device=profile_device,
    )
    return finish_edge_feature_fetch(pending), bool(pending.remote)


def materialize_local_edge_features(
    store: StoreBundle,
    edge_ids: Tensor,
    *,
    names: Sequence[str] | None = None,
    profile: dict[str, float] | None = None,
    profile_prefix: str = "local_edge",
    profile_device: torch.device | None = None,
) -> dict[str, Tensor]:
    """Return edge features for rows known to be owned by the current rank.

    Event supervision batches are filtered by ``edge_master`` during prepare,
    so their positive target edges should be local to the current rank. Reading
    those features through the generic distributed fetch path adds a collective
    probe per batch and can reorder with real sampled-edge fetches. This helper
    intentionally performs no collective communication and raises if the
    ownership invariant is violated.
    """

    keys = tuple(store.features.edge_features.keys()) if names is None else tuple(names)
    enabled = profile is not None
    if not store.features.edge_features:
        return {}
    if int(edge_ids.numel()) == 0:
        return _empty_edge_outputs(store.features, keys, 0)
    row_map = store.features.edge_row_map
    if row_map is None:
        start = _profile_start(enabled, profile_device)
        out = _normalize_comm_feature_payloads(store.features.read_edges(edge_ids, keys))
        _profile_add(profile, f"{profile_prefix}_read_no_row_map", start, enabled, profile_device)
        return out
    start = _profile_start(enabled, profile_device)
    rows = _mapped_rows_or_raise(
        ids=edge_ids,
        row_map=row_map,
        row_count=_feature_row_count(_select_edge_features(store.features, keys)),
        label="local edge",
    )
    _profile_add(profile, f"{profile_prefix}_row_map", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    out = _normalize_comm_feature_payloads(store.features.read_edge_rows(rows.long(), keys))
    _profile_add(profile, f"{profile_prefix}_read_rows", start, enabled, profile_device)
    return out


def stage_node_feature_fetch(
    store: StoreBundle,
    node_ids: Tensor,
    *,
    names: Sequence[str] | None = None,
    assume_unique: bool = False,
    output_device: torch.device | str | None = None,
    stage_remote_route: bool = False,
) -> StagedFeatureFetch | None:
    keys = tuple(store.features.node_features.keys()) if names is None else tuple(names)
    if not store.features.node_features:
        return None
    return _stage_feature_fetch(
        store.features,
        ids=node_ids.long(),
        keys=keys,
        row_map=store.features.node_row_map,
        row_map_identity=bool(getattr(store.features, "node_row_map_is_identity", False)),
        read_rows=store.features.read_node_rows,
        empty_fn=_empty_outputs,
        distributed=(dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1),
        assume_unique=bool(assume_unique),
        output_device=None if output_device is None else torch.device(output_device),
        store=store,
        partition_name="node_dist_index",
        stage_remote_route=bool(stage_remote_route),
    )


def stage_edge_feature_fetch(
    store: StoreBundle,
    edge_ids: Tensor,
    *,
    names: Sequence[str] | None = None,
    assume_unique: bool = False,
    output_device: torch.device | str | None = None,
    stage_remote_route: bool = False,
) -> StagedFeatureFetch | None:
    keys = tuple(store.features.edge_features.keys()) if names is None else tuple(names)
    if not store.features.edge_features:
        return None
    staged = _stage_feature_fetch(
        store.features,
        ids=edge_ids.long(),
        keys=keys,
        row_map=store.features.edge_row_map,
        row_map_identity=bool(getattr(store.features, "edge_row_map_is_identity", False)),
        read_rows=lambda rows, names: _normalize_comm_feature_payloads(store.features.read_edge_rows(rows, names)),
        empty_fn=_empty_edge_outputs,
        distributed=(dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1),
        assume_unique=bool(assume_unique),
        output_device=None if output_device is None else torch.device(output_device),
        store=store,
        partition_name="edge_dist_index",
        stage_remote_route=bool(stage_remote_route),
    )
    return staged


def prelaunch_staged_feature_counts(
    staged: StagedFeatureFetch | None,
    store: StoreBundle,
    partition_name: str,
) -> bool:
    if staged is None or int(staged.missing_ids.numel()) == 0:
        return False
    if str(partition_name) == "edge_dist_index" and _padded_edge_request_enabled():
        return False
    if staged.remote_count_handle is not None or staged.remote_recv_counts is not None:
        return False
    if not (dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1):
        return False
    order, send_counts = _ensure_staged_remote_route(staged, store, partition_name)
    if order is None or send_counts is None:
        return False
    staged.remote_order = order
    staged.remote_send_counts = send_counts
    staged.remote_count_handle = _launch_all_to_all_counts(send_counts)
    return True


def launch_node_feature_fetch(
    store: StoreBundle,
    node_ids: Tensor,
    *,
    names: Sequence[str] | None = None,
    comm: CommScheduler | None = None,
    assume_unique: bool = False,
    staged: StagedFeatureFetch | None = None,
    defer_local_read: bool = False,
    profile: dict[str, float] | None = None,
    profile_prefix: str = "node_fetch",
    profile_device: torch.device | None = None,
) -> PendingNodeFeatureFetch:
    """Launch remote node-feature response exchange when local rows are missing."""

    keys = tuple(store.features.node_features.keys()) if names is None else tuple(names)
    enabled = profile is not None
    _debug_feature_fetch("launch_begin", nodes=int(node_ids.numel()), keys=keys, assume_unique=bool(assume_unique))
    if not store.features.node_features:
        _debug_feature_fetch("launch_no_features")
        return PendingNodeFeatureFetch(keys=keys, out={}, remote=False)
    if staged is not None:
        staged.wait()
        if int(staged.missing_ids.numel()) == 0:
            if bool(staged.remote):
                return _wrap_staged_node_pending(
                    staged,
                    _launch_remote_node_fetch(
                        store,
                        _empty_like_staged_ids(staged, node_ids),
                        keys,
                        comm=comm,
                        out=staged.out,
                        remote=False,
                        profile=profile,
                        profile_prefix=profile_prefix,
                        profile_device=profile_device,
                    ),
                    profile=profile,
                    profile_prefix=profile_prefix,
                    profile_device=profile_device,
                )
            return _wrap_staged_node_pending(
                staged,
                PendingNodeFeatureFetch(keys=keys, out=staged.out, remote=bool(staged.remote)),
                profile=profile,
                profile_prefix=profile_prefix,
                profile_device=profile_device,
            )
        missing_ids, missing_pos = _staged_remote_ids(staged, store, "node_dist_index")
        return _wrap_staged_node_pending(
            staged,
            _launch_remote_node_fetch(
                    store,
                    missing_ids,
                    keys,
                    comm=comm,
                    out=staged.out,
                    missing_pos=missing_pos,
                    remote=bool(staged.remote),
                    precomputed_order=staged.remote_order,
                    precomputed_send_counts=staged.remote_send_counts,
                    precomputed_recv_counts=_take_staged_recv_counts(staged),
                    profile=profile,
                    profile_prefix=profile_prefix,
                    profile_device=profile_device,
            ),
            profile=profile,
            profile_prefix=profile_prefix,
            profile_device=profile_device,
        )
    distributed = dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1
    if int(node_ids.numel()) == 0:
        if distributed and not bool(getattr(store.features, "node_features_replicated", False)):
            return _launch_remote_node_fetch(store, node_ids.new_empty((0,)), keys, comm=comm)
        return PendingNodeFeatureFetch(keys=keys, out=_empty_outputs(store.features, keys, 0), remote=False)
    if not bool(assume_unique):
        _debug_feature_fetch("unique_begin", nodes=int(node_ids.numel()))
        start = _profile_start(enabled, profile_device)
        unique_nodes, inverse = _unique_with_inverse(node_ids.long())
        _profile_add(profile, f"{profile_prefix}_unique", start, enabled, profile_device)
        _debug_feature_fetch("unique_end", unique=int(unique_nodes.numel()), original=int(node_ids.numel()))
        if int(unique_nodes.numel()) < int(node_ids.numel()):
            compact = launch_node_feature_fetch(
                store,
                unique_nodes,
                names=keys,
                comm=comm,
                assume_unique=True,
                defer_local_read=bool(defer_local_read),
                profile=profile,
                profile_prefix=profile_prefix,
                profile_device=profile_device,
            )
            return PendingNodeFeatureFetch(
                keys=keys,
                out={},
                remote=compact.remote,
                compact=compact,
                inverse=inverse.long(),
                cache_kind="edge",
                profile=profile,
                profile_prefix=profile_prefix,
                profile_device=profile_device,
                node_access=node_access_request_context(compact),
            )
    row_map = store.features.node_row_map
    if row_map is None:
        _debug_feature_fetch("launch_no_row_map")
        if bool(defer_local_read):
            return PendingNodeFeatureFetch(
                keys=keys,
                out={},
                remote=False,
                local_rows=node_ids.long(),
                local_read_kind="node_ids",
                feature_manager=store.features,
                profile=profile,
                profile_prefix=profile_prefix,
                profile_device=profile_device,
            )
        return PendingNodeFeatureFetch(keys=keys, out=store.features.read_nodes(node_ids, names), remote=False)

    _debug_feature_fetch("row_map_begin", nodes=int(node_ids.numel()), row_map=int(row_map.numel()))
    start = _profile_start(enabled, profile_device)
    rows = node_ids.long() if bool(getattr(store.features, "node_row_map_is_identity", False)) else row_map.index_select(0, node_ids.to(device=row_map.device).long())
    _profile_add(profile, f"{profile_prefix}_row_map", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    present = rows >= 0
    present_count = int(present.sum().item()) if int(present.numel()) else 0
    _profile_add(profile, f"{profile_prefix}_present_check", start, enabled, profile_device)
    _debug_feature_fetch("row_map_end", present=present_count, missing=int(node_ids.numel()) - present_count)
    start = _profile_start(enabled, profile_device)
    all_present = bool(torch.all(present).item())
    _profile_add(profile, f"{profile_prefix}_all_present_check", start, enabled, profile_device)
    if all_present:
        if bool(defer_local_read):
            out = _empty_outputs(store.features, keys, int(node_ids.numel()))
            if (
                distributed
                and not bool(getattr(store.features, "node_features_replicated", False))
            ):
                pending = _launch_remote_node_fetch(store, node_ids.new_empty((0,)), keys, comm=comm, out=out, remote=False)
            else:
                pending = PendingNodeFeatureFetch(keys=keys, out=out, remote=False)
            pending.local_rows = rows.long()
            pending.local_read_kind = "node_rows"
            pending.feature_manager = store.features
            pending.profile = profile
            pending.profile_prefix = profile_prefix
            pending.profile_device = profile_device
            return pending
        start = _profile_start(enabled, profile_device)
        local = store.features.read_node_rows(rows.long(), keys)
        _profile_add(profile, f"{profile_prefix}_local_read", start, enabled, profile_device)
        if (
            distributed
            and not bool(getattr(store.features, "node_features_replicated", False))
        ):
            return _launch_remote_node_fetch(store, node_ids.new_empty((0,)), keys, comm=comm, out=local, remote=False)
        return PendingNodeFeatureFetch(keys=keys, out=local, remote=False)
    if not distributed:
        return PendingNodeFeatureFetch(keys=keys, out={}, remote=True)

    start = _profile_start(enabled, profile_device)
    out = _empty_outputs(store.features, keys, int(node_ids.numel()))
    _profile_add(profile, f"{profile_prefix}_out_alloc", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    any_present = bool(present.any().item())
    _profile_add(profile, f"{profile_prefix}_any_present_check", start, enabled, profile_device)
    local_rows = None
    local_pos = None
    if any_present:
        local_pos = present.nonzero(as_tuple=True)[0].long()
        local_rows = rows.index_select(0, local_pos.to(device=rows.device)).long()
        if not bool(defer_local_read):
            start = _profile_start(enabled, profile_device)
            local = store.features.read_node_rows(local_rows, keys)
            for key, value in local.items():
                out[key].index_copy_(0, local_pos.to(device=out[key].device), value.to(device=out[key].device, dtype=out[key].dtype))
            _profile_add(profile, f"{profile_prefix}_partial_local_read", start, enabled, profile_device)
            local_rows = None
            local_pos = None

    start = _profile_start(enabled, profile_device)
    missing_pos = (~present).nonzero(as_tuple=True)[0].long()
    missing_nodes = node_ids.index_select(0, missing_pos.to(device=node_ids.device)).long()
    _profile_add(profile, f"{profile_prefix}_missing_index", start, enabled, profile_device)
    cached_pos, cached_nodes, cached_values = _read_node_feature_cache(store.features, missing_nodes, keys)
    if cached_pos is not None and cached_nodes is not None and cached_values is not None:
        global_cached_pos = missing_pos.index_select(0, cached_pos.to(device=missing_pos.device))
        for key, value in cached_values.items():
            out[key].index_copy_(0, global_cached_pos.to(device=out[key].device), value.to(device=out[key].device, dtype=out[key].dtype))
        uncached = torch.ones(int(missing_nodes.numel()), dtype=torch.bool, device=missing_nodes.device)
        uncached.index_fill_(0, cached_pos.to(device=missing_nodes.device), False)
        missing_pos = missing_pos.index_select(0, uncached.nonzero(as_tuple=True)[0].to(device=missing_pos.device))
        missing_nodes = missing_nodes.index_select(0, uncached.nonzero(as_tuple=True)[0].to(device=missing_nodes.device))
        if int(missing_nodes.numel()) == 0:
            if distributed and not bool(getattr(store.features, "node_features_replicated", False)):
                pending = _launch_remote_node_fetch(store, node_ids.new_empty((0,)), keys, comm=comm, out=out, remote=False)
            else:
                pending = PendingNodeFeatureFetch(keys=keys, out=out, remote=False)
            pending.local_rows = local_rows
            pending.local_pos = local_pos
            pending.local_read_kind = "node_rows"
            pending.feature_manager = store.features
            return pending
    _debug_feature_fetch("remote_needed_begin", missing=int(missing_nodes.numel()))
    _debug_feature_fetch("remote_needed_end", missing=int(missing_nodes.numel()))
    start = _profile_start(enabled, profile_device)
    pending = _launch_remote_node_fetch(
        store,
        missing_nodes,
        keys,
        comm=comm,
        out=out,
        missing_pos=missing_pos,
        remote=True,
        profile=profile,
        profile_prefix=profile_prefix,
        profile_device=profile_device,
    )
    _profile_add(profile, f"{profile_prefix}_remote_launch", start, enabled, profile_device)
    pending.local_rows = local_rows
    pending.local_pos = local_pos
    pending.local_read_kind = "node_rows"
    pending.feature_manager = store.features
    return pending


def _wrap_staged_node_pending(
    staged: StagedFeatureFetch,
    pending: PendingNodeFeatureFetch,
    *,
    profile: dict[str, float] | None,
    profile_prefix: str,
    profile_device: torch.device | None,
) -> PendingNodeFeatureFetch:
    if staged.inverse is None:
        return pending
    return PendingNodeFeatureFetch(
        keys=pending.keys,
        out={},
        remote=pending.remote,
        compact=pending,
        inverse=staged.inverse.long(),
        profile=profile,
        profile_prefix=profile_prefix,
        profile_device=profile_device,
        node_access=node_access_request_context(pending),
    )


def node_access_request_context(pending: PendingNodeFeatureFetch | None) -> NodeAccessRequestContext | None:
    if pending is None:
        return None
    if pending.node_access is not None:
        return pending.node_access
    if pending.compact is not None:
        return node_access_request_context(pending.compact)
    return None


def launch_edge_feature_fetch(
    store: StoreBundle,
    edge_ids: Tensor,
    *,
    names: Sequence[str] | None = None,
    comm: CommScheduler | None = None,
    assume_unique: bool = False,
    staged: StagedFeatureFetch | None = None,
    defer_local_read: bool = False,
    profile: dict[str, float] | None = None,
    profile_prefix: str = "edge_fetch",
    profile_device: torch.device | None = None,
) -> PendingEdgeFeatureFetch:
    keys = tuple(store.features.edge_features.keys()) if names is None else tuple(names)
    enabled = profile is not None
    _debug_feature_fetch("edge_launch_begin", edges=int(edge_ids.numel()), keys=keys, assume_unique=bool(assume_unique))
    if not store.features.edge_features:
        _debug_feature_fetch("edge_launch_no_features")
        return PendingEdgeFeatureFetch(keys=keys, out={}, remote=False)
    if staged is not None:
        staged.wait()
        if int(staged.missing_ids.numel()) == 0:
            if bool(staged.remote):
                return _launch_remote_edge_fetch(
                    store,
                    _empty_like_staged_ids(staged, edge_ids),
                    keys,
                    comm=comm,
                    out=staged.out,
                    remote=False,
                    profile=profile,
                    profile_prefix=profile_prefix,
                    profile_device=profile_device,
                )
            return PendingEdgeFeatureFetch(keys=keys, out=staged.out, remote=bool(staged.remote))
        missing_ids, missing_pos = _staged_remote_ids(staged, store, "edge_dist_index")
        return _launch_remote_edge_fetch(
            store,
            missing_ids,
            keys,
            comm=comm,
            out=staged.out,
            missing_pos=missing_pos,
            remote=bool(staged.remote),
            precomputed_order=staged.remote_order,
            precomputed_send_counts=staged.remote_send_counts,
            precomputed_recv_counts=_take_staged_recv_counts(staged),
            profile=profile,
            profile_prefix=profile_prefix,
            profile_device=profile_device,
        )
    distributed = dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1
    if int(edge_ids.numel()) == 0:
        if distributed:
            return _launch_remote_edge_fetch(store, edge_ids.new_empty((0,)), keys, comm=comm)
        return PendingEdgeFeatureFetch(keys=keys, out=_empty_edge_outputs(store.features, keys, 0), remote=False)
    if not bool(assume_unique):
        start = _profile_start(enabled, profile_device)
        unique_edges, inverse = _unique_with_inverse(edge_ids.long())
        _profile_add(profile, f"{profile_prefix}_unique", start, enabled, profile_device)
        _debug_feature_fetch("edge_unique_end", unique=int(unique_edges.numel()), original=int(edge_ids.numel()))
        if int(unique_edges.numel()) < int(edge_ids.numel()):
            compact = launch_edge_feature_fetch(
                store,
                unique_edges,
                names=keys,
                comm=comm,
                assume_unique=True,
                defer_local_read=bool(defer_local_read),
                profile=profile,
                profile_prefix=profile_prefix,
                profile_device=profile_device,
            )
            return PendingEdgeFeatureFetch(
                keys=keys,
                out={},
                remote=compact.remote,
                compact=compact,
                inverse=inverse.long(),
                profile=profile,
                profile_prefix=profile_prefix,
                profile_device=profile_device,
            )
    row_map = store.features.edge_row_map
    if row_map is None:
        if bool(defer_local_read):
            return PendingEdgeFeatureFetch(
                keys=keys,
                out={},
                remote=False,
                local_rows=edge_ids.long(),
                local_read_kind="edge_ids",
                feature_manager=store.features,
                profile=profile,
                profile_prefix=profile_prefix,
                profile_device=profile_device,
            )
        return PendingEdgeFeatureFetch(keys=keys, out=store.features.read_edges(edge_ids, names), remote=False)

    start = _profile_start(enabled, profile_device)
    rows = edge_ids.long() if bool(getattr(store.features, "edge_row_map_is_identity", False)) else row_map.index_select(0, edge_ids.to(device=row_map.device).long())
    _profile_add(profile, f"{profile_prefix}_row_map", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    present = rows >= 0
    present_count = int(present.sum().item()) if int(present.numel()) else 0
    _profile_add(profile, f"{profile_prefix}_present_check", start, enabled, profile_device)
    _debug_feature_fetch("edge_row_map_end", present=present_count, missing=int(edge_ids.numel()) - present_count)
    start = _profile_start(enabled, profile_device)
    all_present = bool(torch.all(present).item())
    _profile_add(profile, f"{profile_prefix}_all_present_check", start, enabled, profile_device)
    if all_present:
        if bool(defer_local_read):
            out = _empty_edge_outputs(store.features, keys, int(edge_ids.numel()))
            pending = (
                _launch_remote_edge_fetch(store, edge_ids.new_empty((0,)), keys, comm=comm, out=out, remote=False)
                if distributed
                else PendingEdgeFeatureFetch(keys=keys, out=out, remote=False)
            )
            pending.local_rows = rows.long()
            pending.local_read_kind = "edge_rows"
            pending.feature_manager = store.features
            pending.profile = profile
            pending.profile_prefix = profile_prefix
            pending.profile_device = profile_device
            return pending
        start = _profile_start(enabled, profile_device)
        local = _normalize_comm_feature_payloads(store.features.read_edge_rows(rows.long(), keys))
        _profile_add(profile, f"{profile_prefix}_local_read", start, enabled, profile_device)
        if distributed:
            return _launch_remote_edge_fetch(store, edge_ids.new_empty((0,)), keys, comm=comm, out=local, remote=False)
        return PendingEdgeFeatureFetch(keys=keys, out=local, remote=False)
    if not distributed:
        return PendingEdgeFeatureFetch(keys=keys, out={}, remote=True)

    start = _profile_start(enabled, profile_device)
    out = _empty_edge_outputs(store.features, keys, int(edge_ids.numel()))
    _profile_add(profile, f"{profile_prefix}_out_alloc", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    cached_pos, cached_edges, cached_values = _read_edge_feature_cache(store.features, edge_ids, keys)
    _profile_add(profile, f"{profile_prefix}_cache_read", start, enabled, profile_device)
    if cached_pos is not None and cached_values is not None:
        for key, value in cached_values.items():
            out[key].index_copy_(0, cached_pos.to(device=out[key].device), value.to(device=out[key].device, dtype=out[key].dtype))
        if int(cached_pos.numel()) == int(edge_ids.numel()):
            return PendingEdgeFeatureFetch(keys=keys, out=out, remote=False)
        present = present.clone()
        present.index_fill_(0, cached_pos.to(device=present.device), True)

    start = _profile_start(enabled, profile_device)
    any_present = bool(present.any().item())
    _profile_add(profile, f"{profile_prefix}_any_present_check", start, enabled, profile_device)
    local_rows = None
    local_pos = None
    if any_present:
        local_pos = present.nonzero(as_tuple=True)[0].long()
        local_rows = rows.index_select(0, local_pos.to(device=rows.device)).long()
        if not bool(defer_local_read):
            start = _profile_start(enabled, profile_device)
            local = _normalize_comm_feature_payloads(store.features.read_edge_rows(local_rows, keys))
            for key, value in local.items():
                out[key].index_copy_(0, local_pos.to(device=out[key].device), value.to(device=out[key].device, dtype=out[key].dtype))
            _profile_add(profile, f"{profile_prefix}_partial_local_read", start, enabled, profile_device)
            local_rows = None
            local_pos = None

    start = _profile_start(enabled, profile_device)
    missing_pos = (~present).nonzero(as_tuple=True)[0].long()
    missing_edges = edge_ids.index_select(0, missing_pos.to(device=edge_ids.device)).long()
    _profile_add(profile, f"{profile_prefix}_missing_index", start, enabled, profile_device)
    _debug_feature_fetch("edge_remote_needed_begin", missing=int(missing_edges.numel()))
    _debug_feature_fetch("edge_remote_needed_end", missing=int(missing_edges.numel()))
    start = _profile_start(enabled, profile_device)
    pending = _launch_remote_edge_fetch(
        store,
        missing_edges,
        keys,
        comm=comm,
        out=out,
        missing_pos=missing_pos,
        remote=True,
        profile=profile,
        profile_prefix=profile_prefix,
        profile_device=profile_device,
    )
    _profile_add(profile, f"{profile_prefix}_remote_launch", start, enabled, profile_device)
    pending.local_rows = local_rows
    pending.local_pos = local_pos
    pending.local_read_kind = "edge_rows"
    pending.feature_manager = store.features
    return pending


def finish_node_feature_fetch(pending: PendingNodeFeatureFetch) -> dict[str, Tensor]:
    enabled = pending.profile is not None
    profile = pending.profile
    profile_prefix = pending.profile_prefix
    profile_device = pending.profile_device
    if pending.compact is not None:
        compact = finish_node_feature_fetch(pending.compact)
        inverse = pending.inverse
        if inverse is None:
            return compact
        start = _profile_start(enabled, profile_device)
        out = {
            key: value.index_select(0, inverse.to(device=value.device))
            for key, value in compact.items()
        }
        _profile_add(profile, f"{profile_prefix}_compact_inverse", start, enabled, profile_device)
        return out
    if not pending.response_handles:
        if pending.local_rows is not None:
            return _finish_deferred_local_feature_read(pending)
        return pending.out
    if pending.scheduler is None or pending.missing_pos is None or pending.order is None:
        return pending.out
    fetched: dict[str, Tensor] = {}
    for key, handle in pending.response_handles.items():
        start = _profile_start(enabled, profile_device)
        recv_payload = pending.scheduler.finish_push(handle)
        _profile_add(profile, f"{profile_prefix}_remote_finish_wait", start, enabled, profile_device)
        start = _profile_start(enabled, profile_device)
        restored = recv_payload.new_empty(recv_payload.shape)
        order = pending.order.to(device=recv_payload.device)
        if int(order.numel()) > 0:
            restored.index_copy_(0, order, recv_payload)
        _profile_add(profile, f"{profile_prefix}_remote_restore_order", start, enabled, profile_device)
        fetched[key] = restored
    for key, value in fetched.items():
        start = _profile_start(enabled, profile_device)
        out = pending.out[key]
        pending.out[key].index_copy_(
            0,
            pending.missing_pos.to(device=out.device),
            value.to(device=out.device, dtype=out.dtype),
        )
        _profile_add(profile, f"{profile_prefix}_remote_scatter_missing", start, enabled, profile_device)
    if pending.local_rows is not None:
        start = _profile_start(enabled, profile_device)
        local = _read_deferred_local_features(pending)
        for key, value in local.items():
            if pending.local_pos is None:
                pending.out[key] = value
            else:
                out = pending.out[key]
                pending.out[key].index_copy_(
                    0,
                    pending.local_pos.to(device=out.device),
                    value.to(device=out.device, dtype=out.dtype),
                )
        _profile_add(profile, f"{profile_prefix}_local_read_finish", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    if pending.cache_kind == "edge":
        _write_edge_feature_cache(pending.feature_manager, pending.cache_nodes, fetched)
    else:
        _write_node_feature_cache(pending.feature_manager, pending.cache_nodes, fetched)
    _profile_add(profile, f"{profile_prefix}_remote_cache_write", start, enabled, profile_device)
    pending.response_handles.clear()
    return pending.out


def finish_edge_feature_fetch(pending: PendingEdgeFeatureFetch) -> dict[str, Tensor]:
    return finish_node_feature_fetch(pending)


def _finish_deferred_local_feature_read(pending: PendingNodeFeatureFetch) -> dict[str, Tensor]:
    enabled = pending.profile is not None
    profile = pending.profile
    start = _profile_start(enabled, pending.profile_device)
    local = _read_deferred_local_features(pending)
    _profile_add(profile, f"{pending.profile_prefix}_local_read_finish", start, enabled, pending.profile_device)
    if pending.local_pos is None:
        pending.out.update(local)
        return pending.out
    for key, value in local.items():
        out = pending.out[key]
        pending.out[key].index_copy_(
            0,
            pending.local_pos.to(device=out.device),
            value.to(device=out.device, dtype=out.dtype),
        )
    return pending.out


def _read_deferred_local_features(pending: PendingNodeFeatureFetch) -> dict[str, Tensor]:
    manager = pending.feature_manager
    rows = pending.local_rows
    if manager is None or rows is None:
        return {}
    kind = str(pending.local_read_kind or "node_rows")
    if kind == "node_ids":
        return manager.read_nodes(rows.long(), pending.keys)
    if kind == "edge_ids":
        return _normalize_comm_feature_payloads(manager.read_edges(rows.long(), pending.keys))
    if kind == "edge_rows":
        return _normalize_comm_feature_payloads(manager.read_edge_rows(rows.long(), pending.keys))
    return manager.read_node_rows(rows.long(), pending.keys)


def _launch_remote_node_fetch(
    store: StoreBundle,
    node_ids: Tensor,
    keys: Sequence[str],
    *,
    comm: CommScheduler | None,
    out: dict[str, Tensor] | None = None,
    missing_pos: Tensor | None = None,
    remote: bool = True,
    precomputed_order: Tensor | None = None,
    precomputed_send_counts: Tensor | None = None,
    precomputed_recv_counts: Tensor | None = None,
    profile: dict[str, float] | None = None,
    profile_prefix: str = "node_fetch",
    profile_device: torch.device | None = None,
) -> PendingNodeFeatureFetch:
    world_size = dist.get_world_size()
    scheduler = comm if comm is not None else CommScheduler()
    out = _empty_outputs(store.features, keys, int(node_ids.numel())) if out is None else out
    enabled = profile is not None
    start = _profile_start(enabled, profile_device)
    if precomputed_order is not None and precomputed_send_counts is not None:
        order = precomputed_order.long()
        send_counts = precomputed_send_counts.long().cpu()
    else:
        node_index = _partition_index_on(store, "node_dist_index", node_ids.device)
        owner = dist_part(node_index.index_select(0, node_ids.to(device=node_index.device).long()))
        order = torch.argsort(owner, stable=True) if int(node_ids.numel()) else torch.empty(0, dtype=torch.long)
        send_counts = _dist_counts(owner, world_size)
    _profile_add(profile, f"{profile_prefix}_remote_owner_order", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    recv_counts = precomputed_recv_counts.long().cpu() if precomputed_recv_counts is not None else _all_to_all_counts(send_counts)
    _profile_add(profile, f"{profile_prefix}_remote_counts", start, enabled, profile_device)
    _debug_feature_fetch(
        "request_counts",
        send=send_counts,
        recv=recv_counts,
        nodes=int(node_ids.numel()),
        keys=tuple(keys),
    )
    request_route = Route(
        send_sizes=tuple(int(v) for v in send_counts.tolist()),
        recv_sizes=tuple(int(v) for v in recv_counts.tolist()),
        send_index=order,
    )
    _debug_feature_fetch("request_launch", send=send_counts, recv=recv_counts)
    start = _profile_start(enabled, profile_device)
    request_node_ids = _request_payload_to_comm_device(node_ids)
    _profile_add(profile, f"{profile_prefix}_remote_request_payload_device", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    recv_nodes = scheduler.finish_push(
        scheduler.launch_push(request_route, request_node_ids, name="feature_request:nodes")
    )
    _profile_add(profile, f"{profile_prefix}_remote_request", start, enabled, profile_device)
    _debug_feature_fetch("request_done", recv_nodes=int(recv_nodes.numel()))

    start = _profile_start(enabled, profile_device)
    response_payloads = _read_requested_features(store.features, recv_nodes, keys)
    _profile_add(profile, f"{profile_prefix}_remote_read_requested", start, enabled, profile_device)
    _debug_feature_fetch("read_requested_done", payloads={k: tuple(v.shape) for k, v in response_payloads.items()})
    handles: dict[str, object] = {}
    for key, payload in response_payloads.items():
        response_route = Route(
            send_sizes=tuple(int(v) for v in recv_counts.tolist()),
            recv_sizes=tuple(int(v) for v in send_counts.tolist()),
            send_index=None,
        )
        _debug_feature_fetch("response_launch", key=key, payload=tuple(payload.shape))
        start = _profile_start(enabled, profile_device)
        handles[key] = scheduler.launch_push(response_route, payload.contiguous(), name=f"feature_response:{key}")
        _profile_add(profile, f"{profile_prefix}_remote_response_launch", start, enabled, profile_device)
    if missing_pos is None:
        missing_pos = torch.arange(int(node_ids.numel()), dtype=torch.long, device=node_ids.device)
    node_access = NodeAccessRequestContext(
        order=order.long(),
        send_counts=send_counts.long().cpu(),
        recv_counts=recv_counts.long().cpu(),
        recv_nodes=recv_nodes.long(),
        scheduler=scheduler,
    )
    return PendingNodeFeatureFetch(
        keys=tuple(keys),
        out=out,
        remote=remote,
        missing_pos=missing_pos.long(),
        order=order.long(),
        response_handles=handles,
        scheduler=scheduler,
        cache_nodes=node_ids.long(),
        feature_manager=store.features,
        profile=profile,
        profile_prefix=profile_prefix,
        profile_device=profile_device,
        node_access=node_access,
    )


def _read_node_feature_cache(
    features: FeatureManager,
    node_ids: Tensor,
    keys: Sequence[str],
) -> tuple[Tensor | None, Tensor | None, dict[str, Tensor] | None]:
    if not bool(getattr(features, "node_feature_cache_enabled", False)) or int(node_ids.numel()) == 0:
        return None, None, None
    mask = getattr(features, "node_feature_cache_mask", None)
    values = getattr(features, "node_feature_cache_values", None)
    if not isinstance(mask, Tensor) or not isinstance(values, dict):
        return None, None, None
    rows = node_ids.long().to(device=mask.device)
    hit = mask.index_select(0, rows)
    if not bool(hit.any().item()):
        return None, None, None
    pos = hit.nonzero(as_tuple=True)[0].long()
    hit_nodes = node_ids.index_select(0, pos.to(device=node_ids.device)).long()
    out = {
        key: values[key].index_select(0, hit_nodes.to(device=values[key].device))
        for key in keys
        if key in values
    }
    if len(out) != len(tuple(keys)):
        return None, None, None
    return pos, hit_nodes, out


def _write_node_feature_cache(
    features: FeatureManager | None,
    node_ids: Tensor | None,
    values: Mapping[str, Tensor],
) -> None:
    if features is None or node_ids is None or int(node_ids.numel()) == 0:
        return
    if not bool(getattr(features, "node_feature_cache_enabled", False)):
        return
    mask = getattr(features, "node_feature_cache_mask", None)
    cache = getattr(features, "node_feature_cache_values", None)
    if not isinstance(mask, Tensor) or not isinstance(cache, dict):
        return
    rows = node_ids.long().to(device=mask.device)
    for key, value in values.items():
        target = cache.get(key)
        if not isinstance(target, Tensor):
            continue
        target.index_copy_(0, rows, value.to(device=target.device, dtype=target.dtype))
    mask.index_fill_(0, rows, True)


def _read_edge_feature_cache(
    features: FeatureManager,
    edge_ids: Tensor,
    keys: Sequence[str],
) -> tuple[Tensor | None, Tensor | None, dict[str, Tensor] | None]:
    if not bool(getattr(features, "edge_feature_cache_enabled", False)) or int(edge_ids.numel()) == 0:
        return None, None, None
    cache_ids = getattr(features, "edge_feature_cache_ids", None)
    values = getattr(features, "edge_feature_cache_values", None)
    if not isinstance(cache_ids, Tensor) or not isinstance(values, dict):
        return None, None, None
    capacity = int(cache_ids.numel())
    if capacity <= 0:
        return None, None, None
    ids = edge_ids.long().to(device=cache_ids.device)
    valid = ids >= 0
    if not bool(valid.any().item()):
        return None, None, None
    valid_pos = valid.nonzero(as_tuple=True)[0]
    valid_ids = ids.index_select(0, valid_pos)
    slots = torch.remainder(valid_ids, capacity).long()
    hit = cache_ids.index_select(0, slots) == valid_ids
    if not bool(hit.any().item()):
        return None, None, None
    pos = valid_pos.index_select(0, hit.nonzero(as_tuple=True)[0].long())
    hit_edges = edge_ids.index_select(0, pos.to(device=edge_ids.device)).long()
    hit_slots = slots.index_select(0, hit.nonzero(as_tuple=True)[0].long())
    out = {
        key: values[key].index_select(0, hit_slots.to(device=values[key].device))
        for key in keys
        if key in values
    }
    if len(out) != len(tuple(keys)):
        return None, None, None
    return pos, hit_edges, out


def _write_edge_feature_cache(
    features: FeatureManager | None,
    edge_ids: Tensor | None,
    values: Mapping[str, Tensor],
) -> None:
    if features is None or edge_ids is None or int(edge_ids.numel()) == 0:
        return
    if not bool(getattr(features, "edge_feature_cache_enabled", False)):
        return
    cache_ids = getattr(features, "edge_feature_cache_ids", None)
    cache = getattr(features, "edge_feature_cache_values", None)
    if not isinstance(cache_ids, Tensor) or not isinstance(cache, dict):
        return
    capacity = int(cache_ids.numel())
    if capacity <= 0:
        return
    ids = edge_ids.long().to(device=cache_ids.device)
    valid = ids >= 0
    if not bool(valid.any().item()):
        return
    if not bool(torch.all(valid).item()):
        pos = valid.nonzero(as_tuple=True)[0]
        ids = ids.index_select(0, pos)
        values = {
            key: value.index_select(0, pos.to(device=value.device))
            for key, value in values.items()
        }
    slots = torch.remainder(ids, capacity).long()
    if int(slots.numel()) > 1:
        order = torch.argsort(slots, stable=True)
        sorted_slots = slots.index_select(0, order)
        keep = torch.ones(int(sorted_slots.numel()), dtype=torch.bool, device=sorted_slots.device)
        keep[:-1] = sorted_slots[:-1] != sorted_slots[1:]
        keep_pos = keep.nonzero(as_tuple=True)[0]
        index = order.index_select(0, keep_pos)
        slots = slots.index_select(0, index)
        ids = ids.index_select(0, index)
        values = {
            key: value.index_select(0, index.to(device=value.device))
            for key, value in values.items()
        }
    for key, value in values.items():
        target = cache.get(key)
        if not isinstance(target, Tensor):
            continue
        target.index_copy_(0, slots, value.to(device=target.device, dtype=target.dtype))
    cache_ids.index_copy_(0, slots, ids)


def _stage_feature_fetch(
    features: FeatureManager,
    *,
    ids: Tensor,
    keys: Sequence[str],
    row_map: Tensor | None,
    row_map_identity: bool,
    read_rows,
    empty_fn,
    distributed: bool,
    assume_unique: bool,
    output_device: torch.device | None,
    store: StoreBundle | None = None,
    partition_name: str | None = None,
    stage_remote_route: bool = False,
) -> StagedFeatureFetch:
    inverse: Tensor | None = None
    if not bool(assume_unique):
        ids, inverse = _unique_with_inverse(ids.long())
    ids = ids.long()
    if int(ids.numel()) == 0:
        out = empty_fn(features, keys, 0)
        out, event = _stage_outputs_to_device(out, output_device)
        return StagedFeatureFetch(
            ids=ids,
            keys=tuple(keys),
            out=out,
            missing_ids=ids.new_empty((0,)),
            missing_pos=ids.new_empty((0,)),
            remote=bool(distributed),
            inverse=inverse,
            event=event,
        )
    if row_map is None:
        out = read_rows(ids, keys)
        out, event = _stage_outputs_to_device(out, output_device)
        return StagedFeatureFetch(
            ids=ids,
            keys=tuple(keys),
            out=out,
            missing_ids=ids.new_empty((0,)),
            missing_pos=ids.new_empty((0,)),
            remote=False,
            inverse=inverse,
            event=event,
        )
    rows = ids if bool(row_map_identity) else row_map.index_select(0, ids.to(device=row_map.device))
    present = rows >= 0
    all_present = bool(torch.all(present).item()) if int(present.numel()) else True
    if all_present:
        out = read_rows(rows.long(), keys)
        out, event = _stage_outputs_to_device(out, output_device)
        return StagedFeatureFetch(
            ids=ids,
            keys=tuple(keys),
            out=out,
            missing_ids=ids.new_empty((0,)),
            missing_pos=ids.new_empty((0,)),
            remote=bool(distributed),
            inverse=inverse,
            event=event,
        )
    out = empty_fn(features, keys, int(ids.numel()))
    if bool(present.any().item()):
        local = read_rows(rows[present].long(), keys)
        for key, value in local.items():
            out[key][present.to(device=out[key].device)] = value
    out, event = _stage_outputs_to_device(out, output_device)
    missing_pos = (~present).nonzero(as_tuple=True)[0].long()
    missing_ids = ids.index_select(0, missing_pos.to(device=ids.device)).long()
    remote_order, remote_send_counts = _stage_remote_route(
        store,
        partition_name,
        missing_ids,
        enabled=bool((stage_remote_route or _stage_remote_route_enabled()) and distributed and int(missing_ids.numel()) > 0),
    )
    return StagedFeatureFetch(
        ids=ids,
        keys=tuple(keys),
        out=out,
        missing_ids=missing_ids,
        missing_pos=missing_pos,
        remote=bool(distributed or int(missing_ids.numel()) > 0),
        inverse=inverse,
        event=event,
        remote_order=remote_order,
        remote_send_counts=remote_send_counts,
    )


def _stage_outputs_to_device(
    values: Mapping[str, Tensor],
    output_device: torch.device | None,
) -> tuple[dict[str, Tensor], torch.cuda.Event | None]:
    if output_device is None or output_device.type != "cuda" or not values:
        return dict(values), None
    stream = torch.cuda.Stream(device=output_device)
    out: dict[str, Tensor] = {}
    with torch.cuda.stream(stream):
        for key, value in values.items():
            if value.device.type == "cuda":
                out[key] = value.to(device=output_device, non_blocking=True)
                continue
            source = value.pin_memory() if not value.is_pinned() else value
            out[key] = source.to(device=output_device, non_blocking=True)
        event = torch.cuda.Event()
        event.record(stream)
    return out, event


def _staged_output_device(staged: StagedFeatureFetch) -> torch.device | None:
    for value in staged.out.values():
        return value.device
    return None


def _stage_remote_route(
    store: StoreBundle | None,
    partition_name: str | None,
    ids: Tensor,
    *,
    enabled: bool,
) -> tuple[Tensor | None, Tensor | None]:
    if not bool(enabled) or store is None or partition_name is None or int(ids.numel()) == 0:
        return None, None
    world_size = int(dist.get_world_size()) if dist.is_available() and dist.is_initialized() else 1
    index = _partition_index_on(store, str(partition_name), ids.device)
    owner = dist_part(index.index_select(0, ids.to(device=index.device).long()))
    order = torch.argsort(owner, stable=True)
    send_counts = _dist_counts(owner, world_size)
    return order.long(), send_counts.long()


def _ensure_staged_remote_route(
    staged: StagedFeatureFetch,
    store: StoreBundle,
    partition_name: str,
) -> tuple[Tensor | None, Tensor | None]:
    if staged.remote_order is not None and staged.remote_send_counts is not None:
        return staged.remote_order, staged.remote_send_counts
    ids = staged.missing_ids.long()
    device = _staged_output_device(staged)
    if (
        str(os.environ.get("STARRYGL_STAGE_REMOTE_IDS_ON_DEVICE", "")).strip().lower() in {"1", "true", "yes", "on"}
        and device is not None
        and _partition_index_uses_device(store, partition_name, device)
    ):
        ids = ids.to(device=device, non_blocking=True)
    return _stage_remote_route(
        store,
        partition_name,
        ids,
        enabled=bool(int(staged.missing_ids.numel()) > 0),
    )


def _take_staged_recv_counts(staged: StagedFeatureFetch) -> Tensor | None:
    if staged.remote_recv_counts is not None:
        return staged.remote_recv_counts
    handle = staged.remote_count_handle
    if handle is None:
        return None
    staged.remote_recv_counts = handle.wait()
    staged.remote_count_handle = None
    return staged.remote_recv_counts


def _stage_remote_route_enabled() -> bool:
    return str(os.environ.get("STARRYGL_STAGE_REMOTE_ROUTE", "")).strip().lower() in {"1", "true", "yes", "on"}


def _staged_remote_ids(staged: StagedFeatureFetch, store: StoreBundle, partition_name: str) -> tuple[Tensor, Tensor]:
    device = _staged_output_device(staged)
    use_device_ids = str(os.environ.get("STARRYGL_STAGE_REMOTE_IDS_ON_DEVICE", "")).strip().lower() in {"1", "true", "yes", "on"}
    if not use_device_ids or device is None or not _partition_index_uses_device(store, partition_name, device):
        return staged.missing_ids.long(), staged.missing_pos.long()
    return (
        staged.missing_ids.long().to(device=device, non_blocking=True),
        staged.missing_pos.long().to(device=device, non_blocking=True),
    )


def _request_payload_to_comm_device(ids: Tensor) -> Tensor:
    if not _stage_remote_payload_ids_enabled():
        return ids.long()
    if not (dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1):
        return ids.long()
    if not torch.cuda.is_available() or str(dist.get_backend()).lower() != "nccl":
        return ids.long()
    device = _local_cuda_device()
    if ids.device == device:
        return ids.long()
    return ids.long().to(device=device, non_blocking=True)


def _stage_remote_payload_ids_enabled() -> bool:
    return str(os.environ.get("STARRYGL_STAGE_REMOTE_PAYLOAD_IDS_ON_DEVICE", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _empty_like_staged_ids(staged: StagedFeatureFetch, fallback: Tensor) -> Tensor:
    device = _staged_output_device(staged)
    if device is None:
        return fallback.new_empty((0,))
    return torch.empty(0, dtype=fallback.dtype, device=device)


def _launch_remote_edge_fetch(
    store: StoreBundle,
    edge_ids: Tensor,
    keys: Sequence[str],
    *,
    comm: CommScheduler | None,
    out: dict[str, Tensor] | None = None,
    missing_pos: Tensor | None = None,
    remote: bool = True,
    precomputed_order: Tensor | None = None,
    precomputed_send_counts: Tensor | None = None,
    precomputed_recv_counts: Tensor | None = None,
    profile: dict[str, float] | None = None,
    profile_prefix: str = "edge_fetch",
    profile_device: torch.device | None = None,
) -> PendingEdgeFeatureFetch:
    world_size = dist.get_world_size()
    scheduler = comm if comm is not None else CommScheduler()
    out = _empty_edge_outputs(store.features, keys, int(edge_ids.numel())) if out is None else out
    enabled = profile is not None
    start = _profile_start(enabled, profile_device)
    if precomputed_order is not None and precomputed_send_counts is not None:
        order = precomputed_order.long()
        send_counts = precomputed_send_counts.long().cpu()
    else:
        edge_index = _partition_index_on(store, "edge_dist_index", edge_ids.device)
        owner = dist_part(edge_index.index_select(0, edge_ids.to(device=edge_index.device).long()))
        order = torch.argsort(owner, stable=True) if int(edge_ids.numel()) else torch.empty(0, dtype=torch.long)
        send_counts = _dist_counts(owner, world_size)
    _profile_add(profile, f"{profile_prefix}_remote_owner_order", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    if precomputed_recv_counts is None and _padded_edge_request_enabled():
        return _launch_remote_edge_fetch_padded(
            store,
            edge_ids,
            keys,
            comm=comm,
            out=out,
            missing_pos=missing_pos,
            remote=remote,
            order=order,
            send_counts=send_counts,
            profile=profile,
            profile_prefix=profile_prefix,
            profile_device=profile_device,
            counts_start=start,
        )
    recv_counts = precomputed_recv_counts.long().cpu() if precomputed_recv_counts is not None else _all_to_all_counts(send_counts)
    _profile_add(profile, f"{profile_prefix}_remote_counts", start, enabled, profile_device)
    _debug_feature_fetch(
        "edge_request_counts",
        send=send_counts,
        recv=recv_counts,
        edges=int(edge_ids.numel()),
        keys=tuple(keys),
    )
    request_route = Route(
        send_sizes=tuple(int(v) for v in send_counts.tolist()),
        recv_sizes=tuple(int(v) for v in recv_counts.tolist()),
        send_index=order,
    )
    _debug_feature_fetch("edge_request_launch", send=send_counts, recv=recv_counts)
    start = _profile_start(enabled, profile_device)
    request_edge_ids = _request_payload_to_comm_device(edge_ids)
    _profile_add(profile, f"{profile_prefix}_remote_request_payload_device", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    recv_edges = scheduler.finish_push(
        scheduler.launch_push(request_route, request_edge_ids, name="edge_feature_request:edges")
    )
    _profile_add(profile, f"{profile_prefix}_remote_request", start, enabled, profile_device)
    _debug_feature_fetch("edge_request_done", recv_edges=int(recv_edges.numel()))
    start = _profile_start(enabled, profile_device)
    response_payloads = _read_requested_edge_features(store.features, recv_edges, keys)
    _profile_add(profile, f"{profile_prefix}_remote_read_requested", start, enabled, profile_device)
    _debug_feature_fetch("edge_read_requested_done", payloads={k: tuple(v.shape) for k, v in response_payloads.items()})
    handles: dict[str, object] = {}
    for key, payload in response_payloads.items():
        response_route = Route(
            send_sizes=tuple(int(v) for v in recv_counts.tolist()),
            recv_sizes=tuple(int(v) for v in send_counts.tolist()),
            send_index=None,
        )
        _debug_feature_fetch("edge_response_launch", key=key, payload=tuple(payload.shape))
        start = _profile_start(enabled, profile_device)
        handles[key] = scheduler.launch_push(response_route, payload.contiguous(), name=f"edge_feature_response:{key}")
        _profile_add(profile, f"{profile_prefix}_remote_response_launch", start, enabled, profile_device)
    if missing_pos is None:
        missing_pos = torch.arange(int(edge_ids.numel()), dtype=torch.long, device=edge_ids.device)
    return PendingEdgeFeatureFetch(
        keys=tuple(keys),
        out=out,
        remote=remote,
        missing_pos=missing_pos.long(),
        order=order.long(),
        response_handles=handles,
        scheduler=scheduler,
        cache_nodes=edge_ids.long(),
        feature_manager=store.features,
        cache_kind="edge",
        profile=profile,
        profile_prefix=profile_prefix,
        profile_device=profile_device,
    )


def _launch_remote_edge_fetch_padded(
    store: StoreBundle,
    edge_ids: Tensor,
    keys: Sequence[str],
    *,
    comm: CommScheduler | None,
    out: dict[str, Tensor],
    missing_pos: Tensor | None,
    remote: bool,
    order: Tensor,
    send_counts: Tensor,
    profile: dict[str, float] | None,
    profile_prefix: str,
    profile_device: torch.device | None,
    counts_start: float,
) -> PendingEdgeFeatureFetch:
    enabled = profile is not None
    scheduler = comm if comm is not None else CommScheduler()
    world_size = int(dist.get_world_size())
    fixed_cap = _fixed_padded_edge_request_cap()
    cap = int(fixed_cap) if int(fixed_cap) > 0 else _all_reduce_max_count(int(send_counts.max().item()) if int(send_counts.numel()) else 0)
    if _validate_padded_edge_request_cap() and int(cap) < (int(send_counts.max().item()) if int(send_counts.numel()) else 0):
        raise RuntimeError(
            f"STARRYGL_PADDED_EDGE_FEATURE_REQUEST_CAP={int(cap)} is smaller than local max send count"
        )
    _profile_add(profile, f"{profile_prefix}_remote_counts", counts_start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    send = _padded_request_tensor(edge_ids.long(), order.long(), send_counts.long(), cap)
    _profile_add(profile, f"{profile_prefix}_remote_padded_pack", start, enabled, profile_device)
    request_route = Route(
        send_sizes=tuple(int(cap) for _ in range(world_size)),
        recv_sizes=tuple(int(cap) for _ in range(world_size)),
        send_index=None,
    )
    start = _profile_start(enabled, profile_device)
    recv_padded = scheduler.finish_push(
        scheduler.launch_push(request_route, send, name="edge_feature_request:padded_edges")
    )
    _profile_add(profile, f"{profile_prefix}_remote_request", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    if int(cap) > 0:
        recv_matrix = recv_padded.reshape(world_size, int(cap))
        valid = recv_matrix >= 0
        recv_counts = valid.sum(dim=1).to(dtype=torch.long, device="cpu")
        recv_edges = recv_matrix[valid].long()
    else:
        recv_counts = torch.zeros(world_size, dtype=torch.long)
        recv_edges = recv_padded.new_empty((0,))
    _profile_add(profile, f"{profile_prefix}_remote_padded_unpack", start, enabled, profile_device)
    start = _profile_start(enabled, profile_device)
    response_payloads = _read_requested_edge_features(store.features, recv_edges, keys)
    _profile_add(profile, f"{profile_prefix}_remote_read_requested", start, enabled, profile_device)
    handles: dict[str, object] = {}
    for key, payload in response_payloads.items():
        response_route = Route(
            send_sizes=tuple(int(v) for v in recv_counts.tolist()),
            recv_sizes=tuple(int(v) for v in send_counts.tolist()),
            send_index=None,
        )
        start = _profile_start(enabled, profile_device)
        handles[key] = scheduler.launch_push(response_route, payload.contiguous(), name=f"edge_feature_response:{key}")
        _profile_add(profile, f"{profile_prefix}_remote_response_launch", start, enabled, profile_device)
    if missing_pos is None:
        missing_pos = torch.arange(int(edge_ids.numel()), dtype=torch.long, device=edge_ids.device)
    return PendingEdgeFeatureFetch(
        keys=tuple(keys),
        out=out,
        remote=remote,
        missing_pos=missing_pos.long(),
        order=order.long(),
        response_handles=handles,
        scheduler=scheduler,
        cache_nodes=edge_ids.long(),
        feature_manager=store.features,
        cache_kind="edge",
        profile=profile,
        profile_prefix=profile_prefix,
        profile_device=profile_device,
    )


def _padded_edge_request_enabled() -> bool:
    return str(os.environ.get("STARRYGL_PADDED_EDGE_FEATURE_REQUEST", "")).strip().lower() in {"1", "true", "yes", "on"}


def _fixed_padded_edge_request_cap() -> int:
    return int(os.environ.get("STARRYGL_PADDED_EDGE_FEATURE_REQUEST_CAP", "0") or 0)


def _validate_padded_edge_request_cap() -> bool:
    return str(os.environ.get("STARRYGL_VALIDATE_PADDED_EDGE_FEATURE_CAP", "")).strip().lower() in {"1", "true", "yes", "on"}


def _all_reduce_max_count(value: int) -> int:
    device = _local_cuda_device() if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl" else torch.device("cpu")
    tensor = torch.tensor([int(value)], dtype=torch.long, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return int(tensor.item())


def _padded_request_tensor(ids: Tensor, order: Tensor, send_counts: Tensor, cap: int) -> Tensor:
    world_size = int(send_counts.numel())
    if int(cap) <= 0:
        return ids.new_empty((0,))
    sorted_ids = ids.index_select(0, order.to(device=ids.device).long()) if int(order.numel()) else ids.new_empty((0,))
    padded = ids.new_full((world_size, int(cap)), -1)
    offset = 0
    for peer, count_value in enumerate(send_counts.tolist()):
        count = int(count_value)
        if count > 0:
            padded[peer, :count] = sorted_ids.narrow(0, offset, count).to(device=padded.device)
            offset += count
    return padded.reshape(-1).contiguous()


def _debug_feature_fetch(event: str, **values) -> None:
    if str(os.environ.get("STARRYGL_PROFILE_COMM", "")).strip().lower() not in {"1", "true", "yes", "on"}:
        return
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    normalized = {}
    for key, value in values.items():
        if isinstance(value, Tensor):
            normalized[key] = [int(v) for v in value.cpu().reshape(-1).tolist()]
        else:
            normalized[key] = value
    print(f"[starrygl.comm] rank={int(rank)} event={event} values={normalized}", flush=True)


def _all_to_all_counts(send_counts: Tensor) -> Tensor:
    if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl":
        device = _local_cuda_device()
        send = send_counts.to(device=device)
        if str(os.environ.get("STARRYGL_COUNT_EXCHANGE", "")).strip().lower() == "allgather":
            world = int(dist.get_world_size())
            gathered = torch.empty((world, int(send.numel())), dtype=send.dtype, device=device)
            dist.all_gather_into_tensor(gathered.reshape(-1), send.contiguous())
            rank = int(dist.get_rank())
            return gathered[:, rank].contiguous().cpu()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        return recv.cpu()
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    return recv_counts


def _launch_all_to_all_counts(send_counts: Tensor) -> CountExchangeHandle:
    if not (dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1):
        return CountExchangeHandle(send_counts=send_counts.clone(), recv=send_counts.clone(), work=None)
    if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl":
        device = _local_cuda_device()
        send = send_counts.to(device=device)
        if str(os.environ.get("STARRYGL_COUNT_EXCHANGE", "")).strip().lower() == "allgather":
            world = int(dist.get_world_size())
            gathered = torch.empty((world, int(send.numel())), dtype=send.dtype, device=device)
            work = dist.all_gather_into_tensor(gathered.reshape(-1), send.contiguous(), async_op=True)
            return CountExchangeHandle(
                send_counts=send_counts.long().cpu(),
                recv=gathered,
                work=work,
                select_rank=int(dist.get_rank()),
            )
        recv = torch.empty_like(send)
        work = dist.all_to_all_single(recv, send, async_op=True)
        return CountExchangeHandle(send_counts=send_counts.long().cpu(), recv=recv, work=work)
    recv = torch.empty_like(send_counts)
    work = dist.all_to_all_single(recv, send_counts, async_op=True)
    return CountExchangeHandle(send_counts=send_counts.long().cpu(), recv=recv, work=work)


def _dist_counts(owner: Tensor, world_size: int) -> Tensor:
    if int(owner.numel()) == 0:
        return torch.zeros(int(world_size), dtype=torch.long)
    return torch.bincount(owner.long(), minlength=int(world_size)).to(dtype=torch.long, device="cpu")


def _partition_index_on(store: StoreBundle, name: str, device: torch.device | str) -> Tensor:
    target = torch.device(device)
    index = store.graph.partition[name].long()
    if index.device == target:
        return index
    if target.type == "cpu":
        return index
    if not _partition_index_uses_device(store, name, target):
        return index
    cache = store.graph.runtime_cache
    key = ("partition_index", str(name), str(target))
    cached = cache.get(key)
    if not isinstance(cached, Tensor):
        cached = index.to(device=target, non_blocking=True)
        cache[key] = cached
    return cached


def _partition_index_uses_device(store: StoreBundle, name: str, device: torch.device | str) -> bool:
    target = torch.device(device)
    index = store.graph.partition[name]
    if not isinstance(index, Tensor):
        return False
    if index.device == target:
        return True
    if target.type == "cpu":
        return False
    max_elements = int(os.environ.get("STARRYGL_GPU_PARTITION_INDEX_MAX_ELEMENTS", "8000000") or 0)
    return max_elements > 0 and int(index.numel()) <= max_elements


def _remote_fetch_needed(local_needed: bool) -> bool:
    device = _local_cuda_device() if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl" else torch.device("cpu")
    flag = torch.tensor([1 if local_needed else 0], dtype=torch.int32, device=device)
    _debug_feature_fetch("remote_fetch_needed_allreduce_begin", local_needed=bool(local_needed), device=str(device))
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    _debug_feature_fetch("remote_fetch_needed_allreduce_end", needed=bool(int(flag.item())))
    return bool(int(flag.item()))


def _local_cuda_device() -> torch.device:
    index = int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))
    torch.cuda.set_device(index)
    return torch.device("cuda", index)


def _read_requested_features(features: FeatureManager, node_ids: Tensor, keys: Sequence[str]) -> dict[str, Tensor]:
    if int(node_ids.numel()) == 0:
        return {key: value.new_empty((0, *value.shape[1:])) for key, value in _select_features(features, keys).items()}
    rows = _mapped_rows_or_raise(
        ids=node_ids,
        row_map=features.node_row_map,
        row_count=_feature_row_count(_select_features(features, keys)),
        label="node",
    )
    return features.read_node_rows(rows.long(), keys)


def _read_requested_edge_features(features: FeatureManager, edge_ids: Tensor, keys: Sequence[str]) -> dict[str, Tensor]:
    if int(edge_ids.numel()) == 0:
        return _empty_edge_outputs(features, keys, 0)
    rows = _mapped_rows_or_raise(
        ids=edge_ids,
        row_map=features.edge_row_map,
        row_count=_feature_row_count(_select_edge_features(features, keys)),
        label="edge",
    )
    return _normalize_comm_feature_payloads(features.read_edge_rows(rows.long(), keys))


def _feature_row_count(values: Mapping[str, Tensor]) -> int:
    if not values:
        return 0
    return int(next(iter(values.values())).shape[0])


def _mapped_rows_or_raise(*, ids: Tensor, row_map: Tensor | None, row_count: int, label: str) -> Tensor:
    if row_map is None:
        rows = ids.long()
    else:
        query = ids.to(device=row_map.device).long()
        in_bounds = (query >= 0) & (query < int(row_map.numel()))
        if not bool(torch.all(in_bounds).item()):
            missing = query[~in_bounds].detach().cpu().tolist()
            raise KeyError(f"owner missing requested {label} features outside row map: {missing[:16]}")
        rows = row_map.index_select(0, query)
    present = rows >= 0
    if not bool(torch.all(present).item()):
        query = ids.to(device=rows.device).long()
        missing = query[~present].detach().cpu().tolist()
        raise KeyError(f"owner missing requested {label} features: {missing[:16]}")
    valid_rows = rows < int(row_count)
    if not bool(torch.all(valid_rows).item()):
        bad_rows = rows[~valid_rows].detach().cpu().tolist()
        query = ids.to(device=rows.device).long()
        bad_ids = query[~valid_rows].detach().cpu().tolist()
        raise KeyError(
            f"owner {label} feature row out of range: ids={bad_ids[:16]} rows={bad_rows[:16]} row_count={int(row_count)}"
        )
    return rows


def _empty_outputs(features: FeatureManager, keys: Sequence[str], count: int) -> dict[str, Tensor]:
    return {
        key: value.new_empty((int(count), *value.shape[1:]))
        for key, value in _select_features(features, keys).items()
    }


def _empty_edge_outputs(features: FeatureManager, keys: Sequence[str], count: int) -> dict[str, Tensor]:
    return {
        key: torch.empty(
            (int(count), *value.shape[1:]),
            dtype=_comm_feature_output_dtype(value),
            device=value.device,
        )
        for key, value in _select_edge_features(features, keys).items()
    }


def _select_features(features: FeatureManager, keys: Sequence[str]) -> Mapping[str, Tensor]:
    return {key: features.node_features[key] for key in keys}


def _select_edge_features(features: FeatureManager, keys: Sequence[str]) -> Mapping[str, Tensor]:
    return {key: features.edge_features[key] for key in keys}


def _normalize_comm_feature_payloads(values: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {key: _comm_feature_dtype(value) for key, value in values.items()}


def _comm_feature_dtype(value: Tensor) -> Tensor:
    return value.to(dtype=torch.uint8) if value.dtype == torch.bool else value


def _comm_feature_output_dtype(value: Tensor) -> torch.dtype:
    return torch.uint8 if value.dtype == torch.bool else value.dtype


def _profile_start(enabled: bool, device: torch.device | None = None) -> float:
    if enabled:
        _profile_sync(device)
    return time.perf_counter() if enabled else 0.0


def _profile_add(
    stats: dict[str, float] | None,
    key: str,
    start: float,
    enabled: bool,
    device: torch.device | None = None,
) -> None:
    if enabled and stats is not None:
        _profile_sync(device)
        stats[key] = stats.get(key, 0.0) + (time.perf_counter() - float(start))


def _profile_sync(device: torch.device | None) -> None:
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _unique_with_inverse(values: Tensor) -> tuple[Tensor, Tensor]:
    unique, inverse = torch.unique(values.long(), sorted=True, return_inverse=True)
    return unique.long(), inverse.long()


__all__ = [
    "CountExchangeHandle",
    "NodeAccessRequestContext",
    "PendingEdgeFeatureFetch",
    "PendingNodeFeatureFetch",
    "StagedFeatureFetch",
    "finish_edge_feature_fetch",
    "finish_node_feature_fetch",
    "launch_edge_feature_fetch",
    "launch_node_feature_fetch",
    "materialize_edge_features",
    "materialize_local_edge_features",
    "materialize_node_features",
    "node_access_request_context",
    "prelaunch_staged_feature_counts",
    "stage_edge_feature_fetch",
    "stage_node_feature_fetch",
]
