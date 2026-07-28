from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch import Tensor

from starrygl.model import StateDelta
from starrygl.utils.route import dist_loc, dist_part


@dataclass(frozen=True)
class StateRead:
    node_ids: Tensor
    values: Tensor
    versions: Tensor
    timestamps: Tensor | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass
class PendingStateCommit:
    delta: StateDelta
    local_nodes: Tensor
    local_values: Tensor
    local_timestamps: Tensor | None
    recv_nodes: Any
    recv_values: Any
    recv_timestamps: Any | None = None


@dataclass
class PendingStateFetch:
    node_ids: Tensor
    ready: StateRead | None
    out_values: Tensor | None
    out_versions: Tensor | None
    out_timestamps: Tensor | None
    missing_pos: Tensor | None
    order: Tensor
    recv_values: Any | None
    recv_versions: Any | None
    recv_timestamps: Any | None
    scheduler: Any | None
    remote_inverse: Tensor | None = None


class StateManager:
    def __init__(
        self,
        *,
        values: Tensor,
        timestamps: Tensor | None = None,
        versions: Tensor | None = None,
        row_map: Tensor | None = None,
        node_dist_index: Tensor | None = None,
        kind: str = "state",
        comm: Any | None = None,
        fetch_versions: bool = True,
        freshness_policy: str | None = None,
        min_version: int | Tensor | None = None,
        max_staleness: int | None = None,
    ) -> None:
        self.kind = str(kind)
        self.values = values
        self.timestamps = timestamps if timestamps is not None else torch.zeros(int(values.shape[0]), dtype=torch.float32, device=values.device)
        self.versions = versions if versions is not None else torch.zeros(int(values.shape[0]), dtype=torch.long, device=values.device)
        self.row_map = row_map.long() if row_map is not None else None
        self.row_map_all_present = _row_map_all_present(self.row_map)
        self.row_map_is_identity = _row_map_is_identity(self.row_map)
        self.node_dist_index = node_dist_index.long() if node_dist_index is not None else None
        self._row_map_cache: dict[str, Tensor] = {}
        self._node_dist_index_cache: dict[str, Tensor] = {}
        self.commit_count = 0
        self.comm = comm
        self.fetch_versions = bool(fetch_versions)
        self.freshness_policy = freshness_policy
        self.min_version = min_version
        self.max_staleness = max_staleness
        self._profile_counters: dict[str, int] = {}

    def read(self, node_ids: Tensor, **kwargs: object) -> StateRead:
        rows = self._rows(node_ids.long()).to(device=self.values.device)
        versions = self.versions.index_select(0, rows)
        _validate_freshness(
            versions,
            freshness=kwargs.get("freshness"),
            min_version=kwargs.get("min_version"),
            max_staleness=kwargs.get("max_staleness"),
        )
        return StateRead(
            node_ids=node_ids.long(),
            values=self.values.index_select(0, rows),
            versions=versions,
            timestamps=None if self.timestamps is None else self.timestamps.index_select(0, rows),
        )

    def materialize(self, node_ids: Tensor, **kwargs: object) -> StateRead:
        return self.finish_materialize_async(self.submit_materialize_async(node_ids, **kwargs))

    def submit_materialize_async(self, node_ids: Tensor, **kwargs: object) -> PendingStateFetch:
        node_ids = node_ids.long()
        read_kwargs = _merge_read_kwargs(self, kwargs)
        if int(node_ids.numel()) == 0:
            ready = StateRead(
                node_ids=node_ids,
                values=self.values.new_empty((0, *self.values.shape[1:])),
                versions=self.versions.new_empty((0,)),
                timestamps=None if self.timestamps is None else self.timestamps.new_empty((0,)),
            )
            if _distributed() and self.node_dist_index is not None and self._remote_fetch_needed(False):
                return self._submit_fetch_remote(node_ids, ready=ready)
            return _ready_state_fetch(ready)
        if self.row_map is None:
            ready = self.read(node_ids, **read_kwargs)
            if _distributed() and self.node_dist_index is not None and self._remote_fetch_needed(False):
                return self._submit_fetch_remote(node_ids.new_empty((0,)), ready=ready)
            return _ready_state_fetch(ready)

        rows = node_ids.long() if self.row_map_is_identity else self._row_map_on(node_ids.device).index_select(0, node_ids)
        present = rows >= 0
        if self.row_map_all_present or bool(torch.all(present).item()):
            local = self.read(node_ids, **read_kwargs)
            if (
                not self.row_map_all_present
                and _distributed()
                and self.node_dist_index is not None
                and self._remote_fetch_needed(False)
            ):
                return self._submit_fetch_remote(node_ids.new_empty((0,)), ready=local)
            return _ready_state_fetch(local)
        if not (_distributed() and self.node_dist_index is not None):
            raise KeyError("state row is not local")

        out_values = self.values.new_empty((int(node_ids.numel()), *self.values.shape[1:]))
        out_versions = self.versions.new_empty((int(node_ids.numel()),))
        out_timestamps = None if self.timestamps is None else self.timestamps.new_empty((int(node_ids.numel()),))
        if bool(present.any().item()):
            local_pos = present.nonzero(as_tuple=True)[0]
            local = self.read(node_ids.index_select(0, local_pos), **read_kwargs)
            out_values.index_copy_(0, local_pos.to(device=out_values.device), local.values)
            out_versions.index_copy_(0, local_pos.to(device=out_versions.device), local.versions)
            if out_timestamps is not None and local.timestamps is not None:
                out_timestamps.index_copy_(0, local_pos.to(device=out_timestamps.device), local.timestamps)

        missing_pos = (~present).nonzero(as_tuple=True)[0]
        if _distributed() and self.node_dist_index is not None:
            self._remote_fetch_needed(True)
        return self._submit_fetch_remote(
            node_ids.index_select(0, missing_pos),
            out_values=out_values,
            out_versions=out_versions,
            out_timestamps=out_timestamps,
            missing_pos=missing_pos,
            result_node_ids=node_ids,
        )

    def finish_materialize_async(self, pending: PendingStateFetch) -> StateRead:
        if pending.ready is not None:
            if pending.recv_values is not None and pending.scheduler is not None:
                pending.scheduler.finish_push(pending.recv_values)
                if pending.recv_versions is not None:
                    pending.scheduler.finish_push(pending.recv_versions)
                if pending.recv_timestamps is not None:
                    pending.scheduler.finish_push(pending.recv_timestamps)
            return pending.ready
        if pending.scheduler is None or pending.recv_values is None:
            raise RuntimeError("pending state fetch is missing response handles")
        recv_values = pending.scheduler.finish_push(pending.recv_values)
        recv_versions = pending.scheduler.finish_push(pending.recv_versions) if pending.recv_versions is not None else None
        recv_timestamps = pending.scheduler.finish_push(pending.recv_timestamps) if pending.recv_timestamps is not None else None
        restored_values = recv_values.new_empty(recv_values.shape)
        order = pending.order.to(device=recv_values.device)
        if int(order.numel()) > 0:
            restored_values.index_copy_(0, order, recv_values)
        restored_versions = self.versions.new_zeros((int(pending.order.numel()),))
        if recv_versions is not None:
            restored_versions = recv_versions.new_empty(recv_versions.shape)
            if int(order.numel()) > 0:
                restored_versions.index_copy_(0, order, recv_versions)
        restored_timestamps = None
        if recv_timestamps is not None:
            restored_timestamps = recv_timestamps.new_empty(recv_timestamps.shape)
            if int(order.numel()) > 0:
                restored_timestamps.index_copy_(0, order, recv_timestamps)
        if pending.remote_inverse is not None:
            inverse = pending.remote_inverse
            restored_values = restored_values.index_select(0, inverse.to(device=restored_values.device).long())
            restored_versions = restored_versions.index_select(0, inverse.to(device=restored_versions.device).long())
            if restored_timestamps is not None:
                restored_timestamps = restored_timestamps.index_select(0, inverse.to(device=restored_timestamps.device).long())
        if pending.out_values is None or pending.out_versions is None or pending.missing_pos is None:
            return StateRead(
                node_ids=pending.node_ids.to(device=self.values.device),
                values=restored_values.to(device=self.values.device, dtype=self.values.dtype),
                versions=restored_versions.to(device=self.versions.device, dtype=self.versions.dtype),
                timestamps=None if restored_timestamps is None else restored_timestamps.to(device=self.timestamps.device, dtype=self.timestamps.dtype),
            )
        pending.out_values.index_copy_(0, pending.missing_pos.to(device=pending.out_values.device), restored_values.to(device=pending.out_values.device, dtype=pending.out_values.dtype))
        pending.out_versions.index_copy_(0, pending.missing_pos.to(device=pending.out_versions.device), restored_versions.to(device=pending.out_versions.device, dtype=pending.out_versions.dtype))
        if pending.out_timestamps is not None and restored_timestamps is not None:
            pending.out_timestamps.index_copy_(0, pending.missing_pos.to(device=pending.out_timestamps.device), restored_timestamps.to(device=pending.out_timestamps.device, dtype=pending.out_timestamps.dtype))
        return StateRead(node_ids=pending.node_ids, values=pending.out_values, versions=pending.out_versions, timestamps=pending.out_timestamps)

    def read_all_rows(self) -> StateRead:
        node_ids = torch.arange(int(self.values.shape[0]), dtype=torch.long, device=self.values.device)
        return StateRead(
            node_ids=node_ids,
            values=self.values,
            versions=self.versions,
            timestamps=self.timestamps,
            metadata={"full_rows": True},
        )

    def commit(self, delta: StateDelta) -> None:
        if int(delta.node_ids.numel()) == 0:
            if _distributed() and self.node_dist_index is not None:
                self._push_remote(delta)
            return
        if _distributed() and self.node_dist_index is not None:
            delta = self._push_remote(delta)
        self._commit_local(delta)

    def submit_commit_async(self, delta: StateDelta) -> PendingStateCommit | None:
        if not (_distributed() and self.node_dist_index is not None):
            self.commit(delta)
            return None
        return self._submit_push_remote(delta)

    def finish_commit_async(self, pending: PendingStateCommit | None) -> None:
        if pending is None:
            return
        self._commit_local(self._finish_push_remote(pending))

    def reset(self) -> None:
        self.values.zero_()
        self.versions.zero_()
        if self.timestamps is not None:
            self.timestamps.zero_()
        self.commit_count = 0

    def _push_remote(self, delta: StateDelta) -> StateDelta:
        from starrygl.executor.runtime.comm import CommScheduler, Route

        world_size = dist.get_world_size()
        scheduler = self.comm if self.comm is not None else CommScheduler()
        node_ids = delta.node_ids.long().cpu()
        owner = (
            dist_part(self.node_dist_index.index_select(0, node_ids.to(device=self.node_dist_index.device))).cpu()
            if int(node_ids.numel())
            else node_ids.new_empty((0,))
        )
        local_rank = dist.get_rank()
        local_mask = owner == int(local_rank)
        remote_mask = ~local_mask
        remote_nodes = node_ids[remote_mask]
        remote_values = delta.values.detach().cpu().index_select(0, remote_mask.nonzero(as_tuple=True)[0]) if int(remote_nodes.numel()) else delta.values.detach().cpu().new_empty((0, *delta.values.shape[1:]))
        remote_ts = None
        if delta.timestamps is not None:
            remote_ts = delta.timestamps.detach().cpu().index_select(0, remote_mask.nonzero(as_tuple=True)[0]) if int(remote_nodes.numel()) else delta.timestamps.detach().cpu().new_empty((0,))

        order = torch.argsort(owner[remote_mask], stable=True) if int(remote_nodes.numel()) else torch.empty(0, dtype=torch.long)
        send_nodes = remote_nodes.index_select(0, order).contiguous() if int(remote_nodes.numel()) else remote_nodes
        send_values = remote_values.index_select(0, order).contiguous() if int(remote_values.numel()) else remote_values
        send_ts = remote_ts.index_select(0, order).contiguous() if remote_ts is not None and int(remote_ts.numel()) else remote_ts
        send_owner = owner[remote_mask].index_select(0, order) if int(remote_nodes.numel()) else owner.new_empty((0,))
        send_counts = torch.tensor([int((send_owner == peer).sum().item()) for peer in range(world_size)], dtype=torch.long)
        recv_counts = _all_to_all_counts(send_counts)
        route = Route(
            send_sizes=tuple(int(v) for v in send_counts.tolist()),
            recv_sizes=tuple(int(v) for v in recv_counts.tolist()),
            send_index=None,
        )

        recv_nodes = scheduler.finish_push(
            scheduler.launch_push(route, send_nodes.contiguous(), name=f"state_push:{self.kind}:nodes")
        )
        recv_values = scheduler.finish_push(
            scheduler.launch_push(route, send_values.contiguous(), name=f"state_push:{self.kind}:values")
        )
        recv_ts = None
        if delta.timestamps is not None:
            if send_ts is None:
                send_ts = delta.timestamps.detach().cpu().new_empty((0,))
            recv_ts = scheduler.finish_push(
                scheduler.launch_push(route, send_ts.contiguous(), name=f"state_push:{self.kind}:timestamps")
            )

        keep_pos = local_mask.nonzero(as_tuple=True)[0]
        local_nodes = node_ids.index_select(0, keep_pos)
        local_values = delta.values.detach().cpu().index_select(0, keep_pos) if int(keep_pos.numel()) else delta.values.detach().cpu().new_empty((0, *delta.values.shape[1:]))
        local_ts = delta.timestamps.detach().cpu().index_select(0, keep_pos) if delta.timestamps is not None and int(keep_pos.numel()) else None
        merged_nodes = torch.cat((local_nodes, recv_nodes), dim=0)
        merged_values = torch.cat((local_values, recv_values), dim=0).to(device=self.values.device, dtype=self.values.dtype)
        merged_ts = None
        if delta.timestamps is not None:
            local_ts = local_ts if local_ts is not None else delta.timestamps.detach().cpu().new_empty((0,))
            merged_ts = torch.cat((local_ts, recv_ts), dim=0).to(device=self.values.device, dtype=self.timestamps.dtype if self.timestamps is not None else delta.timestamps.dtype)
        return StateDelta(node_ids=merged_nodes.to(device=self.values.device), values=merged_values, kind=delta.kind, timestamps=merged_ts, metadata=delta.metadata)

    def _submit_push_remote(self, delta: StateDelta) -> PendingStateCommit:
        from starrygl.executor.runtime.comm import CommScheduler, Route

        world_size = dist.get_world_size()
        scheduler = self.comm if self.comm is not None else CommScheduler()
        node_ids = delta.node_ids.long()
        owner = (
            dist_part(self.node_dist_index.index_select(0, node_ids.to(device=self.node_dist_index.device))).cpu()
            if int(node_ids.numel())
            else torch.empty(0, dtype=torch.long)
        )
        local_rank = dist.get_rank()
        local_mask = owner == int(local_rank)
        remote_pos = (~local_mask).nonzero(as_tuple=True)[0]
        local_pos = local_mask.nonzero(as_tuple=True)[0]
        remote_owner = owner.index_select(0, remote_pos) if int(remote_pos.numel()) else owner.new_empty((0,))
        order = torch.argsort(remote_owner, stable=True) if int(remote_owner.numel()) else torch.empty(0, dtype=torch.long)
        send_owner = remote_owner.index_select(0, order) if int(remote_owner.numel()) else remote_owner
        send_counts = torch.tensor([int((send_owner == peer).sum().item()) for peer in range(world_size)], dtype=torch.long)
        recv_counts = _all_to_all_counts(send_counts)
        route = Route(
            send_sizes=tuple(int(v) for v in send_counts.tolist()),
            recv_sizes=tuple(int(v) for v in recv_counts.tolist()),
            send_index=None,
        )

        node_ids_cpu = node_ids.cpu()
        send_nodes_cpu = node_ids_cpu.index_select(0, remote_pos).index_select(0, order) if int(remote_pos.numel()) else node_ids_cpu.new_empty((0,))
        values_device = self.values.device
        send_nodes = send_nodes_cpu.to(device=values_device, non_blocking=True).contiguous()
        values = delta.values.detach().to(device=values_device, dtype=self.values.dtype)
        remote_values = values.index_select(0, remote_pos.to(device=values_device)) if int(remote_pos.numel()) else values.new_empty((0, *values.shape[1:]))
        send_values = remote_values.index_select(0, order.to(device=values_device)).contiguous() if int(remote_values.numel()) else remote_values.contiguous()

        recv_timestamps = None
        send_ts = None
        local_timestamps = None
        if delta.timestamps is not None:
            ts_device = self.timestamps.device if self.timestamps is not None else values_device
            ts_dtype = self.timestamps.dtype if self.timestamps is not None else delta.timestamps.dtype
            timestamps = delta.timestamps.detach().to(device=ts_device, dtype=ts_dtype)
            remote_ts = timestamps.index_select(0, remote_pos.to(device=ts_device)) if int(remote_pos.numel()) else timestamps.new_empty((0,))
            send_ts = remote_ts.index_select(0, order.to(device=ts_device)).contiguous() if int(remote_ts.numel()) else remote_ts.contiguous()
            local_timestamps = timestamps.index_select(0, local_pos.to(device=ts_device)) if int(local_pos.numel()) else timestamps.new_empty((0,))

        local_nodes = node_ids_cpu.index_select(0, local_pos).to(device=values_device, non_blocking=True) if int(local_pos.numel()) else torch.empty(0, dtype=torch.long, device=values_device)
        local_values = values.index_select(0, local_pos.to(device=values_device)) if int(local_pos.numel()) else values.new_empty((0, *values.shape[1:]))
        recv_nodes = scheduler.launch_push(route, send_nodes, name=f"state_push:{self.kind}:nodes")
        recv_values = scheduler.launch_push(route, send_values, name=f"state_push:{self.kind}:values")
        if send_ts is not None:
            recv_timestamps = scheduler.launch_push(route, send_ts, name=f"state_push:{self.kind}:timestamps")
        return PendingStateCommit(
            delta=delta,
            local_nodes=local_nodes,
            local_values=local_values,
            local_timestamps=local_timestamps,
            recv_nodes=recv_nodes,
            recv_values=recv_values,
            recv_timestamps=recv_timestamps,
        )

    def _finish_push_remote(self, pending: PendingStateCommit) -> StateDelta:
        scheduler = self.comm
        if scheduler is None:
            from starrygl.executor.runtime.comm import CommScheduler

            scheduler = CommScheduler()
        recv_nodes = scheduler.finish_push(pending.recv_nodes)
        recv_values = scheduler.finish_push(pending.recv_values)
        recv_ts = scheduler.finish_push(pending.recv_timestamps) if pending.recv_timestamps is not None else None
        merged_nodes = torch.cat((pending.local_nodes.to(device=recv_nodes.device), recv_nodes), dim=0)
        merged_values = torch.cat((pending.local_values.to(device=recv_values.device), recv_values), dim=0).to(device=self.values.device, dtype=self.values.dtype)
        merged_ts = None
        if pending.delta.timestamps is not None:
            local_ts = pending.local_timestamps
            if local_ts is None:
                ts_device = recv_ts.device if recv_ts is not None else self.values.device
                local_ts = torch.empty(0, dtype=(self.timestamps.dtype if self.timestamps is not None else pending.delta.timestamps.dtype), device=ts_device)
            merged_ts = torch.cat((local_ts.to(device=recv_ts.device), recv_ts), dim=0).to(device=self.timestamps.device if self.timestamps is not None else self.values.device, dtype=self.timestamps.dtype if self.timestamps is not None else pending.delta.timestamps.dtype)
        return StateDelta(
            node_ids=merged_nodes.to(device=self.values.device),
            values=merged_values,
            kind=pending.delta.kind,
            timestamps=merged_ts,
            metadata=pending.delta.metadata,
        )

    def _fetch_remote(self, node_ids: Tensor) -> StateRead:
        return self.finish_materialize_async(self._submit_fetch_remote(node_ids.long()))

    def _submit_fetch_remote(
        self,
        node_ids: Tensor,
        *,
        ready: StateRead | None = None,
        out_values: Tensor | None = None,
        out_versions: Tensor | None = None,
        out_timestamps: Tensor | None = None,
        missing_pos: Tensor | None = None,
        result_node_ids: Tensor | None = None,
    ) -> PendingStateFetch:
        from starrygl.executor.runtime.comm import CommScheduler, Route

        world_size = dist.get_world_size()
        scheduler = self.comm if self.comm is not None else CommScheduler()
        device = self.values.device
        node_ids = node_ids.long().to(device=device, non_blocking=True)
        result_node_ids = node_ids if result_node_ids is None else result_node_ids.long()
        remote_inverse = None
        query_nodes = node_ids
        if int(node_ids.numel()) > 1:
            query_nodes, remote_inverse = torch.unique(node_ids.long(), sorted=True, return_inverse=True)
        owner = (
            dist_part(self._node_dist_index_on(query_nodes.device).index_select(0, query_nodes)).to(device=device)
            if int(query_nodes.numel())
            else query_nodes.new_empty((0,))
        )
        order = torch.argsort(owner, stable=True) if int(query_nodes.numel()) else torch.empty(0, dtype=torch.long, device=device)
        send_owner = owner.index_select(0, order) if int(query_nodes.numel()) else owner
        send_counts = torch.bincount(send_owner.long(), minlength=world_size).to(dtype=torch.long).cpu()
        recv_counts = _all_to_all_counts(send_counts)
        self._record_fetch_profile(
            requested=int(node_ids.numel()),
            send_counts=send_counts,
            recv_counts=recv_counts,
            value_width=int(self.values[0].numel()) if int(self.values.shape[0]) else int(torch.empty(self.values.shape[1:]).numel()),
            timestamp_width=0 if self.timestamps is None else 1,
            version_width=1 if self.fetch_versions else 0,
        )
        request_route = Route(
            send_sizes=tuple(int(v) for v in send_counts.tolist()),
            recv_sizes=tuple(int(v) for v in recv_counts.tolist()),
            send_index=order,
        )
        recv_nodes = scheduler.finish_push(
            scheduler.launch_push(request_route, query_nodes.long(), name=f"state_request:{self.kind}:nodes")
        )
        response = self.read(recv_nodes.to(device=self.values.device)) if int(recv_nodes.numel()) else StateRead(
            node_ids=recv_nodes,
            values=self.values.new_empty((0, *self.values.shape[1:])),
            versions=self.versions.new_empty((0,)),
            timestamps=None if self.timestamps is None else self.timestamps.new_empty((0,)),
        )

        response_route = Route(
            send_sizes=tuple(int(v) for v in recv_counts.tolist()),
            recv_sizes=tuple(int(v) for v in send_counts.tolist()),
            send_index=None,
        )
        recv_values = scheduler.launch_push(
            response_route,
            response.values.detach().contiguous(),
            name=f"state_response:{self.kind}:values",
        )
        recv_versions = None
        if self.fetch_versions:
            recv_versions = scheduler.launch_push(
                response_route,
                response.versions.detach().contiguous(),
                name=f"state_response:{self.kind}:versions",
            )
        recv_timestamps = None
        if self.timestamps is not None:
            send_ts = response.timestamps.detach().contiguous() if response.timestamps is not None else self.timestamps.detach().new_empty((0,))
            recv_timestamps = scheduler.launch_push(
                response_route,
                send_ts,
                name=f"state_response:{self.kind}:timestamps",
            )
        return PendingStateFetch(
            node_ids=result_node_ids.to(device=self.values.device),
            ready=ready,
            out_values=out_values,
            out_versions=out_versions,
            out_timestamps=out_timestamps,
            missing_pos=missing_pos,
            order=order.long(),
            recv_values=recv_values,
            recv_versions=recv_versions,
            recv_timestamps=recv_timestamps,
            scheduler=scheduler,
            remote_inverse=remote_inverse,
        )

    def profile_counters(self) -> dict[str, int]:
        return dict(self._profile_counters)

    def _remote_fetch_needed(self, local_needed: bool) -> bool:
        flag = torch.tensor(
            [1 if bool(local_needed) else 0],
            dtype=torch.int32,
            device=torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl" else torch.device("cpu"),
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        needed = bool(int(flag.item()))
        if not needed:
            key = f"state_fetch_{self.kind}_skipped_empty"
            self._profile_counters[key] = self._profile_counters.get(key, 0) + 1
        return needed

    def _record_fetch_profile(
        self,
        *,
        requested: int,
        send_counts: Tensor,
        recv_counts: Tensor,
        value_width: int,
        timestamp_width: int,
        version_width: int,
    ) -> None:
        sent = int(send_counts.sum().item())
        received = int(recv_counts.sum().item())
        prefix = f"state_fetch_{self.kind}"
        payload_width = int(value_width) + int(timestamp_width) + int(version_width)
        counters = self._profile_counters
        counters[f"{prefix}_calls"] = counters.get(f"{prefix}_calls", 0) + 1
        counters[f"{prefix}_requested_nodes"] = counters.get(f"{prefix}_requested_nodes", 0) + int(requested)
        counters[f"{prefix}_sent_requests"] = counters.get(f"{prefix}_sent_requests", 0) + sent
        counters[f"{prefix}_received_requests"] = counters.get(f"{prefix}_received_requests", 0) + received
        counters[f"{prefix}_response_items"] = counters.get(f"{prefix}_response_items", 0) + sent
        counters[f"{prefix}_served_items"] = counters.get(f"{prefix}_served_items", 0) + received
        counters[f"{prefix}_response_values"] = counters.get(f"{prefix}_response_values", 0) + sent * payload_width
        counters[f"{prefix}_served_values"] = counters.get(f"{prefix}_served_values", 0) + received * payload_width

    def _commit_local(self, delta: StateDelta) -> None:
        if int(delta.node_ids.numel()) == 0:
            return
        rows = self._rows(delta.node_ids.long().to(device=self.values.device))
        values = delta.values.to(device=self.values.device, dtype=self.values.dtype)
        keep = torch.ones(int(rows.numel()), dtype=torch.bool, device=self.values.device)
        timestamps = None
        if delta.timestamps is not None and self.timestamps is not None:
            timestamps = delta.timestamps.to(device=self.values.device, dtype=self.timestamps.dtype)
            keep = timestamps >= self.timestamps.index_select(0, rows)
        if not bool(keep.any().item()):
            return
        rows = rows[keep]
        values = values[keep]
        if timestamps is not None:
            timestamps = timestamps[keep]
        self.values.index_copy_(0, rows, values)
        self.versions.index_add_(0, rows, torch.ones(int(rows.numel()), dtype=self.versions.dtype, device=self.versions.device))
        if timestamps is not None and self.timestamps is not None:
            self.timestamps.index_copy_(0, rows, timestamps)
        self.commit_count += 1

    def _rows(self, node_ids: Tensor) -> Tensor:
        if self.row_map_is_identity:
            rows = node_ids.long()
        elif self.row_map is not None:
            rows = self._row_map_on(node_ids.device).index_select(0, node_ids.long())
        elif self.node_dist_index is not None:
            rows = dist_loc(self._node_dist_index_on(node_ids.device).index_select(0, node_ids.long()))
        else:
            rows = node_ids.long()
        if bool(torch.any(rows < 0).item()):
            raise KeyError("state row is not local")
        return rows.long()

    def _row_map_on(self, device: torch.device | str) -> Tensor:
        if self.row_map is None:
            raise KeyError("state row_map is not available")
        target = torch.device(device)
        if self.row_map.device == target:
            return self.row_map
        key = str(target)
        cached = self._row_map_cache.get(key)
        if cached is None:
            cached = self.row_map.to(device=target, non_blocking=True)
            self._row_map_cache[key] = cached
        return cached

    def _node_dist_index_on(self, device: torch.device | str) -> Tensor:
        if self.node_dist_index is None:
            raise KeyError("state node_dist_index is not available")
        target = torch.device(device)
        if self.node_dist_index.device == target:
            return self.node_dist_index
        key = str(target)
        cached = self._node_dist_index_cache.get(key)
        if cached is None:
            cached = self.node_dist_index.to(device=target, non_blocking=True)
            self._node_dist_index_cache[key] = cached
        return cached


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1


def _ready_state_fetch(read: StateRead) -> PendingStateFetch:
    return PendingStateFetch(
        node_ids=read.node_ids,
        ready=read,
        out_values=None,
        out_versions=None,
        out_timestamps=None,
        missing_pos=None,
        order=torch.empty(0, dtype=torch.long, device=read.node_ids.device),
        recv_values=None,
        recv_versions=None,
        recv_timestamps=None,
        scheduler=None,
    )


def _merge_read_kwargs(manager: StateManager, kwargs: Mapping[str, object]) -> dict[str, object]:
    out = dict(kwargs)
    if out.get("freshness") is None and manager.freshness_policy is not None:
        out["freshness"] = manager.freshness_policy
    if out.get("min_version") is None and manager.min_version is not None:
        out["min_version"] = manager.min_version
    if out.get("max_staleness") is None and manager.max_staleness is not None:
        out["max_staleness"] = manager.max_staleness
    return out


def _all_to_all_counts(send_counts: Tensor) -> Tensor:
    if torch.cuda.is_available() and str(dist.get_backend()).lower() == "nccl":
        device = torch.device("cuda", torch.cuda.current_device())
        send = send_counts.to(device=device)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        return recv.cpu()
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    return recv_counts


def _validate_freshness(versions: Tensor, *, freshness: object, min_version: object, max_staleness: object) -> None:
    if freshness is None or min_version is None:
        return
    policy = str(freshness)
    if policy not in {"exact", "bounded_stale"}:
        return
    minimum = torch.as_tensor(min_version, dtype=versions.dtype, device=versions.device)
    if int(minimum.numel()) == 1:
        minimum = minimum.expand_as(versions)
    else:
        minimum = minimum.reshape_as(versions)
    if policy == "bounded_stale":
        minimum = minimum - (0 if max_staleness is None else int(max_staleness))
    if bool(torch.any(versions < minimum).item()):
        raise RuntimeError(f"state freshness policy {policy!r} rejected stale values")


def _row_map_all_present(row_map: Tensor | None) -> bool:
    return row_map is not None and int(row_map.numel()) > 0 and bool(torch.all(row_map >= 0).item())


def _row_map_is_identity(row_map: Tensor | None) -> bool:
    return row_map is not None and int(row_map.numel()) > 0 and bool(torch.equal(row_map.cpu(), torch.arange(int(row_map.numel()), dtype=row_map.dtype)))


__all__ = ["PendingStateCommit", "StateManager", "StateRead"]
