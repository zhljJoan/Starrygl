from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch import Tensor

from starrygl.utils.route import dist_part


@dataclass(frozen=True)
class MailboxRead:
    node_ids: Tensor
    values: Tensor
    versions: Tensor
    timestamps: Tensor
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass
class PendingMailboxCommit:
    local_nodes: Tensor
    local_messages: Tensor
    local_timestamps: Tensor
    recv_nodes: Any
    recv_messages: Any
    recv_timestamps: Any


@dataclass
class PendingMailboxFetch:
    node_ids: Tensor
    ready: MailboxRead | None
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


class MailboxManager:
    """Runtime-owned TGN/APAN mailbox state.

    `values[n, k]` stores the k-th message slot for node n.  The first
    implementation keeps writes timestamp ordered by replacing the oldest slot;
    for the common TGN case `mailbox_size == 1`, this is exactly latest-message
    semantics.
    """

    def __init__(
        self,
        *,
        values: Tensor,
        timestamps: Tensor | None = None,
        versions: Tensor | None = None,
        row_map: Tensor | None = None,
        node_dist_index: Tensor | None = None,
        kind: str = "mailbox",
        comm: Any | None = None,
        fetch_versions: bool = True,
    ) -> None:
        if values.dim() != 3:
            raise ValueError("MailboxManager.values must have shape [num_nodes, mailbox_size, msg_dim]")
        self.kind = str(kind)
        self.values = values
        shape = values.shape[:2]
        self.timestamps = timestamps if timestamps is not None else torch.zeros(shape, dtype=torch.float32, device=values.device)
        self.versions = versions if versions is not None else torch.zeros(shape, dtype=torch.long, device=values.device)
        self.row_map = row_map.long() if row_map is not None else None
        self.row_map_all_present = _row_map_all_present(self.row_map)
        self.row_map_is_identity = _row_map_is_identity(self.row_map)
        self.node_dist_index = node_dist_index.long() if node_dist_index is not None else None
        self._row_map_cache: dict[str, Tensor] = {}
        self._node_dist_index_cache: dict[str, Tensor] = {}
        self.commit_count = 0
        self.comm = comm
        self.fetch_versions = bool(fetch_versions)
        self._profile_counters: dict[str, int] = {}

    def read(self, node_ids: Tensor, **_: object) -> MailboxRead:
        rows = self._rows(node_ids.long()).to(device=self.values.device)
        return MailboxRead(
            node_ids=node_ids.long(),
            values=self.values.index_select(0, rows),
            versions=self.versions.index_select(0, rows).amax(dim=1),
            timestamps=self.timestamps.index_select(0, rows),
        )

    def materialize(self, node_ids: Tensor) -> MailboxRead:
        return self.finish_materialize_async(self.submit_materialize_async(node_ids))

    def submit_materialize_async(self, node_ids: Tensor) -> PendingMailboxFetch:
        node_ids = node_ids.long()
        if int(node_ids.numel()) == 0:
            ready = MailboxRead(
                node_ids=node_ids,
                values=self.values.new_empty((0, *self.values.shape[1:])),
                versions=self.versions.new_empty((0,)),
                timestamps=self.timestamps.new_empty((0, *self.timestamps.shape[1:])),
            )
            if _distributed() and self.node_dist_index is not None and self._remote_fetch_needed(False):
                return self._submit_fetch_remote(node_ids, ready=ready)
            return _ready_mailbox_fetch(ready)
        if self.row_map is None:
            ready = self.read(node_ids)
            if _distributed() and self.node_dist_index is not None and self._remote_fetch_needed(False):
                return self._submit_fetch_remote(node_ids.new_empty((0,)), ready=ready)
            return _ready_mailbox_fetch(ready)

        rows = node_ids.long() if self.row_map_is_identity else self._row_map_on(node_ids.device).index_select(0, node_ids)
        present = rows >= 0
        if self.row_map_all_present or bool(torch.all(present).item()):
            local = self.read(node_ids)
            if (
                not self.row_map_all_present
                and _distributed()
                and self.node_dist_index is not None
                and self._remote_fetch_needed(False)
            ):
                return self._submit_fetch_remote(node_ids.new_empty((0,)), ready=local)
            return _ready_mailbox_fetch(local)
        if not (_distributed() and self.node_dist_index is not None):
            raise KeyError("mailbox row is not local")

        out_values = self.values.new_empty((int(node_ids.numel()), *self.values.shape[1:]))
        out_versions = self.versions.new_empty((int(node_ids.numel()),))
        out_timestamps = self.timestamps.new_empty((int(node_ids.numel()), *self.timestamps.shape[1:]))
        if bool(present.any().item()):
            local_pos = present.nonzero(as_tuple=True)[0]
            local = self.read(node_ids.index_select(0, local_pos))
            out_values.index_copy_(0, local_pos.to(device=out_values.device), local.values)
            out_versions.index_copy_(0, local_pos.to(device=out_versions.device), local.versions)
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

    def finish_materialize_async(self, pending: PendingMailboxFetch) -> MailboxRead:
        if pending.ready is not None:
            if pending.recv_values is not None and pending.scheduler is not None:
                pending.scheduler.finish_push(pending.recv_values)
                if pending.recv_versions is not None:
                    pending.scheduler.finish_push(pending.recv_versions)
                if pending.recv_timestamps is not None:
                    pending.scheduler.finish_push(pending.recv_timestamps)
            return pending.ready
        if pending.scheduler is None or pending.recv_values is None or pending.recv_timestamps is None:
            raise RuntimeError("pending mailbox fetch is missing response handles")
        recv_values = pending.scheduler.finish_push(pending.recv_values)
        recv_versions = pending.scheduler.finish_push(pending.recv_versions) if pending.recv_versions is not None else None
        recv_timestamps = pending.scheduler.finish_push(pending.recv_timestamps)
        restored_values = recv_values.new_empty(recv_values.shape)
        restored_versions = self.versions.new_zeros((int(pending.order.numel()),))
        restored_timestamps = recv_timestamps.new_empty(recv_timestamps.shape)
        order = pending.order.to(device=recv_values.device)
        if int(order.numel()) > 0:
            restored_values.index_copy_(0, order, recv_values)
            if recv_versions is not None:
                restored_versions = recv_versions.new_empty(recv_versions.shape)
                restored_versions.index_copy_(0, order, recv_versions)
            restored_timestamps.index_copy_(0, order, recv_timestamps)
        if pending.remote_inverse is not None:
            inverse = pending.remote_inverse
            restored_values = restored_values.index_select(0, inverse.to(device=restored_values.device).long())
            restored_versions = restored_versions.index_select(0, inverse.to(device=restored_versions.device).long())
            restored_timestamps = restored_timestamps.index_select(0, inverse.to(device=restored_timestamps.device).long())
        if pending.out_values is None or pending.out_versions is None or pending.out_timestamps is None or pending.missing_pos is None:
            return MailboxRead(
                node_ids=pending.node_ids.to(device=self.values.device),
                values=restored_values.to(device=self.values.device, dtype=self.values.dtype),
                versions=restored_versions.to(device=self.versions.device, dtype=self.versions.dtype),
                timestamps=restored_timestamps.to(device=self.timestamps.device, dtype=self.timestamps.dtype),
            )
        pending.out_values.index_copy_(0, pending.missing_pos.to(device=pending.out_values.device), restored_values.to(device=pending.out_values.device, dtype=pending.out_values.dtype))
        pending.out_versions.index_copy_(0, pending.missing_pos.to(device=pending.out_versions.device), restored_versions.to(device=pending.out_versions.device, dtype=pending.out_versions.dtype))
        pending.out_timestamps.index_copy_(0, pending.missing_pos.to(device=pending.out_timestamps.device), restored_timestamps.to(device=pending.out_timestamps.device, dtype=pending.out_timestamps.dtype))
        return MailboxRead(node_ids=pending.node_ids, values=pending.out_values, versions=pending.out_versions, timestamps=pending.out_timestamps)

    def append(self, node_ids: Tensor, messages: Tensor, timestamps: Tensor) -> None:
        if int(node_ids.numel()) == 0:
            return
        rows, messages, timestamps = self._deduplicate_latest(node_ids, messages, timestamps)
        rows = self._rows(rows.to(device=self.values.device)).to(device=self.values.device)
        messages = messages.to(device=self.values.device, dtype=self.values.dtype).reshape(int(rows.numel()), -1)
        timestamps = timestamps.to(device=self.values.device, dtype=self.timestamps.dtype).reshape(-1)
        if int(messages.shape[1]) != int(self.values.shape[2]):
            messages = _fit_last_dim(messages, int(self.values.shape[2]))
        slot = self.timestamps.index_select(0, rows).argmin(dim=1)
        self.values[rows, slot] = messages
        self.timestamps[rows, slot] = timestamps
        self.versions[rows, slot] += 1
        self.commit_count += 1

    def commit(self, delta) -> None:
        messages = delta.metadata.get("mailbox_messages")
        timestamps = delta.metadata.get("mailbox_timestamps")
        nodes = delta.metadata.get("mailbox_nodes", delta.node_ids)
        if messages is None or timestamps is None:
            if _distributed() and self.node_dist_index is not None:
                self._push_remote(
                    torch.empty(0, dtype=torch.long),
                    self.values.new_empty((0, int(self.values.shape[2]))),
                    self.timestamps.new_empty((0,)),
                )
            return
        if _distributed() and self.node_dist_index is not None:
            nodes, messages, timestamps = self._push_remote(nodes.long(), messages, timestamps)
        self.append(nodes.long(), messages, timestamps)

    def submit_commit_async(self, delta) -> PendingMailboxCommit | None:
        messages = delta.metadata.get("mailbox_messages")
        timestamps = delta.metadata.get("mailbox_timestamps")
        nodes = delta.metadata.get("mailbox_nodes", delta.node_ids)
        if messages is None or timestamps is None:
            if _distributed() and self.node_dist_index is not None:
                return self._submit_push_remote(
                    torch.empty(0, dtype=torch.long),
                    self.values.new_empty((0, int(self.values.shape[2]))),
                    self.timestamps.new_empty((0,)),
                )
            return None
        if not (_distributed() and self.node_dist_index is not None):
            self.append(nodes.long(), messages, timestamps)
            return None
        return self._submit_push_remote(nodes.long(), messages, timestamps)

    def finish_commit_async(self, pending: PendingMailboxCommit | None) -> None:
        if pending is None:
            return
        nodes, messages, timestamps = self._finish_push_remote(pending)
        self.append(nodes.long(), messages, timestamps)

    def reset(self) -> None:
        self.values.zero_()
        self.timestamps.zero_()
        self.versions.zero_()
        self.commit_count = 0

    def _rows(self, node_ids: Tensor) -> Tensor:
        if self.row_map is None:
            rows = node_ids.long()
        elif self.row_map_is_identity:
            rows = node_ids.long()
        elif self.node_dist_index is not None:
            rows = self._row_map_on(node_ids.device).index_select(0, node_ids.long())
        else:
            rows = self._row_map_on(node_ids.device).index_select(0, node_ids.long())
        if bool(torch.any(rows < 0).item()):
            raise KeyError("mailbox row is not local")
        return rows.long()

    def _push_remote(self, node_ids: Tensor, messages: Tensor, timestamps: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        from starrygl.executor.runtime.comm import CommScheduler, Route

        world_size = dist.get_world_size()
        scheduler = self.comm if self.comm is not None else CommScheduler()
        node_ids = node_ids.long().cpu()
        owner = (
            dist_part(self.node_dist_index.index_select(0, node_ids.to(device=self.node_dist_index.device))).cpu()
            if int(node_ids.numel())
            else node_ids.new_empty((0,))
        )
        local_rank = dist.get_rank()
        local_mask = owner == int(local_rank)
        remote_pos = (~local_mask).nonzero(as_tuple=True)[0]
        remote_nodes = node_ids.index_select(0, remote_pos)
        remote_messages = messages.detach().cpu().index_select(0, remote_pos) if int(remote_pos.numel()) else messages.detach().cpu().new_empty((0, *messages.shape[1:]))
        remote_ts = timestamps.detach().cpu().index_select(0, remote_pos) if int(remote_pos.numel()) else timestamps.detach().cpu().new_empty((0,))
        remote_owner = owner.index_select(0, remote_pos)
        order = torch.argsort(remote_owner, stable=True) if int(remote_owner.numel()) else torch.empty(0, dtype=torch.long)
        send_owner = remote_owner.index_select(0, order) if int(remote_owner.numel()) else remote_owner
        send_counts = torch.tensor([int((send_owner == peer).sum().item()) for peer in range(world_size)], dtype=torch.long)
        recv_counts = _all_to_all_counts(send_counts)
        route = Route(
            send_sizes=tuple(int(v) for v in send_counts.tolist()),
            recv_sizes=tuple(int(v) for v in recv_counts.tolist()),
            send_index=None,
        )
        send_nodes = remote_nodes.index_select(0, order).contiguous() if int(remote_nodes.numel()) else remote_nodes
        send_messages = remote_messages.index_select(0, order).contiguous() if int(remote_messages.numel()) else remote_messages
        send_ts = remote_ts.index_select(0, order).contiguous() if int(remote_ts.numel()) else remote_ts
        recv_nodes = scheduler.finish_push(scheduler.launch_push(route, send_nodes, name=f"mailbox_push:{self.kind}:nodes"))
        recv_messages = scheduler.finish_push(scheduler.launch_push(route, send_messages, name=f"mailbox_push:{self.kind}:messages"))
        recv_ts = scheduler.finish_push(scheduler.launch_push(route, send_ts, name=f"mailbox_push:{self.kind}:timestamps"))
        local_pos = local_mask.nonzero(as_tuple=True)[0]
        local_nodes = node_ids.index_select(0, local_pos)
        local_messages = messages.detach().cpu().index_select(0, local_pos) if int(local_pos.numel()) else messages.detach().cpu().new_empty((0, *messages.shape[1:]))
        local_ts = timestamps.detach().cpu().index_select(0, local_pos) if int(local_pos.numel()) else timestamps.detach().cpu().new_empty((0,))
        return (
            torch.cat((local_nodes, recv_nodes), dim=0).to(device=self.values.device),
            torch.cat((local_messages, recv_messages), dim=0).to(device=self.values.device, dtype=self.values.dtype),
            torch.cat((local_ts, recv_ts), dim=0).to(device=self.timestamps.device, dtype=self.timestamps.dtype),
        )

    def _submit_push_remote(self, node_ids: Tensor, messages: Tensor, timestamps: Tensor) -> PendingMailboxCommit:
        from starrygl.executor.runtime.comm import CommScheduler, Route

        world_size = dist.get_world_size()
        scheduler = self.comm if self.comm is not None else CommScheduler()
        node_ids = node_ids.long()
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

        device = self.values.device
        node_ids_cpu = node_ids.cpu()
        send_nodes_cpu = node_ids_cpu.index_select(0, remote_pos).index_select(0, order) if int(remote_pos.numel()) else node_ids_cpu.new_empty((0,))
        send_nodes = send_nodes_cpu.to(device=device, non_blocking=True).contiguous()
        msg = messages.detach().to(device=device, dtype=self.values.dtype)
        remote_messages = msg.index_select(0, remote_pos.to(device=device)) if int(remote_pos.numel()) else msg.new_empty((0, *msg.shape[1:]))
        send_messages = remote_messages.index_select(0, order.to(device=device)).contiguous() if int(remote_messages.numel()) else remote_messages.contiguous()
        ts = timestamps.detach().to(device=self.timestamps.device, dtype=self.timestamps.dtype)
        remote_ts = ts.index_select(0, remote_pos.to(device=ts.device)) if int(remote_pos.numel()) else ts.new_empty((0,))
        send_ts = remote_ts.index_select(0, order.to(device=ts.device)).contiguous() if int(remote_ts.numel()) else remote_ts.contiguous()

        recv_nodes = scheduler.launch_push(route, send_nodes, name=f"mailbox_push:{self.kind}:nodes")
        recv_messages = scheduler.launch_push(route, send_messages, name=f"mailbox_push:{self.kind}:messages")
        recv_timestamps = scheduler.launch_push(route, send_ts, name=f"mailbox_push:{self.kind}:timestamps")
        local_nodes = node_ids_cpu.index_select(0, local_pos).to(device=device, non_blocking=True) if int(local_pos.numel()) else torch.empty(0, dtype=torch.long, device=device)
        local_messages = msg.index_select(0, local_pos.to(device=device)) if int(local_pos.numel()) else msg.new_empty((0, *msg.shape[1:]))
        local_ts = ts.index_select(0, local_pos.to(device=ts.device)) if int(local_pos.numel()) else ts.new_empty((0,))
        return PendingMailboxCommit(
            local_nodes=local_nodes,
            local_messages=local_messages,
            local_timestamps=local_ts,
            recv_nodes=recv_nodes,
            recv_messages=recv_messages,
            recv_timestamps=recv_timestamps,
        )

    def _finish_push_remote(self, pending: PendingMailboxCommit) -> tuple[Tensor, Tensor, Tensor]:
        scheduler = self.comm
        if scheduler is None:
            from starrygl.executor.runtime.comm import CommScheduler

            scheduler = CommScheduler()
        recv_nodes = scheduler.finish_push(pending.recv_nodes)
        recv_messages = scheduler.finish_push(pending.recv_messages)
        recv_ts = scheduler.finish_push(pending.recv_timestamps)
        return (
            torch.cat((pending.local_nodes.to(device=recv_nodes.device), recv_nodes), dim=0).to(device=self.values.device),
            torch.cat((pending.local_messages.to(device=recv_messages.device), recv_messages), dim=0).to(device=self.values.device, dtype=self.values.dtype),
            torch.cat((pending.local_timestamps.to(device=recv_ts.device), recv_ts), dim=0).to(device=self.timestamps.device, dtype=self.timestamps.dtype),
        )

    def _fetch_remote(self, node_ids: Tensor) -> MailboxRead:
        return self.finish_materialize_async(self._submit_fetch_remote(node_ids.long()))

    def _submit_fetch_remote(
        self,
        node_ids: Tensor,
        *,
        ready: MailboxRead | None = None,
        out_values: Tensor | None = None,
        out_versions: Tensor | None = None,
        out_timestamps: Tensor | None = None,
        missing_pos: Tensor | None = None,
        result_node_ids: Tensor | None = None,
    ) -> PendingMailboxFetch:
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
            timestamp_width=int(self.timestamps.shape[1]) if self.timestamps.dim() > 1 else 1,
            version_width=1 if self.fetch_versions else 0,
        )
        request_route = Route(
            send_sizes=tuple(int(v) for v in send_counts.tolist()),
            recv_sizes=tuple(int(v) for v in recv_counts.tolist()),
            send_index=order,
        )
        recv_nodes = scheduler.finish_push(scheduler.launch_push(request_route, query_nodes, name=f"mailbox_request:{self.kind}:nodes"))
        response = self.read(recv_nodes.to(device=self.values.device)) if int(recv_nodes.numel()) else MailboxRead(
            node_ids=recv_nodes,
            values=self.values.new_empty((0, *self.values.shape[1:])),
            versions=self.versions.new_empty((0,)),
            timestamps=self.timestamps.new_empty((0, *self.timestamps.shape[1:])),
        )
        response_route = Route(
            send_sizes=tuple(int(v) for v in recv_counts.tolist()),
            recv_sizes=tuple(int(v) for v in send_counts.tolist()),
            send_index=None,
        )
        recv_values = scheduler.launch_push(response_route, response.values.detach().contiguous(), name=f"mailbox_response:{self.kind}:values")
        recv_versions = (
            scheduler.launch_push(response_route, response.versions.detach().contiguous(), name=f"mailbox_response:{self.kind}:versions")
            if self.fetch_versions
            else None
        )
        recv_timestamps = scheduler.launch_push(response_route, response.timestamps.detach().contiguous(), name=f"mailbox_response:{self.kind}:timestamps")
        return PendingMailboxFetch(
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
            key = f"mailbox_fetch_{self.kind}_skipped_empty"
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
        prefix = f"mailbox_fetch_{self.kind}"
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

    def _deduplicate_latest(self, node_ids: Tensor, messages: Tensor, timestamps: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        node_ids = node_ids.long()
        timestamps = timestamps.reshape(-1)
        if int(node_ids.numel()) <= 1:
            return node_ids, messages, timestamps
        unique_nodes, inverse = torch.unique(node_ids, sorted=True, return_inverse=True)
        if int(unique_nodes.numel()) == int(node_ids.numel()):
            return node_ids, messages, timestamps
        latest_ts = timestamps.new_full((int(unique_nodes.numel()),), -torch.inf)
        latest_ts.scatter_reduce_(0, inverse.to(device=timestamps.device), timestamps, reduce="amax", include_self=True)
        keep = timestamps == latest_ts.index_select(0, inverse.to(device=timestamps.device))
        pos = torch.arange(int(node_ids.numel()), dtype=torch.long, device=node_ids.device)
        latest_pos = torch.full((int(unique_nodes.numel()),), -1, dtype=torch.long, device=node_ids.device)
        latest_pos.scatter_reduce_(0, inverse, pos.masked_fill(~keep.to(device=pos.device), -1), reduce="amax", include_self=True)
        return (
            unique_nodes,
            messages.index_select(0, latest_pos.to(device=messages.device)),
            timestamps.index_select(0, latest_pos.to(device=timestamps.device)),
        )

    def _row_map_on(self, device: torch.device | str) -> Tensor:
        if self.row_map is None:
            raise KeyError("mailbox row_map is not available")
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
            raise KeyError("mailbox node_dist_index is not available")
        target = torch.device(device)
        if self.node_dist_index.device == target:
            return self.node_dist_index
        key = str(target)
        cached = self._node_dist_index_cache.get(key)
        if cached is None:
            cached = self.node_dist_index.to(device=target, non_blocking=True)
            self._node_dist_index_cache[key] = cached
        return cached


def _fit_last_dim(value: Tensor, width: int) -> Tensor:
    if int(value.shape[-1]) == int(width):
        return value
    if int(value.shape[-1]) > int(width):
        return value[..., : int(width)]
    pad = value.new_zeros((*value.shape[:-1], int(width) - int(value.shape[-1])))
    return torch.cat((value, pad), dim=-1)


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1


def _ready_mailbox_fetch(read: MailboxRead) -> PendingMailboxFetch:
    return PendingMailboxFetch(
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


def _row_map_all_present(row_map: Tensor | None) -> bool:
    return row_map is not None and int(row_map.numel()) > 0 and bool(torch.all(row_map >= 0).item())


def _row_map_is_identity(row_map: Tensor | None) -> bool:
    return row_map is not None and int(row_map.numel()) > 0 and bool(torch.equal(row_map.cpu(), torch.arange(int(row_map.numel()), dtype=row_map.dtype)))


__all__ = ["MailboxManager", "MailboxRead", "PendingMailboxCommit"]
