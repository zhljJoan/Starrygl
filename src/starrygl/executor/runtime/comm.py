from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
import time
from typing import Mapping

import torch
import torch.distributed as dist
from torch import Tensor
from torch.autograd import Function


_PROFILE_STATS: dict[str, float] = {}


def _profile_enabled() -> bool:
    return str(os.environ.get("STARRYGL_PROFILE_COMM", "")).strip().lower() in {"1", "true", "yes", "on"}


def _profile_add(key: str, value: float = 1.0) -> None:
    if not _profile_enabled():
        return
    _PROFILE_STATS[key] = float(_PROFILE_STATS.get(key, 0.0)) + float(value)


def get_comm_profile(*, reset: bool = False) -> dict[str, float]:
    out = {key: float(value) for key, value in sorted(_PROFILE_STATS.items())}
    if reset:
        _PROFILE_STATS.clear()
    return out


@dataclass(frozen=True)
class Route:
    send_sizes: tuple[int, ...]
    recv_sizes: tuple[int, ...]
    send_index: Tensor | None = None
    recv_index: Tensor | None = None
    output_len: int | None = None

    @property
    def send_len(self) -> int:
        return int(sum(self.send_sizes))

    @property
    def recv_len(self) -> int:
        return int(sum(self.recv_sizes))

    @property
    def world_size(self) -> int:
        return len(self.send_sizes)

    def to(self, *args, **kwargs) -> Route:
        return Route(
            send_sizes=self.send_sizes,
            recv_sizes=self.recv_sizes,
            send_index=None if self.send_index is None else self.send_index.to(*args, **kwargs),
            recv_index=None if self.recv_index is None else self.recv_index.to(*args, **kwargs),
            output_len=self.output_len,
        )

    def pin_memory(self, device=None) -> Route:
        return Route(
            send_sizes=self.send_sizes,
            recv_sizes=self.recv_sizes,
            send_index=None if self.send_index is None else self.send_index.pin_memory(device=device),
            recv_index=None if self.recv_index is None else self.recv_index.pin_memory(device=device),
            output_len=self.output_len,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "send_sizes": list(self.send_sizes),
            "recv_sizes": list(self.recv_sizes),
            "send_index": self.send_index,
            "recv_index": self.recv_index,
            "output_len": self.output_len,
        }

    @classmethod
    def empty(cls, world_size: int) -> Route:
        sizes = tuple(0 for _ in range(int(world_size)))
        return cls(send_sizes=sizes, recv_sizes=sizes, send_index=torch.empty(0, dtype=torch.long), output_len=0)


@dataclass
class RouteHandle:
    route: Route
    local: Tensor
    recv_buffer: Tensor
    work: dist.Work | None
    op: str
    name: str
    event: torch.cuda.Event | None = None
    send_buffer: Tensor | None = None

    def wait(self) -> Tensor:
        if self.work is not None:
            self.work.wait()
        return self._result()

    def ready(self) -> bool:
        if self.event is not None:
            return bool(self.event.query())
        if self.work is None:
            return True
        completed = getattr(self.work, "is_completed", None)
        return bool(completed()) if callable(completed) else False

    def result(self) -> Tensor:
        return self.wait()

    def wait_on_stream(self, stream: torch.cuda.Stream | None = None) -> Tensor:
        if self.event is not None and stream is not None:
            stream.wait_event(self.event)
        if self.work is not None:
            self.work.wait()
        return self._result()

    async def async_wait(self, stream: torch.cuda.Stream | None = None) -> Tensor:
        await asyncio.sleep(0.0)
        return self.wait_on_stream(stream)

    def __await__(self):
        return self.async_wait().__await__()

    def _result(self) -> Tensor:
        if self.op == "pull":
            if self.route.recv_index is None:
                return torch.cat((self.local, self.recv_buffer), dim=0)
            rows = self.route.recv_index.to(device=self.recv_buffer.device).long()
            size = int(self.route.output_len) if self.route.output_len is not None else max(
                int(self.local.shape[0]),
                int(rows.max().item()) + 1 if int(rows.numel()) else 0,
            )
            out = self.local.new_zeros((size, *self.local.shape[1:]))
            if int(self.local.shape[0]) > 0:
                out[: int(self.local.shape[0])] = self.local
            if int(rows.numel()) > 0:
                out.index_copy_(0, rows, self.recv_buffer)
            return out
        if self.op == "push":
            return self.recv_buffer
        raise RuntimeError(f"unknown route handle op: {self.op!r}")


@dataclass
class AllGatherHandle:
    recv_counts: Tensor
    recv_buffer: Tensor
    work: dist.Work | None
    name: str
    max_len: int
    output_device: torch.device
    event: torch.cuda.Event | None = None
    send_buffer: Tensor | None = None

    def wait(self) -> Tensor:
        if self.work is not None:
            self.work.wait()
        return self._result()

    def ready(self) -> bool:
        if self.event is not None:
            return bool(self.event.query())
        if self.work is None:
            return True
        completed = getattr(self.work, "is_completed", None)
        return bool(completed()) if callable(completed) else False

    def result(self) -> Tensor:
        return self.wait()

    def _result(self) -> Tensor:
        if int(self.recv_counts.numel()) == 1:
            count = int(self.recv_counts[0].item())
            return self.recv_buffer[:count].to(device=self.output_device)
        parts = []
        offset = 0
        for count in self.recv_counts.tolist():
            count = int(count)
            if count:
                parts.append(self.recv_buffer[offset : offset + count])
            offset += int(self.max_len)
        if not parts:
            shape = (0, *self.recv_buffer.shape[1:])
            return self.recv_buffer.new_empty(shape).to(device=self.output_device)
        return torch.cat(parts, dim=0).to(device=self.output_device)


class _AutogradPullContext:
    def __init__(self, route: Route, x_shape: tuple[int, ...], group: dist.ProcessGroup | None) -> None:
        self.route = route
        self.x_shape = x_shape
        self.group = group
        self.forward_task: tuple[Tensor, Tensor, Tensor, dist.Work] | Tensor | None = None
        self.backward_task: tuple[Tensor, Tensor, Tensor, dist.Work] | None = None

    def forward_send(self, x: Tensor) -> None:
        assert self.forward_task is None
        send_index = self.route.send_index
        if send_index is None or not _distributed():
            self.forward_task = x
            return
        _profile_add("autograd_pull_forward_launches")
        _profile_add("autograd_pull_forward_send_rows", self.route.send_len)
        _profile_add("autograd_pull_forward_recv_rows", self.route.recv_len)
        _profile_add("autograd_pull_forward_payload_elements", (self.route.send_len + self.route.recv_len) * int(x[0].numel() if int(x.shape[0]) else 0))
        start = time.perf_counter()
        send = x.index_select(0, send_index.to(device=x.device).long()).contiguous()
        recv = x.new_empty((self.route.recv_len, *x.shape[1:]))
        work = dist.all_to_all_single(
            recv,
            send,
            self.route.recv_sizes,
            self.route.send_sizes,
            group=self.group,
            async_op=True,
        )
        _profile_add("autograd_pull_forward_launch_seconds", time.perf_counter() - start)
        self.forward_task = (x, recv, send, work)

    def forward_recv(self) -> Tensor:
        task = self.forward_task
        assert task is not None
        self.forward_task = None
        if isinstance(task, Tensor):
            return task
        x, recv, _send, work = task
        start = time.perf_counter()
        work.wait()
        _profile_add("autograd_pull_forward_wait_seconds", time.perf_counter() - start)
        _profile_add("autograd_pull_forward_waits")
        start = time.perf_counter()
        recv_index = self.route.recv_index
        if recv_index is None:
            out = torch.cat((x, recv), dim=0)
            _profile_add("autograd_pull_forward_result_seconds", time.perf_counter() - start)
            return out
        rows = recv_index.to(device=recv.device).long()
        size = int(self.route.output_len) if self.route.output_len is not None else max(
            int(x.shape[0]),
            int(rows.max().item()) + 1 if int(rows.numel()) else 0,
        )
        out = x.new_zeros((size, *x.shape[1:]))
        if int(x.shape[0]) > 0:
            out[: int(x.shape[0])] = x
        if int(rows.numel()) > 0:
            out.index_copy_(0, rows, recv)
        _profile_add("autograd_pull_forward_result_seconds", time.perf_counter() - start)
        return out

    def backward_send(self, grad_output: Tensor) -> None:
        send_index = self.route.send_index
        if send_index is None or not _distributed():
            self.backward_task = (
                grad_output,
                grad_output.new_empty((0, *grad_output.shape[1:])),
                grad_output.new_empty((0, *grad_output.shape[1:])),
                _CompletedWork(),
            )
            return
        _profile_add("autograd_pull_backward_launches")
        _profile_add("autograd_pull_backward_send_rows", self.route.recv_len)
        _profile_add("autograd_pull_backward_recv_rows", self.route.send_len)
        _profile_add("autograd_pull_backward_payload_elements", (self.route.send_len + self.route.recv_len) * int(grad_output[0].numel() if int(grad_output.shape[0]) else 0))
        start = time.perf_counter()
        grad_x = grad_output.new_zeros(self.x_shape)
        local_rows = min(int(self.x_shape[0]), int(grad_output.shape[0]))
        if local_rows > 0:
            grad_x[:local_rows].copy_(grad_output[:local_rows])
        recv_index = self.route.recv_index
        if recv_index is None:
            remote_grad = grad_output[int(self.x_shape[0]) :].contiguous()
        else:
            rows = recv_index.to(device=grad_output.device).long()
            remote_grad = grad_output.index_select(0, rows).contiguous()
        returned = grad_output.new_empty((self.route.send_len, *grad_output.shape[1:]))
        work = dist.all_to_all_single(
            returned,
            remote_grad,
            self.route.send_sizes,
            self.route.recv_sizes,
            group=self.group,
            async_op=True,
        )
        _profile_add("autograd_pull_backward_launch_seconds", time.perf_counter() - start)
        self.backward_task = (grad_x, returned, remote_grad, work)

    def backward_recv(self) -> Tensor:
        task = self.backward_task
        assert task is not None
        self.backward_task = None
        grad_x, returned, _remote_grad, work = task
        start = time.perf_counter()
        work.wait()
        _profile_add("autograd_pull_backward_wait_seconds", time.perf_counter() - start)
        _profile_add("autograd_pull_backward_waits")
        start = time.perf_counter()
        send_index = self.route.send_index
        if send_index is not None and int(send_index.numel()) > 0 and int(returned.numel()) > 0:
            grad_x.index_add_(0, send_index.to(device=grad_x.device).long(), returned)
        _profile_add("autograd_pull_backward_result_seconds", time.perf_counter() - start)
        return grad_x


class _CompletedWork:
    def wait(self) -> None:
        return None


class _AutogradRoutePullSend(Function):
    @staticmethod
    def forward(ctx, x: Tensor, route: Route, group: object):
        pull_ctx = _AutogradPullContext(route, tuple(x.shape), group)
        pull_ctx.forward_send(x)
        key = torch.empty(0, dtype=torch.float32, device=x.device)
        key._starrygl_pull_ctx = pull_ctx
        ctx.pull_ctx = pull_ctx
        return key

    @staticmethod
    def backward(ctx, _grad_key: Tensor):
        return ctx.pull_ctx.backward_recv(), None, None


class _AutogradRoutePullRecv(Function):
    @staticmethod
    def forward(ctx, key: Tensor):
        pull_ctx = key._starrygl_pull_ctx
        ctx.pull_ctx = pull_ctx
        return pull_ctx.forward_recv()

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        ctx.pull_ctx.backward_send(grad_output)
        return torch.empty(0, dtype=torch.float32, device=grad_output.device)


@dataclass
class AutogradRoutePullHandle:
    key: Tensor

    def wait(self) -> Tensor:
        return _AutogradRoutePullRecv.apply(self.key)

    def result(self) -> Tensor:
        return self.wait()

    def ready(self) -> bool:
        return False

    def wait_on_stream(self, stream: torch.cuda.Stream | None = None) -> Tensor:
        del stream
        return self.wait()

    async def async_wait(self, stream: torch.cuda.Stream | None = None) -> Tensor:
        del stream
        await asyncio.sleep(0.0)
        return self.wait()

    def __await__(self):
        return self.async_wait().__await__()


def autograd_pull_async(route: Route, x: Tensor, *, group: dist.ProcessGroup | None = None) -> AutogradRoutePullHandle:
    if route.send_index is None or not _distributed():
        empty_route = Route(send_sizes=(0,), recv_sizes=(0,), send_index=None, output_len=int(x.shape[0]))
        return AutogradRoutePullHandle(_AutogradRoutePullSend.apply(x, empty_route, group))
    return AutogradRoutePullHandle(_AutogradRoutePullSend.apply(x, route, group))


def autograd_pull(route: Route, x: Tensor, *, group: dist.ProcessGroup | None = None) -> Tensor:
    if route.send_index is None or not _distributed():
        return x
    return autograd_pull_async(route, x, group=group).wait()


class _AutogradRoutePush(Function):
    @staticmethod
    def forward(ctx, x: Tensor, send_index: Tensor, send_sizes: Tensor, recv_sizes: Tensor, group: object):
        send_index = send_index.long().to(device=x.device)
        send = x.index_select(0, send_index).contiguous()
        send_sizes_tuple = tuple(int(v) for v in send_sizes.cpu().tolist())
        recv_sizes_tuple = tuple(int(v) for v in recv_sizes.cpu().tolist())
        recv = x.new_empty((sum(recv_sizes_tuple), *x.shape[1:]))
        dist.all_to_all_single(recv, send, recv_sizes_tuple, send_sizes_tuple, group=group)
        ctx.group = group
        ctx.x_shape = tuple(x.shape)
        ctx.save_for_backward(send_index, send_sizes.cpu(), recv_sizes.cpu())
        return recv

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        send_index, send_sizes, recv_sizes = ctx.saved_tensors
        send_sizes_tuple = tuple(int(v) for v in send_sizes.tolist())
        recv_sizes_tuple = tuple(int(v) for v in recv_sizes.tolist())
        returned = grad_output.new_empty((sum(send_sizes_tuple), *grad_output.shape[1:]))
        dist.all_to_all_single(returned, grad_output.contiguous(), send_sizes_tuple, recv_sizes_tuple, group=ctx.group)
        grad_x = grad_output.new_zeros(ctx.x_shape)
        if int(send_index.numel()) > 0:
            grad_x.index_add_(0, send_index.to(device=grad_x.device).long(), returned)
        return grad_x, None, None, None, None


def autograd_push(route: Route, x: Tensor, *, group: dist.ProcessGroup | None = None) -> Tensor:
    if route.send_index is None or not _distributed():
        return x.contiguous()
    send_sizes = torch.tensor(route.send_sizes, dtype=torch.long)
    recv_sizes = torch.tensor(route.recv_sizes, dtype=torch.long)
    return _AutogradRoutePush.apply(x, route.send_index, send_sizes, recv_sizes, group)


class CommScheduler:
    """Small ordered collective scheduler for route-based communication."""

    def __init__(self, *, group: dist.ProcessGroup | None = None) -> None:
        self.group = group
        self.next_ticket = 0
        self.launched: list[tuple[int, str, str]] = []

    @property
    def world_size(self) -> int:
        if _distributed():
            return int(dist.get_world_size(group=self.group))
        return 1

    def launch_pull(
        self,
        route: Route,
        x: Tensor,
        *,
        name: str = "pull",
        ticket: int | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> RouteHandle:
        ticket = self._ticket(ticket, name=name, op="pull")
        del ticket
        if route.send_index is None:
            return RouteHandle(route=route, local=x, recv_buffer=x.new_empty((0, *x.shape[1:])), work=None, op="pull", name=name)
        if stream is not None and x.device.type == "cuda":
            with torch.cuda.stream(stream):
                send = x.index_select(0, route.send_index.to(device=x.device).long()).contiguous()
                recv = x.new_empty((route.recv_len, *x.shape[1:]))
                work = self._all_to_all(recv, send, route.recv_sizes, route.send_sizes)
                event = torch.cuda.Event()
                event.record(stream)
            return RouteHandle(route=route, local=x, recv_buffer=recv, work=work, op="pull", name=name, event=event, send_buffer=send)
        send = x.index_select(0, route.send_index.to(device=x.device).long()).contiguous()
        recv = x.new_empty((route.recv_len, *x.shape[1:]))
        if self._needs_cuda_collective(send):
            recv.copy_(self._all_to_all_sync_cuda(send, route.recv_sizes, route.send_sizes))
            return RouteHandle(route=route, local=x, recv_buffer=recv, work=None, op="pull", name=name)
        work = self._all_to_all(recv, send, route.recv_sizes, route.send_sizes)
        return RouteHandle(route=route, local=x, recv_buffer=recv, work=work, op="pull", name=name, send_buffer=send)

    def finish_pull(self, handle: RouteHandle) -> Tensor:
        if handle.op != "pull":
            raise RuntimeError("finish_pull received a non-pull handle")
        return handle.wait()

    def launch_push(
        self,
        route: Route,
        x: Tensor,
        *,
        name: str = "push",
        ticket: int | None = None,
    ) -> RouteHandle:
        ticket = self._ticket(ticket, name=name, op="push")
        del ticket
        if route.send_index is None:
            send = x.contiguous()
        else:
            send = x.index_select(0, route.send_index.to(device=x.device).long()).contiguous()
        recv = x.new_empty((route.recv_len, *x.shape[1:]))
        if self._needs_cuda_collective(send):
            return self._launch_cpu_nccl_push(route, send, x, name=name)
        work = self._all_to_all(recv, send, route.recv_sizes, route.send_sizes)
        return RouteHandle(route=route, local=x, recv_buffer=recv, work=work, op="push", name=name, send_buffer=send)

    def finish_push(self, handle: RouteHandle) -> Tensor:
        if handle.op != "push":
            raise RuntimeError("finish_push received a non-push handle")
        return handle.wait()

    def launch_group(self, requests: Mapping[str, tuple[Route, Tensor]]) -> dict[str, RouteHandle]:
        return {
            name: self.launch_pull(route, payload, name=name)
            for name, (route, payload) in requests.items()
        }

    def finish_group(self, handles: Mapping[str, RouteHandle]) -> dict[str, Tensor]:
        return {name: self.finish_pull(handle) for name, handle in handles.items()}

    def launch_all_gather(
        self,
        x: Tensor,
        *,
        name: str = "all_gather",
        ticket: int | None = None,
    ) -> AllGatherHandle | RouteHandle:
        """Launch a variable-length all-gather without duplicating payloads."""

        ticket = self._ticket(ticket, name=name, op="all_gather")
        del ticket
        if not _distributed():
            return AllGatherHandle(
                recv_counts=torch.tensor([int(x.shape[0])], dtype=torch.long),
                recv_buffer=x.contiguous(),
                work=None,
                name=name,
                max_len=int(x.shape[0]),
                output_device=x.device,
            )
        send_len = int(x.shape[0])
        recv_counts = _all_gather_counts(send_len, group=self.group)
        return self._launch_all_gather_with_counts(x, recv_counts, name=name)

    def launch_all_gather_with_counts(
        self,
        x: Tensor,
        recv_counts: Tensor,
        *,
        name: str = "all_gather",
        ticket: int | None = None,
    ) -> AllGatherHandle | RouteHandle:
        ticket = self._ticket(ticket, name=name, op="all_gather")
        del ticket
        if not _distributed():
            return AllGatherHandle(
                recv_counts=torch.tensor([int(x.shape[0])], dtype=torch.long),
                recv_buffer=x.contiguous(),
                work=None,
                name=name,
                max_len=int(x.shape[0]),
                output_device=x.device,
            )
        return self._launch_all_gather_with_counts(x, recv_counts, name=name)

    def _launch_all_gather_with_counts(
        self,
        x: Tensor,
        recv_counts: Tensor,
        *,
        name: str,
    ) -> AllGatherHandle:
        send_len = int(x.shape[0])
        max_len = int(recv_counts.max().item()) if int(recv_counts.numel()) else send_len
        backend = str(dist.get_backend(group=self.group)).lower()
        output_device = x.device
        send_src = x.contiguous()
        if backend == "nccl" and not send_src.is_cuda:
            send_src = send_src.to(device=_local_cuda_device(), non_blocking=True)
        if max_len == 0:
            recv = send_src.new_empty((0, *send_src.shape[1:]))
            return AllGatherHandle(
                recv_counts=recv_counts,
                recv_buffer=recv,
                work=None,
                name=name,
                max_len=0,
                output_device=output_device,
            )
        if send_len < max_len:
            padded = send_src.new_empty((max_len, *send_src.shape[1:]))
            if send_len:
                padded[:send_len].copy_(send_src)
            if max_len > send_len:
                padded[send_len:].zero_()
            send = padded.contiguous()
        else:
            send = send_src
        recv = send.new_empty((self.world_size * max_len, *send.shape[1:]))
        work = dist.all_gather_into_tensor(recv, send, group=self.group, async_op=True)
        _profile_add("all_gather_padded_async_launches")
        _profile_add("all_gather_padded_sent_rows", max_len)
        _profile_add("all_gather_padded_recv_rows", self.world_size * max_len)
        return AllGatherHandle(
            recv_counts=recv_counts,
            recv_buffer=recv,
            work=work,
            name=name,
            max_len=max_len,
            output_device=output_device,
            send_buffer=send,
        )

    def finish_all_gather(self, handle: AllGatherHandle | RouteHandle) -> Tensor:
        if isinstance(handle, AllGatherHandle):
            return handle.wait()
        return self.finish_push(handle)

    def _ticket(self, ticket: int | None, *, name: str, op: str) -> int:
        expected = self.next_ticket
        if ticket is None:
            ticket = expected
        if int(ticket) != expected:
            raise RuntimeError(f"collective ticket order mismatch: expected {expected}, got {ticket}")
        self.next_ticket += 1
        self.launched.append((int(ticket), op, name))
        return int(ticket)

    def _all_to_all(
        self,
        recv: Tensor,
        send: Tensor,
        recv_sizes: tuple[int, ...],
        send_sizes: tuple[int, ...],
    ) -> dist.Work | None:
        if not _distributed():
            if int(send.numel()) and recv.shape == send.shape:
                recv.copy_(send)
            return None
        return dist.all_to_all_single(
            recv,
            send,
            output_split_sizes=[int(v) for v in recv_sizes],
            input_split_sizes=[int(v) for v in send_sizes],
            group=self.group,
            async_op=True,
        )

    def _needs_cuda_collective(self, tensor: Tensor) -> bool:
        return _distributed() and tensor.device.type == "cpu" and torch.cuda.is_available() and str(dist.get_backend(group=self.group)).lower() == "nccl"

    def _all_to_all_sync_cuda(
        self,
        send: Tensor,
        recv_sizes: tuple[int, ...],
        send_sizes: tuple[int, ...],
    ) -> Tensor:
        device = _local_cuda_device()
        send_cuda = send.to(device=device, non_blocking=True).contiguous()
        recv_cuda = torch.empty((int(sum(recv_sizes)), *send.shape[1:]), dtype=send.dtype, device=device)
        work = dist.all_to_all_single(
            recv_cuda,
            send_cuda,
            output_split_sizes=[int(v) for v in recv_sizes],
            input_split_sizes=[int(v) for v in send_sizes],
            group=self.group,
            async_op=True,
        )
        work.wait()
        return recv_cuda.to(device=send.device)

    def _launch_cpu_nccl_push(self, route: Route, send: Tensor, local: Tensor, *, name: str) -> RouteHandle:
        device = _local_cuda_device()
        send_cuda = send.to(device=device, non_blocking=True).contiguous()
        recv_cuda = torch.empty((route.recv_len, *send.shape[1:]), dtype=send.dtype, device=device)
        work = dist.all_to_all_single(
            recv_cuda,
            send_cuda,
            output_split_sizes=[int(v) for v in route.recv_sizes],
            input_split_sizes=[int(v) for v in route.send_sizes],
            group=self.group,
            async_op=True,
        )
        _profile_add("cpu_nccl_push_async_launches")
        _profile_add("cpu_nccl_push_async_rows", route.send_len + route.recv_len)
        _profile_add(
            "cpu_nccl_push_async_elements",
            (route.send_len + route.recv_len) * int(send[0].numel() if int(send.shape[0]) else 0),
        )
        return RouteHandle(route=route, local=local, recv_buffer=recv_cuda, work=work, op="push", name=name, send_buffer=send_cuda)


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1


def _all_to_all_counts(send_counts: Tensor, *, group: dist.ProcessGroup | None = None) -> Tensor:
    if not _distributed():
        return send_counts.clone()
    if torch.cuda.is_available() and str(dist.get_backend(group=group)).lower() == "nccl":
        device = _local_cuda_device()
        send = send_counts.to(device=device)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=group)
        return recv.cpu()
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    return recv_counts


def _all_gather_counts(send_len: int, *, group: dist.ProcessGroup | None = None) -> Tensor:
    if not _distributed():
        return torch.tensor([int(send_len)], dtype=torch.long)
    world_size = int(dist.get_world_size(group=group))
    if torch.cuda.is_available() and str(dist.get_backend(group=group)).lower() == "nccl":
        device = _local_cuda_device()
        send = torch.tensor([int(send_len)], dtype=torch.long, device=device)
        recv = torch.empty((world_size,), dtype=torch.long, device=device)
        dist.all_gather_into_tensor(recv, send, group=group)
        return recv.cpu()
    send = torch.tensor([int(send_len)], dtype=torch.long)
    recv_list = [torch.empty_like(send) for _ in range(world_size)]
    dist.all_gather(recv_list, send, group=group)
    return torch.cat(recv_list, dim=0)


def _local_cuda_device() -> torch.device:
    index = int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))
    torch.cuda.set_device(index)
    return torch.device("cuda", index)


__all__ = [
    "AutogradRoutePullHandle",
    "CommScheduler",
    "Route",
    "RouteHandle",
    "autograd_pull",
    "autograd_pull_async",
    "autograd_push",
    "get_comm_profile",
]
