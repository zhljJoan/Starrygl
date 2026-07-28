from __future__ import annotations

import datetime
import io
import json
import logging
import os
import socket
import time
from contextlib import contextmanager
from math import floor
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.distributed as dist
import torch.distributed.rpc as rpc
from tqdm import tqdm

__all__ = ["DistributedContext"]


class DistributedContext:
    """Global context manager for legacy distributed utilities."""

    @classmethod
    def init(
        cls,
        backend: str = "nccl",
        use_rpc: bool = False,
        use_gpu: bool | None = None,
        rpc_gpu: bool | None = None,
        cache_use_rpc: bool = False,
        memory_group_num: int = 1,
    ) -> "DistributedContext":
        if cls.is_initialized():
            raise RuntimeError("not allowed to call init method twice.")

        rank = int(os.getenv("RANK") or os.getenv("OMPI_COMM_WORLD_RANK"))
        world_size = int(os.getenv("WORLD_SIZE") or os.getenv("OMPI_COMM_WORLD_SIZE"))
        local_rank = os.getenv("LOCAL_RANK") or os.getenv("OMPI_COMM_WORLD_LOCAL_RANK")
        local_size = os.getenv("LOCAL_SIZE") or os.getenv("OMPI_COMM_WORLD_LOCAL_SIZE")
        if local_rank is None:
            logging.warning("LOCAL_RANK has not been set, using the default value 0.")
            os.environ["LOCAL_RANK"] = local_rank = "0"
        local_rank = int(local_rank)

        backend = backend.lower()
        if use_gpu is None:
            use_gpu = backend in {"nccl", "mpi"}
        else:
            use_gpu = bool(use_gpu)
        if rpc_gpu is None:
            rpc_gpu = use_gpu
        else:
            rpc_gpu = bool(rpc_gpu)

        master_addr = os.environ["MASTER_ADDR"]
        master_port = int(os.environ["MASTER_PORT"])
        ccl_init_method = f"tcp://{master_addr}:{master_port}"
        rpc_init_method = f"tcp://{master_addr}:{master_port + 1}"

        ctx = DistributedContext(
            backend=backend,
            init_method=ccl_init_method,
            ccl_init_method=ccl_init_method,
            rpc_init_method=rpc_init_method,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            local_size=local_size,
            master_addr=master_addr,
            master_port=master_port,
            use_rpc=use_rpc,
            use_gpu=use_gpu,
            rpc_gpu=rpc_gpu,
            cache_use_rpc=cache_use_rpc,
            memory_group_num=memory_group_num,
        )
        setattr(cls, "_instance_", ctx)
        return ctx

    @classmethod
    def get_default_context(cls) -> "DistributedContext":
        if not cls.is_initialized():
            raise RuntimeError("please call the init method first.")
        return getattr(cls, "_instance_")

    @classmethod
    def is_initialized(cls) -> bool:
        return hasattr(cls, "_instance_")

    def __init__(
        self,
        backend: str,
        init_method: str,
        rank: int,
        world_size: int,
        local_rank: int,
        local_size: int | str | None,
        master_addr: str,
        master_port: int | str,
        *,
        ccl_init_method: str | None = None,
        rpc_init_method: str | None = None,
        use_rpc: bool = False,
        use_gpu: bool | None = None,
        rpc_gpu: bool | None = None,
        cache_use_rpc: bool = False,
        memory_group_num: int = 1,
    ) -> None:
        if DistributedContext.is_initialized():
            raise RuntimeError("there has been a context instance.")

        backend = str(backend).lower()
        ccl_init_method = init_method if ccl_init_method is None else ccl_init_method
        rpc_init_method = init_method if rpc_init_method is None else rpc_init_method
        if use_gpu is None:
            use_gpu = backend in {"nccl", "mpi"}
        if rpc_gpu is None:
            rpc_gpu = bool(use_gpu)

        self.master_addr = master_addr
        self.master_port = master_port
        self._env_local_size = None if local_size is None else int(local_size)

        if bool(use_gpu) and torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")

        dist.init_process_group(
            backend=backend,
            init_method=ccl_init_method,
            rank=rank,
            world_size=world_size,
        )

        rpc_backend_options = rpc.TensorPipeRpcBackendOptions()
        rpc_backend_options.init_method = rpc_init_method

        self._group = dist.GroupMember.WORLD
        _, self._store = dist.distributed_c10d._world.pg_map[self._group]

        if dist.get_backend(self._group) != "gloo":
            self._cpu_group = dist.new_group(backend="gloo")
        else:
            self._cpu_group = self._group
        self._gloo_group = self._cpu_group

        self._rank = int(rank)
        self._world_size = int(world_size)
        self._local_rank = int(local_rank)
        self._device = device
        self._compute_device = device
        self._use_rpc = bool(use_rpc)
        self._cache_use_rpc = bool(cache_use_rpc)
        self._hostname = socket.gethostname()

        t = torch.tensor([local_rank], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self._group)
        self._local_size = int(t.item()) + 1
        if self._env_local_size is not None:
            self._local_size = max(self._local_size, int(self._env_local_size))

        rank_to_host: list[Any] = [None] * int(world_size)
        dist.all_gather_object(rank_to_host, (self.hostname, self.local_rank))
        self._rank_to_host = tuple(rank_to_host)
        host_index = sorted({host for host, _ in self._rank_to_host})
        self._host_index = {host: idx for idx, host in enumerate(host_index)}

        if bool(use_gpu) and bool(rpc_gpu) and device.type == "cuda":
            device_maps = torch.zeros(int(world_size), dtype=torch.long, device=device)
            device_maps[int(rank)] = int(local_rank)
            dist.all_reduce(device_maps, op=dist.ReduceOp.SUM)
            for worker_rank, worker_device in enumerate(device_maps.tolist()):
                rpc_backend_options.set_device_map(
                    to=f"worker{worker_rank}",
                    device_map={int(local_rank): int(worker_device)},
                )
        if self._use_rpc or self._cache_use_rpc:
            rpc.init_rpc(
                name=f"worker{rank}",
                rank=int(rank),
                world_size=int(world_size),
                rpc_backend_options=rpc_backend_options,
            )

        self.memory_group_num = int(memory_group_num)
        if self.memory_group_num < 1:
            raise ValueError("memory_group_num must be >= 1")
        if int(world_size) % self.memory_group_num != 0:
            raise ValueError("world_size must be divisible by memory_group_num")
        self.memory_group_size = int(floor(int(world_size) / self.memory_group_num))
        self.memory_group = int(int(rank) // self.memory_group_size)
        self.memory_group_rank = int(int(rank) % self.memory_group_size)
        memory_ranks = list(
            range(
                self.memory_group * self.memory_group_size,
                (self.memory_group + 1) * self.memory_group_size,
            )
        )
        self.memory_gloo_group = dist.new_group(ranks=memory_ranks, backend="gloo")
        self.memory_nccl_group = None
        if bool(use_gpu) and torch.cuda.is_available():
            self.memory_nccl_group = dist.new_group(ranks=memory_ranks, backend="nccl")

        self.__temp_ag_remote_object: rpc.RRef | None = None

    def shutdown(self) -> None:
        if self._use_rpc or self._cache_use_rpc:
            rpc.shutdown()

    def __del__(self) -> None:
        try:
            self.__del_disk_logger__()
        except Exception:
            pass
        if not dist.is_available() or not dist.is_initialized():
            return
        try:
            if self._use_rpc or self._cache_use_rpc:
                rpc.shutdown()
        except Exception:
            pass
        try:
            if getattr(self, "memory_nccl_group", None) is not None:
                dist.destroy_process_group(self.memory_nccl_group)
            if getattr(self, "memory_gloo_group", None) is not None:
                dist.destroy_process_group(self.memory_gloo_group)
            if self._cpu_group is self._group:
                dist.destroy_process_group(self._group)
            else:
                dist.destroy_process_group(self._cpu_group)
                dist.destroy_process_group(self._group)
        except Exception:
            pass

    @property
    def rank(self) -> int:
        return dist.get_rank()

    @property
    def size(self) -> int:
        return dist.get_world_size()

    @property
    def world_size(self) -> int:
        return dist.get_world_size()

    @property
    def local_rank(self) -> int:
        return self._local_rank

    @property
    def local_size(self) -> int:
        world_size = self.world_size
        local_size = self._local_size
        assert world_size % local_size == 0
        return local_size

    @property
    def cross_rank(self) -> int:
        return self.world_size % self.local_size

    @property
    def cross_size(self) -> int:
        return self.world_size // self.local_size

    @property
    def device(self) -> torch.device:
        return self._device

    def get_device(self) -> torch.device:
        return self.device

    @property
    def hostname(self) -> str:
        return self._hostname

    @property
    def rank_to_host(self):
        return self._rank_to_host

    @property
    def host_index(self):
        return self._host_index

    @property
    def group(self) -> dist.ProcessGroup:
        return self._group

    @property
    def store(self) -> dist.Store:
        return self._store

    @property
    def cpu_group(self) -> dist.ProcessGroup:
        return self._cpu_group

    @property
    def gloo_group(self):
        return self._gloo_group

    def get_default_group(self):
        return dist.GroupMember.WORLD

    def get_default_store(self):
        return dist.distributed_c10d._get_default_store()

    def get_ranks_by_host(self, hostname: str | None = None) -> tuple[int, ...]:
        if hostname is None:
            hostname = self.hostname
        ranks = [rank for rank, (host, _) in enumerate(self.rank_to_host) if host == hostname]
        return tuple(sorted(ranks))

    def get_ranks_by_local(self, local_rank: int | None = None) -> tuple[int, ...]:
        if local_rank is None:
            local_rank = self.local_rank
        ranks = [
            (rank, host)
            for rank, (host, rank_local) in enumerate(self.rank_to_host)
            if int(rank_local) == int(local_rank)
        ]
        ranks.sort(key=lambda item: self.host_index[item[1]])
        return tuple(rank for rank, _ in ranks)

    def get_hybrid_matrix(self) -> torch.Tensor:
        hosts = sorted(self.host_index.items(), key=lambda item: item[1])
        matrix = [self.get_ranks_by_host(host) for host, _ in hosts]
        return torch.tensor(matrix, dtype=torch.long, device="cpu")

    def new_hybrid_subgroups(
        self,
        matrix: torch.Tensor | None = None,
        backend: Any = None,
    ) -> tuple[Any, Any]:
        if matrix is None:
            matrix = self.get_hybrid_matrix()
        assert matrix.dim() == 2
        row_group = None
        col_group = None
        for row in matrix.tolist():
            if self.rank in row:
                row_group = dist.new_group(row, backend=backend, use_local_synchronization=True)
                break
        for col in matrix.t().tolist():
            if self.rank in col:
                col_group = dist.new_group(col, backend=backend, use_local_synchronization=True)
                break
        assert row_group is not None
        assert col_group is not None
        return row_group, col_group

    def get_worker_info(self, rank: int | None = None) -> rpc.WorkerInfo:
        rank = dist.get_rank() if rank is None else int(rank)
        return rpc.get_worker_info(f"worker{rank}")

    def remote_call(self, method, rref: rpc.RRef, *args: Any, **kwargs: Any):
        return _rpc_remote_call(method, rref, *args, **kwargs)

    def remote_void_call(self, method, rref: rpc.RRef, *args: Any, **kwargs: Any):
        return _rpc_remote_void_call(method, rref, *args, **kwargs)

    def remote_exec(self, method, rref: rpc.RRef, *args: Any, **kwargs: Any):
        return _rpc_remote_exec(method, rref, *args, **kwargs)

    @contextmanager
    def use_stream(self, stream: torch.cuda.Stream, with_event: bool = True):
        event = torch.cuda.Event() if with_event else None
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            yield event
            if with_event and event is not None:
                event.record()

    def all_gather_remote_objects(self, obj: Any) -> list[rpc.RRef]:
        if not isinstance(obj, rpc.RRef):
            obj = rpc.RRef(obj)
        self.__temp_ag_remote_object = obj

        dist.barrier()
        futures = []
        for rank in range(self.world_size):
            info = rpc.get_worker_info(f"worker{rank}")
            futures.append(rpc.rpc_async(info, DistributedContext._remote_object))
        rrefs = []
        for future in futures:
            future.wait()
            rrefs.append(future.value())
        dist.barrier()

        self.__temp_ag_remote_object = None
        return rrefs

    @staticmethod
    def _remote_object():
        ctx = DistributedContext.get_default_context()
        return ctx.__temp_ag_remote_object

    def sync_print(self, *args: Any, **kwargs: Any) -> None:
        for i in range(self.world_size):
            if i == self.rank:
                print(f"rank {self.rank}:", *args, **kwargs)
            dist.barrier(group=self.cpu_group)

    def main_print(self, *args: Any, **kwargs: Any) -> None:
        if self.rank == 0:
            print(*args, **kwargs)
        dist.barrier(group=self.cpu_group)

    def all_reduce_mean_scalar(self, x: float, n: int = 1) -> float:
        xs = [None] * self.group.size()
        dist.all_gather_object(xs, obj=(x, n), group=self.cpu_group)
        values = [value for value, _ in xs]
        counts = [count for _, count in xs]
        return sum(values) / max(1e-10, sum(counts))

    @contextmanager
    def tqdm(self, total: int | None = None, desc: str | None = None):
        disable = self.local_rank != 0
        with tqdm(total=total, desc=desc, disable=disable) as bar:
            yield bar

    def trange_epoch(self, epochs: int, desc: str | None = None):
        assert not hasattr(self, "_epoch_bar_")
        with self.tqdm(total=epochs, desc=desc) as bar:
            setattr(self, "_epoch_bar_", bar)
            for ep in range(epochs):
                yield ep
            delattr(self, "_epoch_bar_")

    def update_epoch(self, desc: str, n: int = 1) -> None:
        tmp_bar = getattr(self, "_epoch_bar_", None)
        if tmp_bar is None:
            return
        tmp_bar.set_description(desc)
        tmp_bar.update(n)

    def memory_allocated(self) -> str:
        if not torch.cuda.is_available():
            return "0.00MB"
        torch.cuda.synchronize()
        max_memory_allocated = torch.cuda.max_memory_allocated()
        return f"{max_memory_allocated / 1024 / 1024:.2f}MB"

    def host_memory_allocated(self) -> str:
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        return f"{memory_info.rss / 1024 / 1024:.2f}MB"

    def memory_desc(self, sep: str = "=>") -> str:
        dev_mem = self.memory_allocated()
        host_mem = self.host_memory_allocated()
        return f"memory[gpu]{sep}{dev_mem} memory[cpu]{sep}{host_mem}"

    def init_disk_logger(self, root: str | Path, params: dict[str, Any] | None = None) -> None:
        root_key = "__disk_logger_root__"
        file_key = "__disk_logger_file_open__"
        time_key = "__disk_logger_init_time__"

        if hasattr(self, root_key):
            raise RuntimeError("Disk logger has already been initialized.")

        name = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_GPU{self.world_size:02d}"
        root = Path(root).expanduser().resolve() / name
        setattr(self, root_key, root)

        if self.rank != 0:
            return
        root.mkdir(parents=True, exist_ok=True)

        if params is not None:
            with open(root / "params.txt", "w", encoding="utf-8") as f:
                json.dump(params, f, ensure_ascii=False, indent=4)

        file_open = open(root / "log.txt", "a", encoding="utf-8")
        init_time = time.perf_counter()
        setattr(self, file_key, file_open)
        setattr(self, time_key, init_time)

    def __del_disk_logger__(self) -> None:
        root_key = "__disk_logger_root__"
        file_key = "__disk_logger_file_open__"
        time_key = "__disk_logger_init_time__"

        file_open: io.TextIOWrapper | None = getattr(self, file_key, None)
        if file_open is not None:
            file_open.close()

        if hasattr(self, root_key):
            delattr(self, root_key)
        if hasattr(self, file_key):
            delattr(self, file_key)
        if hasattr(self, time_key):
            delattr(self, time_key)

    def info(self, ep: int, train_loss: float, eval_loss: float, comm_time: float = 0.0) -> None:
        file_key = "__disk_logger_file_open__"
        time_key = "__disk_logger_init_time__"

        file_open: io.TextIOWrapper | None = getattr(self, file_key, None)
        if file_open is None:
            return
        memory = self.memory_desc("=>")
        duration = time.perf_counter() - getattr(self, time_key)
        text = (
            f"epoch=>{ep}:{duration:.4f}s train_loss=>{train_loss:.4f} "
            f"eval_loss=>{eval_loss:.4f} comm_time=>{comm_time:.4f} {memory}\n"
        )
        file_open.write(text)
        file_open.flush()


def _rpc_remote_call(method, rref: rpc.RRef, *args: Any, **kwargs: Any):
    return rpc.rpc_async(rref.owner(), _rpc_method_call, args=(method, rref) + args, kwargs=kwargs)


def _rpc_method_call(method, rref: rpc.RRef, *args: Any, **kwargs: Any):
    obj = rref.local_value()
    return method(obj, *args, **kwargs)


def _rpc_remote_void_call(method, rref: rpc.RRef, *args: Any, **kwargs: Any):
    return rpc.rpc_async(rref.owner(), _rpc_method_void_call, args=(method, rref) + args, kwargs=kwargs)


def _rpc_method_void_call(method, rref: rpc.RRef, *args: Any, **kwargs: Any):
    obj = rref.local_value()
    method(obj, *args, **kwargs)


def _rpc_remote_exec(method, rref: rpc.RRef, *args: Any, **kwargs: Any):
    return rpc.rpc_async(rref.owner(), _rpc_method_exec, args=(method, rref) + args, kwargs=kwargs)


@rpc.functions.async_execution
def _rpc_method_exec(method, rref: rpc.RRef, *args: Any, **kwargs: Any):
    obj = rref.local_value()
    return method(obj, *args, **kwargs)
