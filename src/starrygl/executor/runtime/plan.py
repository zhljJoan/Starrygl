from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor


InputKind = Literal["event", "snapshot"]


@dataclass(frozen=True)
class RuntimeBatchPlan:
    split: str
    window_id: int
    input_kind: InputKind
    storage_view: str
    materialize_policy: str
    window_ids: Tensor
    target_id: int
    chunk_limits: Tensor | None = None

    @property
    def snapshot_ids(self) -> Tensor:
        return self.window_ids

    @property
    def target_snapshot_id(self) -> int:
        return int(self.target_id)

    @property
    def policy(self) -> str:
        return self.materialize_policy

    def chunk_limits_or_full(self) -> Tensor:
        if self.chunk_limits is not None:
            return self.chunk_limits
        return torch.full((int(self.window_ids.numel()),), -1, dtype=torch.long)


__all__ = ["InputKind", "RuntimeBatchPlan"]
