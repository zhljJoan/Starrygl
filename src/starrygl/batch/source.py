from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Literal, Mapping, Sequence

from torch import Tensor

from starrygl.view.base import GraphBlock


BatchMode = Literal["event", "snapshot"]


@dataclass(frozen=True)
class WindowContext:
    split: str
    window_id: int | None = None
    start_time: float | None = None
    end_time: float | None = None


@dataclass(frozen=True)
class BatchMeta:
    """Runtime metadata for scheduling, tracing, and debugging."""

    rank: int | None = None
    epoch: int | None = None
    step: int | None = None
    values: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetBatch:
    values: Mapping[str, Tensor] = field(default_factory=dict)
    window: WindowContext | None = None
    meta: BatchMeta | None = None


@dataclass
class Batch:
    """Single model input element.

    `mfgs[window][layer]` is the canonical model-facing graph input shape.
    `blocks` and `graph` remain as compact compatibility forms for a single
    window or a single full graph.
    """

    mode: BatchMode
    features: Mapping[str, Any] = field(default_factory=dict)
    state: Mapping[str, Any] = field(default_factory=dict)
    targets: Mapping[str, Any] = field(default_factory=dict)
    mfgs: Sequence[Sequence[GraphBlock]] | None = None
    blocks: Sequence[GraphBlock] | None = None
    graph: GraphBlock | None = None
    num_layers: int = 1
    window: WindowContext | None = None
    meta: BatchMeta | None = None

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if self.mfgs is None and self.blocks is None and self.graph is None:
            raise ValueError("Batch requires mfgs, blocks, or graph")
        if self.mfgs is not None:
            if len(self.mfgs) < 1:
                raise ValueError("mfgs requires at least one window")
            if any(len(window) < 1 for window in self.mfgs):
                raise ValueError("each mfgs window requires at least one layer")

    def layer_blocks(self) -> Iterable[GraphBlock]:
        if self.mfgs is not None:
            return iter(self.mfgs[0])
        if self.blocks is not None:
            return iter(self.blocks)
        return (self.graph for _ in range(self.num_layers) if self.graph is not None)

    def window_blocks(self, window_id: int) -> Sequence[GraphBlock]:
        if self.mfgs is not None:
            return self.mfgs[int(window_id)]
        if int(window_id) != 0:
            raise IndexError(window_id)
        if self.blocks is not None:
            return self.blocks
        if self.graph is not None:
            return tuple(self.graph for _ in range(self.num_layers))
        raise IndexError(window_id)

    def iter_mfgs(self) -> Iterator[Sequence[GraphBlock]]:
        if self.mfgs is not None:
            return iter(self.mfgs)
        return iter((self.window_blocks(0),))


@dataclass(frozen=True)
class BatchWindow:
    """Runtime scheduling window containing one or more model input elements."""

    elements: Sequence[Batch]
    context: WindowContext
    meta: BatchMeta | None = None

    def __post_init__(self) -> None:
        if len(self.elements) < 1:
            raise ValueError("BatchWindow requires at least one element")

    def __iter__(self) -> Iterator[Batch]:
        return iter(self.elements)

    def __len__(self) -> int:
        return len(self.elements)


__all__ = [
    "Batch",
    "BatchMeta",
    "BatchMode",
    "BatchWindow",
    "DatasetBatch",
    "WindowContext",
]
