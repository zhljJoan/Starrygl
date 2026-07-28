from __future__ import annotations

from typing import Any

from starrygl.batch import Batch
from starrygl.model import ModelOutput, StarryModel

from .window_scan import run_cached_streaming_window_scan, run_decoupled_window_dag_scan, run_streaming_window_scan


def encode_model(model: StarryModel, batch: Batch) -> ModelOutput:
    cell = getattr(model, "runtime_cell", None)
    build_output = getattr(model, "runtime_output_from_scan", None)
    if cell is not None and callable(build_output) and not bool(getattr(cell, "reads_neighbor_state", False)):
        force_persist = False
        stream_scan = False
        gcn_cache = None
        if batch.meta is not None:
            values = batch.meta.values
            force_persist = bool(values.get("runtime_persist_state", False))
            stream_scan = bool(values.get("runtime_stream_window_scan", False))
            gcn_cache = values.get("runtime_gcn_cache")
        persist_state = force_persist or bool(getattr(model, "runtime_persist_state", getattr(model, "persist_state", False)))
        input_project = getattr(model, "runtime_input_project", getattr(model, "input", _identity))
        if stream_scan and isinstance(gcn_cache, dict):
            scan = run_cached_streaming_window_scan(
                batch,
                input_project=input_project,
                cell=cell,
                gcn_cache=gcn_cache,
                persist_state=persist_state,
            )
        else:
            scan_fn = run_streaming_window_scan if stream_scan else run_decoupled_window_dag_scan
            scan = scan_fn(
                batch,
                input_project=input_project,
                cell=cell,
                persist_state=persist_state,
            )
        return build_output(batch, scan)
    return model.encode(batch)


def _identity(value: Any) -> Any:
    return value


__all__ = ["encode_model"]
