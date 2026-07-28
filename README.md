# StarryGL

StarryGL is a distributed dynamic graph neural network framework organized
around the Spatio-Temporal Chunk (STC) abstraction.

This open-source staging tree is arranged to match the paper method:

- STC indexed data organization
- Multi-view chunk store
- Coupling-aware distributed executor
- Generalized execution interface
- Model backbones and task segments as composable semantics

## Source Layout

```text
src/starrygl/
  interface/   semantic compile API, specs, and observable plans
  stc/         spatio-temporal chunk construction, partitioning, and routes
  store/       multi-view chunk store, graph views, batch materialization
  executor/    dependency-aware scheduling, communication, and runtime loops
  model/       DGNN backbones
  task/        task segments, supervision, negative sampling, metrics
  native/      C++/CUDA kernels and optional native operators
  cli/         command-line entry points
  utils/       shared utilities
```

The intended public entry is:

```python
import starrygl as sg

trainer = sg.compile(
    data_source=...,
    backbone=...,
    task_segment=...,
)

print(trainer.plan.explain())
```

Legacy migration code is intentionally not copied into this tree.
