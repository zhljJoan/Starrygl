from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactBundle:
    root: Path
    graph_mode: str
    world_size: int
    files: dict[str, Path]

    def require(self, name: str) -> Path:
        try:
            return self.files[str(name)]
        except KeyError as exc:
            raise FileNotFoundError(f"artifact {name!r} not found under {self.root}") from exc


def artifact_bundle(
    root: str | Path,
    *,
    graph_mode: str = "event",
    world_size: int = 1,
) -> ArtifactBundle:
    path = Path(root)
    files: dict[str, Path] = {}
    for item in path.iterdir() if path.exists() else ():
        if item.is_file():
            files[item.stem] = item
    graph = path / "graph.pt"
    if graph.exists():
        files.setdefault("graph", graph)
    for rank in range(int(world_size)):
        rank_path = path / f"rank_{rank:03d}.pt"
        if rank_path.exists():
            files.setdefault(f"rank_{rank:03d}", rank_path)
    return ArtifactBundle(root=path, graph_mode=str(graph_mode), world_size=int(world_size), files=files)


__all__ = ["ArtifactBundle", "artifact_bundle"]
