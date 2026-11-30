"""Find EvoAB runs inside a selected archive without descending into run artifacts."""
from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from .run import read_result_json

_MARKERS = {"trajectory.jsonl", "monitor.json", "supervisor.json"}
_LEAVES = {
    "images", "artifacts", "videos", "monitor_media", ".codex", "codex_responses",
    "telemetry", "scratch", "home", "tmp", ".studio", ".git", "__pycache__", "node_modules",
}


def _is_run(directory: Path, files: set[str] | None = None) -> bool:
    if files is None:
        files = {name for name in _MARKERS | {"result.json"} if (directory / name).is_file()}
    if files & _MARKERS:
        return True
    if "result.json" in files:
        try:
            result = read_result_json(directory / "result.json")
        except (OSError, ValueError):
            return False
        return bool(result.keys() & {"task_success", "accepted", "integration"})
    return False


def discover(paths: Iterable[Path | str], *, include_root: bool = True) -> list[Path]:
    """Find run directories or, for replay, accept an explicitly selected run itself."""
    found: dict[Path, Path] = {}
    for raw in paths:
        root = Path(raw).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Run directory does not exist: {root}")
        if include_root and (root / "deployment.json").is_file():
            found.setdefault(root, root)
            continue
        for raw_dir, children, files in os.walk(root, followlinks=False):
            directory = Path(raw_dir)
            if (include_root or directory != root) and _is_run(directory, set(files)):
                found.setdefault(directory.resolve(), directory)
                children.clear()
                continue
            if "pyvenv.cfg" in files:
                children.clear()
                continue
            children[:] = sorted(name for name in children if name not in _LEAVES)
            if directory == root:
                # In-tree aliases keep their links without publishing external archives.
                for name in children:
                    child = root / name
                    if child.is_symlink() and child.is_dir():
                        target = child.resolve()
                        if target.is_relative_to(root) and _is_run(target):
                            found.setdefault(target, child)
    return list(found.values())
