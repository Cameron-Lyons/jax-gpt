"""Fail CI if build artifacts are tracked again after #81."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _is_build_artifact(path: str) -> bool:
    normalized = path.replace("\\", "/")
    name = Path(normalized).name
    return (
        "/__pycache__/" in f"/{normalized}/"
        or normalized.endswith(".pyc")
        or normalized.endswith(".pyo")
        or ".egg-info/" in normalized
        or normalized.endswith(".egg-info")
        or name == ".DS_Store"
    )


def test_git_does_not_track_build_artifacts() -> None:
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        text=True,
    ).split("\0")
    tracked = [path for path in tracked if path]
    offenders = [path for path in tracked if _is_build_artifact(path)]
    assert not offenders, (
        "Build artifacts are tracked in git again "
        f"({len(offenders)} paths, e.g. {offenders[:5]}). "
        "This already happened before #81 (__pycache__/, *.pyc, "
        "jax_gpt.egg-info/). Remove them with `git rm -r --cached` and keep "
        ".gitignore coverage; do not force-add these paths."
    )
