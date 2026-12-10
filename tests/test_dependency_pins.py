"""Guardrails so dependency pins stay a single source of truth."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
UV_LOCK = ROOT / "uv.lock"


def test_uv_lock_is_absent() -> None:
    assert not UV_LOCK.exists(), (
        "uv.lock is present but this repo pins versions in requirements.txt. "
        "Dual lockfiles have already drifted (e.g. jax 0.9.1 in uv.lock vs "
        "0.10.2 in requirements.txt) while Dependabot kept bumping uv.lock "
        "transitives. Delete uv.lock; do not reintroduce it."
    )


def test_ci_uses_requirements_constraints() -> None:
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")
    assert re.search(r"pip install\s+-c\s+requirements\.txt\b", workflow), (
        "CI must install with `-c requirements.txt` so toolchain pins match "
        "the project pin file. Do not float tools with bare "
        "`pip install ruff>=...` (that ignored Dependabot ruff bumps)."
    )
    assert not re.search(r"pip install\s+ruff\s*>=", workflow), (
        "CI lint must not float ruff with an unbound `pip install ruff>=...`. "
        "Install ruff under `-c requirements.txt` instead."
    )


def test_requirements_packages_are_declared_in_pyproject() -> None:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - py<3.11
        import tomli as tomllib  # type: ignore[no-redef]

    from packaging.requirements import Requirement

    pinned: set[str] = set()
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"([A-Za-z0-9_.-]+)==", line)
        assert match, f"requirements.txt entries must be exact pins, got: {line!r}"
        pinned.add(match.group(1).lower())

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared: set[str] = set()
    for dep in pyproject["project"]["dependencies"]:
        declared.add(Requirement(dep).name.lower())
    for extra_deps in pyproject["project"]["optional-dependencies"].values():
        for dep in extra_deps:
            declared.add(Requirement(dep).name.lower())

    orphaned = sorted(pinned - declared)
    assert not orphaned, (
        "requirements.txt pins packages not declared in pyproject.toml: "
        f"{orphaned}. Declare them in project dependencies/extras or drop the pin."
    )
