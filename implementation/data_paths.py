"""Canonical dataset locations for the active project layout."""
from pathlib import Path


def madi_root(project: Path) -> Path:
    return Path(project) / "data" / "madi" / "madi"


def synthetic_root(project: Path) -> Path:
    return Path(project) / "data" / "madi" / "synthetic"


def ocsf_root(project: Path) -> Path:
    return Path(project) / "data" / "ocsf"
