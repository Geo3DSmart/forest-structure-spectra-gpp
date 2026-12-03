"""Configuration loading with explicit project-relative paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping and remember its source directory."""

    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must contain a mapping: {config_path}")
    value["_config_path"] = config_path
    value["_config_dir"] = config_path.parent
    return value


def resolve_path(value: str | Path, config: dict[str, Any]) -> Path:
    """Resolve a path relative to the repository root or configuration file."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    config_dir = Path(config["_config_dir"])
    repository_root = config_dir.parent if config_dir.name == "configs" else config_dir
    return (repository_root / path).resolve()


def require(config: dict[str, Any], *keys: str) -> Any:
    """Read a nested required setting with a useful error message."""

    current: Any = config
    walked: list[str] = []
    for key in keys:
        walked.append(key)
        if not isinstance(current, dict) or key not in current:
            raise KeyError(f"Missing configuration key: {'.'.join(walked)}")
        current = current[key]
    return current
