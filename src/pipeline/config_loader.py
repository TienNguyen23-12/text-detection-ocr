from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = deep_merge_dicts(existing, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_yaml_file(path: Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")
    return loaded


def load_merged_config(
    base_config_path: Path,
    override_config_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = load_yaml_file(base_config_path)
    if override_config_path is not None:
        merged = deep_merge_dicts(merged, load_yaml_file(override_config_path))
    if overrides:
        merged = deep_merge_dicts(merged, overrides)
    return merged
