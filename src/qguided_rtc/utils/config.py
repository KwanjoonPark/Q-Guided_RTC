"""Experiment config composition.

An experiment YAML names one file per group under ``configs/`` (``defaults: {policy, benchmark, method}``)
and adds its own keys (seed, eval scope, output). ``${VAR}`` strings are expanded from the environment,
and ``--set key.sub=value`` overrides are applied last (values parsed as YAML). The fully resolved dict
is what gets written to ``config_resolved.yaml`` for every run.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs"
GROUPS = ("policy", "benchmark", "method")
_ENV_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):

        def substitute(match: re.Match) -> str:
            name = match.group(1)
            if name not in os.environ:
                raise KeyError(f"Environment variable {name} is not set (source scripts/setup/env.sh first)")
            return os.environ[name]

        return _ENV_VAR.sub(substitute, value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def _deep_merge(base: dict, update: dict) -> dict:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _set_dotted(cfg: dict, dotted_key: str, value: Any) -> None:
    *parents, leaf = dotted_key.split(".")
    node = cfg
    for key in parents:
        if not isinstance(node.get(key), dict):
            raise KeyError(f"Override '{dotted_key}': '{key}' is not a config section")
        node = node[key]
    if leaf not in node:
        raise KeyError(f"Override '{dotted_key}': unknown key '{leaf}'")
    node[leaf] = value


def load_experiment_config(
    path: str | Path, overrides: Iterable[str] = (), groups: dict[str, str] | None = None
) -> dict[str, Any]:
    """Compose an experiment config with its policy/benchmark/method files and apply overrides.

    ``groups`` replaces entries of the experiment's ``defaults`` (e.g. ``{"method": "base_s25"}`` for one arm of a
    sweep); the choice is recorded in ``config_files``.
    """
    experiment = yaml.safe_load(Path(path).read_text())
    defaults = {**experiment.pop("defaults"), **(groups or {})}
    cfg: dict[str, Any] = {}
    for group in GROUPS:
        group_cfg = yaml.safe_load((CONFIG_ROOT / group / f"{defaults[group]}.yaml").read_text())
        # An experiment may refine a group in place (e.g. `method: {policy_overrides: {...}}`).
        cfg[group] = _deep_merge(group_cfg, experiment.pop(group, {}) or {})
    cfg = {**experiment, **cfg}
    cfg["config_files"] = {
        "experiment": str(Path(path).resolve()),
        **{group: str(CONFIG_ROOT / group / f"{defaults[group]}.yaml") for group in GROUPS},
    }
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key.sub=value, got '{item}'")
        _set_dotted(cfg, key, yaml.safe_load(raw))
    cfg["overrides"] = list(overrides)
    return _expand_env(cfg)


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    """A self-contained YAML config (e.g. configs/training/*.yaml): ${VAR} expansion and key.sub=value overrides."""
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key.sub=value, got '{item}'")
        _set_dotted(cfg, key, yaml.safe_load(raw))
    cfg["config_file"], cfg["overrides"] = str(Path(path).resolve()), list(overrides)
    return _expand_env(cfg)
