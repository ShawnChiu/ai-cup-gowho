"""YAML config loading with dotted access and CLI overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .paths import resolve


class Config(dict):
    """A dict that also supports ``cfg.foo.bar`` and ``cfg.get_path("data.root")``."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:  # pragma: no cover - attribute errors are rare
            raise AttributeError(name) from exc
        return Config(value) if isinstance(value, dict) else value

    def dotted(self, key: str, default: Any = ...) -> Any:
        """Look up ``"a.b.c"``."""
        node: Any = self
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                if default is ...:
                    raise KeyError(key)
                return default
            node = node[part]
        return node

    def get_path(self, key: str, default: Any = ...) -> Path:
        return resolve(self.dotted(key, default))


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load a YAML config, applying ``key.path=value`` overrides from the CLI.

    A config may set ``inherits: other.yaml`` (resolved relative to itself) to
    reuse a base; the child's keys win, merged recursively.
    """
    path = resolve(path)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    parent = raw.pop("inherits", None)
    if parent is not None:
        base = load_config(path.parent / parent)
        raw = _deep_merge(base, raw)

    cfg = Config(raw)
    for override in overrides or []:
        key, _, value = override.partition("=")
        if not _:
            raise ValueError(f"override {override!r} must look like key.path=value")
        _set_dotted(cfg, key.strip(), yaml.safe_load(value))
    return cfg


def _deep_merge(base: dict, child: dict) -> dict:
    out = copy.deepcopy(dict(base))
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _set_dotted(cfg: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value
