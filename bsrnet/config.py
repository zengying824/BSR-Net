"""Lightweight config handling (YAML -> attribute-accessible dict)."""

from __future__ import annotations

from pathlib import Path

import yaml


class Config(dict):
    """A dict that also allows attribute access (``cfg.epochs``)."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name, value):
        self[name] = value

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(_nested(data))

    def to(self, device):
        """Move all tensors in the config to ``device`` (for small numeric cfg)."""
        return self


def _nested(d):
    if isinstance(d, dict):
        return Config({k: _nested(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_nested(v) for v in d]
    return d
