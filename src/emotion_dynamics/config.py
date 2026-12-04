"""YAML configuration with paths resolved against the repository root."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


class Config:
    """Thin wrapper over the YAML dict with resolved path properties."""

    def __init__(self, raw: dict, root: Path = ROOT):
        self.raw = raw
        self.root = root

    def __getitem__(self, key):
        return self.raw[key]

    def _path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else self.root / p

    @property
    def data_dir(self) -> Path:
        return self._path("data_dir")

    @property
    def models_dir(self) -> Path:
        return self._path("models_dir")

    @property
    def outputs_dir(self) -> Path:
        return self._path("outputs_dir")

    @property
    def web_dir(self) -> Path:
        return self._path("web_dir")

    @property
    def cache_dir(self) -> Path:
        return self.outputs_dir / "cache"

    @property
    def actors(self) -> list[str]:
        return [str(a).zfill(2) for a in self.raw["actors"]]

    def actor_dir(self, actor: str) -> Path:
        return self.data_dir / f"Actor_{actor}"

    def cache_file(self, actor: str) -> Path:
        return self.cache_dir / f"logits_{actor}.npz"

    def adapter_file(self, held_out: str | None) -> Path:
        """Adapter trained without ``held_out``; ``None`` = trained on every actor."""
        name = f"adapter_excl{held_out}.npz" if held_out else "adapter_all.npz"
        return self.models_dir / name


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
