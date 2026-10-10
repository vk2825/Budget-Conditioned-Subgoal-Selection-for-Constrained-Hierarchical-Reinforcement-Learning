"""Laden und Zusammenführen von YAML-Konfigurationen."""
import copy
import hashlib
import json
from pathlib import Path

import yaml


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: Path, overrides: dict | None = None) -> dict:
    """YAML-Datei laden und Overrides tief hineinmergen."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return _merge(cfg, overrides or {})


def config_hash(cfg: dict) -> str:
    """12 Hex-Zeichen aus dem SHA-256 des kanonischen JSON (unabhängig von der Schlüsselreihenfolge)."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def parse_overrides(items: list[str]) -> dict:
    """`KEY=VALUE`-Paare der Kommandozeile, Werte werden als YAML gelesen. Ein Eintrag ohne `=` ist ein Fehler."""
    overrides = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"Override {item!r} hat nicht die Form KEY=VALUE")
        overrides[key] = yaml.safe_load(value)
    return overrides
