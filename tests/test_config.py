from pathlib import Path

import pytest
import yaml

from chrl.config import config_hash, load_config


def write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_override_merges_nested(tmp_path):
    base = write_yaml(tmp_path / "base.yaml", {"train": {"steps": 10, "device": "cpu"}})
    cfg = load_config(base, {"train": {"steps": 20}})
    assert cfg["train"]["steps"] == 20
    assert cfg["train"]["device"] == "cpu"


def test_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_hash_changes_with_value():
    assert config_hash({"a": 1}) != config_hash({"a": 2})
    assert len(config_hash({"a": 1})) == 12


def test_parse_overrides_reads_yaml_values_and_rejects_items_without_equals():
    from chrl.config import parse_overrides

    assert parse_overrides(["a=1", "b=[8, 8]", "c=x"]) == {"a": 1, "b": [8, 8], "c": "x"}
    with pytest.raises(ValueError):
        parse_overrides(["lambda_lr"])
