from pathlib import Path

import yaml

from chrl.launch.matrix import RunSpec, expand_matrix

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _load(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_sweep_has_50_unique_runs():
    runs = expand_matrix(_load("sweep.yaml"))
    assert len(runs) == 50
    assert len({r.run_id for r in runs}) == 50


def test_run_id_format():
    runs = expand_matrix(_load("sweep.yaml"))
    assert "chrl_B25_T1000_s0" in {r.run_id for r in runs}
    assert isinstance(runs[0], RunSpec)


def test_pilot_has_10_runs():
    runs = expand_matrix(_load("pilot.yaml"))
    assert len(runs) == 10
    assert {r.system for r in runs} == {"PPOLag", "SACLag"}
    assert "PPOLag_B25_T1000_s4" in {r.run_id for r in runs}
