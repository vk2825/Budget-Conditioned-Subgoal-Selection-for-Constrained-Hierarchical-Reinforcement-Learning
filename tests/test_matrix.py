from pathlib import Path

import yaml

import pytest

from chrl.launch.matrix import RunSpec, expand_matrix, steps_for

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


def test_steps_per_system_override_default():
    cfg = {"systems": ["PPOLag", "SACLag"], "steps": {"PPOLag": 10_000_000}}
    assert steps_for(cfg, "PPOLag", 1_000_000) == 10_000_000
    assert steps_for(cfg, "SACLag", 1_000_000) == 1_000_000
    assert steps_for({"systems": ["PPOLag"]}, "PPOLag", 1_000_000) == 1_000_000


def test_steps_for_unknown_system_is_rejected():
    # Ein Tippfehler im Systemnamen würde sonst still die Standard-Schrittzahl verwenden
    with pytest.raises(ValueError):
        steps_for({"systems": ["PPOLag"], "steps": {"PPOlag": 10}}, "PPOLag", 1)


@pytest.mark.parametrize(
    ("name", "system"),
    [
        ("pilot_saclag_default_3m.yaml", "SACLag"),
        ("pilot_saclag_default_10m.yaml", "SACLag"),
        ("pilot_ppolag_10m.yaml", "PPOLag"),
    ],
)
def test_control_matrices_have_five_seeds_of_one_system(name, system):
    runs = expand_matrix(_load(name))
    assert [r.system for r in runs] == [system] * 5
    assert {r.budget for r in runs} == {25.0}
