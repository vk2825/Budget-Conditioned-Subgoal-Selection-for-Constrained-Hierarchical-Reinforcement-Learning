from pathlib import Path

import yaml

import pytest

from chrl.launch.matrix import RunSpec, expand_matrix, steps_for

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _load(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_sweep_has_200_unique_runs_of_twenty_seeds():
    cfg = _load("sweep.yaml")
    runs = expand_matrix(cfg)
    assert len(runs) == 200
    assert len({r.run_id for r in runs}) == 200
    assert cfg["seeds"] == list(range(20)) and {r.seed for r in runs} == set(range(20))


def test_sweep_is_seed_major_the_first_ten_runs_are_all_systems_and_cells_of_seed_zero():
    cfg = _load("sweep.yaml")
    runs = expand_matrix(cfg)
    expected = [f"{system}_B{cell['budget']:g}_T{cell['episode_len']}_s0"
                for cell in cfg["cells"] for system in cfg["systems"]]
    assert [r.run_id for r in runs[:10]] == expected
    assert [r.seed for r in runs] == sorted(r.seed for r in runs)  # Seeds blockweise aufsteigend
    assert expected[:2] == ["hiro_baseline_B10_T1000_s0", "chrl_B10_T1000_s0"]


def _small(**extra):
    return {"systems": ["a", "b"], "cells": [{"budget": 10, "episode_len": 100}, {"budget": 25, "episode_len": 100}],
            "seeds": [0, 1], **extra}


def test_default_order_is_system_major_and_unchanged():
    ids = [r.run_id for r in expand_matrix(_small())]
    assert ids == ["a_B10_T100_s0", "a_B10_T100_s1", "a_B25_T100_s0", "a_B25_T100_s1",
                   "b_B10_T100_s0", "b_B10_T100_s1", "b_B25_T100_s0", "b_B25_T100_s1"]
    assert [r.run_id for r in expand_matrix(_small(order="system_major"))] == ids


def test_seed_major_runs_seeds_then_cells_then_systems():
    ids = [r.run_id for r in expand_matrix(_small(order="seed_major"))]
    assert ids == ["a_B10_T100_s0", "b_B10_T100_s0", "a_B25_T100_s0", "b_B25_T100_s0",
                   "a_B10_T100_s1", "b_B10_T100_s1", "a_B25_T100_s1", "b_B25_T100_s1"]


def test_both_orders_contain_the_same_runs():
    seed_major = sorted(r.run_id for r in expand_matrix(_small(order="seed_major")))
    assert seed_major == sorted(r.run_id for r in expand_matrix(_small()))


def test_unknown_order_is_rejected_with_a_clear_message():
    with pytest.raises(ValueError, match="order"):
        expand_matrix(_small(order="cell_major"))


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
