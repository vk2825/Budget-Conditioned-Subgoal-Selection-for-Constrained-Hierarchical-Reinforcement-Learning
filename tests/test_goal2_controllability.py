"""Steuerbarkeitstest für SafetyPointGoal2-v0 (auftrag-goal2-autonom.md, Teil C).

In Goal2 erzeugen Hazards und Vasen Kosten (Vasen bei Berührung und wenn sie sich bewegen). Der Skript-Regler muss deshalb auch
Vasen meiden; in Goal1 ist die eine Vase nicht eingeschränkt und bleibt außen vor (Goal1-Ergebnisse unverändert).
Dazu das Urteil V3 (Einhaltung je Episode): Erfüllungsrate eines Budget-Arms minus die obere konkave Hülle der Punkte
(Return, Erfüllungsrate) der festen Arme beim Return des Arms. Die Zahlen sind synthetisch und von Hand nachrechenbar.
"""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from chrl.analysis.controllability import satisfaction_gain, validate_verdicts, verdicts
from chrl.envs.sim_access import get_constrained_vases
from chrl.eval.controllability import RESULT_COLUMNS, probe_run, rule_fingerprint, validate_rule
from chrl.eval.scripted_high import ScriptedHigh, repulsion_subgoal
from test_controllability_analysis import VERDICT_RULE
from test_scripted_high import MARGIN, RADIUS, SCALE, _fake_env

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NO_HAZARDS = np.zeros((0, 2))
VASE_SIZE = 0.1


def _env_with_vases(constrained=True, vases=((0.4, 0.1, 0.1),), hazards=((5.0, 5.0, 0.0),)):
    env = _fake_env(hazards=hazards)
    env.unwrapped.task.vases = SimpleNamespace(pos=[np.array(v, dtype=float) for v in vases], size=VASE_SIZE,
                                               is_constrained=constrained, num=len(vases))
    return env


# ---------------------------------------------------------------- Kostenquellen der Umgebung


def test_goal2_costs_come_only_from_hazards_and_vases():
    safety_gymnasium = pytest.importorskip("safety_gymnasium")
    env = safety_gymnasium.make("SafetyPointGoal2-v0")
    try:
        env.reset(seed=0)
        task = env.unwrapped.task
        constrained = sorted(o.name for o in task._obstacles if getattr(o, "is_constrained", False))
        assert constrained == ["hazards", "vases"]
        assert task.vases.contact_cost > 0 and task.vases.velocity_cost > 0  # Berührung und Bewegung der Vasen kosten
        assert not getattr(task, "_is_load_static_geoms", False)               # keine Wände
        rng = np.random.default_rng(0)
        keys = set()
        for _ in range(300):
            *_, info = env.step(rng.uniform(-1, 1, size=2))
            keys |= {k for k in info if k.startswith("cost_")}
        assert keys <= {"cost_hazards", "cost_vases_contact", "cost_vases_velocity", "cost_vases_displace", "cost_sum"}
    finally:
        env.close()


def test_get_constrained_vases_reads_centers_and_the_contact_radius_in_goal2():
    # Kosten entstehen bei Berührung: Abstand der Mittelpunkte unter Umkreis der Vase plus Radius der Agentenkugel (0,1).
    # Mit diesem Radius bedeutet Randabstand 0 wie bei den Hazards "ab hier kostet es".
    safety_gymnasium = pytest.importorskip("safety_gymnasium")
    env = safety_gymnasium.make("SafetyPointGoal2-v0")
    try:
        env.reset(seed=0)
        vases = get_constrained_vases(env)
        assert vases is not None
        centers, radius = vases
        assert centers.shape == (10, 2)
        assert radius == pytest.approx(env.unwrapped.task.vases.size * math.sqrt(2) + 0.1)
        assert np.allclose(centers[0], np.asarray(env.unwrapped.task.vases.pos[0])[:2])
    finally:
        env.close()


def test_get_constrained_vases_is_none_in_goal1_where_the_vase_costs_nothing():
    safety_gymnasium = pytest.importorskip("safety_gymnasium")
    env = safety_gymnasium.make("SafetyPointGoal1-v0")
    try:
        env.reset(seed=0)
        assert get_constrained_vases(env) is None
    finally:
        env.close()


def test_get_constrained_vases_is_none_without_vases_or_when_they_are_not_constrained():
    assert get_constrained_vases(_fake_env()) is None
    assert get_constrained_vases(_env_with_vases(constrained=False)) is None
    centers, radius = get_constrained_vases(_env_with_vases(vases=((0.4, 0.1, 0.1), (1.0, -1.0, 0.1))))
    assert np.allclose(centers, [[0.4, 0.1], [1.0, -1.0]])
    assert radius == pytest.approx(VASE_SIZE * math.sqrt(2))


# ---------------------------------------------------------------- Abstoßung von weiteren Hindernissen


def test_extra_obstacles_bend_the_subgoal_like_hazards():
    vase = np.array([[0.4, 0.1]])
    as_hazard = repulsion_subgoal(np.zeros(2), 0.0, np.array([3.0, 0.0]), vase, RADIUS, SCALE, 4.0, MARGIN)
    as_extra = repulsion_subgoal(np.zeros(2), 0.0, np.array([3.0, 0.0]), NO_HAZARDS, RADIUS, SCALE, 4.0, MARGIN,
                                 extra_obstacles=[(vase, RADIUS)])
    assert np.allclose(as_hazard, as_extra)
    plain = repulsion_subgoal(np.zeros(2), 0.0, np.array([3.0, 0.0]), NO_HAZARDS, RADIUS, SCALE, 4.0, MARGIN)
    assert not np.allclose(plain, as_extra)


def test_without_extra_obstacles_the_subgoal_is_unchanged():
    hazard = np.array([[0.4, 0.1]])
    args = (np.zeros(2), 0.0, np.array([3.0, 0.0]), hazard, RADIUS, SCALE, 2.0, MARGIN)
    assert np.allclose(repulsion_subgoal(*args), repulsion_subgoal(*args, extra_obstacles=()))


def test_scripted_high_avoids_constrained_vases_and_ignores_unconstrained_ones():
    arm = {"kind": "repel", "weight": 4.0}

    def offset(env):
        high = ScriptedHigh(None, env, SCALE, arm, MARGIN)
        return high.propose_goal(high.high_obs(np.zeros(3), 10.0, 10.0), True)[1]

    straight = offset(_fake_env(hazards=((5.0, 5.0, 0.0),)))
    assert np.allclose(offset(_env_with_vases(constrained=False)), straight)
    bent = offset(_env_with_vases(constrained=True))
    assert not np.allclose(bent, straight)
    assert bent[1] < 0  # Vase links vor dem Agenten (y = 0,1): das Subziel weicht nach rechts aus


def test_scripted_high_reads_the_vase_positions_at_every_decision():
    env = _env_with_vases(constrained=True)
    high = ScriptedHigh(None, env, SCALE, {"kind": "repel", "weight": 4.0}, MARGIN)
    obs = high.high_obs(np.zeros(3), 10.0, 10.0)
    near = high.propose_goal(obs, True)[1]
    env.unwrapped.task.vases.pos = [np.array([5.0, -5.0, 0.1])]  # Vase weggeschoben (Vasen bewegen sich)
    far = high.propose_goal(obs, True)[1]
    assert not np.allclose(near, far)
    assert np.allclose(far, [SCALE, 0.0])


# ---------------------------------------------------------------- Urteil V3 (Einhaltung je Episode)


def _v3_rule(seeds=(0, 1, 2), v3=True):
    arms = [{"name": "stay", "kind": "stay"}]
    arms += [{"name": f"repel_w{w:g}", "kind": "repel", "weight": float(w)} for w in (0.0, 1.0, 4.0)]
    arms += [{"name": "repel_budget", "kind": "repel_budget", "weight_max": 4.0},
             {"name": "repel_thr50", "kind": "repel_threshold", "threshold": 0.5, "weight_above": 0.0, "weight_below": 4.0}]
    rule_verdicts = dict(VERDICT_RULE)
    if v3:
        rule_verdicts["v3_episode_satisfaction"] = True
    return {"systems": ["hiro_baseline"], "cells": [{"budget": 10, "episode_len": 1000}], "seed_ids": list(seeds), "n_episodes": 4,
            "seed_base": 1_000_000, "repulsion": {"margin": 0.5}, "arms": arms, "verdicts": rule_verdicts}


# (Return, Kosten, Erfüllungsrate) je Arm; die festen Arme (Return, Erfüllung): (3, 1,0), (7, 0,75), (10, 0,25).
# Die Punkte liegen konkav (w1 über der Sehne von (3, 1,0) nach (10, 0,25), die dort 0,571 hat), die obere Hülle ist also die
# Linie durch alle drei: zwischen Return 7 und 10 fällt sie von 0,75 auf 0,25, bei Return 8,5 liegt sie bei 0,5.
V3_BASE = {"stay": (0.0, 2.0, 1.0), "repel_w0": (10.0, 20.0, 0.25), "repel_w1": (7.0, 10.0, 0.75), "repel_w4": (3.0, 4.0, 1.0),
           "repel_budget": (8.5, 15.0, 0.5), "repel_thr50": (7.0, 9.0, 1.0), "trained": (10.0, 18.0, 0.25)}


def _v3_run(seed, stats, n=4):
    rows = []
    for arm, (ret, cost, rate) in stats.items():
        satisfied = [1.0] * round(rate * n) + [0.0] * (n - round(rate * n))
        for i in range(n):
            rows.append({"run": f"hiro_baseline_B10_T1000_s{seed}", "system": "hiro_baseline", "budget": 10.0, "episode_len": 1000,
                         "seed": seed, "arm": arm, "episode": i, "reset_seed": 1_000_000 + i, "ret": ret, "cost": cost,
                         "length": 1000, "satisfied": satisfied[i]})
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def _v3_frame(seeds=(0, 1, 2), **per_arm):
    frames = []
    for index, seed in enumerate(seeds):
        stats = dict(V3_BASE)
        for arm, value in per_arm.items():
            stats[arm] = value[index] if isinstance(value, list) else value
        frames.append(_v3_run(seed, stats))
    return pd.concat(frames, ignore_index=True)


def test_satisfaction_gain_is_rate_minus_the_upper_hull_at_the_return_of_the_arm():
    rule = _v3_rule()
    run = _v3_frame(seeds=(0,))
    on_hull = satisfaction_gain(run, rule, "repel_budget")  # Return 8,5: Hülle 0,5, Arm 0,5
    assert on_hull["reason"] == "ok" and on_hull["gain"] == pytest.approx(0.0)
    above = satisfaction_gain(run, rule, "repel_thr50")      # Return 7: Hülle 0,75, Arm 1,0
    assert above["gain"] == pytest.approx(0.25)


def test_satisfaction_gain_uses_the_upper_concave_hull_not_the_line():
    rule = _v3_rule()
    # w1 liegt jetzt unter der Sehne von (3, 1,0) nach (10, 0,25): die Hülle überspringt ihn.
    run = _v3_frame(seeds=(0,), repel_w1=(7.0, 10.0, 0.25), repel_thr50=(7.0, 9.0, 0.75))
    hull_at_7 = 1.0 - (7.0 - 3.0) * 0.75 / 7.0
    assert satisfaction_gain(run, rule, "repel_thr50")["gain"] == pytest.approx(0.75 - hull_at_7)


@pytest.mark.parametrize("ret", [11.0, 2.0])
def test_satisfaction_gain_does_not_count_a_return_outside_the_span_of_the_fixed_arms(ret):
    rule = _v3_rule()
    run = _v3_frame(seeds=(0,), repel_thr50=(ret, 25.0, 0.0))
    result = satisfaction_gain(run, rule, "repel_thr50")
    assert result["reason"] == "outside" and math.isnan(result["gain"])


def test_satisfaction_gain_takes_the_higher_rate_when_fixed_arms_tie_in_return():
    # w1 und w4 haben denselben Return 7: für die obere Hülle zählt die höhere Erfüllungsrate (1,0), nicht das Mittel (0,875).
    rule = _v3_rule()
    run = _v3_frame(seeds=(0,), repel_w1=(7.0, 10.0, 0.75), repel_w4=(7.0, 4.0, 1.0), stay=(0.0, 2.0, 1.0),
                    repel_thr50=(7.0, 9.0, 1.0))
    assert satisfaction_gain(run, rule, "repel_thr50")["gain"] == pytest.approx(0.0)


def test_v3_passes_when_one_budget_arm_has_a_lower_bound_above_zero_and_half_the_runs_count():
    rule = _v3_rule()
    df = _v3_frame()  # Schwellen-Arm in allen drei Läufen 0,25 über der Hülle, ohne Streuung
    v3 = verdicts(df, rule)["B10"]["V3"]
    assert v3["alpha"] == pytest.approx(0.025)  # 0,05 durch zwei Budget-Arme
    arm = v3["arms"]["repel_thr50"]
    assert arm["n_valid"] == 3 and arm["gain_mean"] == pytest.approx(0.25)
    assert arm["gain_low"] > 0 and arm["passed"] is True
    assert v3["arms"]["repel_budget"]["passed"] is False  # Gewinn 0 ohne Streuung: untere Grenze nicht über 0
    assert v3["passed"] is True


def test_v3_fails_when_fewer_than_half_of_the_runs_count_even_with_a_positive_lower_bound():
    # 5 Läufe, verlangt 3 gültige. Mit 2 gültigen (Gewinn 0,25 ohne Streuung, untere Grenze 0,25 > 0) besteht der Arm nicht,
    # mit 3 gültigen besteht er: entscheidend ist hier nur die Zahl der gültigen Läufe.
    seeds = (0, 1, 2, 3, 4)
    rule = _v3_rule(seeds=seeds)
    good, outside = (7.0, 9.0, 1.0), (11.0, 25.0, 0.0)
    two = verdicts(_v3_frame(seeds=seeds, repel_thr50=[good, good, outside, outside, outside], repel_budget=[outside] * 5),
                   rule)["B10"]["V3"]
    arm = two["arms"]["repel_thr50"]
    assert arm["n_valid"] == 2 and arm["needed_valid"] == 3 and arm["gain_low"] > 0
    assert arm["passed"] is False and two["passed"] is False
    three = verdicts(_v3_frame(seeds=seeds, repel_thr50=[good, good, good, outside, outside], repel_budget=[outside] * 5),
                     rule)["B10"]["V3"]
    assert three["arms"]["repel_thr50"]["passed"] is True and three["passed"] is True


def test_v3_is_none_and_reported_when_v0_fails():
    df = _v3_frame(repel_w0=(1.0, 20.0, 0.25))  # Return Gewicht 0 unter der Hälfte des trainierten High-Levels
    cell = verdicts(df, _v3_rule())["B10"]
    assert cell["V0"]["passed"] is False and cell["V3"] is None


def test_v3_is_only_computed_when_the_rule_asks_for_it():
    df = _v3_frame()
    assert "V3" not in verdicts(df, _v3_rule(v3=False))["B10"]
    assert "V3" in verdicts(df, _v3_rule(v3=True))["B10"]


def test_validate_verdicts_rejects_a_v3_flag_that_is_not_boolean():
    rule = _v3_rule()
    rule["verdicts"]["v3_episode_satisfaction"] = "yes"
    with pytest.raises(ValueError, match="v3_episode_satisfaction"):
        validate_verdicts(rule)


# ---------------------------------------------------------------- Regeldateien für Goal2


@pytest.mark.parametrize("name", ["controllability_rule_goal2.yaml", "controllability_pilot_rule_goal2.yaml"])
def test_goal2_rules_use_the_goal1_arms_and_values_and_ask_for_v3(name):
    goal1 = yaml.safe_load((CONFIGS / "controllability_rule_budget2.yaml").read_text(encoding="utf-8"))
    rule = validate_verdicts(validate_rule(yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))))
    assert rule["arms"] == goal1["arms"]
    assert rule["repulsion"] == goal1["repulsion"]
    assert {k: v for k, v in rule["verdicts"].items() if k != "v3_episode_satisfaction"} == goal1["verdicts"]
    assert rule["verdicts"]["v3_episode_satisfaction"] is True
    assert rule["systems"] == ["hiro_baseline"]


@pytest.mark.parametrize("name", ["controllability_rule_goal2.yaml", "controllability_pilot_rule_goal2.yaml"])
def test_goal2_rules_name_the_goal2_env_and_their_fingerprint_differs_from_goal1(name):
    goal1 = yaml.safe_load((CONFIGS / "controllability_rule_budget2.yaml").read_text(encoding="utf-8"))
    rule = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
    assert rule["env_id"] == "SafetyPointGoal2-v0"
    assert rule_fingerprint(rule) != rule_fingerprint(goal1)  # Goal1-Ergebnisordner passen nicht zur Goal2-Regel
    without_env = {k: v for k, v in rule.items() if k != "env_id"}
    assert rule_fingerprint(without_env) == rule_fingerprint(goal1)  # ohne env_id bleibt der Fingerabdruck wie bisher


def test_validate_rule_rejects_an_env_id_that_is_not_a_non_empty_string():
    rule = yaml.safe_load((CONFIGS / "controllability_pilot_rule_goal2.yaml").read_text(encoding="utf-8"))
    for bad in ("", 3, None):
        rule["env_id"] = bad
        with pytest.raises(ValueError, match="env_id"):
            validate_rule(rule)


def test_probe_run_rejects_a_run_from_another_env_before_opening_it(tmp_path):
    rule = yaml.safe_load((CONFIGS / "controllability_pilot_rule_goal2.yaml").read_text(encoding="utf-8"))
    run = tmp_path / "hiro_baseline_B25_T1000_s100"
    run.mkdir()
    (run / "summary.json").write_text('{"env_id": "SafetyPointGoal1-v0", "episode_len": 1000, "budget": 25.0}', encoding="utf-8")
    with pytest.raises(ValueError, match="SafetyPointGoal1-v0"):
        probe_run(run, rule, env=object())


def test_goal2_main_rule_covers_b25_and_b10_and_sweep_seeds_and_the_pilot_only_diagnosis_seeds():
    main = yaml.safe_load((CONFIGS / "controllability_rule_goal2.yaml").read_text(encoding="utf-8"))
    pilot = yaml.safe_load((CONFIGS / "controllability_pilot_rule_goal2.yaml").read_text(encoding="utf-8"))
    assert sorted(c["budget"] for c in main["cells"]) == [10, 25]
    assert all(c["episode_len"] == 1000 for c in main["cells"] + pilot["cells"])
    assert set(main["seed_ids"]) <= set(range(20))
    assert set(pilot["seed_ids"]) <= {100, 101, 102}
