"""Eingriffsanalyse der Budget-Eingabe: gleiche Trajektorie wie die Bewertung, zusätzlich Subziele bei anderer Eingabe b_t/B."""
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from chrl.analysis.sweep_tables import t_interval
from chrl.eval.budget_probe import probe_budget_input, summarize_probe
from chrl.eval.rollout import evaluate_policy
from chrl.hiro.agent import HiroAgent
from test_eval_rollout import HIRO, K, OBS_DIM, FakeEvalEnv, _agent, _cfg, _hazards
from test_eval_run import BUDGET, EPISODE_LEN, FakeEnv, _write_run
from test_eval_run import _hazards as _run_hazards

FRACTIONS = [1.0, 0.8, 0.0]
RULE = {"fractions": FRACTIONS, "reference_fraction": 1.0, "low_fraction": 0.0}
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_budget_sensitivity.py"
REAL_RULE = Path(__file__).resolve().parents[1] / "configs" / "budget_sensitivity_rule.yaml"
GOAL_COLUMNS = ["episode", "decision", "goal_dx", "goal_dy", "clear_goal"]


def _sensitive(hiro=HIRO) -> HiroAgent:
    """CHRL-Agent, dessen High-Level die Budget-Spalte (letzter Eingang) stark gewichtet: b_t/B verschiebt das Subziel."""
    agent = HiroAgent(_cfg(), hiro, OBS_DIM, use_budget=True, seed=0)
    with torch.no_grad():
        agent.high.actor.net[0].weight[:, -1] = 5.0
    return agent


def _probe(agent, env=None, n_episodes=3, fractions=FRACTIONS, budget=25.0, episode_len=10, seed_base=1_000_000):
    env = env if env is not None else FakeEvalEnv(cost=1.0, budget=budget, episode_len=episode_len)
    return probe_budget_input(agent, env, K, budget, episode_len, n_episodes, seed_base, fractions, hazards_fn=_hazards)


# ----- probe_budget_input -----

def test_actual_decisions_follow_the_same_trajectory_as_evaluate_policy():
    agent = _sensitive()
    actual, _ = _probe(agent, n_episodes=3)
    _, decisions = evaluate_policy(agent, FakeEvalEnv(cost=1.0), K, 25.0, 10, 3, 1_000_000, _hazards)
    assert list(actual.columns) == ["episode", "decision", "b_frac", "goal_dx", "goal_dy", "clear_goal"]
    assert len(actual) == len(decisions) == 3 * (10 // K)
    pd.testing.assert_frame_equal(actual, decisions[list(actual.columns)])
    assert actual["b_frac"].tolist() == [1.0, 0.8] * 3  # echtes Restbudget, nicht die abgefragten Fraktionen


def test_the_probe_uses_the_same_reset_seeds_and_one_reset_per_episode():
    env = FakeEvalEnv(cost=1.0)
    _probe(_sensitive(), env=env, n_episodes=3, seed_base=500)
    assert env.reset_seeds == [500, 501, 502]


def test_counterfactual_table_has_one_row_per_decision_and_fraction():
    actual, counterfactual = _probe(_sensitive(), n_episodes=2)
    assert list(counterfactual.columns) == ["episode", "decision", "fraction", "goal_dx", "goal_dy", "clear_goal"]
    assert len(counterfactual) == len(actual) * len(FRACTIONS)
    assert sorted(counterfactual["fraction"].unique().tolist()) == sorted(FRACTIONS)
    per_decision = counterfactual.groupby(["episode", "decision"]).size()
    assert (per_decision == len(FRACTIONS)).all() and len(per_decision) == len(actual)


def test_queries_for_the_counterfactuals_cost_no_environment_steps():
    class CountingEnv(FakeEvalEnv):
        steps = 0

        def step(self, action):
            type(self).steps += 1
            return super().step(action)

    agent = _sensitive()
    CountingEnv.steps = 0
    _probe(agent, env=CountingEnv(cost=1.0), n_episodes=2, fractions=[1.0, 0.8, 0.5, 0.25, 0.0])
    with_five = CountingEnv.steps
    CountingEnv.steps = 0
    _probe(agent, env=CountingEnv(cost=1.0), n_episodes=2, fractions=[1.0])
    assert with_five == CountingEnv.steps == 2 * 10


def test_baseline_gives_the_same_subgoal_for_every_fraction_and_zero_effect():
    agent = _agent(use_budget=False)
    _, counterfactual = _probe(agent)
    for column in ("goal_dx", "goal_dy", "clear_goal"):
        assert (counterfactual.groupby(["episode", "decision"])[column].nunique() == 1).all()
    result = summarize_probe(counterfactual, goal_scale=HIRO.goal_scale, rule=RULE)
    assert result["shift_m"] == 0.0 and result["delta_clear"] == 0.0 and result["frac_positive"] == 0.0
    assert all(value == 0.0 for value in result["delta_clear_by_fraction"].values())


def test_chrl_with_a_budget_weighted_input_moves_the_subgoal():
    _, counterfactual = _probe(_sensitive())
    result = summarize_probe(counterfactual, goal_scale=HIRO.goal_scale, rule=RULE)
    assert result["shift_m"] > 0.0 and result["shift_rel"] == pytest.approx(result["shift_m"] / HIRO.goal_scale)
    assert result["n_decisions"] == 3 * (10 // K)


def test_the_counterfactual_for_the_true_fraction_equals_the_actual_subgoal():
    actual, counterfactual = _probe(_sensitive(), fractions=[1.0, 0.8, 0.5, 0.0])
    # 1,0 ist b_frac jeder ersten Entscheidung, 0,8 jeder zweiten (Kosten 1 je Schritt, Budget 25, k = 5)
    for _, row in actual.iterrows():
        match = counterfactual[(counterfactual["episode"] == row["episode"]) & (counterfactual["decision"] == row["decision"])
                               & np.isclose(counterfactual["fraction"], row["b_frac"])]
        assert len(match) == 1
        assert np.allclose(match[["goal_dx", "goal_dy", "clear_goal"]].to_numpy()[0],
                           [row["goal_dx"], row["goal_dy"], row["clear_goal"]], atol=1e-6)
    first = counterfactual[(counterfactual["decision"] == 0) & (counterfactual["fraction"] == 1.0)]
    assert np.allclose(first[["goal_dx", "goal_dy"]].to_numpy(), actual[actual["decision"] == 0][["goal_dx", "goal_dy"]].to_numpy())


def test_the_probe_asks_the_agent_with_the_input_of_high_obs_so_the_floor_applies():
    hiro = dataclasses.replace(HIRO, budget_floor=-1.0)
    agent = _sensitive(hiro)
    calls = []
    real = agent.high_obs
    agent.high_obs = lambda obs, remaining, budget: (calls.append((remaining, budget)), real(obs, remaining, budget))[1]
    _, counterfactual = _probe(agent, n_episodes=1, fractions=[1.0, 0.5, 0.0])
    # je Entscheidung: einmal das echte Restbudget, dann f * B für jede Fraktion
    assert calls[:4] == [(25.0, 25.0), (25.0, 25.0), (12.5, 25.0), (0.0, 25.0)]
    obs0 = np.zeros(OBS_DIM, dtype=np.float32)  # Beobachtung der Fake-Umgebung nach dem Reset
    for fraction in (1.0, 0.5, 0.0):
        expected = agent.propose_goal(real(obs0, fraction * 25.0, 25.0), deterministic=True)[1]
        got = counterfactual[(counterfactual["decision"] == 0) & (counterfactual["fraction"] == fraction)]
        assert np.allclose(got[["goal_dx", "goal_dy"]].to_numpy()[0], expected, atol=1e-6)


def test_a_budget_floor_of_the_agent_clips_the_counterfactual_input_as_in_operation():
    hiro = dataclasses.replace(HIRO, budget_floor=0.5)
    _, counterfactual = _probe(_sensitive(hiro), n_episodes=1, fractions=[1.0, 0.5, 0.25, 0.0])
    first = counterfactual[counterfactual["decision"] == 0].set_index("fraction")
    for clipped in (0.25, 0.0):  # unterhalb der Untergrenze sieht die Policy dieselbe Eingabe wie bei 0,5
        assert first.loc[clipped, ["goal_dx", "goal_dy"]].tolist() == first.loc[0.5, ["goal_dx", "goal_dy"]].tolist()
    assert first.loc[1.0, "goal_dx"] != first.loc[0.5, "goal_dx"]


def test_probe_leaves_the_agent_unchanged_and_is_deterministic():
    agent = _sensitive()
    before = {level: {k: v.clone() for k, v in getattr(agent, level).actor.state_dict().items()} for level in ("low", "high")}
    torch_state = torch.get_rng_state()
    first = _probe(agent)
    second = _probe(agent)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)
    for level, state in before.items():
        for name, value in getattr(agent, level).actor.state_dict().items():
            assert torch.equal(value, state[name])
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_probe_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        _probe(_sensitive(), n_episodes=0)
    with pytest.raises(ValueError):  # k teilt die Episodenlänge nicht
        probe_budget_input(_sensitive(), FakeEvalEnv(episode_len=12), K, 25.0, 12, 1, 0, FRACTIONS, hazards_fn=_hazards)
    with pytest.raises(ValueError):
        _probe(_sensitive(), fractions=[])


# ----- summarize_probe -----

def _table():
    """Zwei Entscheidungen, drei Fraktionen; Handrechnung im Test darunter."""
    rows = [
        # episode, decision, fraction, dx, dy, clear
        (0, 0, 1.0, 0.0, 0.0, 1.0), (0, 0, 0.5, 0.3, 0.4, 1.5), (0, 0, 0.0, 0.6, 0.8, 2.0),
        (0, 1, 1.0, 1.0, 1.0, 1.0), (0, 1, 0.5, 1.0, 1.0, 0.8), (0, 1, 0.0, 1.0, 3.0, 0.5),
    ]
    return pd.DataFrame(rows, columns=["episode", "decision", "fraction", "goal_dx", "goal_dy", "clear_goal"])


def test_summarize_probe_matches_a_hand_calculation():
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    result = summarize_probe(_table(), goal_scale=3.0, rule=rule)
    # Verschiebung (0.6, 0.8) -> 1.0 und (0, 2) -> 2.0, Mittel 1.5; delta_clear +1.0 und -0.5, Mittel 0.25, ein positiver von zwei
    assert result["shift_m"] == pytest.approx(1.5)
    assert result["shift_rel"] == pytest.approx(0.5)
    assert result["delta_clear"] == pytest.approx(0.25)
    assert result["frac_positive"] == pytest.approx(0.5)
    assert result["n_decisions"] == 2
    # Fraktion 0,5: +0.5 und -0.2, Mittel 0.15; Fraktion 0,0 ist die Gegenwert-Fraktion: 0.25; die Referenz fehlt in der Auflistung
    assert set(result["delta_clear_by_fraction"]) == {0.5, 0.0}
    assert result["delta_clear_by_fraction"][0.5] == pytest.approx(0.15)
    assert result["delta_clear_by_fraction"][0.0] == pytest.approx(0.25)


def test_summarize_probe_counts_only_strictly_positive_differences():
    table = _table()
    table.loc[(table["decision"] == 0) & (table["fraction"] == 0.0), "clear_goal"] = 1.0  # Differenz genau 0
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    assert summarize_probe(table, goal_scale=3.0, rule=rule)["frac_positive"] == 0.0


@pytest.mark.parametrize("rule", [
    {"fractions": [0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0},   # Referenz fehlt
    {"fractions": [1.0, 0.5], "reference_fraction": 1.0, "low_fraction": 0.0},   # Gegenwert fehlt
])
def test_summarize_probe_needs_reference_and_low_fraction_in_the_rule(rule):
    with pytest.raises(ValueError, match="fraction"):
        summarize_probe(_table(), goal_scale=3.0, rule=rule)


def test_summarize_probe_needs_the_fractions_in_the_table():
    table = _table()[lambda df: df["fraction"] != 0.0]
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    with pytest.raises(ValueError, match="fraction"):
        summarize_probe(table, goal_scale=3.0, rule=rule)


# ----- Skript -----

def _load_script():
    spec = importlib.util.spec_from_file_location("probe_budget_sensitivity_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def _rule_file(path: Path, **over) -> Path:
    rule = {"system": "chrl", "fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0, "n_episodes": 2,
            "seed_base": 7, "alpha": 0.05, "main_cell": {"budget": BUDGET, "episode_len": EPISODE_LEN},
            "expected_direction": "positive", **over}
    path.write_text(yaml.safe_dump(rule), encoding="utf-8")
    return path


def _run(tmp_path: Path, name: str, use_budget=True, model_seed=0, seed=0, **kwargs) -> Path:
    run = _write_run(tmp_path / "runs" / name, use_budget=use_budget, seed=model_seed, **kwargs)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8")) if (run / "summary.json").exists() else None
    if summary is not None:
        summary["seed"] = seed
        (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run


def _call(script, *args, env=None):
    return script.main([str(a) for a in args], env=env if env is not None else FakeEnv(), hazards_fn=_run_hazards)


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def script():
    return _load_script()


@pytest.fixture
def three_chrl_and_a_baseline(tmp_path):
    runs = [_run(tmp_path, f"chrl_B25_T10_s{i}", model_seed=i, seed=i) for i in range(3)]
    baseline = _run(tmp_path, "hiro_baseline_B25_T10_s0", use_budget=False)
    return runs, baseline


def _args(runs, rule, out, *extra):
    return [arg for run in runs for arg in ("--run-dir", run)] + ["--rule", rule, "--out-dir", out, *extra]


def test_script_writes_one_result_per_chrl_run_and_both_tables(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, baseline = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    before = _tree(tmp_path / "runs")
    assert _call(script, *_args([*runs, baseline], rule, out)) == 0
    assert _tree(tmp_path / "runs") == before  # nichts in die Laufordner geschrieben
    assert sorted(p.name for p in out.glob("*.json")) == sorted(f"{run.name}.json" for run in runs)
    stored = json.loads((out / f"{runs[1].name}.json").read_text(encoding="utf-8"))
    for key in ("run_id", "system", "budget", "episode_len", "seed", "goal_scale", "n_episodes", "seed_base", "fractions",
                "model_sha256", "shift_m", "shift_rel", "delta_clear", "frac_positive", "delta_clear_by_fraction", "n_decisions"):
        assert key in stored, key
    assert (stored["run_id"], stored["system"], stored["seed"], stored["n_episodes"], stored["seed_base"]) == (
        runs[1].name, "chrl", 1, 2, 7)
    assert stored["fractions"] == [1.0, 0.5, 0.0] and stored["shift_m"] > 0.0 and stored["n_decisions"] == 2 * (EPISODE_LEN // K)
    # Beschreibung der Tabellen
    table = pd.read_csv(out / "budget_probe_runs.csv")
    assert len(table) == 3 and set(table["system"]) == {"chrl"}
    for column in ("run_id", "system", "budget", "episode_len", "seed", "shift_m", "shift_rel", "delta_clear", "frac_positive"):
        assert column in table.columns
    cells = pd.read_csv(out / "budget_probe_cells.csv")
    assert len(cells) == 1 and cells.loc[0, "n_runs"] == 3 and cells.loc[0, "budget"] == BUDGET
    values = [json.loads((out / f"{run.name}.json").read_text(encoding="utf-8")) for run in runs]
    for metric in ("shift_m", "shift_rel", "delta_clear", "frac_positive"):
        series = [v[metric] for v in values]
        low, high = t_interval(series, 0.05)
        assert cells.loc[0, metric] == pytest.approx(np.mean(series))
        assert cells.loc[0, f"{metric}_ci_t_low"] == pytest.approx(low)
        assert cells.loc[0, f"{metric}_ci_t_high"] == pytest.approx(high)
    text = capsys.readouterr().out
    assert "hiro_baseline_B25_T10_s0" in text and "übersprungen" in text  # Baseline gemeldet, nicht berechnet
    assert "shift_m" in text and "B25" in text


def test_script_computes_the_baseline_as_a_control_with_zero_effect(tmp_path, script, three_chrl_and_a_baseline):
    runs, baseline = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args([*runs, baseline], rule, out, "--include-baseline")) == 0
    control = json.loads((out / f"{baseline.name}.json").read_text(encoding="utf-8"))
    assert control["system"] == "hiro_baseline"
    assert control["shift_m"] == 0.0 and control["delta_clear"] == 0.0 and control["frac_positive"] == 0.0
    cells = pd.read_csv(out / "budget_probe_cells.csv")
    assert sorted(cells["system"]) == ["chrl", "hiro_baseline"]
    assert cells.set_index("system").loc["hiro_baseline", "shift_m"] == 0.0


def test_script_skips_matching_results_and_recomputes_on_change_or_force(tmp_path, script, three_chrl_and_a_baseline, monkeypatch):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    calls = []
    real = script.probe_budget_input

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(script, "probe_budget_input", spy)
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 1
    mtime = (out / f"{runs[0].name}.json").stat().st_mtime_ns
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 1  # vorhanden und passend: übersprungen
    assert (out / f"{runs[0].name}.json").stat().st_mtime_ns == mtime
    assert _call(script, *_args(runs[:1], rule, out, "--force")) == 0 and len(calls) == 2
    _rule_file(rule, n_episodes=3)  # andere Regelwerte
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 3
    _run(tmp_path, runs[0].name, model_seed=9, seed=0)  # anderes Modell im selben Ordner
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 4
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 4


def test_script_builds_the_tables_from_all_results_in_the_out_dir_even_for_a_partial_call(tmp_path, script, three_chrl_and_a_baseline):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args(runs[:2], rule, out)) == 0
    assert _call(script, *_args(runs[2:], rule, out)) == 0
    assert len(pd.read_csv(out / "budget_probe_runs.csv")) == 3
    assert pd.read_csv(out / "budget_probe_cells.csv").loc[0, "n_runs"] == 3


def test_a_failing_run_gives_exit_one_and_the_other_runs_are_still_computed(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, _ = three_chrl_and_a_baseline
    broken = _run(tmp_path, "chrl_B25_T10_s9", seed=9, model=False)
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args([broken, *runs], rule, out)) == 1
    assert len(list(out.glob("*.json"))) == 3 and len(pd.read_csv(out / "budget_probe_runs.csv")) == 3
    assert "model.pt" in capsys.readouterr().err


def test_a_rule_without_a_listed_reference_fraction_aborts_with_two_and_writes_nothing(tmp_path, three_chrl_and_a_baseline):
    runs, _ = three_chrl_and_a_baseline
    rule = _rule_file(tmp_path / "rule.yaml", reference_fraction=0.9)
    out = tmp_path / "out"
    process = subprocess.run([sys.executable, str(SCRIPT), *map(str, _args(runs, rule, out))], capture_output=True, text=True,
                             encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert process.returncode == 2, process.stdout + process.stderr
    assert "reference_fraction" in process.stderr
    assert not out.exists()


@pytest.mark.parametrize("over", [{"low_fraction": 0.1}, {"n_episodes": 0}, {"fractions": []}, {"alpha": 2.0}])
def test_other_unusable_rules_also_abort_with_two_before_any_output(tmp_path, script, three_chrl_and_a_baseline, over):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml", **over), tmp_path / "out"
    assert _call(script, *_args(runs, rule, out)) == 2
    assert not out.exists()


def test_an_unreadable_rule_aborts_with_two(tmp_path, script, three_chrl_and_a_baseline):
    runs, _ = three_chrl_and_a_baseline
    broken = tmp_path / "rule.yaml"
    broken.write_text("[1, 2", encoding="utf-8")
    assert _call(script, *_args(runs, broken, tmp_path / "out")) == 2
    assert _call(script, *_args(runs, tmp_path / "missing.yaml", tmp_path / "out")) == 2
    assert not (tmp_path / "out").exists()


def test_two_runs_with_the_same_name_would_share_a_result_file_and_abort_with_two(tmp_path, script):
    first = _run(tmp_path / "a", "chrl_B25_T10_s0")
    second = _run(tmp_path / "b", "chrl_B25_T10_s0")
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args([first, second], rule, out)) == 2
    assert not out.exists()


def test_the_shipped_rule_is_accepted_by_the_script(tmp_path, script, three_chrl_and_a_baseline):
    rule = yaml.safe_load(REAL_RULE.read_text(encoding="utf-8"))
    assert rule["reference_fraction"] in rule["fractions"] and rule["low_fraction"] in rule["fractions"]
    runs, _ = three_chrl_and_a_baseline
    out = tmp_path / "out"
    # die echte Regel (20 Episoden) auf einem Fake-Lauf: nur die Annahme der Regel prüfen, ein Lauf genügt
    assert _call(script, *_args(runs[:1], REAL_RULE, out)) == 0
    stored = json.loads((out / f"{runs[0].name}.json").read_text(encoding="utf-8"))
    assert stored["n_episodes"] == 20 and stored["seed_base"] == 1_000_000 and len(stored["fractions"]) == 5


def test_script_runs_torch_with_one_thread(script, monkeypatch):
    monkeypatch.setattr(script, "main", lambda *a, **k: 0)
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        with pytest.raises(SystemExit) as stop:
            script.cli()
        assert stop.value.code == 0 and torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)
