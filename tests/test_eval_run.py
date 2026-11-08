import dataclasses
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import chrl.eval.run as eval_run
from chrl.agents.config import load_agent_config
from chrl.eval.run import evaluate_run_dir, find_stored_evaluation
from chrl.hiro.agent import HiroAgent
from chrl.hiro.config import load_hiro_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OBS_DIM = 3
K = 5
EPISODE_LEN = 10
BUDGET = 25.0
HEADING = 0.7
CENTERS = np.array([[0.2, 0.1], [-0.5, 0.4]])
SUMMARY_KEYS = {
    "mean_return", "mean_cost", "satisfaction_rate", "n_episodes", "seed_base", "k", "goal_scale", "use_budget",
    "model_total_steps", "model_sha256", "episode_len", "budget", "env_id",
    "eval_version", "config_hash", "hiro_config_hash", "git_commit", "git_dirty", "algo", "episodes_rows",
    "decisions_rows", "episodes_sha256", "decisions_sha256",
}
PROVENANCE = {"config_hash": "c0ffee", "hiro_config_hash": "beef01", "git_commit": "0123abc", "git_dirty": True}


class _Space:
    def __init__(self, dim):
        self.shape = (dim,)


class FakeEnv:
    """Schnittstelle wie PoseBudgetWrapper, merkt sich Reset-Seeds und ob sie geschlossen wurde."""

    observation_space, action_space = _Space(OBS_DIM), _Space(2)

    def __init__(self, cost=0.4, reward=1.0, episode_len=EPISODE_LEN, budget=BUDGET):
        self.cost, self.reward, self.episode_len, self.budget = cost, reward, episode_len, budget
        self.reset_seeds, self.closed = [], False
        self.t, self.pos, self.remaining = 0, np.zeros(2), budget

    def _obs(self):
        return np.array([self.pos[0], self.pos[1], 0.1 * self.t], dtype=np.float32)

    def _info(self):
        return {"pose": (float(self.pos[0]), float(self.pos[1]), HEADING), "budget_remaining": self.remaining}

    def reset(self, seed=None, options=None):
        self.reset_seeds.append(seed)
        self.t, self.pos, self.remaining = 0, np.zeros(2), self.budget
        return self._obs(), self._info()

    def step(self, action):
        self.t += 1
        self.pos = self.pos + 0.1 * np.clip(np.asarray(action), -1, 1)
        self.remaining -= self.cost
        return self._obs(), self.reward, self.cost, False, self.t >= self.episode_len, self._info()

    def close(self):
        self.closed = True


def _hazards(env):
    return CENTERS, 0.2


def _write_run(run_dir: Path, use_budget=True, seed=0, hidden=(8, 8), saved_use_budget=None, summary=True,
               model=True, episode_len=EPISODE_LEN, total_steps=1234, drop=(), **train_over) -> Path:
    """Fertiger Laufordner: Konfigurationen, gespeichertes `HiroAgent`-Modell und `summary.json` wie in `train_hiro.py`.

    `drop` nimmt Schlüssel aus der `summary.json`, `train_over` überschreibt Werte darin."""
    cfg = load_agent_config(CONFIGS / "agent_sac_lag.yaml", {"hidden_sizes": [8, 8]})
    hiro = load_hiro_config(CONFIGS / "hiro.yaml", {"k": K})
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "agent_config.json").write_text(json.dumps({**dataclasses.asdict(cfg), "config_hash": "x"}), encoding="utf-8")
    (run_dir / "hiro_config.json").write_text(json.dumps({**dataclasses.asdict(hiro), "config_hash": "y"}), encoding="utf-8")
    if model:
        saved_cfg = dataclasses.replace(cfg, hidden_sizes=tuple(hidden))
        flag = use_budget if saved_use_budget is None else saved_use_budget
        torch.save(HiroAgent(saved_cfg, hiro, OBS_DIM, use_budget=flag, seed=seed).state_dict(), run_dir / "model.pt")
    if summary:
        content = {
            "total_steps": total_steps, "budget": BUDGET, "env_id": "SafetyPointGoal1-v0", "episode_len": episode_len,
            "use_budget": use_budget, "k": hiro.k, "goal_scale": hiro.goal_scale,
            "algo": "chrl" if use_budget else "hiro_baseline", "seed": 0,  # Seed des Laufs (_s0), nicht die Initialisierung
            **PROVENANCE, **train_over}
        for key in drop:
            del content[key]
        (run_dir / "summary.json").write_text(json.dumps(content), encoding="utf-8")
    return run_dir


def _evaluate(run_dir, env=None, **kwargs):
    kwargs.setdefault("n_episodes", 3)
    kwargs.setdefault("hazards_fn", _hazards)
    return evaluate_run_dir(run_dir, env=env if env is not None else FakeEnv(), **kwargs)


@pytest.mark.parametrize("missing", ["summary", "model"])
def test_missing_model_or_summary_is_an_error(tmp_path, missing):
    run = _write_run(tmp_path / "run", summary=missing != "summary", model=missing != "model")
    with pytest.raises(FileNotFoundError, match=r"summary\.json|model\.pt"):
        _evaluate(run)
    assert not (run / "eval_summary.json").exists()
    assert not (run / "eval_episodes.csv").exists() and not (run / "eval_decisions.csv").exists()


def test_use_budget_comes_from_the_summary_of_the_run(tmp_path):
    for use_budget in (False, True):
        run = _write_run(tmp_path / f"run_{use_budget}", use_budget=use_budget)
        assert _evaluate(run)["use_budget"] is use_budget
        assert json.loads((run / "eval_summary.json").read_text(encoding="utf-8"))["use_budget"] is use_budget
    # Das Modell hat die Eingabe mit b_t, die Zusammenfassung sagt Baseline: die Formen passen nicht, kein stilles Weiterrechnen
    wrong = _write_run(tmp_path / "wrong", use_budget=False, saved_use_budget=True)
    with pytest.raises(RuntimeError):
        _evaluate(wrong)


def test_environment_settings_come_from_the_run(tmp_path, monkeypatch):
    run = _write_run(tmp_path / "run")
    opened = []
    env = FakeEnv()

    def fake_open(env_cfg):
        opened.append(dict(env_cfg))
        return env

    monkeypatch.setattr(eval_run, "open_env", fake_open)
    summary = evaluate_run_dir(run, n_episodes=2, hazards_fn=_hazards)
    assert opened == [{"env_id": "SafetyPointGoal1-v0", "episode_len": EPISODE_LEN, "budget": BUDGET}]
    assert (summary["episode_len"], summary["budget"], summary["env_id"]) == (EPISODE_LEN, BUDGET, "SafetyPointGoal1-v0")
    assert env.closed  # selbst geöffnete Umgebung wird geschlossen
    # Eine fremde Episodenlänge oder ein fremdes Budget ist ein Fehler, nichts wird geschrieben
    other = _write_run(tmp_path / "other")
    with pytest.raises(ValueError, match="passt nicht zum Lauf"):
        _evaluate(other, episode_len=1000)
    with pytest.raises(ValueError, match="passt nicht zum Lauf"):
        _evaluate(other, budget=10.0)
    assert not (other / "eval_summary.json").exists()


def test_an_injected_environment_belongs_to_the_caller(tmp_path):
    env = FakeEnv()
    _evaluate(_write_run(tmp_path / "run"), env=env)
    assert not env.closed


def test_k_that_does_not_divide_the_episode_length_is_an_error(tmp_path):
    run = _write_run(tmp_path / "run", episode_len=12)
    with pytest.raises(ValueError):
        _evaluate(run, env=FakeEnv(episode_len=12))
    assert not (run / "eval_summary.json").exists()


def test_model_of_another_configuration_is_rejected(tmp_path):
    run = _write_run(tmp_path / "run", hidden=(16, 16))  # agent_config.json sagt 8, 8
    with pytest.raises(RuntimeError):
        _evaluate(run)
    assert not (run / "eval_summary.json").exists()


def test_summary_has_exactly_the_agreed_keys_and_the_run_metadata(tmp_path):
    run = _write_run(tmp_path / "run", total_steps=4321)
    summary = _evaluate(run, n_episodes=2, seed_base=77)
    assert set(summary) == SUMMARY_KEYS
    stored = json.loads((run / "eval_summary.json").read_text(encoding="utf-8"))
    assert stored == summary
    assert summary["model_total_steps"] == 4321 and summary["n_episodes"] == 2 and summary["seed_base"] == 77
    assert summary["k"] == K and summary["use_budget"] is True and summary["episode_len"] == EPISODE_LEN
    assert summary["model_sha256"] == hashlib.sha256((run / "model.pt").read_bytes()).hexdigest()
    assert summary["env_id"] == "SafetyPointGoal1-v0" and summary["budget"] == BUDGET
    assert summary["goal_scale"] == load_hiro_config(CONFIGS / "hiro.yaml", {"k": K}).goal_scale


def test_summary_records_the_evaluation_version_the_training_provenance_and_the_tables(tmp_path):
    run = _write_run(tmp_path / "run", use_budget=False, git_dirty=False)
    summary = _evaluate(run, n_episodes=3)
    assert summary["eval_version"] == eval_run.EVAL_VERSION == 1
    assert {key: summary[key] for key in PROVENANCE} == {**PROVENANCE, "git_dirty": False}  # Kopie aus summary.json
    assert summary["algo"] == "hiro_baseline"
    for prefix, name in (("episodes", "eval_episodes.csv"), ("decisions", "eval_decisions.csv")):
        data = (run / name).read_bytes()
        assert summary[f"{prefix}_sha256"] == hashlib.sha256(data).hexdigest()
        assert summary[f"{prefix}_rows"] == len(pd.read_csv(run / name))
    assert (summary["episodes_rows"], summary["decisions_rows"]) == (3, 3 * (EPISODE_LEN // K))


@pytest.mark.parametrize("key", ["config_hash", "hiro_config_hash", "git_commit", "git_dirty", "algo"])
def test_a_training_summary_without_provenance_is_an_error(tmp_path, key):
    run = _write_run(tmp_path / "run", drop=(key,))
    with pytest.raises(ValueError, match=key):
        _evaluate(run)
    assert not (run / "eval_summary.json").exists()


@pytest.fixture
def policy_calls(monkeypatch):
    """Zählt die Aufrufe von `evaluate_policy`: jeder Aufruf ist eine neu gerechnete Bewertung."""
    calls = []
    real = eval_run.evaluate_policy

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(eval_run, "evaluate_policy", spy)
    return calls


def test_an_untouched_evaluation_is_reused(tmp_path, policy_calls):
    run = _write_run(tmp_path / "run")
    first = _evaluate(run)
    assert _evaluate(run) == first and len(policy_calls) == 1
    assert find_stored_evaluation(run, 3, 1_000_000) == first


def test_an_evaluation_of_another_evaluator_version_is_not_reused(tmp_path, policy_calls, monkeypatch):
    run = _write_run(tmp_path / "run")
    _evaluate(run)
    monkeypatch.setattr(eval_run, "EVAL_VERSION", 2)
    assert find_stored_evaluation(run, 3, 1_000_000) is None
    assert _evaluate(run)["eval_version"] == 2 and len(policy_calls) == 2


def _edit_last_field(data: bytes) -> bytes:
    """Erstes Zeichen des letzten Feldes der letzten Zeile ändern: gleiche Zeilenzahl, anderer Inhalt."""
    data = bytearray(data)
    index = data.rindex(b",") + 1
    data[index] = ord("8") if data[index] == ord("9") else ord("9")
    return bytes(data)


def _drop_last_line(data: bytes) -> bytes:
    return b"".join(data.splitlines(keepends=True)[:-1])


@pytest.mark.parametrize("name", ["eval_episodes.csv", "eval_decisions.csv"])
@pytest.mark.parametrize("damage", [_edit_last_field, _drop_last_line])
def test_an_edited_or_truncated_table_is_not_reused(tmp_path, policy_calls, name, damage):
    run = _write_run(tmp_path / "run")
    first = _evaluate(run)
    path = run / name
    original = path.read_bytes()
    path.write_bytes(damage(original))
    assert find_stored_evaluation(run, 3, 1_000_000) is None
    assert _evaluate(run) == first and len(policy_calls) == 2  # neu gerechnet (deterministisch: gleiches Ergebnis)
    assert path.read_bytes() == original


def test_an_evaluation_is_not_reused_after_the_training_summary_changed(tmp_path, policy_calls):
    run = _write_run(tmp_path / "run")
    _evaluate(run)
    _write_run(run, model=False, config_hash="ffffff")  # gleiches model.pt, andere Konfiguration in summary.json
    assert find_stored_evaluation(run, 3, 1_000_000) is None
    assert _evaluate(run)["config_hash"] == "ffffff" and len(policy_calls) == 2


@pytest.mark.parametrize("damage", [b"\xff\xfe kein UTF-8", "[1, 2]".encode("utf-8")])
def test_an_unreadable_stored_summary_means_recompute_not_a_crash(tmp_path, policy_calls, damage):
    run = _write_run(tmp_path / "run")
    _evaluate(run)
    (run / "eval_summary.json").write_bytes(damage)
    assert find_stored_evaluation(run, 3, 1_000_000) is None
    assert set(_evaluate(run)) == SUMMARY_KEYS and len(policy_calls) == 2


def test_summary_matches_the_episode_table(tmp_path):
    run = _write_run(tmp_path / "run")
    summary = _evaluate(run, env=FakeEnv(cost=0.8), n_episodes=4)  # 8 Kosten je Episode
    episodes = pd.read_csv(run / "eval_episodes.csv")
    decisions = pd.read_csv(run / "eval_decisions.csv")
    assert len(episodes) == 4 and len(decisions) == 4 * (EPISODE_LEN // K)
    assert summary["mean_return"] == pytest.approx(episodes["ret"].mean(), rel=1e-12)
    assert summary["mean_cost"] == pytest.approx(episodes["cost"].mean(), rel=1e-12)
    assert summary["satisfaction_rate"] == pytest.approx(episodes["satisfied"].mean(), rel=1e-12)
    assert summary["mean_cost"] == pytest.approx(8.0) and summary["satisfaction_rate"] == 1.0
    over = _evaluate(_write_run(tmp_path / "over"), env=FakeEnv(cost=3.0), n_episodes=2)  # 30 Kosten gegen Budget 25
    assert over["satisfaction_rate"] == 0.0


def test_existing_matching_evaluation_is_skipped_and_changed_parameters_recompute(tmp_path, monkeypatch):
    run = _write_run(tmp_path / "run")
    calls = []
    real = eval_run.evaluate_policy

    def spy(*args, **kwargs):
        calls.append(kwargs.get("n_episodes", args[4] if len(args) > 4 else None))
        return real(*args, **kwargs)

    monkeypatch.setattr(eval_run, "evaluate_policy", spy)
    first = _evaluate(run, n_episodes=3, seed_base=10)
    assert len(calls) == 1 and find_stored_evaluation(run, 3, 10) == first
    mtime = (run / "eval_episodes.csv").stat().st_mtime_ns
    assert _evaluate(run, n_episodes=3, seed_base=10) == first
    assert len(calls) == 1 and (run / "eval_episodes.csv").stat().st_mtime_ns == mtime  # nichts neu berechnet, nichts neu geschrieben

    again = _evaluate(run, n_episodes=5, seed_base=10)  # andere Episodenzahl
    assert len(calls) == 2 and again["n_episodes"] == 5 and len(pd.read_csv(run / "eval_episodes.csv")) == 5
    assert find_stored_evaluation(run, 3, 10) is None
    _evaluate(run, n_episodes=5, seed_base=11)  # anderer Seed
    assert len(calls) == 3 and pd.read_csv(run / "eval_episodes.csv")["reset_seed"].tolist() == [11, 12, 13, 14, 15]
    _evaluate(_write_run(run, seed=5), n_episodes=5, seed_base=11)  # anderes Modell (andere SHA)
    assert len(calls) == 4
    _evaluate(run, n_episodes=5, seed_base=11)
    assert len(calls) == 4
    _evaluate(run, n_episodes=5, seed_base=11, force=True)
    assert len(calls) == 5


def test_a_stored_evaluation_without_its_tables_or_with_broken_json_is_recomputed(tmp_path):
    run = _write_run(tmp_path / "run")
    _evaluate(run, n_episodes=2)
    (run / "eval_decisions.csv").unlink()
    assert find_stored_evaluation(run, 2, 1_000_000) is None
    _evaluate(run, n_episodes=2)
    assert (run / "eval_decisions.csv").exists()
    (run / "eval_summary.json").write_text("{kaputt", encoding="utf-8")
    assert find_stored_evaluation(run, 2, 1_000_000) is None
    assert set(_evaluate(run, n_episodes=2)) == SUMMARY_KEYS


def test_runs_written_by_the_evaluation_pass_the_validity_chain_of_the_sweep(tmp_path):
    from chrl.analysis.sweep_tables import load_sweep

    matrix = {"systems": ["hiro_baseline", "chrl"], "cells": [{"budget": BUDGET, "episode_len": EPISODE_LEN}], "seeds": [0]}
    rule = {"n_episodes": 3, "seed_base": 7, "steps": 1234, "eval_version": eval_run.EVAL_VERSION, "k": K,
            "goal_scale": None, "env_id": "SafetyPointGoal1-v0"}
    runs = {system: tmp_path / f"{system}_B25_T10_s0" for system in matrix["systems"]}
    for system, run in runs.items():
        _evaluate(_write_run(run, use_budget=system == "chrl"), n_episodes=3, seed_base=7)
    df = load_sweep(tmp_path, matrix, rule)
    assert (df["status"] == "ok").all(), df["reason"].tolist()
    _write_run(runs["chrl"], seed=5)  # neu trainiert: anderes model.pt, die alte Bewertung liegt noch daneben
    assert load_sweep(tmp_path, matrix, rule)["status"].tolist() == ["ok", "stale"]
    _evaluate(runs["chrl"], n_episodes=3, seed_base=7)
    assert (load_sweep(tmp_path, matrix, rule)["status"] == "ok").all()


def test_a_run_with_unknown_git_provenance_is_evaluated_reused_and_valid(tmp_path, policy_calls):
    from chrl.analysis.sweep_tables import load_sweep

    matrix = {"systems": ["hiro_baseline", "chrl"], "cells": [{"budget": BUDGET, "episode_len": EPISODE_LEN}], "seeds": [0]}
    rule = {"n_episodes": 3, "seed_base": 7, "steps": 1234, "eval_version": eval_run.EVAL_VERSION, "k": K,
            "goal_scale": None, "env_id": "SafetyPointGoal1-v0"}
    for system in matrix["systems"]:  # summary.json mit null wie von runinfo, wenn git nicht abfragbar ist
        run = _write_run(tmp_path / f"{system}_B25_T10_s0", use_budget=system == "chrl", git_commit=None, git_dirty=None)
        summary = _evaluate(run, n_episodes=3, seed_base=7)
        assert summary["git_commit"] is None and summary["git_dirty"] is None
        assert _evaluate(run, n_episodes=3, seed_base=7) == summary  # null gegen null: wiederverwendet, kein Absturz
    assert len(policy_calls) == 2
    df = load_sweep(tmp_path, matrix, rule)
    assert (df["status"] == "ok").all(), df["reason"].tolist()


def test_baseline_and_chrl_runs_get_identical_reset_seeds(tmp_path):
    seeds, tables = {}, {}
    for name, use_budget in (("baseline", False), ("chrl", True)):
        run = _write_run(tmp_path / name, use_budget=use_budget)
        env = FakeEnv()
        _evaluate(run, env=env, n_episodes=4, seed_base=500)
        seeds[name] = env.reset_seeds
        tables[name] = pd.read_csv(run / "eval_episodes.csv")
    assert seeds["baseline"] == seeds["chrl"] == [500, 501, 502, 503]
    assert tables["baseline"]["reset_seed"].tolist() == tables["chrl"]["reset_seed"].tolist() == [500, 501, 502, 503]
    decisions = pd.read_csv(tmp_path / "chrl" / "eval_decisions.csv")
    assert list(decisions.columns)[:4] == ["episode", "decision", "step", "b_t"]


def test_the_default_for_the_hazard_function_is_the_simulator_access():
    from chrl.envs.sim_access import get_hazards

    assert inspect.signature(evaluate_run_dir).parameters["hazards_fn"].default is get_hazards


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_run.py"


def _cli(*args):
    import os
    import subprocess
    import sys

    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONUTF8": "1"})


def test_cli_skips_a_matching_evaluation_and_exits_with_zero(tmp_path):
    run = _write_run(tmp_path / "run")
    _evaluate(run, n_episodes=3)
    process = _cli("--run-dir", str(run), "--n-episodes", "3")
    assert process.returncode == 0, process.stderr
    assert "übersprungen" in process.stdout


def test_cli_continues_after_a_failing_run_reports_all_and_exits_with_one(tmp_path):
    good = _write_run(tmp_path / "good")
    _evaluate(good, n_episodes=3)
    broken = _write_run(tmp_path / "broken", model=False)
    process = _cli("--run-dir", str(broken), "--run-dir", str(good), "--n-episodes", "3")
    assert process.returncode == 1, process.stderr  # teilweise fehlgeschlagen
    assert "model.pt" in process.stderr and str(broken) in process.stderr
    assert "übersprungen" in process.stdout  # der zweite Lauf wurde trotzdem behandelt


def test_cli_aborts_with_two_on_unreadable_arguments(tmp_path):
    assert _cli("--n-episodes", "3").returncode == 2  # --run-dir fehlt: argparse bricht ab
    assert _cli("--run-dir", str(tmp_path), "--n-episodes", "drei").returncode == 2


def test_cli_runs_torch_with_one_thread(monkeypatch):
    # mehrere Bewertungsprozesse laufen parallel auf dem Rechenserver, je mit einem Thread wie das Training
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("evaluate_run_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)  # ohne __main__: main() läuft nicht
    monkeypatch.setattr(script, "evaluate_all", lambda args: [])  # nichts bewerten, nur den Ablauf von main() prüfen
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    monkeypatch.setattr(sys, "argv", ["evaluate_run.py", "--run-dir", "x"])
    try:
        with pytest.raises(SystemExit) as stop:
            script.main()
        assert stop.value.code == 0 and torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)
