import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

import chrl.eval.run as eval_run
from chrl.eval.run import find_stored_evaluation
from chrl.launch.matrix import expand_matrix
from test_eval_run import BUDGET, EPISODE_LEN, FakeEnv, _hazards, _write_run

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "evaluate_pending.py"
N_EPISODES, SEED_BASE = 3, 7
MATRIX = {"systems": ["hiro_baseline", "chrl"], "cells": [{"budget": BUDGET, "episode_len": EPISODE_LEN}], "seeds": [0, 1]}
IDS = [spec.run_id for spec in expand_matrix(MATRIX)]


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_pending_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)  # ohne __main__: main() läuft nicht
    return script


@pytest.fixture(scope="module")
def script():
    return _load_script()


def _status(run_dir: Path, state: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "status.json").write_text(json.dumps({"state": state, "started_at": 1.0, "finished_at": 2.0, "exit_code": 0}),
                                         encoding="utf-8")


def _trained(runs_dir: Path, run_id: str, state: str = "done") -> Path:
    """Fertig trainierter Lauf mit echtem kleinem Modell, `summary.json` und Status, noch ohne Bewertung."""
    run = _write_run(runs_dir / run_id, use_budget=run_id.startswith("chrl"))
    _status(run, state)
    return run


def _real_evaluation(run: Path) -> None:
    eval_run.evaluate_run_dir(run, N_EPISODES, SEED_BASE, env=FakeEnv(), hazards_fn=_hazards)


class Recorder:
    """Ersatz für `evaluate_run_dir`: zählt Aufrufe je Lauf, einzelne Läufe können scheitern."""

    def __init__(self, fail=(), real=False):
        self.calls, self.fail, self.real = [], set(fail), real

    def __call__(self, run_dir, n_episodes, seed_base):
        run_dir = Path(run_dir)
        self.calls.append(run_dir.name)
        if run_dir.name in self.fail:
            raise RuntimeError(f"absichtlicher Fehler bei {run_dir.name}")
        if self.real:
            return eval_run.evaluate_run_dir(run_dir, n_episodes, seed_base, env=FakeEnv(), hazards_fn=_hazards)
        return {}


def _go(script, runs_dir, recorder, monkeypatch, **kwargs):
    monkeypatch.setattr(script, "evaluate_run_dir", recorder)
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    options = {"n_episodes": N_EPISODES, "seed_base": SEED_BASE, "interval": 0.0, "once": True, "max_attempts": 2}
    return script.evaluate_pending(expand_matrix(MATRIX), runs_dir, **{**options, **kwargs})


def test_runs_that_are_not_done_are_skipped(tmp_path, script, monkeypatch, capsys):
    _trained(tmp_path, IDS[0], "running")
    _trained(tmp_path, IDS[1], "interrupted")
    (tmp_path / IDS[2]).mkdir()  # Ordner ohne status.json
    summary_missing = _trained(tmp_path, IDS[3])
    (summary_missing / "summary.json").unlink()  # done, aber ohne summary.json: noch nicht fertig geschrieben
    recorder = Recorder()
    assert _go(script, tmp_path, recorder, monkeypatch) == 1
    assert recorder.calls == []
    assert f"bewertet 0 von {len(IDS)}" in capsys.readouterr().out


def test_a_done_run_is_evaluated_and_a_valid_stored_evaluation_is_not_recomputed(tmp_path, script, monkeypatch):
    fresh, stored = _trained(tmp_path, IDS[0]), _trained(tmp_path, IDS[1])
    _real_evaluation(stored)
    mtime = (stored / "eval_episodes.csv").stat().st_mtime_ns
    recorder = Recorder(real=True)
    _go(script, tmp_path, recorder, monkeypatch)
    assert recorder.calls == [fresh.name]
    assert find_stored_evaluation(fresh, N_EPISODES, SEED_BASE) is not None
    assert (stored / "eval_episodes.csv").stat().st_mtime_ns == mtime


def test_a_stored_evaluation_with_other_parameters_is_computed_again(tmp_path, script, monkeypatch):
    run = _trained(tmp_path, IDS[0])
    _real_evaluation(run)
    recorder = Recorder(real=True)
    _go(script, tmp_path, recorder, monkeypatch, seed_base=SEED_BASE + 1)
    assert recorder.calls == [run.name]


def test_a_failing_run_is_retried_until_max_attempts_then_abandoned_while_the_others_continue(tmp_path, script, monkeypatch, capsys):
    for run_id in IDS:
        _trained(tmp_path, run_id)
    recorder = Recorder(fail={IDS[1]}, real=True)
    code = _go(script, tmp_path, recorder, monkeypatch, once=False, max_attempts=3)
    assert recorder.calls.count(IDS[1]) == 3  # nicht öfter
    assert all(recorder.calls.count(run_id) == 1 for run_id in IDS if run_id != IDS[1])  # die anderen genau einmal
    assert code == 1  # ein aufgegebener Lauf -> unvollständig
    captured = capsys.readouterr()
    assert IDS[1] in captured.err and "absichtlicher Fehler" in captured.err  # Traceback auf stderr
    assert "aufgegeben" in captured.out and IDS[1] in captured.out


def test_attempts_are_counted_across_passes_and_an_abandoned_run_is_not_retried(tmp_path, script, monkeypatch):
    _trained(tmp_path, IDS[0])
    recorder = Recorder(fail={IDS[0]})
    monkeypatch.setattr(script, "evaluate_run_dir", recorder)
    attempts: dict = {}
    for _ in range(5):
        script.run_pass(expand_matrix(MATRIX), tmp_path, N_EPISODES, SEED_BASE, attempts, max_attempts=2)
    assert recorder.calls == [IDS[0]] * 2


def test_exit_code_zero_when_every_expected_run_is_evaluated(tmp_path, script, monkeypatch, capsys):
    for run_id in IDS:
        _trained(tmp_path, run_id)
    recorder = Recorder(real=True)
    assert _go(script, tmp_path, recorder, monkeypatch) == 0
    assert sorted(recorder.calls) == sorted(IDS)
    assert f"bewertet {len(IDS)} von {len(IDS)}" in capsys.readouterr().out
    assert _go(script, tmp_path, Recorder(), monkeypatch) == 0  # zweiter Durchgang: nichts mehr zu tun


def test_exit_code_one_with_a_training_failed_run_and_the_loop_does_not_wait_for_it(tmp_path, script, monkeypatch):
    for run_id in IDS[:-1]:
        _trained(tmp_path, run_id)
    _trained(tmp_path, IDS[-1], "failed")
    recorder = Recorder(real=True)
    sleeps = []
    monkeypatch.setattr(script, "evaluate_run_dir", recorder)
    monkeypatch.setattr(script.time, "sleep", sleeps.append)
    code = script.evaluate_pending(expand_matrix(MATRIX), tmp_path, N_EPISODES, SEED_BASE, interval=5.0, once=False,
                                   max_attempts=2)
    assert code == 1 and sleeps == [] and IDS[-1] not in recorder.calls  # alles andere ist fertig, kein Warten auf den Fehlschlag


def test_once_stops_after_one_pass_with_open_runs(tmp_path, script, monkeypatch):
    _trained(tmp_path, IDS[0])
    _trained(tmp_path, IDS[1], "running")
    sleeps = []
    monkeypatch.setattr(script, "evaluate_run_dir", Recorder(real=True))
    monkeypatch.setattr(script.time, "sleep", sleeps.append)
    code = script.evaluate_pending(expand_matrix(MATRIX), tmp_path, N_EPISODES, SEED_BASE, interval=5.0, once=True,
                                   max_attempts=2)
    assert code == 1 and sleeps == []


def test_the_loop_waits_for_running_runs_and_ends_when_they_are_evaluated(tmp_path, script, monkeypatch):
    for run_id in IDS:
        _trained(tmp_path, run_id, "running")
    sleeps = []

    def finish_one_run(seconds):  # während des Wartens wird je Pause ein weiterer Lauf fertig
        sleeps.append(seconds)
        _status(tmp_path / IDS[len(sleeps) - 1], "done")

    monkeypatch.setattr(script, "evaluate_run_dir", Recorder(real=True))
    monkeypatch.setattr(script.time, "sleep", finish_one_run)
    code = script.evaluate_pending(expand_matrix(MATRIX), tmp_path, N_EPISODES, SEED_BASE, interval=0.01, once=False,
                                   max_attempts=2)
    assert code == 0 and sleeps == [0.01] * len(IDS)


def test_one_failing_evaluation_never_stops_the_loop(tmp_path, script, monkeypatch):
    for run_id in IDS:
        _trained(tmp_path, run_id)
    recorder = Recorder(fail={IDS[0], IDS[1]}, real=True)
    _go(script, tmp_path, recorder, monkeypatch, once=False)
    assert all(find_stored_evaluation(tmp_path / run_id, N_EPISODES, SEED_BASE) is not None for run_id in IDS[2:])


def test_a_corrupt_status_file_counts_as_not_done(tmp_path, script, monkeypatch):
    run = _trained(tmp_path, IDS[0])
    (run / "status.json").write_text("{kaputt", encoding="utf-8")
    recorder = Recorder()
    assert _go(script, tmp_path, recorder, monkeypatch) == 1
    assert recorder.calls == []


def test_a_missing_runs_directory_is_waiting_not_an_error(tmp_path, script, monkeypatch):
    recorder = Recorder()
    assert _go(script, tmp_path / "gibt-es-nicht", recorder, monkeypatch) == 1
    assert recorder.calls == []


# ---------- Kommandozeile ----------

def _cli(tmp_path, *extra, matrix=MATRIX, runs=None):
    config = tmp_path / "matrix.yaml"
    if matrix is not None:
        config.write_text(yaml.safe_dump(matrix), encoding="utf-8")
    else:
        config.unlink(missing_ok=True)
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-dir", str(runs or tmp_path / "runs"), "--config", str(config),
         "--n-episodes", str(N_EPISODES), "--seed-base", str(SEED_BASE), "--once", *extra],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})


def test_cli_exit_code_one_with_nothing_trained_and_lines_carry_a_timestamp(tmp_path):
    (tmp_path / "runs").mkdir()
    process = _cli(tmp_path)
    assert process.returncode == 1, process.stderr
    assert f"bewertet 0 von {len(IDS)}" in process.stdout
    assert process.stdout.startswith("[20")  # [2026-10-12 06:30:00] ...


def test_cli_aborts_with_two_on_unreadable_arguments_or_matrix(tmp_path):
    assert subprocess.run([sys.executable, str(SCRIPT)], capture_output=True).returncode == 2  # --runs-dir fehlt
    assert _cli(tmp_path, "--max-attempts", "viele").returncode == 2
    assert _cli(tmp_path, matrix=None).returncode == 2  # Matrix-Datei fehlt
    (tmp_path / "matrix.yaml").write_text("systems: [a\n", encoding="utf-8")
    broken = subprocess.run([sys.executable, str(SCRIPT), "--runs-dir", str(tmp_path), "--config", str(tmp_path / "matrix.yaml"),
                             "--once"], capture_output=True, text=True, encoding="utf-8")
    assert broken.returncode == 2 and "Traceback" in broken.stderr
    assert _cli(tmp_path, matrix={"systems": ["a"], "cells": [], "seeds": [0], "order": "quer"}).returncode == 2


def test_cli_runs_torch_with_one_thread(monkeypatch, script):
    monkeypatch.setattr(script, "evaluate_pending", lambda *args, **kwargs: 0)
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    monkeypatch.setattr(sys, "argv", ["evaluate_pending.py", "--runs-dir", "x", "--once"])
    try:
        with pytest.raises(SystemExit) as stop:
            script.main()
        assert stop.value.code == 0 and torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)
