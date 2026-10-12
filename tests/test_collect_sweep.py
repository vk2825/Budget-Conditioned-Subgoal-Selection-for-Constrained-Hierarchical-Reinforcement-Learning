import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

import chrl.eval.run as eval_run
from chrl.launch.matrix import expand_matrix
from test_eval_run import BUDGET, EPISODE_LEN, FakeEnv, _hazards, _write_run

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "collect_sweep.py"
N_EPISODES, SEED_BASE = 3, 7
MATRIX = {"systems": ["hiro_baseline", "chrl"], "cells": [{"budget": BUDGET, "episode_len": EPISODE_LEN}], "seeds": [0]}
IDS = [spec.run_id for spec in expand_matrix(MATRIX)]
FILES = ["summary.json", "progress.csv", "run_info.json", "agent_config.json", "hiro_config.json", "eval_episodes.csv",
         "eval_decisions.csv", "eval_summary.json"]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("collect_sweep_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # ohne __main__: main() läuft nicht
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluated(runs_dir: Path, run_id: str, state: str = "done", evaluate: bool = True, finished_at: float = 2.0) -> Path:
    """Fertiger, bewerteter Lauf mit allen Dateien, die der Sammler kopiert (Status `state`)."""
    run = _write_run(runs_dir / run_id, use_budget=run_id.startswith("chrl"))
    (run / "status.json").write_text(json.dumps({"state": state, "started_at": 1.0, "finished_at": finished_at, "exit_code": 0}),
                                     encoding="utf-8")
    (run / "progress.csv").write_text("epoch,return\n1,0.5\n", encoding="utf-8")
    (run / "run_info.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    if evaluate:
        eval_run.evaluate_run_dir(run, N_EPISODES, SEED_BASE, env=FakeEnv(), hazards_fn=_hazards)
    return run


def _collect(script, runs_dir, out_dir, **kwargs):
    options = {"n_episodes": N_EPISODES, "seed_base": SEED_BASE, "with_model": False, "interval": 0.0, "once": True,
               "max_attempts": 3}
    return script.collect_sweep(expand_matrix(MATRIX), runs_dir, out_dir, **{**options, **kwargs})


def test_a_complete_run_is_copied_with_equal_bytes_and_exactly_the_listed_files(tmp_path, script, capsys):
    run = _evaluated(tmp_path / "runs", IDS[0])
    assert _collect(script, tmp_path / "runs", tmp_path / "out") == 1  # der zweite Lauf fehlt noch
    target = tmp_path / "out" / IDS[0]
    assert sorted(path.name for path in target.iterdir()) == sorted(FILES)
    for name in FILES:
        assert (target / name).read_bytes() == (run / name).read_bytes()
    assert not (tmp_path / "out" / IDS[1]).exists()
    out = capsys.readouterr().out
    assert IDS[0] in out and "kopiert 1" in out and "aktuell 0" in out and "fehlend 1" in out


def test_the_exit_code_is_zero_when_every_expected_run_is_in_the_target(tmp_path, script):
    for run_id in IDS:
        _evaluated(tmp_path / "runs", run_id)
    assert _collect(script, tmp_path / "runs", tmp_path / "out") == 0
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == sorted(IDS)


def test_a_second_pass_copies_nothing(tmp_path, script):
    for run_id in IDS:
        _evaluated(tmp_path / "runs", run_id)
    _collect(script, tmp_path / "runs", tmp_path / "out")
    stamps = {path: path.stat().st_mtime_ns for path in (tmp_path / "out").rglob("*") if path.is_file()}
    assert _collect(script, tmp_path / "runs", tmp_path / "out") == 0
    assert {path: path.stat().st_mtime_ns for path in (tmp_path / "out").rglob("*") if path.is_file()} == stamps


def test_the_second_pass_reports_the_runs_as_up_to_date(tmp_path, script, capsys):
    for run_id in IDS:
        _evaluated(tmp_path / "runs", run_id)
    _collect(script, tmp_path / "runs", tmp_path / "out")
    capsys.readouterr()
    _collect(script, tmp_path / "runs", tmp_path / "out")
    assert f"kopiert 0, aktuell {len(IDS)}, fehlend 0" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["run_info.json", "progress.csv"])  # beide gehen nicht in die Gültigkeit der Bewertung ein
def test_a_changed_source_file_is_copied_again_and_only_that_one(tmp_path, script, name):
    run = _evaluated(tmp_path / "runs", IDS[0])
    _collect(script, tmp_path / "runs", tmp_path / "out")
    target = tmp_path / "out" / IDS[0]
    stamps = {file: (target / file).stat().st_mtime_ns for file in FILES}
    same_size = (run / name).read_bytes()[:-1] + b"X"  # gleiche Größe, anderer Inhalt: nur der SHA-256 unterscheidet
    (run / name).write_bytes(same_size)
    _collect(script, tmp_path / "runs", tmp_path / "out")
    assert (target / name).read_bytes() == same_size
    assert [file for file in FILES if (target / file).stat().st_mtime_ns != stamps[file]] == [name]


def test_a_longer_source_file_is_copied_again(tmp_path, script):
    run = _evaluated(tmp_path / "runs", IDS[0])
    _collect(script, tmp_path / "runs", tmp_path / "out")
    with open(run / "progress.csv", "ab") as handle:
        handle.write(b"2,0.7\n")
    _collect(script, tmp_path / "runs", tmp_path / "out")
    assert (tmp_path / "out" / IDS[0] / "progress.csv").read_bytes() == (run / "progress.csv").read_bytes()


def test_no_temporary_files_are_left_behind(tmp_path, script):
    for run_id in IDS:
        _evaluated(tmp_path / "runs", run_id)
    _collect(script, tmp_path / "runs", tmp_path / "out", with_model=True)
    names = [path.name for path in (tmp_path / "out").rglob("*") if path.is_file()]
    assert len(names) == len(IDS) * (len(FILES) + 1)
    assert not [name for name in names if name.endswith((".tmp", ".part")) or "tmp" in name]


def test_a_failure_while_writing_leaves_no_half_file_and_no_target_file(tmp_path, script, monkeypatch):
    _evaluated(tmp_path / "runs", IDS[0])

    def broken_replace(source, target):
        raise PermissionError("Ziel gesperrt")

    monkeypatch.setattr(script.os, "replace", broken_replace)
    assert _collect(script, tmp_path / "runs", tmp_path / "out", max_attempts=1) == 1
    assert [path for path in (tmp_path / "out").rglob("*") if path.is_file()] == []


def test_a_half_written_temp_file_of_an_earlier_crash_is_overwritten_not_taken_for_a_copy(tmp_path, script):
    run = _evaluated(tmp_path / "runs", IDS[0])
    target = tmp_path / "out" / IDS[0]
    target.mkdir(parents=True)
    for leftover in target.iterdir():
        leftover.unlink()
    for name in FILES:  # Reste eines früheren, abgestürzten Kopierens
        (target / f"{name}.part").write_bytes(b"halb")
    _collect(script, tmp_path / "runs", tmp_path / "out")
    for name in FILES:
        assert (target / name).read_bytes() == (run / name).read_bytes()


def test_unevaluated_and_not_done_runs_are_not_copied(tmp_path, script, capsys):
    _evaluated(tmp_path / "runs", IDS[0], evaluate=False)  # fertig, aber nicht bewertet
    _evaluated(tmp_path / "runs", IDS[1], state="running")  # bewertet (Altlast), aber der Lauf läuft laut Status
    assert _collect(script, tmp_path / "runs", tmp_path / "out") == 1
    assert not (tmp_path / "out" / IDS[0]).exists() and not (tmp_path / "out" / IDS[1]).exists()
    assert "kopiert 0, aktuell 0, fehlend 2" in capsys.readouterr().out


def test_a_stale_evaluation_is_not_copied(tmp_path, script):
    run = _evaluated(tmp_path / "runs", IDS[0])
    _write_run(run, use_budget=False, seed=5)  # neu trainiert: anderes model.pt, die alte Bewertung liegt noch daneben
    assert _collect(script, tmp_path / "runs", tmp_path / "out") == 1
    assert not (tmp_path / "out" / IDS[0]).exists()


def test_a_missing_required_file_is_an_error_for_that_run_only(tmp_path, script, capsys):
    broken = _evaluated(tmp_path / "runs", IDS[0])
    good = _evaluated(tmp_path / "runs", IDS[1])
    (broken / "run_info.json").unlink()
    assert _collect(script, tmp_path / "runs", tmp_path / "out") == 1
    assert (tmp_path / "out" / IDS[1] / "eval_summary.json").read_bytes() == (good / "eval_summary.json").read_bytes()
    assert not (tmp_path / "out" / IDS[0]).exists() or not (tmp_path / "out" / IDS[0] / "eval_summary.json").exists()
    captured = capsys.readouterr()
    assert IDS[0] in captured.err and "run_info.json" in captured.err
    assert "kopiert 1, aktuell 0, fehlend 1" in captured.out


def test_the_model_is_copied_only_with_the_flag(tmp_path, script):
    run = _evaluated(tmp_path / "runs", IDS[0])
    _collect(script, tmp_path / "runs", tmp_path / "plain")
    assert not (tmp_path / "plain" / IDS[0] / "model.pt").exists()
    _collect(script, tmp_path / "runs", tmp_path / "with", with_model=True)
    assert (tmp_path / "with" / IDS[0] / "model.pt").read_bytes() == (run / "model.pt").read_bytes()
    _collect(script, tmp_path / "runs", tmp_path / "plain", with_model=True)  # später nachgezogen
    assert _sha(tmp_path / "plain" / IDS[0] / "model.pt") == _sha(run / "model.pt")


def test_nothing_in_the_target_is_ever_deleted(tmp_path, script):
    _evaluated(tmp_path / "runs", IDS[0])
    stranger = tmp_path / "out" / "anderer_lauf" / "summary.json"
    stranger.parent.mkdir(parents=True)
    stranger.write_text("{}", encoding="utf-8")
    extra = tmp_path / "out" / IDS[0] / "notizen.txt"
    extra.parent.mkdir(parents=True)
    extra.write_text("bleibt", encoding="utf-8")
    _collect(script, tmp_path / "runs", tmp_path / "out", with_model=True)
    assert stranger.exists() and extra.read_text(encoding="utf-8") == "bleibt"


def test_the_loop_waits_until_the_runs_are_evaluated_and_ends_when_all_are_copied(tmp_path, script, monkeypatch):
    runs = tmp_path / "runs"
    for run_id in IDS:
        _evaluated(runs, run_id, evaluate=False)
    sleeps = []

    def evaluate_one(seconds):  # während der Pause wird ein Lauf bewertet
        sleeps.append(seconds)
        eval_run.evaluate_run_dir(runs / IDS[len(sleeps) - 1], N_EPISODES, SEED_BASE, env=FakeEnv(), hazards_fn=_hazards)

    monkeypatch.setattr(script.time, "sleep", evaluate_one)
    assert _collect(script, runs, tmp_path / "out", once=False, interval=0.01) == 0
    assert sleeps == [0.01] * len(IDS)


def test_the_loop_ends_with_one_when_the_remaining_runs_failed_in_training(tmp_path, script, monkeypatch):
    _evaluated(tmp_path / "runs", IDS[0])
    _evaluated(tmp_path / "runs", IDS[1], state="failed", evaluate=False)
    sleeps = []
    monkeypatch.setattr(script.time, "sleep", sleeps.append)
    assert _collect(script, tmp_path / "runs", tmp_path / "out", once=False, interval=5.0) == 1
    assert sleeps == []


def test_the_loop_gives_up_on_a_run_that_keeps_failing(tmp_path, script, monkeypatch):
    broken = _evaluated(tmp_path / "runs", IDS[0])
    (broken / "run_info.json").unlink()
    _evaluated(tmp_path / "runs", IDS[1])
    sleeps = []
    monkeypatch.setattr(script.time, "sleep", sleeps.append)
    assert _collect(script, tmp_path / "runs", tmp_path / "out", once=False, interval=1.0, max_attempts=3) == 1
    assert len(sleeps) == 2  # drei Durchgänge, dann aufgegeben


GRACE = 10_800.0


def test_a_recently_failed_run_keeps_the_loop_alive_and_is_copied_when_the_launcher_finishes_it(tmp_path, script, monkeypatch):
    _evaluated(tmp_path / "runs", IDS[0])
    last = _evaluated(tmp_path / "runs", IDS[1], state="failed", evaluate=False, finished_at=time.time() - 60)
    assert _collect(script, tmp_path / "runs", tmp_path / "out", failed_grace=GRACE) == 1  # --once: unvollständig
    sleeps = []

    def launcher_restarts_and_finishes(seconds):
        sleeps.append(seconds)
        (last / "status.json").write_text(json.dumps({"state": "done", "finished_at": time.time()}), encoding="utf-8")
        eval_run.evaluate_run_dir(last, N_EPISODES, SEED_BASE, env=FakeEnv(), hazards_fn=_hazards)

    monkeypatch.setattr(script.time, "sleep", launcher_restarts_and_finishes)
    assert _collect(script, tmp_path / "runs", tmp_path / "out", once=False, interval=1.0, failed_grace=GRACE) == 0
    assert len(sleeps) == 1 and (tmp_path / "out" / IDS[1] / "eval_summary.json").exists()


def test_a_failed_run_older_than_the_grace_period_is_terminal(tmp_path, script, monkeypatch):
    _evaluated(tmp_path / "runs", IDS[0])
    _evaluated(tmp_path / "runs", IDS[1], state="failed", evaluate=False, finished_at=time.time() - GRACE - 60)
    sleeps = []
    monkeypatch.setattr(script.time, "sleep", sleeps.append)
    assert _collect(script, tmp_path / "runs", tmp_path / "out", once=False, interval=1.0, failed_grace=GRACE) == 1
    assert sleeps == []


def test_each_pass_names_the_runs_it_is_still_waiting_for(tmp_path, script, capsys):
    _evaluated(tmp_path / "runs", IDS[0])
    _evaluated(tmp_path / "runs", IDS[1], state="running", evaluate=False)
    _collect(script, tmp_path / "runs", tmp_path / "out")
    out = capsys.readouterr().out
    assert "warte auf 1 Lauf" in out and IDS[1] in out and IDS[0] not in out.split("warte auf")[1]


def test_the_waiting_list_is_cut_after_ten_ids(tmp_path, script, capsys):
    matrix = {**MATRIX, "seeds": list(range(14))}
    script.collect_sweep(expand_matrix(matrix), tmp_path / "runs", tmp_path / "out", n_episodes=N_EPISODES, seed_base=SEED_BASE,
                         with_model=False, interval=0.0, once=True, max_attempts=3)
    out = capsys.readouterr().out
    assert "warte auf 28 Läufe" in out and "und 18 weitere" in out and out.count("hiro_baseline_B25_T10_s") == 10 and "chrl_B25" not in out  # genau die ersten zehn


def test_a_missing_runs_directory_is_warned_about_on_stderr_and_waited_for(tmp_path, script, capsys):
    assert _collect(script, tmp_path / "gibt-es-nicht", tmp_path / "out") == 1
    assert "gibt-es-nicht" in capsys.readouterr().err


def test_a_failing_cleanup_of_the_part_file_does_not_hide_the_original_error(tmp_path, script, monkeypatch, capsys):
    _evaluated(tmp_path / "runs", IDS[0])
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name.endswith(".part"):
            raise PermissionError("Aufräumen gesperrt")
        return real_unlink(self, *args, **kwargs)

    def broken_replace(source, target):
        raise PermissionError("Ziel gesperrt")

    monkeypatch.setattr(script.os, "replace", broken_replace)
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(Path, "unlink", unlink)
    assert _collect(script, tmp_path / "runs", tmp_path / "out", max_attempts=1) == 1
    err = capsys.readouterr().err
    assert "Ziel gesperrt" in err and "Aufräumen gesperrt" not in err


def test_defaults_and_the_failed_grace_option_reach_the_loop(monkeypatch, script):
    seen = {}

    def fake(*args, **kwargs):
        seen["values"] = dict(zip(("runs", "runs_dir", "out_dir", "n_episodes", "seed_base", "with_model", "interval",
                                   "once", "max_attempts", "failed_grace"), args)) | kwargs
        return 0

    monkeypatch.setattr(script, "collect_sweep", fake)
    for extra, grace in (((), 10_800.0), (("--failed-grace", "5"), 5.0)):
        monkeypatch.setattr(sys, "argv", ["collect_sweep.py", "--runs-dir", "x", "--out-dir", "y", "--once", *extra])
        with pytest.raises(SystemExit):
            script.main()
        assert seen["values"]["failed_grace"] == grace


def test_a_target_inside_the_runs_directory_is_refused(tmp_path, script):
    with pytest.raises(ValueError):
        script.collect_sweep(expand_matrix(MATRIX), tmp_path / "runs", tmp_path / "runs", n_episodes=N_EPISODES,
                             seed_base=SEED_BASE, with_model=False, interval=0.0, once=True, max_attempts=3)


# ---------- Kommandozeile ----------

def _cli(tmp_path, *extra, matrix=MATRIX):
    config = tmp_path / "matrix.yaml"
    if matrix is not None:
        config.write_text(yaml.safe_dump(matrix), encoding="utf-8")
    else:
        config.unlink(missing_ok=True)
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out"),
         "--config", str(config), "--n-episodes", str(N_EPISODES), "--seed-base", str(SEED_BASE), "--once", *extra],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})


def test_cli_copies_and_exits_zero_with_the_model_flag(tmp_path):
    for run_id in IDS:
        _evaluated(tmp_path / "runs", run_id)
    process = _cli(tmp_path, "--with-model")
    assert process.returncode == 0, process.stderr
    assert all((tmp_path / "out" / run_id / "model.pt").exists() for run_id in IDS)
    assert f"kopiert {len(IDS)}, aktuell 0, fehlend 0" in process.stdout


def test_cli_exit_one_when_incomplete_and_two_on_unreadable_arguments(tmp_path):
    (tmp_path / "runs").mkdir()
    assert _cli(tmp_path).returncode == 1
    assert subprocess.run([sys.executable, str(SCRIPT)], capture_output=True).returncode == 2  # Pflichtargumente fehlen
    assert _cli(tmp_path, "--interval", "bald").returncode == 2
    assert _cli(tmp_path, matrix=None).returncode == 2  # Matrix fehlt
    assert _cli(tmp_path, matrix={"systems": ["a"], "cells": [], "seeds": [0], "order": "quer"}).returncode == 2
