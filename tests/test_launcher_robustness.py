import json
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from chrl.launch import launcher as launcher_module
from chrl.launch.launcher import launcher_lock, run_all
from chrl.launch.matrix import RunSpec


def _specs(n):
    return [RunSpec(f"run{i}", "x", 25.0, 1000, i) for i in range(n)]


def _cmd(code):
    def command_for(spec, run_dir):
        return [sys.executable, "-c", code, spec.run_id, str(run_dir)]

    return command_for


def _status(runs_dir, run_id):
    return json.loads((runs_dir / run_id / "status.json").read_text(encoding="utf-8"))


def _write_stale(runs_dir, pid, create_time):
    (runs_dir / "run0").mkdir()
    stale = {
        "state": "running", "started_at": 1.0, "finished_at": None, "exit_code": None,
        "pid": pid, "pid_create_time": create_time,
    }
    (runs_dir / "run0" / "status.json").write_text(json.dumps(stale), encoding="utf-8")


def test_fingerprint_mismatch_reruns(tmp_path):
    runs = _specs(1)
    assert run_all(runs, _cmd("pass"), tmp_path, poll_s=0.05, fingerprint=lambda s: "a") == {"run0": "done"}
    assert run_all(runs, _cmd("pass"), tmp_path, poll_s=0.05, fingerprint=lambda s: "b") == {"run0": "done"}
    assert run_all(runs, _cmd("pass"), tmp_path, poll_s=0.05, fingerprint=lambda s: "b") == {"run0": "skipped"}


def test_attempts_counted_and_log_appended(tmp_path):
    runs = _specs(1)
    run_all(runs, _cmd("import sys; print('erster Versuch'); sys.exit(3)"), tmp_path, poll_s=0.05)
    run_all(runs, _cmd("print('zweiter Versuch')"), tmp_path, poll_s=0.05)
    log = (tmp_path / "run0" / "stdout.log").read_text(encoding="utf-8")
    assert "erster Versuch" in log and "zweiter Versuch" in log
    assert _status(tmp_path, "run0")["attempts"] == 2


def test_second_launcher_is_rejected(tmp_path):
    with launcher_lock(tmp_path):
        with pytest.raises(RuntimeError):
            with launcher_lock(tmp_path):
                pass
    with launcher_lock(tmp_path):  # nach der Freigabe wieder möglich
        pass


def test_interrupt_marks_interrupted_and_stops_children(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fake_sleep(_):
        calls["n"] += 1
        if calls["n"] >= 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(launcher_module, "time", SimpleNamespace(time=time.time, sleep=fake_sleep))
    with pytest.raises(KeyboardInterrupt):
        run_all(_specs(1), _cmd("import time; time.sleep(60)"), tmp_path, poll_s=0.05)
    status = _status(tmp_path, "run0")
    assert status["state"] == "interrupted"
    assert status["finished_at"] is not None
    time.sleep(0.5)
    assert not psutil.pid_exists(status["pid"])


def test_popen_failure_marks_failed_and_others_continue(tmp_path):
    def command_for(spec, run_dir):
        if spec.run_id == "run0":
            return ["dieses-programm-gibt-es-nicht-xyz"]
        return [sys.executable, "-c", "pass"]

    result = run_all(_specs(2), command_for, tmp_path, poll_s=0.05)
    assert result["run0"] == "failed" and result["run1"] == "done"
    assert _status(tmp_path, "run0")["error"]


def test_max_parallel_below_one_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_all(_specs(1), _cmd("pass"), tmp_path, max_parallel=0)


def test_orphan_with_matching_identity_is_killed(tmp_path):
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _write_stale(tmp_path, orphan.pid, psutil.Process(orphan.pid).create_time())
        run_all(_specs(1), _cmd("pass"), tmp_path, poll_s=0.05)
        assert orphan.wait(timeout=10) is not None
    finally:
        if orphan.poll() is None:
            orphan.kill()


def test_process_with_reused_pid_is_not_killed(tmp_path):
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        wrong_time = psutil.Process(stranger.pid).create_time() + 1000.0
        _write_stale(tmp_path, stranger.pid, wrong_time)
        run_all(_specs(1), _cmd("pass"), tmp_path, poll_s=0.05)
        assert stranger.poll() is None
    finally:
        stranger.kill()


def test_status_write_survives_permission_error(tmp_path, monkeypatch):
    real_replace = launcher_module.os.replace
    state = {"fails": 3}

    def flaky(src, dst):
        if state["fails"] > 0:
            state["fails"] -= 1
            raise PermissionError(5, "Zugriff verweigert")
        return real_replace(src, dst)

    monkeypatch.setattr(launcher_module.os, "replace", flaky)
    assert run_all(_specs(1), _cmd("pass"), tmp_path, poll_s=0.05) == {"run0": "done"}
