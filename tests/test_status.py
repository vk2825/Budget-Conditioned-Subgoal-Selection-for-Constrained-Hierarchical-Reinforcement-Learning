import json

from chrl.launch.status import summarize


def _write(runs_dir, run_id, state, started=0.0, finished=None):
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    status = {"state": state, "started_at": started, "finished_at": finished, "exit_code": None}
    (run_dir / "status.json").write_text(json.dumps(status), encoding="utf-8")


def test_counts(tmp_path):
    _write(tmp_path, "a", "done", 0.0, 100.0)
    _write(tmp_path, "b", "running", 5.0)
    _write(tmp_path, "c", "failed", 0.0, 3.0)
    s = summarize(tmp_path, total=6)
    assert (s["done"], s["running"], s["failed"], s["pending"]) == (1, 1, 1, 3)


def test_eta_from_done_runs(tmp_path):
    _write(tmp_path, "a", "done", 0.0, 100.0)
    _write(tmp_path, "b", "done", 0.0, 100.0)
    _write(tmp_path, "c", "running", 0.0)
    _write(tmp_path, "d", "running", 0.0)
    assert summarize(tmp_path, total=8)["eta_s"] == 200.0


def test_eta_none_without_done(tmp_path):
    _write(tmp_path, "a", "running", 0.0)
    assert summarize(tmp_path, total=4)["eta_s"] is None



def test_progress_csv_counts_as_a_sign_of_life(tmp_path):
    import os
    import time

    from chrl.launch.status import summarize

    old = time.time() - 3 * 3600
    for name, progress_fresh in (("hanging", False), ("healthy", True)):
        run = tmp_path / name
        run.mkdir()
        (run / "status.json").write_text(json.dumps({"state": "running", "started_at": old}), encoding="utf-8")
        (run / "stdout.log").write_text("=== Versuch 1 ===\n", encoding="utf-8")
        (run / "progress.csv").write_text("Train/Epoch\n0\n", encoding="utf-8")
        os.utime(run / "stdout.log", (old, old))
        os.utime(run / "progress.csv", (time.time(), time.time()) if progress_fresh else (old, old))
    assert summarize(tmp_path, total=2)["stale"] == ["hanging"]
