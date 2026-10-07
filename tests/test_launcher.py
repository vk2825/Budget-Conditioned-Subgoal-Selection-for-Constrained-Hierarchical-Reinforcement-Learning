import json
import sys

from chrl.launch.launcher import run_all
from chrl.launch.matrix import RunSpec


def _specs(n):
    return [RunSpec(f"run{i}", "x", 25.0, 1000, i) for i in range(n)]


def _cmd(code):
    def command_for(spec, run_dir):
        return [sys.executable, "-c", code, spec.run_id, str(run_dir)]

    return command_for


def _status(runs_dir, run_id):
    return json.loads((runs_dir / run_id / "status.json").read_text(encoding="utf-8"))


def test_all_done_and_second_call_skips(tmp_path):
    runs = _specs(4)
    first = run_all(runs, _cmd("print('ok')"), tmp_path, max_parallel=2, poll_s=0.05)
    assert set(first.values()) == {"done"}
    second = run_all(runs, _cmd("print('ok')"), tmp_path, max_parallel=2, poll_s=0.05)
    assert set(second.values()) == {"skipped"}


def test_never_exceeds_max_parallel(tmp_path):
    code = (
        "import sys, time, pathlib\n"
        "p = pathlib.Path(sys.argv[2]); p.mkdir(parents=True, exist_ok=True)\n"
        "start = time.time(); time.sleep(0.4); end = time.time()\n"
        "(p / 'span.txt').write_text(f'{start} {end}')\n"
    )
    runs = _specs(6)
    run_all(runs, _cmd(code), tmp_path, max_parallel=2, poll_s=0.05)
    spans = []
    for r in runs:
        start, end = (tmp_path / r.run_id / "span.txt").read_text().split()
        spans.append((float(start), float(end)))
    events = sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans])
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    assert peak <= 2


def test_failure_marks_failed_and_others_continue(tmp_path):
    code = "import sys; sys.exit(3 if sys.argv[1] == 'run1' else 0)"
    result = run_all(_specs(3), _cmd(code), tmp_path, max_parallel=2, poll_s=0.05)
    assert result["run1"] == "failed"
    assert result["run0"] == "done" and result["run2"] == "done"
    assert _status(tmp_path, "run1")["exit_code"] == 3


def test_utf8_output_survives(tmp_path):
    run_all(_specs(1), _cmd("print('Größe ü')"), tmp_path, max_parallel=1, poll_s=0.05)
    assert "Größe ü" in (tmp_path / "run0" / "stdout.log").read_text(encoding="utf-8")


def test_stale_running_is_restarted(tmp_path):
    (tmp_path / "run0").mkdir()
    stale = {"state": "running", "started_at": 1.0, "finished_at": None, "exit_code": None}
    (tmp_path / "run0" / "status.json").write_text(json.dumps(stale), encoding="utf-8")
    result = run_all(_specs(1), _cmd("print('ok')"), tmp_path, max_parallel=1, poll_s=0.05)
    assert result["run0"] == "done"
    assert _status(tmp_path, "run0")["state"] == "done"
