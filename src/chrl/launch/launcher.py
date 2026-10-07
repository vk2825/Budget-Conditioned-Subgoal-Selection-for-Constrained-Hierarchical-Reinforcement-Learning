"""Parallele Läufe starten, Status in Dateien führen, fertige Läufe überspringen."""
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from chrl.launch.matrix import RunSpec

_CHILD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
}


def _write_status(run_dir: Path, **fields) -> None:
    status = {"state": None, "started_at": None, "finished_at": None, "exit_code": None, **fields}
    tmp = run_dir / "status.json.tmp"
    tmp.write_text(json.dumps(status), encoding="utf-8")
    os.replace(tmp, run_dir / "status.json")


def _read_state(run_dir: Path) -> str | None:
    try:
        return json.loads((run_dir / "status.json").read_text(encoding="utf-8")).get("state")
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def run_all(
    runs: list[RunSpec],
    command_for: Callable[[RunSpec, Path], list[str]],
    runs_dir: Path,
    max_parallel: int = 6,
    poll_s: float = 0.2,
) -> dict[str, str]:
    """Alle Läufe starten. Ergebnis: run_id -> done | failed | skipped.

    Läufe mit Status `done` werden übersprungen. Alles andere (auch ein nach einem Neustart
    als `running` hängengebliebener Lauf) wird neu gestartet.
    """
    runs_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    pending: list[RunSpec] = []
    for spec in runs:
        if _read_state(runs_dir / spec.run_id) == "done":
            results[spec.run_id] = "skipped"
        else:
            pending.append(spec)

    env = {**os.environ, **_CHILD_ENV}
    active: dict[str, tuple[subprocess.Popen, Path, float, object]] = {}
    try:
        while pending or active:
            while pending and len(active) < max_parallel:
                spec = pending.pop(0)
                run_dir = runs_dir / spec.run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                started = time.time()
                _write_status(run_dir, state="running", started_at=started)
                log = open(run_dir / "stdout.log", "wb")
                proc = subprocess.Popen(
                    command_for(spec, run_dir), stdout=log, stderr=subprocess.STDOUT, env=env
                )
                active[spec.run_id] = (proc, run_dir, started, log)
            time.sleep(poll_s)
            for run_id in list(active):
                proc, run_dir, started, log = active[run_id]
                code = proc.poll()
                if code is None:
                    continue
                log.close()
                state = "done" if code == 0 else "failed"
                _write_status(
                    run_dir, state=state, started_at=started, finished_at=time.time(), exit_code=code
                )
                results[run_id] = state
                del active[run_id]
    finally:
        for proc, _, _, log in active.values():
            proc.terminate()
            log.close()
    return results
