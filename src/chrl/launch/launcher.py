"""Parallele Läufe starten, Status in Dateien führen, fertige Läufe überspringen."""
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import psutil

from chrl.launch.matrix import RunSpec

_CHILD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
}


def _write_status(run_dir: Path, **fields) -> None:
    """Status atomar schreiben. Ein Lesezugriff darf den Sweep nie beenden: bei PermissionError
    (Windows, Datei gerade geöffnet) wiederholen, danach nur warnen."""
    status = {"state": None, "started_at": None, "finished_at": None, "exit_code": None, **fields}
    tmp = run_dir / "status.json.tmp"
    try:
        tmp.write_text(json.dumps(status), encoding="utf-8")
        for _ in range(20):
            try:
                os.replace(tmp, run_dir / "status.json")
                return
            except PermissionError:
                time.sleep(0.05)
        raise PermissionError(f"status.json von {run_dir.name} blieb gesperrt")
    except OSError as error:
        print(f"WARNUNG: status.json für {run_dir.name} nicht geschrieben: {error!r}", file=sys.stderr)


def _read_status(run_dir: Path) -> dict:
    try:
        data = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):  # fehlt, gesperrt, kein gültiges JSON oder UTF-8
        return {}
    return data if isinstance(data, dict) else {}


@contextmanager
def launcher_lock(runs_dir: Path):
    """Verhindert zwei gleichzeitige Launcher auf demselben Verzeichnis. Das Betriebssystem gibt die
    Sperre frei, sobald der Prozess endet, es bleiben also keine veralteten Sperren zurück."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    handle = open(runs_dir / "launcher.lock", "a+b")
    try:
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Ein anderer Launcher nutzt dieses Verzeichnis bereits.") from error
        yield
    finally:
        handle.close()


def _kill_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
        victims = parent.children(recursive=True) + [parent]
    except psutil.Error:
        return
    for process in victims:
        try:
            process.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(victims, timeout=5)


def _kill_orphan(status: dict) -> None:
    """Prozess eines früheren, hängengebliebenen Versuchs beenden, aber nur wenn es nachweislich
    derselbe Prozess ist (PID und Startzeit stimmen). Nach einem Neustart kann die PID neu vergeben sein."""
    pid, created = status.get("pid"), status.get("pid_create_time")
    if status.get("state") != "running" or pid is None or created is None:
        return
    try:
        if abs(psutil.Process(pid).create_time() - created) > 2.0:
            return
    except psutil.Error:
        return
    _kill_tree(pid)


def _create_time(pid: int) -> float | None:
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def run_all(
    runs: list[RunSpec],
    command_for: Callable[[RunSpec, Path], list[str]],
    runs_dir: Path,
    max_parallel: int = 6,
    poll_s: float = 0.2,
    fingerprint: Callable[[RunSpec], str] | None = None,
) -> dict[str, str]:
    """Alle Läufe starten. Ergebnis: run_id -> done | failed | skipped.

    Ein Lauf mit Status `done` wird nur übersprungen, wenn (falls `fingerprint` übergeben wurde) auch
    der gespeicherte Fingerprint passt. Alles andere, auch ein nach einem Neustart als `running`
    hängengebliebener Lauf, wird neu gestartet. Pro Verzeichnis läuft höchstens ein Launcher.
    """
    if max_parallel < 1:
        raise ValueError("max_parallel muss mindestens 1 sein.")
    runs_dir.mkdir(parents=True, exist_ok=True)
    with launcher_lock(runs_dir):
        return _run_locked(runs, command_for, runs_dir, max_parallel, poll_s, fingerprint)


def _run_locked(runs, command_for, runs_dir, max_parallel, poll_s, fingerprint) -> dict[str, str]:
    results: dict[str, str] = {}
    pending: list[tuple[RunSpec, str | None]] = []
    for spec in runs:
        wanted = fingerprint(spec) if fingerprint else None
        status = _read_status(runs_dir / spec.run_id)
        if status.get("state") == "done" and (wanted is None or status.get("fingerprint") == wanted):
            results[spec.run_id] = "skipped"
        else:
            pending.append((spec, wanted))

    env = {**os.environ, **_CHILD_ENV}
    active: dict[str, dict] = {}
    try:
        while pending or active:
            while pending and len(active) < max_parallel:
                spec, wanted = pending.pop(0)
                run_dir = runs_dir / spec.run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                previous = _read_status(run_dir)
                _kill_orphan(previous)
                attempts = int(previous.get("attempts") or 0) + 1
                started = time.time()
                log = None
                try:
                    log = open(run_dir / "stdout.log", "ab")
                    header = f"\n=== Versuch {attempts}, Start {datetime.now().isoformat(timespec='seconds')} ===\n"
                    log.write(header.encode("utf-8"))
                    log.flush()
                    proc = subprocess.Popen(
                        command_for(spec, run_dir), stdout=log, stderr=subprocess.STDOUT, env=env
                    )
                except Exception as error:  # ein kaputter Start darf die anderen Läufe nicht stoppen
                    if log is not None:
                        log.close()
                    _write_status(
                        run_dir, state="failed", started_at=started, finished_at=time.time(),
                        attempts=attempts, fingerprint=wanted, error=repr(error),
                    )
                    results[spec.run_id] = "failed"
                    continue
                base = {
                    "started_at": started, "attempts": attempts, "fingerprint": wanted,
                    "pid": proc.pid, "pid_create_time": _create_time(proc.pid),
                }
                _write_status(run_dir, state="running", **base)
                active[spec.run_id] = {"proc": proc, "run_dir": run_dir, "log": log, "base": base}
            time.sleep(poll_s)
            for run_id in list(active):
                entry = active[run_id]
                code = entry["proc"].poll()
                if code is None:
                    continue
                entry["log"].close()
                state = "done" if code == 0 else "failed"
                _write_status(
                    entry["run_dir"], state=state, finished_at=time.time(), exit_code=code, **entry["base"]
                )
                results[run_id] = state
                del active[run_id]
    finally:
        for entry in active.values():
            _kill_tree(entry["proc"].pid)
            try:
                entry["proc"].wait(timeout=5)
            except subprocess.TimeoutExpired:
                entry["proc"].kill()
            entry["log"].close()
            _write_status(entry["run_dir"], state="interrupted", finished_at=time.time(), **entry["base"])
    return results
