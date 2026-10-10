"""Fortschritt eines Sweeps aus den Statusdateien der Läufe zusammenfassen."""
import json
import time
from pathlib import Path


def summarize(runs_dir: Path, total: int, stale_after_s: float = 1800.0) -> dict:
    """Zählt Läufe nach Zustand. `eta_s` = mittlere Dauer fertiger Läufe x offene Läufe / laufende Läufe.

    `stale` nennt Läufe im Zustand `running`, deren `stdout.log` und `progress.csv` seit mehr als `stale_after_s`
    Sekunden nicht mehr beschrieben wurden (möglicherweise hängend). OmniSafe schreibt pro Epoche eine Ausgabe, die
    eigenen Skripte schreiben nur `progress.csv` (je Epoche) und erst am Ende eine Zeile in `stdout.log`.
    """
    counts = {"done": 0, "running": 0, "failed": 0}
    durations = []
    stale = []
    for status_path in Path(runs_dir).glob("*/status.json"):
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(status, dict):
            continue
        state = status.get("state")
        if state in counts:
            counts[state] += 1
        if state == "running":
            mtimes = []
            for name in ("stdout.log", "progress.csv"):  # eigene Skripte melden sich nur über progress.csv
                try:
                    mtimes.append((status_path.parent / name).stat().st_mtime)
                except OSError:
                    continue
            last_output = max(mtimes) if mtimes else status.get("started_at") or 0.0
            if time.time() - last_output > stale_after_s:
                stale.append(status_path.parent.name)
        if state == "done" and status.get("finished_at") and status.get("started_at") is not None:
            durations.append(status["finished_at"] - status["started_at"])
    pending = max(0, total - sum(counts.values()))
    eta = None
    if durations:
        eta = (sum(durations) / len(durations)) * pending / max(counts["running"], 1)
    return {**counts, "pending": pending, "eta_s": eta, "stale": sorted(stale)}
