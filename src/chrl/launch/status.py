"""Fortschritt eines Sweeps aus den Statusdateien der Läufe zusammenfassen."""
import json
from pathlib import Path


def summarize(runs_dir: Path, total: int) -> dict:
    """Zählt Läufe nach Zustand. `eta_s` = mittlere Dauer fertiger Läufe x offene Läufe / laufende Läufe."""
    counts = {"done": 0, "running": 0, "failed": 0}
    durations = []
    for status_path in Path(runs_dir).glob("*/status.json"):
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        state = status.get("state")
        if state in counts:
            counts[state] += 1
        if state == "done" and status.get("finished_at") and status.get("started_at") is not None:
            durations.append(status["finished_at"] - status["started_at"])
    pending = max(0, total - sum(counts.values()))
    eta = None
    if durations:
        eta = (sum(durations) / len(durations)) * pending / max(counts["running"], 1)
    return {**counts, "pending": pending, "eta_s": eta}
