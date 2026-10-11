"""Gemeinsame Hilfen der Trainingsskripte (flach und hierarchisch)."""
import json
from pathlib import Path

from chrl.omni.runner import validate_summary

_RESULT_FILES = (
    "progress.csv", "summary.json", "summary.invalid.json", "run_info.json", "agent_config.json", "hiro_config.json",
    "model.pt",
    # Bewertung (chrl.eval.run): sie gehört zum Modell des alten Versuchs und darf nach einem Neustart nicht stehen bleiben
    "eval_episodes.csv", "eval_decisions.csv", "eval_summary.json",
)


def clean_previous_attempt(run_dir: Path) -> None:
    """Ein nach Neustart wiederholter Lauf beginnt von vorn: Ergebnisdateien des Versuchs entfernen.

    Dateien des Launchers (`status.json`, `stdout.log`) bleiben stehen.
    """
    for name in _RESULT_FILES:
        (run_dir / name).unlink(missing_ok=True)


def write_summary(run_dir: Path, summary: dict, expected_steps: int) -> None:
    """`summary.json` schreiben, wenn die Zusammenfassung gültig ist, sonst nur `summary.invalid.json` und beenden.

    Der Lauf gilt dann als fehlgeschlagen (Exit-Code ungleich 0): Ein ungültiges Ergebnis soll nie wie ein
    gültiges aussehen.
    """
    problems = validate_summary(summary, expected_steps)
    if problems:
        (run_dir / "summary.invalid.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        raise SystemExit("Ungültige Zusammenfassung, Lauf gilt als fehlgeschlagen: " + "; ".join(problems))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
