"""Fertige Läufe bewerten: deterministische Episoden mit dem gespeicherten Modell, Ergebnis als eval_*-Dateien im Laufordner.

Schreibt `eval_episodes.csv`, `eval_decisions.csv` und `eval_summary.json`. Eine vorhandene Bewertung mit gleicher
Episodenzahl, gleichem Seed und gleichem Modell wird übersprungen (`--force` rechnet trotzdem neu). Umgebung, Budget und
Episodenlänge kommen aus der `summary.json` des Laufs.

Exit-Code 0: alle Läufe bewertet oder übersprungen. 2: Abbruch bei mindestens einem Lauf (die anderen werden trotzdem bewertet).
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import sys
import time
import traceback
from pathlib import Path

from chrl.eval.run import evaluate_run_dir, find_stored_evaluation


def evaluate_all(args: argparse.Namespace) -> list[Path]:
    """Alle Läufe bewerten; ein Fehler bricht die übrigen nicht ab. Gibt die fehlgeschlagenen Laufordner zurück."""
    failed = []
    for run_dir in args.run_dir:
        try:
            skipped = not args.force and find_stored_evaluation(run_dir, args.n_episodes, args.seed_base) is not None
            start = time.perf_counter()
            summary = evaluate_run_dir(run_dir, args.n_episodes, args.seed_base, force=args.force)
            seconds = time.perf_counter() - start
        except Exception:
            print(f"FEHLER bei {run_dir}:", file=sys.stderr)
            traceback.print_exc()
            failed.append(run_dir)
            continue
        state = "übersprungen (Bewertung vorhanden)" if skipped else f"bewertet in {seconds:.1f} s"
        print(f"{run_dir}: {state}; k={summary['k']}, use_budget={summary['use_budget']}, "
              f"Return {summary['mean_return']:.2f}, Kosten {summary['mean_cost']:.2f}, "
              f"Erfüllungsrate {summary['satisfaction_rate']:.2f} ({summary['n_episodes']} Episoden)")
    return failed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, action="append", required=True, help="Laufordner mit model.pt und summary.json (mehrfach möglich)")
    p.add_argument("--n-episodes", type=int, default=100)
    p.add_argument("--seed-base", type=int, default=1_000_000, help="Episode i startet mit dem Reset-Seed seed_base + i")
    p.add_argument("--force", action="store_true", help="auch dann neu rechnen, wenn eine passende Bewertung vorhanden ist")
    args = p.parse_args()
    try:
        failed = evaluate_all(args)
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    if failed:
        print("Nicht bewertet: " + ", ".join(str(run_dir) for run_dir in failed), file=sys.stderr)
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
