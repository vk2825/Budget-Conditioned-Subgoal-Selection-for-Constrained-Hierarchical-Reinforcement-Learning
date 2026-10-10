"""Kurztest am echten Simulator: Baseline und CHRL je wenige tausend Schritte, beide parallel.

Prüft, dass beide Läufe durchlaufen, `summary.json` endlich und vollständig ist, die Hierarchie-Spalten da sind und
nennt die Schritte pro Sekunde. Kein Ersatz für die Baseline-Probe, nur ein Rauchtest nach Codeänderungen.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = {
    "Metrics/EpRet", "Metrics/EpCost", "Metrics/LagrangeMultiplier", "Metrics/LagrangeUpdates", "Hi/GoalDist",
    "Lo/IntrinsicRet", "Lo/ReachRate", "Hi/CostCriticLoss",
}
SMALL = ["--set", "start_learning_steps=500", "--set", "buffer_size=20000", "--set", "steps_per_epoch=1000",
         "--set", "warmup_steps=1000"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--out", type=Path, default=None, help="Ausgabeordner (Standard: Temp-Verzeichnis)")
    args = p.parse_args()
    out = args.out or Path(tempfile.mkdtemp(prefix="smoke_hiro_"))
    processes = {}
    for name, flag in (("baseline", "--no-use-budget"), ("chrl", "--use-budget")):
        command = [sys.executable, str(REPO / "scripts" / "train_hiro.py"), "--steps", str(args.steps), "--seed", "0",
                   "--run-dir", str(out / name), flag, "--no-wandb", *SMALL]
        processes[name] = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                           encoding="utf-8")
    failed = False
    for name, process in processes.items():
        output, _ = process.communicate()
        run_dir = out / name
        problems = []
        if process.returncode != 0:
            problems.append(f"Exit-Code {process.returncode}: {output.strip().splitlines()[-1:]}")
        elif not (run_dir / "summary.json").exists():
            problems.append("summary.json fehlt")
        else:
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            rows = pd.read_csv(run_dir / "progress.csv")
            missing = REQUIRED_COLUMNS - set(rows.columns)
            if missing:
                problems.append(f"Spalten fehlen: {sorted(missing)}")
            else:
                learning = rows.iloc[1:]  # ab der zweiten Epoche muss gelernt werden
                if rows["Metrics/LagrangeUpdates"].sum() <= 0:
                    problems.append("der Multiplikator wurde nie aktualisiert")
                losses = [c for c in rows.columns if c.startswith(("Hi/", "Lo/")) and c != "Lo/ReachRate"]
                bad = [c for c in losses if not learning[c].map(pd.notna).all()]
                if bad:
                    problems.append(f"Spalten nach der ersten Epoche nicht endlich: {bad}")
            print(f"{name}: {summary['steps_per_s']:.1f} Schritte/s, Return {summary['final_return']:.2f}, "
                  f"Kosten {summary['final_cost']:.1f}, Multiplikator {summary['multiplier_mean_last_fifth']:.5f}")
        if problems:
            failed = True
            print(f"{name}: FEHLER {problems}")
    print("SMOKE", "FEHLGESCHLAGEN" if failed else "OK", f"({out})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
