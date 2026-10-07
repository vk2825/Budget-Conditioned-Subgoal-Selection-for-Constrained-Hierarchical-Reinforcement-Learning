"""Pilotläufe auswerten und nach der vorab festgelegten Regel entscheiden."""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.pilot import decide, load_pilot_summaries
from chrl.launch.matrix import expand_matrix

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "pilot_rule.yaml")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "pilot.yaml")
    p.add_argument("--out", type=Path, default=None, help="Tabelle zusätzlich als CSV speichern")
    args = p.parse_args()

    matrix = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    expected = [run.run_id for run in expand_matrix(matrix)]
    df = load_pilot_summaries(args.runs_dir, expected)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.to_string(index=False))
        print()
        print(df.groupby("algo")[["final_return", "final_cost", "cost_std_last_fifth", "wall_s"]].mean())
    missing = int(df["final_cost"].isna().sum())
    if missing:
        print(f"\nACHTUNG: {missing} von {len(df)} Läufen ohne gültige Zusammenfassung.")

    outcome = decide(df, rule)
    print(f"\nGewinner: {outcome['winner']}  (PID ergänzen: {outcome['needs_pid']})")
    for reason in outcome["reasons"]:
        print(" -", reason)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
