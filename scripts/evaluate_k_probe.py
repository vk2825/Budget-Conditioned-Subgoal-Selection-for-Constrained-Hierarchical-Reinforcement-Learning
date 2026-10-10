"""k-Vergleich auswerten: wählt k nach der vorab festgelegten Regel (configs/k_probe_rule.yaml) aus den Läufen."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.k_probe import choose_k
from chrl.analysis.pilot import load_pilot_summaries

REPO = Path(__file__).resolve().parents[1]


def _last_fifth_mean(progress: Path, column: str) -> float:
    rows = pd.read_csv(progress)
    if column not in rows.columns or rows.empty:
        return float("nan")
    return float(rows[column].iloc[-max(1, len(rows) // 5):].mean())


def _report(runs_dir: Path, run_ids: list[str]) -> dict:
    """Nur berichtete Kennzahlen: Durchsatz und Hierarchie-Spalten (letztes Fünftel), Mittel über die vorhandenen Läufe."""
    speed, reach, goal = [], [], []
    for run_id in run_ids:
        summary, progress = runs_dir / run_id / "summary.json", runs_dir / run_id / "progress.csv"
        if summary.exists():
            speed.append(float(json.loads(summary.read_text(encoding="utf-8")).get("steps_per_s", float("nan"))))
        if progress.exists():
            reach.append(_last_fifth_mean(progress, "Lo/ReachRate"))
            goal.append(_last_fifth_mean(progress, "Hi/GoalDist"))

    def mean(values: list[float]) -> float:
        return float(pd.Series(values, dtype=float).mean()) if values else float("nan")

    return {"steps_per_s": mean(speed), "reach_rate_last_fifth": mean(reach), "goal_dist_last_fifth": mean(goal)}


def _json_safe(value):
    """NaN (nicht vorhandene Kennzahl) als null schreiben, `allow_nan=False` bleibt als Schutz erhalten."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return None if isinstance(value, float) and value != value else value


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", type=Path, default=REPO / "runs", help="enthält hiro_probe_k<k>/ je Wert von k")
    p.add_argument("--ks", type=int, nargs="+", default=[10, 25, 50])
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "k_probe_rule.yaml")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--episode-len", type=int, default=1000)
    p.add_argument("--out", type=Path, default=REPO / "results" / "k_probe.json")
    args = p.parse_args()

    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    run_ids = [f"hiro_baseline_B{rule['budget']:g}_T{args.episode_len}_s{seed}" for seed in range(args.seeds)]
    tables, reports = {}, {}
    for k in args.ks:
        runs_dir = args.runs_root / f"hiro_probe_k{k}"
        tables[k] = load_pilot_summaries(runs_dir, run_ids, args.steps, rule["budget"])
        reports[k] = _report(runs_dir, run_ids)
    result = choose_k(tables, rule)
    for k, info in result["per_k"].items():
        info.update(reports[k])
    result["per_k"] = {str(k): info for k, info in result["per_k"].items()}  # JSON-Schlüssel sind Text
    result.update(steps=args.steps, runs_root=str(args.runs_root))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_json_safe(result), indent=2, allow_nan=False), encoding="utf-8")
    for k, info in result["per_k"].items():
        status = "zulässig" if info["eligible"] else f"nicht zulässig ({info['reason']})"
        print(f"k={k}: Return {info['mean_return']:.2f} ± {info['std_return']:.2f}, Kosten {info['mean_cost']:.1f}, "
              f"Seeds im Constraint {info['feasible_seeds']}/{info['n_runs']}, Reach {info['reach_rate_last_fifth']:.2f}, "
              f"{info['steps_per_s']:.1f} Schritte/s, {status}")
    print("Gewählt:", result["chosen_k"], "| Gleichstand:", result["tied"])
    sys.exit(0 if result["chosen_k"] is not None else 1)


if __name__ == "__main__":
    main()
