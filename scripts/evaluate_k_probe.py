"""k-Vergleich auswerten: wählt k nach der vorab festgelegten Regel (configs/k_probe_rule.yaml) aus den Läufen.

Exit-Code 0: endgültige Wahl. 1: kein k zulässig. 2: Abbruch oder unvollständige Läufe (Wahl nur vorläufig).
Alle Parameter der Probe (k-Werte, Seeds, Schritte, Episodenlänge) stehen in der Regel, nicht auf der Kommandozeile.
Optionale Schlüssel der Regel (für eine andere Umgebung, siehe `chrl.analysis.k_probe`): `seed_ids`, `runs_prefix`,
`env_id`, `min_return`. Ohne sie gilt das Verhalten des ersten k-Vergleichs (Seeds 0 bis `seeds - 1`, Ordner `hiro_probe_k<k>`).
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.k_probe import choose_k, expected_summary, rule_seed_ids, runs_dir_name, verify_runs
from chrl.analysis.pilot import load_pilot_summaries

REPO = Path(__file__).resolve().parents[1]


def _last_fifth_mean(progress: Path, column: str) -> float:
    rows = pd.read_csv(progress)
    if column not in rows.columns or rows.empty:
        return float("nan")
    return float(rows[column].iloc[-max(1, len(rows) // 5):].mean())


def _report(runs_dir: Path, runs: pd.DataFrame) -> dict:
    """Nur berichtete Kennzahlen: Durchsatz und Hierarchie-Spalten (letztes Fünftel), Mittel über die gültigen Läufe.

    `n_reported` nennt, aus wie vielen Läufen die Hierarchie-Spalten gelesen werden konnten. Dateien, die nicht
    lesbar sind, fehlen im Bericht und lassen die Auswertung nicht abstürzen.
    """
    speed, reach, goal = [], [], []
    for run_id in runs.loc[runs["status"] == "ok", "run_id"]:
        try:
            speed.append(float(json.loads((runs_dir / run_id / "summary.json").read_text(encoding="utf-8"))["steps_per_s"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            run_reach = _last_fifth_mean(runs_dir / run_id / "progress.csv", "Lo/ReachRate")
            run_goal = _last_fifth_mean(runs_dir / run_id / "progress.csv", "Hi/GoalDist")
        except (OSError, ValueError):  # leere oder halb geschriebene CSV (pandas-Fehler sind ValueError)
            continue
        reach.append(run_reach)
        goal.append(run_goal)

    def mean(values: list[float]) -> float:
        return float(pd.Series(values, dtype=float).mean()) if values else float("nan")

    return {"steps_per_s": mean(speed), "reach_rate_last_fifth": mean(reach), "goal_dist_last_fifth": mean(goal),
            "n_reported": len(reach)}


def _json_safe(value):
    """NaN (nicht vorhandene Kennzahl) als null schreiben, `allow_nan=False` bleibt als Schutz erhalten."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return None if isinstance(value, float) and value != value else value


def evaluate(args: argparse.Namespace) -> int:
    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    if rule["seeds"] < rule["min_seeds_feasible"]:
        raise ValueError(f"seeds={rule['seeds']} ist kleiner als min_seeds_feasible={rule['min_seeds_feasible']}")
    run_ids = [f"{rule['system']}_B{rule['budget']:g}_T{rule['episode_len']}_s{seed}" for seed in rule_seed_ids(rule)]
    tables, reports = {}, {}
    for k in rule["ks"]:
        runs_dir = args.runs_root / runs_dir_name(k, rule)
        runs = load_pilot_summaries(runs_dir, run_ids, rule["steps"], rule["budget"])
        tables[k] = verify_runs(runs, runs_dir, expected_summary(k, rule))
        reports[k] = _report(runs_dir, tables[k])
    result = choose_k(tables, rule)
    for k, info in result["per_k"].items():
        info.update(reports[k])
    result["per_k"] = {str(k): info for k, info in result["per_k"].items()}  # JSON-Schlüssel sind Text
    result.update(runs_root=str(args.runs_root), allow_incomplete=args.allow_incomplete)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_json_safe(result), indent=2, allow_nan=False), encoding="utf-8")
    for k, info in result["per_k"].items():
        status = "zulässig" if info["eligible"] else f"nicht zulässig ({info['reason']})"
        print(f"k={k}: Return {info['mean_return']:.2f} ± {info['std_return']:.2f}, Kosten {info['mean_cost']:.1f}, "
              f"Seeds im Constraint {info['feasible_seeds']}/{info['n_runs']}, Reach {info['reach_rate_last_fifth']:.2f} "
              f"(aus {info['n_reported']} Läufen), {info['steps_per_s']:.1f} Schritte/s, {status}")
    if not result["final"]:
        print(f"VORLÄUFIG: unvollständige k {result['incomplete']}, keine endgültige Wahl.")
    print("Gewählt:", result["chosen_k"], "| Gleichstand:", result["tied"])
    if not result["final"] and not args.allow_incomplete:
        return 2
    return 0 if result["chosen_k"] is not None else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", type=Path, default=REPO / "runs", help="enthält je Wert von k den Ordner <runs_prefix><k>/ (Standard hiro_probe_k<k>/)")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "k_probe_rule.yaml")
    p.add_argument("--out", type=Path, default=REPO / "results" / "k_probe.json")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="auch mit unvollständigen k Exit-Code 0/1 statt 2 (die Wahl bleibt als vorläufig markiert)")
    args = p.parse_args()
    args.out.unlink(missing_ok=True)  # ein altes Ergebnis darf nach einem Abbruch nicht gültig aussehen
    try:
        code = evaluate(args)
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
