"""Pilot der Überschreitungsgrenze auswerten: wählt f nach der vorab festgelegten Regel (configs/overshoot_pilot_rule.yaml).

Exit-Code 0: endgültige Wahl. 1: kein f zulässig (keine Ausweichwahl, die Entscheidung liegt bei der Autorin).
2: Läufe fehlen oder sind unbrauchbar (Wahl nur vorläufig) oder die Auswertung bricht ab.
Alle Parameter des Pilots (Kandidaten, Seeds, Schritte, Schwellen) stehen in der Regel, nicht auf der Kommandozeile.
Je Kandidat f liegen die Läufe in `<runs-root>/<runs_prefix><Prozent>/` (siehe `chrl.analysis.overshoot_pilot`).
"""
import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.overshoot_pilot import choose_limit_fraction, run_id, run_problem, runs_dir_name, validate_rule

REPO = Path(__file__).resolve().parents[1]


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_runs(runs_root: Path, rule: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Gültige Läufe als Tabelle und alle Probleme (fehlend, unbrauchbar, passt nicht zum Kandidaten) als Liste."""
    rows, problems = [], []
    for frac in rule["fractions"]:
        runs_dir = runs_root / runs_dir_name(frac, rule)
        for seed in rule["seeds"]:
            run_dir = runs_dir / run_id(seed, rule)
            summary = _read_json(run_dir / "summary.json")
            if summary is None:
                reason = "summary.json fehlt oder ist nicht lesbar"
            else:
                reason = run_problem(summary, _read_json(run_dir / "hiro_config.json"), frac, seed, rule)
            if reason is None:
                rows.append({"frac": frac, "seed": seed, "final_return": float(summary["final_return"]),
                             "final_overshoot": float(summary["final_overshoot"])})
            else:
                problems.append({"frac": frac, "seed": seed, "run": str(run_dir), "reason": reason})
    return pd.DataFrame(rows, columns=["frac", "seed", "final_return", "final_overshoot"]), problems


def _json_safe(value):
    """NaN (nicht vorhandene Kennzahl) als null schreiben, JSON-Schlüssel sind Text, `allow_nan=False` bleibt als Schutz."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def evaluate(args: argparse.Namespace) -> int:
    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    validate_rule(rule)
    runs, problems = load_runs(args.runs_root, rule)
    result = choose_limit_fraction(runs, rule)
    result.update(rule=rule, runs=runs.to_dict("records"), problems=problems, runs_root=str(args.runs_root))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_json_safe(result), indent=2, allow_nan=False), encoding="utf-8")
    for frac, info in result["per_frac"].items():
        status = "zulässig" if info["admissible"] else f"nicht zulässig ({info['reason']})"
        print(f"f={frac:g} (Grenze {info['limit']:g}): Return {info['mean_return']:.2f}, Überschreitung "
              f"{info['mean_overshoot']:.2f}, Seeds in der Grenze {info['n_ok']}/{info['n_runs']}, {status}")
    for problem in problems:
        print(f"Lauf f={problem['frac']:g} Seed {problem['seed']} zählt nicht: {problem['reason']}")
    if not result["final"]:
        print(f"VORLÄUFIG: unvollständige f {result['incomplete']}, keine endgültige Wahl.")
    if result["chosen"] is None:
        print("Kein f zulässig." + ("" if not result["final"] else " Keine Ausweichwahl, Entscheidung bei Vanessa."))
    print("Gewählt:", result["chosen"])
    if not result["final"]:
        return 2
    return 0 if result["chosen"] is not None else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", type=Path, default=REPO / "runs", help="enthält je Kandidat f den Ordner <runs_prefix><Prozent>/")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "overshoot_pilot_rule.yaml")
    p.add_argument("--out", type=Path, default=REPO / "results" / "overshoot_pilot.json")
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
