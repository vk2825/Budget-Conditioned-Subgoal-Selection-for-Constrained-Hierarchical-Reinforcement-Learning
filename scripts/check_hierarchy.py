"""Hierarchie-Check für fertige Läufe: erreicht das Low-Level Subziele? (Regel: configs/hierarchy_rule.yaml)

Misst das Low-Level aus `model.pt` und, wenn die Regel es verlangt, den Referenzregler (kennt das Ziel) als grobe
Obergrenze. Episodenlänge und Budget kommen aus der `summary.json` des Laufs.

Exit-Code 0: bestanden (oder nur Bericht mit --report-only). 1: mindestens ein Lauf nicht bestanden. 2: Abbruch
(Regel fehlerhaft, Lauf nicht fertig, Namenskollision). 3: nicht aussagekräftig (der Referenzregler erreicht nichts).
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.hierarchy_checks import ensure_unique_result_paths, env_cfg_for_run, evaluate_run, result_path

REPO = Path(__file__).resolve().parents[1]


def check(args: argparse.Namespace) -> int:
    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    ensure_unique_result_paths(args.run_dir, args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failed = inconclusive = False
    for run_dir in args.run_dir:
        out = result_path(args.out_dir, run_dir)
        out.unlink(missing_ok=True)
        env_cfg = env_cfg_for_run(run_dir, args.episode_len, args.budget)
        result = evaluate_run(run_dir, env_cfg, rule, args.seed, with_reference=args.with_reference,
                              report_only=args.report_only)
        result.update(run=run_dir.name, rule=rule, seed=args.seed)
        out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        verdict = {True: "BESTANDEN", False: "NICHT bestanden",
                   None: "nur Bericht" if args.report_only else "NICHT AUSSAGEKRÄFTIG"}[result["passed"]]
        print(f"{run_dir.parent.name}/{run_dir.name} (k={result['k']}, goal_scale={result['goal_scale']:g}): {verdict}")
        table = pd.DataFrame(result["table"])
        if result["reference"] is not None:
            table["reference_rate"] = pd.DataFrame(result["reference"])["success_rate"]
        print(table.to_string(index=False))
        for reason in result["reasons"]:
            print(" -", reason)
        failed |= result["passed"] is False
        inconclusive |= result["passed"] is None and not args.report_only
    return 1 if failed else (3 if inconclusive else 0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, nargs="+", required=True, help="Laufordner mit model.pt und summary.json")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "hierarchy_rule.yaml")
    p.add_argument("--episode-len", type=int, default=None, help="nur zur Kontrolle: muss zum Lauf passen")
    p.add_argument("--budget", type=float, default=None, help="nur zur Kontrolle: muss zum Lauf passen")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--with-reference", action="store_true", help="Referenzregler auch ohne min_ratio in der Regel messen")
    p.add_argument("--report-only", action="store_true", help="nur berichten, die Regel braucht dann keine Schwelle")
    p.add_argument("--out-dir", type=Path, default=REPO / "results")
    args = p.parse_args()
    try:
        code = check(args)
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
