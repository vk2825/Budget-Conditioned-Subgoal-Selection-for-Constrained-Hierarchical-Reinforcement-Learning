"""Hierarchie-Check für fertige Läufe: erreicht das Low-Level Subziele? (Regel: configs/hierarchy_rule.yaml)

Misst das Low-Level aus `model.pt` und, wenn die Regel es verlangt, den Referenzregler (kennt das Ziel) als Obergrenze.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.hierarchy_checks import evaluate_run
from chrl.config import load_config

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, nargs="+", required=True, help="Laufordner mit model.pt")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "hierarchy_rule.yaml")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "base.yaml")
    p.add_argument("--episode-len", type=int, default=1000)
    p.add_argument("--budget", type=float, default=25.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--with-reference", action="store_true", help="Referenzregler auch ohne min_ratio in der Regel messen")
    p.add_argument("--out-dir", type=Path, default=REPO / "results")
    args = p.parse_args()

    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    env_cfg = {"env_id": load_config(args.config)["env_id"], "episode_len": args.episode_len, "budget": args.budget}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for run_dir in args.run_dir:
        result = evaluate_run(run_dir, env_cfg, rule, args.seed, with_reference=args.with_reference)
        result.update(run=run_dir.name, rule=rule, seed=args.seed)
        out = args.out_dir / f"hierarchy_{run_dir.name}.json"
        out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        verdict = {True: "BESTANDEN", False: "NICHT bestanden", None: "nur Bericht (keine Schwelle in der Regel)"}[result["passed"]]
        print(f"{run_dir.name} (k={result['k']}, goal_scale={result['goal_scale']:g}): {verdict}")
        table = pd.DataFrame(result["table"])
        if result["reference"] is not None:
            table["reference_rate"] = pd.DataFrame(result["reference"])["success_rate"]
        print(table.to_string(index=False))
        for reason in result["reasons"]:
            print(" -", reason)
        failed |= result["passed"] is False
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
