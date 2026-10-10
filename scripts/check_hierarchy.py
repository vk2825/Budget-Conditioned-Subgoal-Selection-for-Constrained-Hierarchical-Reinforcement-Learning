"""Hierarchie-Check für fertige Läufe: erreicht das Low-Level nahe Subziele? (Regel: configs/hierarchy_rule.yaml)"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import json
import sys
from pathlib import Path

import yaml

from chrl.analysis.hierarchy_checks import check_rule, low_level_success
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
    p.add_argument("--out-dir", type=Path, default=REPO / "results")
    args = p.parse_args()

    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    env_cfg = {"env_id": load_config(args.config)["env_id"], "episode_len": args.episode_len, "budget": args.budget}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_passed = True
    for run_dir in args.run_dir:
        table = low_level_success(run_dir / "model.pt", env_cfg, rule["distances"], rule["n_goals"], args.seed,
                                  rule["success_factor"])
        result = check_rule(table, rule)
        result.update(run=run_dir.name, rule=rule, seed=args.seed, table=table.to_dict(orient="records"))
        out = args.out_dir / f"hierarchy_{run_dir.name}.json"
        out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(f"{run_dir.name}: {'BESTANDEN' if result['passed'] else 'NICHT bestanden'}")
        print(table.to_string(index=False))
        for reason in result["reasons"]:
            print(" -", reason)
        all_passed &= result["passed"]
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
