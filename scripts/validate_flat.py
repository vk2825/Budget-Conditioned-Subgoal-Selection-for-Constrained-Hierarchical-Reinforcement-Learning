"""Eigene flache Läufe gegen die OmniSafe-Referenz validieren (Regel: configs/validation_rule.yaml)."""
import argparse
import json
import sys
from pathlib import Path

import yaml

from chrl.analysis.pilot import load_pilot_summaries
from chrl.analysis.validation import check_run_config, compare_to_reference, expected_config_hash

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--own-dir", type=Path, required=True, help="Laufordner der eigenen Läufe")
    p.add_argument("--ref-dir", type=Path, required=True, help="Laufordner der OmniSafe-Referenzläufe")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "validation_rule.yaml")
    p.add_argument("--agent-config", type=Path, default=REPO / "configs" / "agent_sac_lag.yaml",
                   help="festgelegte Hyperparameter, die die eigenen Läufe haben müssen")
    p.add_argument("--out", type=Path, default=REPO / "results" / "validation_flat.json")
    p.add_argument("--steps", type=int, default=1_000_000, help="erwartete Trainingsschritte je Lauf")
    p.add_argument("--own-seeds", type=int, default=10, help="Zahl der erwarteten eigenen Läufe (Seeds 0 bis n-1)")
    p.add_argument("--ref-seeds", type=int, default=5, help="Zahl der erwarteten Referenzläufe (Seeds 0 bis n-1)")
    p.add_argument("--episode-len", type=int, default=1000)
    p.add_argument("--own-system", default="sac_flat")
    p.add_argument("--ref-system", default="SACLag")
    args = p.parse_args()

    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))

    def run_ids(system: str, seeds: int) -> list[str]:
        return [f"{system}_B{rule['budget']:g}_T{args.episode_len}_s{seed}" for seed in range(seeds)]

    own = load_pilot_summaries(args.own_dir, run_ids(args.own_system, args.own_seeds), args.steps, rule["budget"])
    ref = load_pilot_summaries(args.ref_dir, run_ids(args.ref_system, args.ref_seeds), args.steps, rule["budget"])
    own = check_run_config(own, args.own_dir, expected_config_hash(args.agent_config))
    print("Eigene Läufe:", own["status"].value_counts().to_dict(), "| Referenz:", ref["status"].value_counts().to_dict())
    try:
        result = compare_to_reference(own, ref, rule)
    except ValueError as error:
        sys.exit(f"KEIN VERGLEICH MÖGLICH: {error}")

    result.update(rule=rule, steps=args.steps, own_dir=str(args.own_dir), ref_dir=str(args.ref_dir))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Validierung {'BESTANDEN' if result['passed'] else 'NICHT bestanden'} (unvollständig: {result['incomplete']})")
    for reason in result["reasons"]:
        print(" -", reason)
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
