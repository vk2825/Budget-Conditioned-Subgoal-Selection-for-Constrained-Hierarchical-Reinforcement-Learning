"""Untergrenze für b_t/B testen: CHRL ohne gegen mit Grenze nach der vorab festgelegten Regel (configs/budget_floor_rule.yaml).

Exit-Code: 0 = Entscheidung getroffen (steht im Ergebnis und auf stdout), 2 = kein Vergleich möglich (zu wenige oder zu viele
Läufe, Dateien unlesbar).
"""
import argparse
import sys
from pathlib import Path

import yaml

from chrl.analysis.budget_floor import decide, load_variant, write_result

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--free-dir", type=Path, required=True, help="Laufordner der Variante ohne Untergrenze")
    p.add_argument("--floor-dir", type=Path, required=True, help="Laufordner der Variante mit Untergrenze")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "budget_floor_rule.yaml")
    p.add_argument("--out", type=Path, default=REPO / "results" / "budget_floor.json")
    args = p.parse_args()

    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    try:
        free = load_variant(args.free_dir, rule, rule["expected_runs"])
        floor = load_variant(args.floor_dir, rule, rule["expected_runs"])
        result = decide(free, floor, rule)
    except (OSError, ValueError, KeyError) as error:
        print(f"KEIN VERGLEICH MÖGLICH: {error}", file=sys.stderr)
        sys.exit(2)
    result.update(runs={"free": free, "floor": floor}, rule_file=str(args.rule))
    write_result(args.out, result)
    for name, runs in (("ohne Grenze", free), ("mit Grenze", floor)):
        for run in runs:
            if run["failed"]:
                print(f"  {name} {run['run']}: FEHLGESCHLAGEN ({run['reason']})")
            else:
                print(f"  {name} {run['run']}: Return {run['ret']:.2f}, Kosten {run['cost']:.2f}, "
                      f"max. Kritikerverlust Kosten {run['max_cost_critic_loss']:.3g} / Return {run['max_reward_critic_loss']:.3g}")
    print(f"Entscheidung: {'mit Untergrenze' if result['decision'] == 'floor' else 'ohne Untergrenze'} "
          f"(Regel {result['rule']}: {result['note']})")


if __name__ == "__main__":
    main()
