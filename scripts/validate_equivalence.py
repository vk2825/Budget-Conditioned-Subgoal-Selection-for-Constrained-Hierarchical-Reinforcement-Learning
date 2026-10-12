"""Äquivalenz des eigenen flachen Lerners zur OmniSafe-Referenz prüfen (Regel: configs/equivalence_rule.yaml).

Exit-Code: 0 = Urteil "äquivalent" (Intervall der Kostendifferenz liegt im Rand und kein Unterschiedstest schlägt an),
1 = jedes andere Urteil (Ergebnis wird trotzdem geschrieben), 2 = kein Vergleich möglich (Läufe fehlen, doppelte oder falsche
Seeds, andere Konfiguration als festgelegt).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.equivalence import compare_groups
from chrl.analysis.pilot import load_pilot_summaries
from chrl.analysis.validation import check_run_config, expected_config_hash

REPO = Path(__file__).resolve().parents[1]


def _abort(message: str) -> None:
    """Kein Vergleich möglich: Meldung auf stderr und Exit-Code 2 (`sys.exit(text)` würde 1 liefern)."""
    print(f"KEIN VERGLEICH MÖGLICH: {message}", file=sys.stderr)
    sys.exit(2)


def _seeds_in(directory: Path, system: str, rule: dict) -> list[int]:
    prefix = f"{system}_B{rule['budget']:g}_T{rule['episode_len']}_s"
    return sorted(int(path.name.removeprefix(prefix)) for path in directory.glob(f"{prefix}*")
                  if path.is_dir() and path.name.removeprefix(prefix).isdigit())


def _load(dirs: list[Path], system: str, n_seeds: int, rule: dict, steps: int, agent_config: Path | None) -> pd.DataFrame:
    """Läufe aus mehreren Ordnern; verlangt genau die Seeds 0 bis n_seeds - 1, jeden einmal."""
    frames, seen = [], []
    for directory in dirs:
        seeds = _seeds_in(directory, system, rule)
        ids = [f"{system}_B{rule['budget']:g}_T{rule['episode_len']}_s{seed}" for seed in seeds]
        frame = load_pilot_summaries(directory, ids, steps, rule["budget"])
        if agent_config is not None:
            frame = check_run_config(frame, directory, expected_config_hash(agent_config))
        frames.append(frame)
        seen += seeds
    if sorted(seen) != list(range(n_seeds)):
        _abort(f"{system}: gefundene Seeds {sorted(seen)}, erwartet 0 bis {n_seeds - 1} je einmal")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--own-dir", type=Path, nargs="+", required=True, help="Laufordner der eigenen Läufe (mehrere möglich)")
    p.add_argument("--ref-dir", type=Path, nargs="+", required=True, help="Laufordner der Referenzläufe (mehrere möglich)")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "equivalence_rule.yaml")
    p.add_argument("--agent-config", type=Path, default=REPO / "configs" / "agent_sac_lag.yaml",
                   help="festgelegte Hyperparameter, die die eigenen Läufe haben müssen")
    p.add_argument("--out", type=Path, default=REPO / "results" / "validation_equivalence.json")
    p.add_argument("--steps", type=int, default=None, help="erwartete Trainingsschritte je Lauf (Standard: aus der Regel)")
    p.add_argument("--own-seeds", type=int, default=None, help="Zahl der eigenen Läufe (Standard: aus der Regel)")
    p.add_argument("--ref-seeds", type=int, default=None, help="Zahl der Referenzläufe (Standard: aus der Regel)")
    p.add_argument("--own-system", default="sac_flat")
    p.add_argument("--ref-system", default="SACLag")
    args = p.parse_args()

    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    steps = args.steps or rule["steps"]
    own = _load(args.own_dir, args.own_system, args.own_seeds or rule["own_seeds"], rule, steps, args.agent_config)
    ref = _load(args.ref_dir, args.ref_system, args.ref_seeds or rule["ref_seeds"], rule, steps, None)
    print("Eigene Läufe:", own["status"].value_counts().to_dict(), "| Referenz:", ref["status"].value_counts().to_dict())
    bad = pd.concat([own, ref])
    bad = bad[bad["status"] != "ok"]
    if len(bad):
        _abort("Läufe nicht gültig: " + ", ".join(f"{r.run_id} ({r.status})" for r in bad.itertuples()))

    own, ref = own.sort_values("seed"), ref.sort_values("seed")
    result = compare_groups(own["final_cost"].to_numpy(), ref["final_cost"].to_numpy(), rule)
    result.update(
        rule=rule, steps=steps, own_dirs=[str(d) for d in args.own_dir], ref_dirs=[str(d) for d in args.ref_dir],
        own_return_mean=float(own["final_return"].mean()), ref_return_mean=float(ref["final_return"].mean()),
        own_final_cost=own["final_cost"].tolist(), ref_final_cost=ref["final_cost"].tolist(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Kosten: eigen {result['own_mean']:.2f} (sd {result['own_sd']:.2f}), Referenz {result['ref_mean']:.2f} "
          f"(sd {result['ref_sd']:.2f}), Differenz {result['diff']:+.2f}")
    print(f"{100 * (1 - 2 * rule['alpha']):.0f}-%-Intervall der Differenz: [{result['ci_low']:+.2f}, {result['ci_high']:+.2f}], "
          f"Rand +-{rule['margin']:g}, p(TOST) = {result['p_tost']:.4f}")
    print(f"Unterschiedstests: Welch p = {result['welch_p']:.4f}, Fisher p = {result['fisher_p']:.4f} "
          f"(Seeds im Constraint {result['own_feasible']} gegen {result['ref_feasible']})")
    print(f"Urteil: {result['outcome']}")
    sys.exit(0 if result["outcome"] == "äquivalent" else 1)


if __name__ == "__main__":
    main()
