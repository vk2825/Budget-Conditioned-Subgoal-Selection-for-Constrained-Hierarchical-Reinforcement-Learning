"""Läufe der eigenen Systeme (flach, Baseline, CHRL) über den Launcher parallel ausführen."""
import argparse
import sys
from pathlib import Path

import yaml

from chrl.agents.config import load_agent_config
from chrl.config import load_config, parse_overrides
from chrl.launch.commands import code_version, command_for_system, sweep_fingerprint
from chrl.launch.launcher import run_all
from chrl.launch.matrix import expand_matrix, steps_for

REPO = Path(__file__).resolve().parents[1]
_HIERARCHICAL = {"hiro_baseline", "chrl"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True, help="Matrix der Läufe (systems, cells, seeds)")
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--max-parallel", type=int, default=6)
    p.add_argument("--steps", type=int, default=1_000_000, help="Standard, wenn die Matrix kein `steps` je System nennt")
    p.add_argument("--agent-config", type=Path, default=REPO / "configs" / "agent_sac_lag.yaml")
    p.add_argument("--hiro-config", type=Path, default=REPO / "configs" / "hiro.yaml")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Hyperparameter für alle Läufe überschreiben")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Befehle und Fingerabdrücke zeigen, nichts starten")
    args = p.parse_args()

    matrix = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    runs = expand_matrix(matrix)
    steps = {system: steps_for(matrix, system, args.steps) for system in matrix["systems"]}
    agent_cfg = load_agent_config(args.agent_config, parse_overrides(args.set))  # prüft die Werte vor dem Start
    hiro_cfg = None
    if _HIERARCHICAL & set(matrix["systems"]):
        if not args.hiro_config.exists():
            sys.exit(f"Hierarchische Systeme in der Matrix, aber {args.hiro_config} fehlt.")
        hiro_cfg = load_config(args.hiro_config)

    extra: list[str] = []
    for item in args.set:
        extra += ["--set", item]
    if args.agent_config != REPO / "configs" / "agent_sac_lag.yaml":
        extra += ["--agent-config", str(args.agent_config)]
    if hiro_cfg is not None and args.hiro_config != REPO / "configs" / "hiro.yaml":
        extra += ["--hiro-config", str(args.hiro_config)]  # nur die hierarchischen Skripte kennen die Option
    if args.no_wandb:
        extra.append("--no-wandb")

    def command_for(spec, run_dir):
        return command_for_system(spec, run_dir, steps[spec.system], REPO, extra)

    env_id = load_config(REPO / "configs" / "base.yaml")["env_id"]
    version = code_version(REPO)

    def fingerprint(spec):
        return sweep_fingerprint(spec, steps[spec.system], agent_cfg, hiro_cfg, env_id, version)

    if args.dry_run:
        for spec in runs:
            print(" ".join(command_for(spec, args.runs_dir / spec.run_id)), "#", fingerprint(spec))
        return
    results = run_all(runs, command_for, args.runs_dir, max_parallel=args.max_parallel, fingerprint=fingerprint)
    for run_id, state in results.items():
        print(run_id, state)
    sys.exit(1 if "failed" in results.values() else 0)


if __name__ == "__main__":
    main()
