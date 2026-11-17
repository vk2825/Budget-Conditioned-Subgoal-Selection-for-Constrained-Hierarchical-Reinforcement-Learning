"""Läufe der eigenen Systeme (flach, Baseline, CHRL) über den Launcher parallel ausführen."""
import argparse
import sys
from pathlib import Path

import yaml

from chrl.agents.config import load_agent_config
from chrl.config import load_config, parse_overrides
from chrl.hiro.config import load_hiro_config
from chrl.hiro.segment import validate_horizon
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
    p.add_argument("--base-config", type=Path, default=REPO / "configs" / "base.yaml",
                   help="Basis-Konfiguration (Umgebung); eine abweichende Datei geht als --config an jedes Trainingsskript")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Hyperparameter für alle Läufe überschreiben")
    p.add_argument("--hiro-set", action="append", default=[], metavar="KEY=VALUE", help="Hierarchie-Einstellung für die hierarchischen Läufe überschreiben")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Befehle und Fingerabdrücke zeigen, nichts starten")
    args = p.parse_args()

    if not args.base_config.exists():
        sys.exit(f"Basis-Konfiguration {args.base_config} fehlt.")
    matrix = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    runs = expand_matrix(matrix)
    steps = {system: steps_for(matrix, system, args.steps) for system in matrix["systems"]}
    agent_cfg = load_agent_config(args.agent_config, parse_overrides(args.set))  # prüft die Werte vor dem Start
    hiro_cfg = None
    if args.hiro_set and not _HIERARCHICAL & set(matrix["systems"]):
        sys.exit(f"--hiro-set ist gesetzt, aber die Matrix {args.config} enthält kein hierarchisches System "
                 f"({', '.join(sorted(_HIERARCHICAL))}); die Einstellung hätte keine Wirkung.")
    if _HIERARCHICAL & set(matrix["systems"]):
        if not args.hiro_config.exists():
            sys.exit(f"Hierarchische Systeme in der Matrix, aber {args.hiro_config} fehlt.")
        typed = load_hiro_config(args.hiro_config, parse_overrides(args.hiro_set))  # prüft die Werte vor dem Start
        hiro_cfg = typed.to_dict()
        for spec in runs:
            if spec.system in _HIERARCHICAL:
                validate_horizon(spec.episode_len, typed.k)  # k muss jede Episodenlänge der Matrix teilen

    extra: list[str] = []
    for item in args.set:
        extra += ["--set", item]
    if args.agent_config != REPO / "configs" / "agent_sac_lag.yaml":
        extra += ["--agent-config", str(args.agent_config)]
    if args.base_config != REPO / "configs" / "base.yaml":
        extra += ["--config", str(args.base_config)]
    hiro_extra: list[str] = []  # nur die hierarchischen Skripte kennen diese Optionen
    if hiro_cfg is not None:
        if args.hiro_config != REPO / "configs" / "hiro.yaml":
            hiro_extra += ["--hiro-config", str(args.hiro_config)]
        for item in args.hiro_set:
            hiro_extra += ["--hiro-set", item]
    if args.no_wandb:
        extra.append("--no-wandb")

    def command_for(spec, run_dir):
        return command_for_system(spec, run_dir, steps[spec.system], REPO,
                                  extra + (hiro_extra if spec.system in _HIERARCHICAL else []))

    env_id = load_config(args.base_config)["env_id"]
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
