"""Pilot starten: OmniSafe PPOLag gegen SACLag, alle Läufe parallel über den Launcher."""
import argparse
import sys
from pathlib import Path

import yaml

from chrl.launch.launcher import run_all
from chrl.launch.matrix import expand_matrix, steps_for
from chrl.omni.runner import pilot_fingerprint, warmup_epochs_for

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=REPO / "configs" / "pilot.yaml")
    p.add_argument("--base-config", type=Path, default=REPO / "configs" / "base.yaml")
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--max-parallel", type=int, default=6)
    p.add_argument("--steps", type=int, default=1_000_000, help="Standard, wenn die Matrix kein `steps` je System nennt")
    p.add_argument(
        "--steps-per-epoch", type=int, default=20_000,
        help="Epochengröße für beide Algorithmen. Gleich groß, damit die Streuung der Epochenmittel vergleichbar ist.",
    )
    p.add_argument(
        "--lambda-lr", type=float, default=None,
        help="Lernrate des Lagrange-Multiplikators für alle Läufe der Matrix (Standard: OmniSafes Wert).",
    )
    args = p.parse_args()

    matrix = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    runs = expand_matrix(matrix)
    steps = {system: steps_for(matrix, system, args.steps) for system in matrix["systems"]}

    def command_for(spec, run_dir):
        warmup = warmup_epochs_for(spec.system, args.steps_per_epoch)
        return [
            sys.executable,
            str(REPO / "scripts" / "run_omnisafe.py"),
            "--algo", spec.system,
            "--seed", str(spec.seed),
            "--steps", str(steps[spec.system]),
            "--steps-per-epoch", str(args.steps_per_epoch),
            "--budget", str(spec.budget),
            "--episode-len", str(spec.episode_len),
            "--run-dir", str(run_dir),
            "--config", str(args.base_config),
        ] + ([] if warmup is None else ["--warmup-epochs", str(warmup)]) + (
            [] if args.lambda_lr is None else ["--lambda-lr", repr(args.lambda_lr)]
        )

    def fingerprint(spec):
        return pilot_fingerprint(spec, steps[spec.system], args.steps_per_epoch, args.lambda_lr)

    results = run_all(
        runs, command_for, args.runs_dir, max_parallel=args.max_parallel, fingerprint=fingerprint
    )
    for run_id, state in results.items():
        print(run_id, state)
    sys.exit(1 if "failed" in results.values() else 0)


if __name__ == "__main__":
    main()
