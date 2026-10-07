"""Durchsatz messen: N gleichzeitige OmniSafe-Läufe, Schritte pro Sekunde je Prozess und gesamt."""
import argparse
import json
import sys
import time
from pathlib import Path

from chrl.launch.benchmark import aggregate_throughput
from chrl.launch.launcher import run_all
from chrl.launch.matrix import RunSpec

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", default="PPOLag")
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--steps-per-epoch", type=int, default=5_000)
    p.add_argument("--procs", type=int, nargs="+", default=[1, 4, 6, 8])
    p.add_argument("--runs-dir", type=Path, default=REPO / "runs" / "bench")
    args = p.parse_args()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    incomplete = False
    for n in args.procs:
        level_dir = args.runs_dir / stamp / f"n{n}"
        runs = [
            RunSpec(f"bench_{args.algo}_n{n}_s{i}", args.algo, 25.0, 1000, i) for i in range(n)
        ]

        def command_for(spec, run_dir):
            cmd = [
                sys.executable, str(REPO / "scripts" / "run_omnisafe.py"),
                "--algo", spec.system, "--seed", str(spec.seed), "--steps", str(args.steps),
                "--budget", str(spec.budget), "--steps-per-epoch", str(args.steps_per_epoch),
                "--run-dir", str(run_dir),
            ]
            if spec.system.startswith("SAC"):
                cmd += ["--start-learning-steps", str(min(2_000, args.steps // 2))]
            return cmd

        results = run_all(runs, command_for, level_dir, max_parallel=n)
        summaries = []
        for run in runs:
            path = level_dir / run.run_id / "summary.json"
            try:
                summaries.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                print(f"N={n}: keine gültige summary.json für {run.run_id}, siehe {level_dir / run.run_id / 'stdout.log'}")
        try:
            if len(summaries) < n:
                raise ValueError(f"nur {len(summaries)} von {n} Läufen gültig ({results})")
            agg = aggregate_throughput(summaries)
        except ValueError as error:
            print(f"N={n}: UNVOLLSTÄNDIG, {error}")
            incomplete = True
            continue
        print(f"N={n} per-proc={agg['per_proc_mean']:.0f} aggregate={agg['aggregate']:.0f}", flush=True)
    if incomplete:
        sys.exit(1)


if __name__ == "__main__":
    main()
