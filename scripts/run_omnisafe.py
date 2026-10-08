"""Einen OmniSafe-Lauf ausführen und eine Zusammenfassung (summary.json) schreiben."""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from chrl.config import load_config
from chrl.launch.matrix import RunSpec
from chrl.omni.runner import build_omnisafe_cfgs, summarize_progress, validate_summary
from chrl.runinfo import collect_run_info, write_run_info

REPO = Path(__file__).resolve().parents[1]


def _clean_previous_attempt(run_dir: Path) -> None:
    """Ein nach Neustart wiederholter Lauf beginnt von vorn: Reste des Versuchs entfernen."""
    for child in run_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        elif child.name in {"progress.csv", "summary.json", "run_info.json"}:
            child.unlink()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--budget", type=float, default=25.0)
    p.add_argument("--episode-len", type=int, default=1000)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=REPO / "configs" / "base.yaml")
    p.add_argument("--steps-per-epoch", type=int, default=None)
    p.add_argument("--start-learning-steps", type=int, default=None)
    p.add_argument("--warmup-epochs", type=int, default=None)
    p.add_argument("--lambda-lr", type=float, default=None)
    args = p.parse_args()

    if args.episode_len != 1000:
        sys.exit("Der OmniSafe-Runner unterstützt nur episode_len=1000.")

    cfg = load_config(args.config)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    _clean_previous_attempt(args.run_dir)

    spec = RunSpec(args.run_dir.name, args.algo, args.budget, args.episode_len, args.seed)
    overrides = {
        key: value
        for key, value in {
            "steps_per_epoch": args.steps_per_epoch,
            "start_learning_steps": args.start_learning_steps,
            "warmup_epochs": args.warmup_epochs,
        }.items()
        if value is not None
    }
    lagrange = None if args.lambda_lr is None else {"lambda_lr": args.lambda_lr}
    cfgs = build_omnisafe_cfgs(spec, cfg, args.run_dir, args.steps, overrides or None, lagrange)

    wandb = cfg.get("wandb", {})
    if wandb.get("enabled"):
        os.environ["WANDB_ENTITY"] = wandb["entity"]
        os.environ["WANDB_PROJECT"] = wandb["project"]

    write_run_info(args.run_dir, collect_run_info(REPO))

    import omnisafe  # erst hier, damit der Rest ohne die Gruppe `reference` importierbar bleibt

    omnisafe.Agent(args.algo, cfg["env_id"], custom_cfgs=cfgs).learn()

    csvs = sorted(args.run_dir.rglob("progress.csv"), key=lambda path: path.stat().st_mtime)
    shutil.copy(csvs[-1], args.run_dir / "progress.csv")
    summary = {
        **summarize_progress(args.run_dir / "progress.csv", args.budget),
        "algo": args.algo,
        "seed": args.seed,
    }
    problems = validate_summary(summary, args.steps)
    if problems:
        # Zur Spurensuche aufheben, aber nicht als gültiges Ergebnis ablegen: Der Lauf gilt als fehlgeschlagen.
        (args.run_dir / "summary.invalid.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        sys.exit("Ungültige Zusammenfassung, Lauf gilt als fehlgeschlagen: " + "; ".join(problems))
    (args.run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"RESULT {json.dumps(summary)}")


if __name__ == "__main__":
    main()
