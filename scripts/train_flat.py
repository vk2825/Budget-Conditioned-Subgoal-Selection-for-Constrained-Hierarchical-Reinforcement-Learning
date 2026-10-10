"""Einen flachen Lauf des eigenen SAC-Lagrangian-Lerners ausführen und eine Zusammenfassung (summary.json) schreiben."""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import dataclasses
import json
import sys
from pathlib import Path

from chrl.agents.config import load_agent_config
from chrl.config import config_hash, load_config, parse_overrides
from chrl.envs.factory import make_env
from chrl.omni.runner import validate_summary
from chrl.runinfo import collect_run_info, write_run_info
from chrl.train.flat import train_flat

REPO = Path(__file__).resolve().parents[1]
_RESULT_FILES = ("progress.csv", "summary.json", "summary.invalid.json", "run_info.json", "agent_config.json", "model.pt")


def _clean_previous_attempt(run_dir: Path) -> None:
    """Ein nach Neustart wiederholter Lauf beginnt von vorn: Reste des Versuchs entfernen."""
    for name in _RESULT_FILES:
        (run_dir / name).unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--budget", type=float, default=25.0)
    p.add_argument("--episode-len", type=int, default=1000)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=REPO / "configs" / "base.yaml")
    p.add_argument("--agent-config", type=Path, default=REPO / "configs" / "agent_sac_lag.yaml")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Hyperparameter überschreiben")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--allow-unconstrained", action="store_true",
                   help="Läufe erlauben, in denen der Multiplikator nie aktualisiert wird (nur für Smoke-Tests)")
    args = p.parse_args()

    base = load_config(args.config)
    cfg = load_agent_config(args.agent_config, parse_overrides(args.set))
    torch.set_num_threads(base["torch_threads"])

    args.run_dir.mkdir(parents=True, exist_ok=True)
    _clean_previous_attempt(args.run_dir)
    run_info = collect_run_info(REPO)
    write_run_info(args.run_dir, run_info)
    agent_cfg = dataclasses.asdict(cfg)
    (args.run_dir / "agent_config.json").write_text(
        json.dumps({**agent_cfg, "config_hash": config_hash(agent_cfg)}, indent=2), encoding="utf-8"
    )

    wandb_cfg = dict(base.get("wandb", {}))
    if args.no_wandb:
        wandb_cfg["enabled"] = False
    wandb_cfg.update(name=args.run_dir.name, config={**agent_cfg, "seed": args.seed, "budget": args.budget})

    env = make_env(base["env_id"], args.episode_len, args.budget)
    summary = train_flat(cfg, env, args.steps, args.run_dir, args.seed, args.budget, wandb_cfg,
                         allow_unconstrained=args.allow_unconstrained)
    summary = {
        **summary, "algo": "sac_flat", "seed": args.seed, "env_id": base["env_id"],
        "config_hash": config_hash(agent_cfg), "git_commit": run_info["git_commit"], "git_dirty": run_info["git_dirty"],
    }
    problems = validate_summary(summary, args.steps)
    if problems:
        # Zur Spurensuche aufheben, aber nicht als gültiges Ergebnis ablegen: Der Lauf gilt als fehlgeschlagen.
        (args.run_dir / "summary.invalid.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        sys.exit("Ungültige Zusammenfassung, Lauf gilt als fehlgeschlagen: " + "; ".join(problems))
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"RESULT {json.dumps(summary)}")


if __name__ == "__main__":
    main()
