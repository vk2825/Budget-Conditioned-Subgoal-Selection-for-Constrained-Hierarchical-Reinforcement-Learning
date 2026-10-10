"""Einen hierarchischen Lauf (Baseline oder CHRL) ausführen und eine Zusammenfassung (summary.json) schreiben."""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import dataclasses
import json
from pathlib import Path

from chrl.agents.config import load_agent_config
from chrl.config import config_hash, load_config, parse_overrides
from chrl.envs.factory import make_env
from chrl.hiro.config import load_hiro_config
from chrl.runinfo import collect_run_info, write_run_info
from chrl.train.common import clean_previous_attempt, write_summary
from chrl.train.hiro import train_hiro

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--budget", type=float, default=25.0)
    p.add_argument("--episode-len", type=int, default=1000)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--use-budget", action=argparse.BooleanOptionalAction, default=False,
                   help="CHRL: Restbudget b_t / B als Eingabe des High-Levels (ohne: Baseline)")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "base.yaml")
    p.add_argument("--agent-config", type=Path, default=REPO / "configs" / "agent_sac_lag.yaml")
    p.add_argument("--hiro-config", type=Path, default=REPO / "configs" / "hiro.yaml")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Agent-Hyperparameter überschreiben")
    p.add_argument("--hiro-set", action="append", default=[], metavar="KEY=VALUE", help="Hierarchie-Einstellung überschreiben")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--allow-unconstrained", action="store_true",
                   help="Läufe erlauben, in denen der Multiplikator nie aktualisiert wird (nur für Smoke-Tests)")
    args = p.parse_args()

    base = load_config(args.config)
    cfg = load_agent_config(args.agent_config, parse_overrides(args.set))
    hiro_cfg = load_hiro_config(args.hiro_config, parse_overrides(args.hiro_set))
    torch.set_num_threads(base["torch_threads"])

    args.run_dir.mkdir(parents=True, exist_ok=True)
    clean_previous_attempt(args.run_dir)
    run_info = collect_run_info(REPO)
    write_run_info(args.run_dir, run_info)
    agent_cfg, hiro_dict = dataclasses.asdict(cfg), dataclasses.asdict(hiro_cfg)
    (args.run_dir / "agent_config.json").write_text(
        json.dumps({**agent_cfg, "config_hash": config_hash(agent_cfg)}, indent=2), encoding="utf-8")
    (args.run_dir / "hiro_config.json").write_text(
        json.dumps({**hiro_dict, "config_hash": config_hash(hiro_dict)}, indent=2), encoding="utf-8")

    system = "chrl" if args.use_budget else "hiro_baseline"
    wandb_cfg = dict(base.get("wandb", {}))
    if args.no_wandb:
        wandb_cfg["enabled"] = False
    wandb_cfg.update(name=args.run_dir.name, config={
        **agent_cfg, **{f"hiro_{key}": value for key, value in hiro_dict.items()},
        "system": system, "seed": args.seed, "budget": args.budget, "episode_len": args.episode_len})

    env = make_env(base["env_id"], args.episode_len, args.budget)
    try:
        summary = train_hiro(cfg, hiro_cfg, env, args.steps, args.run_dir, args.seed, args.budget, args.use_budget,
                             args.episode_len, wandb_cfg, args.allow_unconstrained)
    finally:
        env.close()
    summary = {
        **summary, "algo": system, "seed": args.seed, "env_id": base["env_id"], "episode_len": args.episode_len,
        "use_budget": args.use_budget, "k": hiro_cfg.k, "goal_scale": hiro_cfg.goal_scale,
        "config_hash": config_hash(agent_cfg), "hiro_config_hash": config_hash(hiro_dict),
        "git_commit": run_info["git_commit"], "git_dirty": run_info["git_dirty"],
    }
    write_summary(args.run_dir, summary, args.steps)
    print(f"RESULT {json.dumps(summary)}")


if __name__ == "__main__":
    main()
