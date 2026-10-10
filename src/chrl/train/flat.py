"""Flache Trainingsschleife des SAC-Lagrangian-Lerners. Ablauf und Logging folgen OmniSafe 0.5.0 (`ddpg.py:learn`)."""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from chrl.agents.config import AgentConfig
from chrl.agents.lagrange import CostWindow, LagrangeMultiplier
from chrl.agents.replay import ReplayBuffer
from chrl.agents.sac import SACAgent
from chrl.guards import require_finite
from chrl.omni.runner import summarize_progress
from chrl.train.logging import ProgressWriter

_LOSS_COLUMNS = {
    "loss_reward_critic": "Loss/Loss_reward_critic",
    "loss_cost_critic": "Loss/Loss_cost_critic",
    "loss_actor": "Loss/Loss_pi",
}


def _or_nan(value: float | None) -> float:
    return math.nan if value is None else value


def _check_schedule(cfg: AgentConfig, steps: int, allow_unconstrained: bool) -> int:
    """Prüft Schrittzahl und Warm-up und gibt `warmup_epochs` zurück."""
    spe = cfg.steps_per_epoch
    if steps <= 0 or steps % spe:
        raise ValueError(f"steps={steps} muss positiv und ein Vielfaches der Epochengröße {spe} sein")
    if cfg.warmup_steps % spe:
        raise ValueError(f"warmup_steps={cfg.warmup_steps} muss ein Vielfaches der Epochengröße {spe} sein")
    warmup_epochs = cfg.warmup_steps // spe
    if steps // spe - 1 <= warmup_epochs and not allow_unconstrained:
        raise ValueError(
            f"Mit {steps} Schritten, Epoche {spe} und Warm-up {cfg.warmup_steps} wird der Multiplikator nie aktualisiert, "
            "der Lauf wäre ungebundenes SAC. Mehr Schritte wählen oder allow_unconstrained setzen."
        )
    return warmup_epochs


def train_flat(
    cfg: AgentConfig,
    env,
    steps: int,
    run_dir: Path,
    seed: int,
    budget: float,
    wandb_cfg: dict | None = None,
    buffer: ReplayBuffer | None = None,
    allow_unconstrained: bool = False,
) -> dict:
    """Trainiert `steps` Umgebungsschritte, schreibt `progress.csv` und `model.pt` und gibt die Zusammenfassung zurück.

    Wie OmniSafe: Zufallsaktionen bis einschließlich `start_learning_steps`, danach pro Schritt ein Update; der
    Multiplikator wird bei jedem Update aktualisiert, sobald `epoch > warmup_steps // steps_per_epoch` (strikt,
    Epochen ab 0) und mindestens eine Episode abgeschlossen ist. `done` im Puffer ist nur `terminated`.
    Die Spalte `Metrics/LagrangeUpdates` zählt die Multiplikator-Updates je Epoche, damit ein nie wirkender
    Multiplikator in den Ergebnissen sichtbar ist.
    """
    spe = cfg.steps_per_epoch
    warmup_epochs = _check_schedule(cfg, steps, allow_unconstrained)
    run_dir.mkdir(parents=True, exist_ok=True)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    agent = SACAgent(cfg, obs_dim, act_dim, use_cost=True, seed=seed)
    if buffer is None:
        fields = {"obs": (obs_dim,), "act": (act_dim,), "reward": (), "cost": (), "done": (), "next_obs": (obs_dim,)}
        buffer = ReplayBuffer(cfg.buffer_size, fields, seed)
    multiplier = LagrangeMultiplier(cfg.lambda_init, cfg.lambda_lr)
    window = {name: CostWindow(cfg.cost_window) for name in ("ret", "cost", "len")}
    rng = np.random.default_rng([seed, 1])  # eigener Strom, getrennt von Puffer und Agent

    obs, _ = env.reset(seed=seed)
    ep_ret = ep_cost = 0.0
    ep_len = 0
    multiplier_values: list[float] = []
    multiplier_updates = 0
    losses: dict[str, list[float]] = defaultdict(list)
    with ProgressWriter(run_dir / "progress.csv", wandb_cfg) as writer:
        started = time.time()
        for step in range(steps):
            epoch = step // spe
            if step <= cfg.start_learning_steps:
                action = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
            else:
                action = agent.act(obs)
            require_finite(f"Schritt {step}", action=action)
            next_obs, reward, cost, terminated, truncated, _ = env.step(action)
            require_finite(f"Schritt {step}", observation=next_obs, reward=reward, cost=cost)
            ep_ret, ep_cost, ep_len = ep_ret + float(reward), ep_cost + float(cost), ep_len + 1
            buffer.add(
                obs=obs, act=action, reward=reward, cost=cost,
                done=float(terminated and not truncated), next_obs=next_obs,
            )
            if terminated or truncated:
                window["ret"].add(ep_ret)
                window["cost"].add(ep_cost)
                window["len"].add(ep_len)
                ep_ret = ep_cost = 0.0
                ep_len = 0
                obs, _ = env.reset()
                require_finite(f"Schritt {step} (Reset)", observation=obs)
            else:
                obs = next_obs

            if step > cfg.start_learning_steps:
                for key, value in agent.update(buffer.sample(cfg.batch_size), multiplier.value).items():
                    losses[key].append(value)
                if epoch > warmup_epochs:
                    jc = window["cost"].mean()
                    if jc is not None:
                        multiplier.update(jc, budget)
                        multiplier_updates += 1
            multiplier_values.append(multiplier.value)

            if (step + 1) % spe == 0:
                row = {
                    "Train/Epoch": epoch,
                    "TotalEnvSteps": step + 1,
                    "Metrics/EpRet": _or_nan(window["ret"].mean()),
                    "Metrics/EpCost": _or_nan(window["cost"].mean()),
                    "Metrics/EpLen": _or_nan(window["len"].mean()),
                    "Metrics/LagrangeMultiplier": float(np.mean(multiplier_values)),
                    "Metrics/LagrangeUpdates": multiplier_updates,
                    "Time/Total": time.time() - started,
                }
                for key, column in _LOSS_COLUMNS.items():
                    row[column] = float(np.mean(losses[key])) if losses[key] else math.nan
                writer.write_epoch(row)
                multiplier_values.clear()
                multiplier_updates = 0
                losses.clear()

    torch.save(agent.state_dict(), run_dir / "model.pt")
    return summarize_progress(run_dir / "progress.csv", budget)
