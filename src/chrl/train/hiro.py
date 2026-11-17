"""Hierarchische Trainingsschleife (HIRO-artig). Baseline und CHRL laufen durch dieselbe Schleife, nur `use_budget` ändert
die High-Level-Beobachtung um den Eintrag `b_t / B`.

Ablauf je Segment (`k` Umgebungsschritte): das High-Level wählt ein Subziel, das Low-Level fährt `k` Schritte darauf zu
und lernt dabei bei jedem Schritt (kostenblind, intrinsischer Reward), danach lernt das High-Level einmal aus Segmenten
des Puffers, deren Ziele mit dem aktuellen Low-Level neu zugeordnet werden (Off-Policy-Correction).
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from chrl.agents.config import AgentConfig
from chrl.agents.lagrange import CostWindow, LagrangeMultiplier
from chrl.agents.replay import ReplayBuffer
from chrl.guards import require_finite
from chrl.hiro.agent import HiroAgent
from chrl.hiro.config import HiroConfig
from chrl.hiro.goals import scale_goal
from chrl.hiro.relabel import relabel_arrays
from chrl.hiro.segment import run_segment, validate_horizon
from chrl.omni.runner import summarize_progress
from chrl.train.flat import check_schedule
from chrl.train.logging import ProgressWriter

_ACT_DIM = 2


def _derived(seed: int, stream: int) -> int:
    return int(np.random.SeedSequence([seed, stream]).generate_state(1)[0])


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def _or_nan(value: float | None) -> float:
    return math.nan if value is None else value


def train_hiro(
    cfg: AgentConfig,
    hiro_cfg: HiroConfig,
    env,
    steps: int,
    run_dir: Path,
    seed: int,
    budget: float,
    use_budget: bool,
    episode_len: int,
    wandb_cfg: dict | None = None,
    allow_unconstrained: bool = False,
    agent: HiroAgent | None = None,
    low_buffer: ReplayBuffer | None = None,
    high_buffer: ReplayBuffer | None = None,
) -> dict:
    """Trainiert `steps` Umgebungsschritte, schreibt `progress.csv` und `model.pt` und gibt die Zusammenfassung zurück.

    Zufallsaktionen und Zufallsziele für Segmente, die bis einschließlich `start_learning_steps` beginnen (gröber als im
    flachen Fall: Segment statt Schritt). Das Low-Level lernt nach jedem Umgebungsschritt, das High-Level nach jedem
    Segment. Der Multiplikator wird nach jedem High-Level-Update mit `lambda_lr * k` aktualisiert, sobald
    `epoch > warmup_steps // steps_per_epoch` und mindestens eine Episode abgeschlossen ist. Das Episodenende erkennt die
    Schleife am Zähler (Zeitlimit nach `episode_len` Schritten) oder an `terminated`.
    """
    spe, k = cfg.steps_per_epoch, hiro_cfg.k
    warmup_epochs = check_schedule(cfg, steps, allow_unconstrained)
    validate_horizon(episode_len, k)
    if spe % k:
        raise ValueError(f"Subziel-Intervall k={k} muss die Epochengröße {spe} teilen")
    run_dir.mkdir(parents=True, exist_ok=True)
    obs_dim = env.observation_space.shape[0]
    if agent is None:
        agent = HiroAgent(cfg, hiro_cfg, obs_dim, use_budget, seed)
    elif agent.use_budget != use_budget:
        raise ValueError("Der übergebene Agent passt nicht zu use_budget")
    scale = hiro_cfg.goal_scale
    high_dim = obs_dim + int(use_budget)
    if low_buffer is None:
        low_buffer = ReplayBuffer(cfg.buffer_size, {
            "obs": (obs_dim + 2,), "act": (_ACT_DIM,), "reward": (), "done": (), "next_obs": (obs_dim + 2,)},
            _derived(seed, 3))
    if high_buffer is None:
        high_buffer = ReplayBuffer(max(cfg.buffer_size // k, 1), {
            "obs": (high_dim,), "act": (2,), "reward": (), "cost": (), "done": (), "next_obs": (high_dim,),
            "seg_obs": (k + 1, obs_dim), "seg_acts": (k, _ACT_DIM), "seg_poses": (k + 1, 3), "goal0": (2,),
            "valid_len": ()}, _derived(seed, 4))
    multiplier = LagrangeMultiplier(cfg.lambda_init, agent.lambda_lr_high)
    overshoot_mode = hiro_cfg.cost_signal == "overshoot"
    gated_mode = hiro_cfg.reward_mode == "gated"
    window = {name: CostWindow(cfg.cost_window) for name in ("ret", "cost", "len", "over", "ret_gated")}
    rng = np.random.default_rng(_derived(seed, 1))  # Zufallsziele und Zufallsaktionen (gleich für beide Schalterstellungen)
    relabel_rng = np.random.default_rng(_derived(seed, 2))

    counters = {"step": 0, "intrinsic": 0.0}
    losses: dict[str, list[float]] = defaultdict(list)
    segment_stats: dict[str, list[float]] = defaultdict(list)

    def on_low_transition(transition: dict) -> None:
        index = counters["step"]
        counters["step"] += 1
        counters["intrinsic"] += transition["reward"]
        low_buffer.add(**transition)
        if index > cfg.start_learning_steps:
            for key, value in agent.low.update(low_buffer.sample(cfg.batch_size), 0.0).items():
                losses[f"lo_{key}"].append(value)

    def update_high() -> None:
        batch = high_buffer.sample(cfg.batch_size)
        goals = relabel_arrays(
            agent.low.actor, batch["seg_obs"].numpy(), batch["seg_acts"].numpy(), batch["seg_poses"].numpy(),
            batch["goal0"].numpy(), np.rint(batch["valid_len"].numpy()).astype(int), scale, relabel_rng,
            hiro_cfg.relabel_candidates, hiro_cfg.relabel_std,
        )
        changed = np.any(np.abs(goals - batch["goal0"].numpy()) > 1e-5, axis=1)
        segment_stats["relabel_changed"].append(float(changed.mean()))  # Anteil der wirklich neu zugeordneten Ziele
        batch["act"] = torch.as_tensor(goals / scale, dtype=torch.float32)  # neu zugeordnetes Ziel als Aktion
        for key, value in agent.high.update(batch, multiplier.value).items():
            losses[f"hi_{key}"].append(value)

    episodes_done = 0
    obs, info = env.reset(seed=_derived(seed, 100))  # Layout je Episode nur von Seed und Episodennummer abhängig
    require_finite("Reset", observation=obs)
    pose, remaining = info["pose"], info["budget_remaining"]
    ep_ret = ep_cost = ep_over = ep_ret_gated = 0.0
    ep_steps = 0
    multiplier_values: list[float] = []
    multiplier_updates = 0
    epochs_written = 0
    with ProgressWriter(run_dir / "progress.csv", wandb_cfg) as writer:
        started = time.time()
        while counters["step"] < steps:
            start_step = counters["step"]
            epoch = start_step // spe
            random_phase = start_step <= cfg.start_learning_steps
            high_obs = agent.high_obs(obs, remaining, budget)
            if random_phase:
                goal = scale_goal(rng.uniform(-1.0, 1.0, size=2), scale)
            else:
                _, goal = agent.propose_goal(high_obs)
            require_finite(f"Schritt {start_step}", subgoal=goal)

            counters["intrinsic"] = 0.0
            seg = run_segment(env, agent.low, obs, pose, goal, k, rng, random_phase, on_low_transition)
            valid = seg.valid_len
            high_next = agent.high_obs(seg.obs[valid], seg.budget_after, budget)
            high_reward = seg.gated_reward_sum if gated_mode else seg.reward_sum
            high_buffer.add(
                obs=high_obs, act=goal / scale, reward=high_reward, cost=seg.overshoot if overshoot_mode else seg.cost_sum,
                done=float(seg.terminated), next_obs=high_next, seg_obs=seg.obs, seg_acts=seg.acts, seg_poses=seg.poses,
                goal0=goal, valid_len=float(valid),
            )
            segment_stats["goal_dist"].append(float(np.linalg.norm(goal)))
            segment_stats["intrinsic"].append(counters["intrinsic"])
            segment_stats["reach"].append(float(np.linalg.norm(seg.goals[valid]) < 0.5 * np.linalg.norm(goal)))

            ep_ret, ep_cost, ep_steps = ep_ret + seg.reward_sum, ep_cost + seg.cost_sum, ep_steps + valid
            ep_over += seg.overshoot
            if gated_mode:
                ep_ret_gated += high_reward
            if abs(seg.budget_after - (budget - ep_cost)) > 1e-6 * max(1.0, abs(budget)):
                raise RuntimeError(
                    f"Restbudget {seg.budget_after:g} der Umgebung passt nicht zu Budget {budget:g} minus Kosten {ep_cost:g}")
            if seg.terminated or ep_steps >= episode_len:
                window["ret"].add(ep_ret)
                window["cost"].add(ep_cost)
                window["len"].add(ep_steps)
                window["over"].add(ep_over)
                if gated_mode:
                    window["ret_gated"].add(ep_ret_gated)
                ep_ret = ep_cost = ep_over = ep_ret_gated = 0.0
                ep_steps = 0
                episodes_done += 1
                obs, info = env.reset(seed=_derived(seed, 100 + episodes_done))
                require_finite(f"Schritt {counters['step']} (Reset)", observation=obs)
                pose, remaining = info["pose"], info["budget_remaining"]
            else:
                obs, pose, remaining = seg.obs[valid], tuple(float(x) for x in seg.poses[valid]), seg.budget_after

            if start_step > cfg.start_learning_steps:
                update_high()
                if epoch > warmup_epochs:
                    jc = window["over" if overshoot_mode else "cost"].mean()
                    if jc is not None:
                        multiplier.update(jc, hiro_cfg.overshoot_limit_frac * budget if overshoot_mode else budget)
                        multiplier_updates += 1
            multiplier_values.append(multiplier.value)

            while counters["step"] >= (epochs_written + 1) * spe:
                row = {
                    "Train/Epoch": epochs_written,
                    "TotalEnvSteps": counters["step"],
                    "Metrics/EpRet": _or_nan(window["ret"].mean()),
                    "Metrics/EpCost": _or_nan(window["cost"].mean()),
                    "Metrics/EpLen": _or_nan(window["len"].mean()),
                    "Metrics/LagrangeMultiplier": _mean(multiplier_values),
                    "Metrics/LagrangeUpdates": multiplier_updates,
                    "Hi/GoalDist": _mean(segment_stats["goal_dist"]),
                    "Lo/IntrinsicRet": _mean(segment_stats["intrinsic"]),
                    "Lo/ReachRate": _mean(segment_stats["reach"]),
                    "Hi/RelabelChanged": _mean(segment_stats["relabel_changed"]),
                    "Hi/CostCriticLoss": _mean(losses["hi_loss_cost_critic"]),
                    "Hi/Loss_reward_critic": _mean(losses["hi_loss_reward_critic"]),
                    "Hi/Loss_pi": _mean(losses["hi_loss_actor"]),
                    "Lo/Loss_reward_critic": _mean(losses["lo_loss_reward_critic"]),
                    "Lo/Loss_pi": _mean(losses["lo_loss_actor"]),
                    "Time/Total": time.time() - started,
                }
                if overshoot_mode:
                    row["Metrics/EpOvershoot"] = _or_nan(window["over"].mean())
                if gated_mode:
                    row["Metrics/EpRetGated"] = _or_nan(window["ret_gated"].mean())
                writer.write_epoch(row)
                multiplier_values.clear()
                multiplier_updates = 0
                segment_stats.clear()
                losses.clear()
                epochs_written += 1

    torch.save(agent.state_dict(), run_dir / "model.pt")
    return summarize_progress(run_dir / "progress.csv", budget)
