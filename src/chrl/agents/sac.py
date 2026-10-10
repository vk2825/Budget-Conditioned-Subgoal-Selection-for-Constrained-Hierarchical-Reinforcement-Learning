"""SAC-Agent mit optionalem Cost-Critic, Ablauf der Updates wie in OmniSafe 0.5.0 (`ddpg.py`, `sac.py`, `sac_lag.py`).

Je `update`: Reward-Critic, Cost-Critic (nur mit `use_cost`), und jede `policy_delay`-te Aktualisierung ein Actor-Schritt
mit anschließendem Polyak-Update der Ziel-Critics. Der Lagrange-Multiplikator liegt außerhalb und wird als `lam` übergeben.
"""
import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from chrl.agents.config import AgentConfig
from chrl.agents.networks import GaussianActor, QNet


class SACAgent:
    def __init__(self, cfg: AgentConfig, obs_dim: int, act_dim: int, use_cost: bool, seed: int):
        self.cfg = cfg
        self.use_cost = use_cost
        self.update_count = 0
        self._generator = torch.Generator().manual_seed(seed + 1_000_003)  # anderer Strom als die Initialisierung
        # Jedes Netz und jede Schicht startet aus einem eigenen Strom (Seed, Netz, Position): Agenten, die sich nur in
        # der Eingabebreite unterscheiden, sind in allen späteren Schichten gleich, mit oder ohne Cost-Critic.
        def net_seed(net_id: int) -> int:
            return int(np.random.SeedSequence([seed, net_id]).generate_state(1)[0])

        self.actor = GaussianActor(obs_dim, act_dim, cfg.hidden_sizes, cfg.activation, net_seed(0))
        self.reward_critics = nn.ModuleList(
            [QNet(obs_dim, act_dim, cfg.hidden_sizes, cfg.activation, net_seed(1 + i)) for i in range(2)]
        )
        self.cost_critic = QNet(obs_dim, act_dim, cfg.hidden_sizes, cfg.activation, net_seed(3)) if use_cost else None
        self.target_reward_critics = copy.deepcopy(self.reward_critics).requires_grad_(False)
        self.target_cost_critic = copy.deepcopy(self.cost_critic).requires_grad_(False) if use_cost else None

        self._actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self._reward_opt = torch.optim.Adam(self.reward_critics.parameters(), lr=cfg.critic_lr)
        self._cost_opt = torch.optim.Adam(self.cost_critic.parameters(), lr=cfg.critic_lr) if use_cost else None

    # ----- Aktion -----
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action, _ = self.actor.sample(tensor, deterministic, self._generator)
        return action[0].numpy().astype(np.float32)

    # ----- Update -----
    def update(self, batch: dict[str, torch.Tensor], lam: float) -> dict[str, float]:
        cfg = self.cfg
        obs, act, reward, done, next_obs = (batch[key] for key in ("obs", "act", "reward", "done", "next_obs"))
        cost = batch["cost"] if self.use_cost else None  # das kostenblinde Low-Level speichert keine Kosten
        n = obs.shape[0]
        for name, value in (("reward", reward), ("done", done), ("cost", cost)):
            if value is not None and value.shape != (n,):  # (B, 1) würde in den MSE-Zielen still zu (B, B) broadcasten
                raise ValueError(f"Batch-Feld {name} hat die Form {tuple(value.shape)}, erwartet ({n},)")
        if not (math.isfinite(lam) and lam >= 0):
            raise ValueError(f"lam muss endlich und >= 0 sein, ist {lam!r}")
        for name, value in batch.items():
            if not torch.isfinite(value).all():
                raise FloatingPointError(f"Batch-Feld {name} enthält nicht endliche Werte")
        self.update_count += 1
        losses: dict[str, float] = {}

        # Reward-Critic: zwei Netze, Ziel mit stochastischer Folgeaktion und Entropieterm
        with torch.no_grad():
            next_action, next_logp = self.actor.sample(next_obs, False, self._generator)
            next_q = torch.min(*(c(next_obs, next_action) for c in self.target_reward_critics))
            target_r = reward + cfg.gamma * (1 - done) * (next_q - cfg.alpha * next_logp)
        loss_r = sum(F.mse_loss(c(obs, act), target_r) for c in self.reward_critics)
        self._step(self._reward_opt, loss_r, self.reward_critics.parameters())
        losses["loss_reward_critic"] = loss_r.item()

        # Cost-Critic: ein Netz, Ziel mit deterministischer Folgeaktion
        if self.use_cost:
            with torch.no_grad():
                next_det, _ = self.actor.sample(next_obs, True)
                target_c = cost + cfg.gamma * (1 - done) * self.target_cost_critic(next_obs, next_det)
            loss_c = F.mse_loss(self.cost_critic(obs, act), target_c)
            self._step(self._cost_opt, loss_c, self.cost_critic.parameters())
            losses["loss_cost_critic"] = loss_c.item()

        # Actor jede policy_delay-te Aktualisierung, danach Polyak-Update der Ziel-Critics
        if self.update_count % cfg.policy_delay == 0:
            loss_a = self._actor_loss(obs, lam)
            self._step(self._actor_opt, loss_a, self.actor.parameters())
            losses["loss_actor"] = loss_a.item()
            self._polyak(self.reward_critics, self.target_reward_critics)
            if self.use_cost:
                self._polyak(self.cost_critic, self.target_cost_critic)

        bad = {k: v for k, v in losses.items() if not math.isfinite(v)}
        if bad:
            raise FloatingPointError(f"Nicht endliche Verluste: {bad}")
        return losses

    def _actor_loss(self, obs: torch.Tensor, lam: float) -> torch.Tensor:
        """SAC: α·logπ − min Q. Mit Cost-Critic: (α·logπ − min Q + λ·Qc) / (1 + λ) wie OmniSafe SACLag."""
        action, logp = self.actor.sample(obs, False, self._generator)
        q = torch.min(*(c(obs, action) for c in self.reward_critics))
        loss = self.cfg.alpha * logp - q
        if self.use_cost:
            loss = (loss + lam * self.cost_critic(obs, action)) / (1 + lam)
        return loss.mean()

    def _step(self, optimizer: torch.optim.Optimizer, loss: torch.Tensor, params) -> None:
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(params, self.cfg.max_grad_norm)
        optimizer.step()

    def _polyak(self, online: nn.Module, target: nn.Module) -> None:
        tau = self.cfg.polyak
        with torch.no_grad():
            for t, o in zip(target.parameters(), online.parameters()):
                t.mul_(1 - tau).add_(o, alpha=tau)

    # ----- Zustand -----
    def state_dict(self) -> dict:
        state = {
            "actor": self.actor.state_dict(),
            "reward_critics": self.reward_critics.state_dict(),
            "target_reward_critics": self.target_reward_critics.state_dict(),
            "actor_opt": self._actor_opt.state_dict(),
            "reward_opt": self._reward_opt.state_dict(),
            "update_count": self.update_count,
            "generator": self._generator.get_state(),
        }
        if self.use_cost:
            state.update(
                cost_critic=self.cost_critic.state_dict(),
                target_cost_critic=self.target_cost_critic.state_dict(),
                cost_opt=self._cost_opt.state_dict(),
            )
        return copy.deepcopy(state)  # Momentaufnahme, keine lebenden Verweise auf die Parameter

    def load_state_dict(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.reward_critics.load_state_dict(state["reward_critics"])
        self.target_reward_critics.load_state_dict(state["target_reward_critics"])
        self._actor_opt.load_state_dict(state["actor_opt"])
        self._reward_opt.load_state_dict(state["reward_opt"])
        self.update_count = state["update_count"]
        self._generator.set_state(state["generator"])
        if self.use_cost:
            self.cost_critic.load_state_dict(state["cost_critic"])
            self.target_cost_critic.load_state_dict(state["target_cost_critic"])
            self._cost_opt.load_state_dict(state["cost_opt"])
