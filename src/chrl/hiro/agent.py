"""HIRO-artiger Agent: kostenblindes Low-Level (SAC) und High-Level mit Lagrange-Constraint (SAC mit Cost-Critic).

Baseline und CHRL sind derselbe Code. Der Schalter `use_budget` macht die High-Level-Beobachtung um den Eintrag
`b_t / B` breiter, sonst nichts. Beide Systeme starten bei gleichem Seed mit gleichem Low-Level und, bis auf die erste
Schicht, mit gleichem High-Level.
"""
import numpy as np

from chrl.agents.config import AgentConfig
from chrl.agents.sac import SACAgent
from chrl.envs.budget import high_level_obs
from chrl.guards import require_finite
from chrl.hiro.config import HiroConfig
from chrl.hiro.goals import scale_goal

_GOAL_DIM = 2  # (dx, dy); gleichzeitig Aktionsdimension des High-Levels
_ACT_DIM = 2  # Point: Vorwärts- und Drehaktion


class HiroAgent:
    def __init__(self, cfg: AgentConfig, hiro_cfg: HiroConfig, obs_dim: int, use_budget: bool, seed: int):
        self.cfg, self.hiro_cfg, self.use_budget, self.obs_dim = cfg, hiro_cfg, use_budget, obs_dim
        # Unabhängige Seeds je Ebene (nicht seed und seed + 1: Lauf s + 1 würde sonst die Netze von Lauf s wiederholen).
        low_seed, high_seed = (int(np.random.SeedSequence([seed, level]).generate_state(1)[0]) for level in (0, 1))
        self.low = SACAgent(cfg, obs_dim + _GOAL_DIM, _ACT_DIM, use_cost=False, seed=low_seed)
        self.high = SACAgent(cfg, obs_dim + int(use_budget), _GOAL_DIM, use_cost=True, seed=high_seed)

    @property
    def lambda_lr_high(self) -> float:
        """Lernrate des High-Level-Multiplikators je High-Level-Update.

        Er wird nur alle `k` Umgebungsschritte aktualisiert, mal `k` bleibt die größtmögliche Änderung je
        Umgebungsschritt wie im flachen Fall (Herleitung, nicht gemessen).
        """
        return self.cfg.lambda_lr * self.hiro_cfg.k

    def high_obs(self, obs: np.ndarray, remaining: float, budget: float) -> np.ndarray:
        """Beobachtung des High-Levels. Bei `use_budget` steht `b_t / B` als letzter Eintrag dahinter.

        Die Skalierung durch `B` ist Eingabeaufbereitung (Zellen mit verschiedenem Budget bleiben vergleichbar), keine
        zusätzliche Information. `b_t` kann negativ werden und wird nur abgeschnitten, wenn `budget_floor` gesetzt ist
        (dann steht höchstens `budget_floor` als Eingabe nach unten; Umgebung und Auswertung behalten das echte Restbudget).
        """
        if budget <= 0:
            raise ValueError(f"Das Budget muss positiv sein, ist {budget!r}")
        require_finite("High-Level-Beobachtung", observation=obs, remaining=remaining)
        fraction = remaining / budget
        if self.hiro_cfg.budget_floor is not None:
            fraction = max(fraction, self.hiro_cfg.budget_floor)
        return high_level_obs(obs, fraction, self.use_budget)

    def propose_goal(self, high_obs: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """High-Level-Aktion in (-1, 1)^2 (so landet sie im Puffer) und das daraus skalierte Subziel."""
        action = self.high.act(high_obs, deterministic)
        return action, scale_goal(action, self.hiro_cfg.goal_scale)

    def state_dict(self) -> dict:
        return {"low": self.low.state_dict(), "high": self.high.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.low.load_state_dict(state["low"])
        self.high.load_state_dict(state["high"])
