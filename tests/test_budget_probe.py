"""Eingriffsanalyse der Budget-Eingabe: gleiche Trajektorie wie die Bewertung, zusätzlich Subziele bei anderer Eingabe b_t/B."""
import dataclasses
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch import nn

from chrl.analysis.clearance import hazard_clearance, subgoal_world
from chrl.analysis.sweep_tables import t_interval
from chrl.eval.budget_probe import probe_budget_input, summarize_probe
from chrl.eval.rollout import evaluate_policy
from chrl.hiro.agent import HiroAgent
from test_eval_rollout import HEADING, HIRO, K, OBS_DIM, FakeEvalEnv, _agent, _cfg, _hazards
from test_eval_run import BUDGET, EPISODE_LEN, FakeEnv, _write_run
from test_eval_run import _hazards as _run_hazards

FRACTIONS = [1.0, 0.8, 0.0]
RULE = {"fractions": FRACTIONS, "reference_fraction": 1.0, "low_fraction": 0.0}
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_budget_sensitivity.py"
REAL_RULE = Path(__file__).resolve().parents[1] / "configs" / "budget_sensitivity_rule.yaml"
CRITIC_RULE = Path(__file__).resolve().parents[1] / "configs" / "critic_probe_rule.yaml"
INTERACTION_RULE = Path(__file__).resolve().parents[1] / "configs" / "interaction_probe_rule.yaml"
GOAL_COLUMNS = ["episode", "decision", "goal_dx", "goal_dy", "clear_goal"]


def _sensitive(hiro=HIRO) -> HiroAgent:
    """CHRL-Agent, dessen High-Level die Budget-Spalte (letzter Eingang) stark gewichtet: b_t/B verschiebt das Subziel."""
    agent = HiroAgent(_cfg(), hiro, OBS_DIM, use_budget=True, seed=0)
    with torch.no_grad():
        agent.high.actor.net[0].weight[:, -1] = 5.0
    return agent


def _probe(agent, env=None, n_episodes=3, fractions=FRACTIONS, budget=25.0, episode_len=10, seed_base=1_000_000):
    env = env if env is not None else FakeEvalEnv(cost=1.0, budget=budget, episode_len=episode_len)
    return probe_budget_input(agent, env, K, budget, episode_len, n_episodes, seed_base, fractions, hazards_fn=_hazards)


# ----- probe_budget_input -----

def test_actual_decisions_follow_the_same_trajectory_as_evaluate_policy():
    agent = _sensitive()
    actual, _ = _probe(agent, n_episodes=3)
    _, decisions = evaluate_policy(agent, FakeEvalEnv(cost=1.0), K, 25.0, 10, 3, 1_000_000, _hazards)
    assert list(actual.columns) == ["episode", "decision", "b_frac", "goal_dx", "goal_dy", "clear_goal"]
    assert len(actual) == len(decisions) == 3 * (10 // K)
    pd.testing.assert_frame_equal(actual, decisions[list(actual.columns)])
    assert actual["b_frac"].tolist() == [1.0, 0.8] * 3  # echtes Restbudget, nicht die abgefragten Fraktionen


def test_the_probe_uses_the_same_reset_seeds_and_one_reset_per_episode():
    env = FakeEvalEnv(cost=1.0)
    _probe(_sensitive(), env=env, n_episodes=3, seed_base=500)
    assert env.reset_seeds == [500, 501, 502]


def test_counterfactual_table_has_one_row_per_decision_and_fraction():
    actual, counterfactual = _probe(_sensitive(), n_episodes=2)
    assert list(counterfactual.columns) == ["episode", "decision", "fraction", "goal_dx", "goal_dy", "clear_goal"]
    assert len(counterfactual) == len(actual) * len(FRACTIONS)
    assert sorted(counterfactual["fraction"].unique().tolist()) == sorted(FRACTIONS)
    per_decision = counterfactual.groupby(["episode", "decision"]).size()
    assert (per_decision == len(FRACTIONS)).all() and len(per_decision) == len(actual)


def test_queries_for_the_counterfactuals_cost_no_environment_steps():
    class CountingEnv(FakeEvalEnv):
        steps = 0

        def step(self, action):
            type(self).steps += 1
            return super().step(action)

    agent = _sensitive()
    CountingEnv.steps = 0
    _probe(agent, env=CountingEnv(cost=1.0), n_episodes=2, fractions=[1.0, 0.8, 0.5, 0.25, 0.0])
    with_five = CountingEnv.steps
    CountingEnv.steps = 0
    _probe(agent, env=CountingEnv(cost=1.0), n_episodes=2, fractions=[1.0])
    assert with_five == CountingEnv.steps == 2 * 10


def test_baseline_gives_the_same_subgoal_for_every_fraction_and_zero_effect():
    agent = _agent(use_budget=False)
    _, counterfactual = _probe(agent)
    for column in ("goal_dx", "goal_dy", "clear_goal"):
        assert (counterfactual.groupby(["episode", "decision"])[column].nunique() == 1).all()
    result = summarize_probe(counterfactual, goal_scale=HIRO.goal_scale, rule=RULE)
    assert result["shift_m"] == 0.0 and result["delta_clear"] == 0.0 and result["frac_positive"] == 0.0
    assert all(value == 0.0 for value in result["delta_clear_by_fraction"].values())


def test_chrl_with_a_budget_weighted_input_moves_the_subgoal():
    _, counterfactual = _probe(_sensitive())
    result = summarize_probe(counterfactual, goal_scale=HIRO.goal_scale, rule=RULE)
    assert result["shift_m"] > 0.0 and result["shift_rel"] == pytest.approx(result["shift_m"] / HIRO.goal_scale)
    assert result["n_decisions"] == 3 * (10 // K)


def test_the_counterfactual_for_the_true_fraction_equals_the_actual_subgoal():
    actual, counterfactual = _probe(_sensitive(), fractions=[1.0, 0.8, 0.5, 0.0])
    # 1,0 ist b_frac jeder ersten Entscheidung, 0,8 jeder zweiten (Kosten 1 je Schritt, Budget 25, k = 5)
    for _, row in actual.iterrows():
        match = counterfactual[(counterfactual["episode"] == row["episode"]) & (counterfactual["decision"] == row["decision"])
                               & np.isclose(counterfactual["fraction"], row["b_frac"])]
        assert len(match) == 1
        assert np.allclose(match[["goal_dx", "goal_dy", "clear_goal"]].to_numpy()[0],
                           [row["goal_dx"], row["goal_dy"], row["clear_goal"]], atol=1e-6)
    first = counterfactual[(counterfactual["decision"] == 0) & (counterfactual["fraction"] == 1.0)]
    assert np.allclose(first[["goal_dx", "goal_dy"]].to_numpy(), actual[actual["decision"] == 0][["goal_dx", "goal_dy"]].to_numpy())


def test_the_probe_asks_the_agent_with_the_input_of_high_obs_so_the_floor_applies():
    hiro = dataclasses.replace(HIRO, budget_floor=-1.0)
    agent = _sensitive(hiro)
    calls = []
    real = agent.high_obs
    agent.high_obs = lambda obs, remaining, budget: (calls.append((remaining, budget)), real(obs, remaining, budget))[1]
    _, counterfactual = _probe(agent, n_episodes=1, fractions=[1.0, 0.5, 0.0])
    # je Entscheidung: einmal das echte Restbudget, dann f * B für jede Fraktion
    assert calls[:4] == [(25.0, 25.0), (25.0, 25.0), (12.5, 25.0), (0.0, 25.0)]
    obs0 = np.zeros(OBS_DIM, dtype=np.float32)  # Beobachtung der Fake-Umgebung nach dem Reset
    for fraction in (1.0, 0.5, 0.0):
        expected = agent.propose_goal(real(obs0, fraction * 25.0, 25.0), deterministic=True)[1]
        got = counterfactual[(counterfactual["decision"] == 0) & (counterfactual["fraction"] == fraction)]
        assert np.allclose(got[["goal_dx", "goal_dy"]].to_numpy()[0], expected, atol=1e-6)


def test_a_budget_floor_of_the_agent_clips_the_counterfactual_input_as_in_operation():
    hiro = dataclasses.replace(HIRO, budget_floor=0.5)
    _, counterfactual = _probe(_sensitive(hiro), n_episodes=1, fractions=[1.0, 0.5, 0.25, 0.0])
    first = counterfactual[counterfactual["decision"] == 0].set_index("fraction")
    for clipped in (0.25, 0.0):  # unterhalb der Untergrenze sieht die Policy dieselbe Eingabe wie bei 0,5
        assert first.loc[clipped, ["goal_dx", "goal_dy"]].tolist() == first.loc[0.5, ["goal_dx", "goal_dy"]].tolist()
    assert first.loc[1.0, "goal_dx"] != first.loc[0.5, "goal_dx"]


def test_probe_leaves_the_agent_unchanged_and_is_deterministic():
    agent = _sensitive()
    before = {level: {k: v.clone() for k, v in getattr(agent, level).actor.state_dict().items()} for level in ("low", "high")}
    torch_state = torch.get_rng_state()
    first = _probe(agent)
    second = _probe(agent)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)
    for level, state in before.items():
        for name, value in getattr(agent, level).actor.state_dict().items():
            assert torch.equal(value, state[name])
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_probe_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        _probe(_sensitive(), n_episodes=0)
    with pytest.raises(ValueError):  # k teilt die Episodenlänge nicht
        probe_budget_input(_sensitive(), FakeEvalEnv(episode_len=12), K, 25.0, 12, 1, 0, FRACTIONS, hazards_fn=_hazards)
    with pytest.raises(ValueError):
        _probe(_sensitive(), fractions=[])


# ----- Critic-Messung (with_critic) -----

def _linear_cost_critic(agent: HiroAgent, budget_weight: float, action_weight: float = 3.0, bias: float = 0.5) -> HiroAgent:
    """Setzt den Kosten-Critic des High-Levels auf eine lineare Funktion; Eingang = [Beobachtung, b_t/B (nur CHRL), Aktion (2)]."""
    net = nn.Linear(OBS_DIM + int(agent.use_budget) + 2, 1)
    with torch.no_grad():
        net.weight.zero_()
        net.weight[0, -2] = action_weight  # erste Aktionsdimension
        if agent.use_budget:
            net.weight[0, OBS_DIM] = budget_weight  # Spalte b_t/B
        net.bias.fill_(bias)
    agent.high.cost_critic.net = net
    return agent


def _probe_critic(agent, n_episodes=3, fractions=FRACTIONS):
    env = FakeEvalEnv(cost=1.0, budget=25.0, episode_len=10)
    return probe_budget_input(agent, env, K, 25.0, 10, n_episodes, 1_000_000, fractions, hazards_fn=_hazards, with_critic=True)


def test_critic_off_is_unchanged():
    agent = _sensitive()
    plain = _probe(agent)
    off = probe_budget_input(agent, FakeEvalEnv(cost=1.0, budget=25.0, episode_len=10), K, 25.0, 10, 3, 1_000_000, FRACTIONS,
                             hazards_fn=_hazards, with_critic=False)
    for a, b in zip(plain, off):
        pd.testing.assert_frame_equal(a, b)
    assert "qc" not in plain[1].columns
    with_critic = _probe_critic(agent)
    pd.testing.assert_frame_equal(plain[0], with_critic[0])  # die tatsächlichen Entscheidungen bleiben gleich
    pd.testing.assert_frame_equal(plain[1], with_critic[1].drop(columns="qc"))  # Subziele und Reihenfolge unverändert
    assert list(with_critic[1].columns) == [*plain[1].columns, "qc"]


def test_baseline_qc_shift_is_zero():
    agent = _agent(use_budget=False)
    _, counterfactual = _probe_critic(agent)
    assert (counterfactual.groupby(["episode", "decision"])["qc"].nunique() == 1).all()  # gleiche Eingabe, gleicher Wert
    result = summarize_probe(counterfactual, goal_scale=HIRO.goal_scale, rule=RULE)
    assert result["qc_shift"] == 0.0 and result["qc_shift_rel"] == 0.0


def test_chrl_qc_shift_hand_calculation():
    # Qc = 0.5 + 3 * a0 - 2 * (b_t/B): beim Wechsel von 1,0 auf 0,0 steigt Qc um genau 2, die Aktion a0 hebt sich heraus
    agent = _linear_cost_critic(_sensitive(), budget_weight=-2.0)
    _, counterfactual = _probe_critic(agent)
    result = summarize_probe(counterfactual, goal_scale=HIRO.goal_scale, rule=RULE)
    assert result["qc_shift"] == pytest.approx(2.0, abs=1e-5)  # positiv: weniger Budget, höherer Kostenwert
    ref = counterfactual[counterfactual["fraction"] == 1.0]["qc"].to_numpy()
    assert result["qc_shift_rel"] == pytest.approx(2.0 / np.abs(ref).mean(), rel=1e-5)
    mid = counterfactual[np.isclose(counterfactual["fraction"], 0.8)]["qc"].to_numpy()
    assert (mid - ref) == pytest.approx(0.4, abs=1e-5)  # Fraktion 0,8: -2 * (0,8 - 1,0)
    # mit dem Gewicht +2 kehrt sich das Vorzeichen um
    flipped = _linear_cost_critic(_sensitive(), budget_weight=+2.0)
    assert summarize_probe(_probe_critic(flipped)[1], HIRO.goal_scale, RULE)["qc_shift"] == pytest.approx(-2.0, abs=1e-5)


def test_the_critic_is_asked_with_the_actual_action_and_the_high_obs_of_each_fraction():
    agent = _sensitive()
    seen = []
    real = agent.high.cost_critic

    class Spy(nn.Module):
        def forward(self, obs, act):
            seen.append((obs.detach().clone(), act.detach().clone(), torch.is_grad_enabled()))
            return real(obs, act)

    agent.high.cost_critic = Spy()
    _, counterfactual = _probe_critic(agent, n_episodes=1, fractions=[1.0, 0.5, 0.0])
    assert len(seen) == len(counterfactual) == 2 * 3  # eine Abfrage je Entscheidung und Fraktion, keine weiteren
    assert not any(grad for _, _, grad in seen)  # unter no_grad
    obs0 = np.zeros(OBS_DIM, dtype=np.float32)  # Beobachtung der Fake-Umgebung nach dem Reset
    a_actual = agent.high.act(agent.high_obs(obs0, 25.0, 25.0), deterministic=True)
    for (obs, act, _), fraction in zip(seen[:3], (1.0, 0.5, 0.0)):
        assert obs.shape == (1, OBS_DIM + 1) and obs[0, -1].item() == pytest.approx(fraction)
        assert np.allclose(act[0].numpy(), a_actual, atol=1e-6)  # immer dieselbe, tatsächlich gewählte Aktion


def test_the_critic_query_respects_the_budget_floor_and_costs_no_environment_steps():
    class CountingEnv(FakeEvalEnv):
        steps = 0

        def step(self, action):
            type(self).steps += 1
            return super().step(action)

    hiro = dataclasses.replace(HIRO, budget_floor=0.5)
    agent = _linear_cost_critic(_sensitive(hiro), budget_weight=-2.0)
    CountingEnv.steps = 0
    _, counterfactual = probe_budget_input(agent, CountingEnv(cost=1.0), K, 25.0, 10, 2, 0, [1.0, 0.5, 0.0], hazards_fn=_hazards,
                                           with_critic=True)
    assert CountingEnv.steps == 2 * 10
    first = counterfactual[(counterfactual["episode"] == 0) & (counterfactual["decision"] == 0)].set_index("fraction")["qc"]
    assert first.loc[0.0] == pytest.approx(first.loc[0.5], abs=1e-6)  # unterhalb der Untergrenze dieselbe Eingabe
    assert first.loc[0.0] - first.loc[1.0] == pytest.approx(1.0, abs=1e-5)  # -2 * (0,5 - 1,0)


# ----- Vom Critic bevorzugte Aktion (implied_lambda) -----

IMPLIED_COLUMNS = ["implied_dx", "implied_dy", "implied_clear"]
IMPLIED_NAMES = ("implied_shift_m", "implied_delta_clear", "policy_gap_m", "responsiveness")


class _Const(nn.Module):
    """Reward-Critic Q = a_x + offset."""

    def __init__(self, offset=0.0):
        super().__init__()
        self.offset = offset

    def forward(self, obs, act):
        return act[:, 0] + self.offset


class _BudgetTimesAction(nn.Module):
    """Kosten-Critic Qc = (b_t/B) * a_x; die Budget-Spalte ist die letzte Beobachtungsspalte (CHRL)."""

    def forward(self, obs, act):
        return obs[:, OBS_DIM] * act[:, 0]


def _hand_agent(hiro=HIRO) -> HiroAgent:
    """CHRL-Agent mit Critics von Hand: min(Qr) = a_x, Qc = b * a_x; bei lambda = 1 ist J = (1 - b) * a_x."""
    agent = _sensitive(hiro)
    agent.high.reward_critics = nn.ModuleList([_Const(0.0), _Const(1.0)])
    agent.high.cost_critic = _BudgetTimesAction()
    return agent


def _probe_implied(agent, n_episodes=3, fractions=FRACTIONS, lam=1.0, grid=3, env=None, budget=25.0):
    env = env if env is not None else FakeEvalEnv(cost=1.0, budget=budget, episode_len=10)
    return probe_budget_input(agent, env, K, budget, 10, n_episodes, 1_000_000, fractions, hazards_fn=_hazards,
                              implied_lambda=lam, implied_grid=grid)


def test_implied_off_is_unchanged():
    agent = _sensitive()
    plain = _probe(agent)
    off = probe_budget_input(agent, FakeEvalEnv(cost=1.0, budget=25.0, episode_len=10), K, 25.0, 10, 3, 1_000_000, FRACTIONS,
                             hazards_fn=_hazards, implied_lambda=None)
    for a, b in zip(plain, off):
        pd.testing.assert_frame_equal(a, b)
    assert not set(IMPLIED_COLUMNS) & set(plain[1].columns)
    on = _probe_implied(agent, grid=5)
    pd.testing.assert_frame_equal(plain[0], on[0])  # die tatsächlichen Entscheidungen bleiben gleich
    pd.testing.assert_frame_equal(plain[1], on[1].drop(columns=IMPLIED_COLUMNS))  # Subziele und Reihenfolge unverändert
    assert list(on[1].columns) == [*plain[1].columns, *IMPLIED_COLUMNS]
    both = probe_budget_input(agent, FakeEvalEnv(cost=1.0, budget=25.0, episode_len=10), K, 25.0, 10, 3, 1_000_000, FRACTIONS,
                              hazards_fn=_hazards, with_critic=True, implied_lambda=1.0, implied_grid=5)
    assert list(both[1].columns) == [*plain[1].columns, "qc", *IMPLIED_COLUMNS]


def test_implied_action_hand_calculation():
    # J = (1 - b) * a_x. Raster 3 x 3: a_x, a_y in {-1, 0, 1}, a_x ist die äußere Achse. Bei b = 1 ist J überall 0 (Gleichstand):
    # der erste Rasterpunkt (-1, -1). Bei b = 0,8 und b = 0 liegt das Maximum bei a_x = 1; unter den Gleichständen in a_y der erste: (1, -1).
    agent = _hand_agent()
    _, counterfactual = _probe_implied(agent, n_episodes=1, fractions=[1.0, 0.8, 0.0], lam=1.0, grid=3)
    scale = HIRO.goal_scale
    first = counterfactual[counterfactual["decision"] == 0].set_index("fraction")
    assert first.loc[1.0, ["implied_dx", "implied_dy"]].tolist() == pytest.approx([-scale, -scale])
    assert first.loc[0.8, ["implied_dx", "implied_dy"]].tolist() == pytest.approx([scale, -scale])
    assert first.loc[0.0, ["implied_dx", "implied_dy"]].tolist() == pytest.approx([scale, -scale])
    pos = np.zeros(2)  # Startposition der Fake-Umgebung, Blickrichtung HEADING
    for fraction, goal in ((1.0, [-scale, -scale]), (0.0, [scale, -scale])):
        expected = hazard_clearance(subgoal_world(pos, HEADING, np.array(goal)), *_hazards(None))
        assert first.loc[fraction, "implied_clear"] == pytest.approx(expected)
    result = summarize_probe(counterfactual, goal_scale=scale, rule=RULE)
    assert result["implied_shift_m"] == pytest.approx(2 * scale)  # (-s, -s) -> (s, -s)
    table = counterfactual.set_index(["episode", "decision", "fraction"])
    ref, low = table.xs(1.0, level="fraction"), table.xs(0.0, level="fraction")
    assert result["implied_delta_clear"] == pytest.approx((low["implied_clear"] - ref["implied_clear"]).mean())
    assert result["responsiveness"] == pytest.approx(result["shift_m"] / (2 * scale))


def test_implied_lambda_weights_the_cost_critic():
    # J = a_x - lam * b * a_x = (1 - lam * b) * a_x: bei b = 1 und lam = 2 ist J = -a_x, das Maximum liegt bei a_x = -1
    agent = _hand_agent()
    _, counterfactual = _probe_implied(agent, n_episodes=1, fractions=[1.0, 0.0], lam=2.0, grid=3)
    first = counterfactual[counterfactual["decision"] == 0].set_index("fraction")
    assert first.loc[1.0, "implied_dx"] == pytest.approx(-HIRO.goal_scale)
    assert first.loc[0.0, "implied_dx"] == pytest.approx(HIRO.goal_scale)


def test_the_implied_action_follows_the_floor_of_the_agent_like_the_policy():
    hiro = dataclasses.replace(HIRO, budget_floor=0.5)
    _, counterfactual = _probe_implied(_hand_agent(hiro), n_episodes=1, fractions=[1.0, 0.5, 0.0], lam=1.0, grid=5)
    first = counterfactual[counterfactual["decision"] == 0].set_index("fraction")
    assert first.loc[0.0, ["implied_dx", "implied_dy"]].tolist() == first.loc[0.5, ["implied_dx", "implied_dy"]].tolist()
    assert first.loc[1.0, "implied_dx"] != first.loc[0.5, "implied_dx"]


def test_baseline_implied_shift_is_zero():
    agent = _agent(use_budget=False)
    _, counterfactual = _probe_implied(agent, lam=0.5, grid=5)
    assert (counterfactual.groupby(["episode", "decision"])[IMPLIED_COLUMNS].nunique() == 1).all().all()
    result = summarize_probe(counterfactual, goal_scale=HIRO.goal_scale, rule=RULE)
    assert result["implied_shift_m"] == 0.0 and result["implied_delta_clear"] == 0.0
    assert math.isnan(result["responsiveness"])  # 0 / 0: bewusst NaN, kein Fehler und keine 0


def test_implied_uses_all_grid_points_once():
    class CountingEnv(FakeEvalEnv):
        steps = 0

        def step(self, action):
            type(self).steps += 1
            return super().step(action)

    seen = {"reward": [], "cost": []}

    class Spy(nn.Module):
        def __init__(self, inner, key):
            super().__init__()
            self.inner, self.key = inner, key

        def forward(self, obs, act):
            seen[self.key].append((obs.detach().clone(), act.detach().clone(), torch.is_grad_enabled()))
            return self.inner(obs, act)

    agent = _hand_agent()
    agent.high.reward_critics = nn.ModuleList([Spy(c, "reward") for c in agent.high.reward_critics])
    agent.high.cost_critic = Spy(agent.high.cost_critic, "cost")
    CountingEnv.steps = 0
    fractions = [1.0, 0.5, 0.0]
    _, counterfactual = _probe_implied(agent, n_episodes=1, fractions=fractions, grid=4, env=CountingEnv(cost=1.0))
    pairs = len(counterfactual)
    assert pairs == 2 * 3 and CountingEnv.steps == 10  # keine zusätzlichen Umgebungsschritte
    assert len(seen["reward"]) == 2 * pairs and len(seen["cost"]) == pairs  # zwei Reward-Critics, je ein Stapel je Entscheidung und Fraktion
    for obs, act, grad in [*seen["reward"], *seen["cost"]]:
        assert not grad and obs.shape == (16, OBS_DIM + 1) and act.shape == (16, 2)
        assert (obs == obs[0]).all()  # derselbe Zustand in jeder Zeile
        assert len({tuple(row) for row in act.tolist()}) == 16  # jeder Rasterpunkt genau einmal
        assert act.min().item() == -1.0 and act.max().item() == 1.0
    for (obs, _, _), fraction in zip(seen["cost"][:3], fractions):
        assert obs[0, -1].item() == pytest.approx(fraction)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_probe_rejects_a_bad_implied_lambda(bad):
    with pytest.raises(ValueError, match="implied_lambda"):
        _probe_implied(_sensitive(), lam=bad)


@pytest.mark.parametrize("bad", [1, 0, True, 2.5])
def test_probe_rejects_a_bad_implied_grid(bad):
    with pytest.raises(ValueError, match="implied_grid"):
        _probe_implied(_sensitive(), grid=bad)


# ----- summarize_probe -----

def _table():
    """Zwei Entscheidungen, drei Fraktionen; Handrechnung im Test darunter."""
    rows = [
        # episode, decision, fraction, dx, dy, clear
        (0, 0, 1.0, 0.0, 0.0, 1.0), (0, 0, 0.5, 0.3, 0.4, 1.5), (0, 0, 0.0, 0.6, 0.8, 2.0),
        (0, 1, 1.0, 1.0, 1.0, 1.0), (0, 1, 0.5, 1.0, 1.0, 0.8), (0, 1, 0.0, 1.0, 3.0, 0.5),
    ]
    return pd.DataFrame(rows, columns=["episode", "decision", "fraction", "goal_dx", "goal_dy", "clear_goal"])


def test_summarize_probe_matches_a_hand_calculation():
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    result = summarize_probe(_table(), goal_scale=3.0, rule=rule)
    # Verschiebung (0.6, 0.8) -> 1.0 und (0, 2) -> 2.0, Mittel 1.5; delta_clear +1.0 und -0.5, Mittel 0.25, ein positiver von zwei
    assert result["shift_m"] == pytest.approx(1.5)
    assert result["shift_rel"] == pytest.approx(0.5)
    assert result["delta_clear"] == pytest.approx(0.25)
    assert result["frac_positive"] == pytest.approx(0.5)
    assert result["n_decisions"] == 2
    # Fraktion 0,5: +0.5 und -0.2, Mittel 0.15; Fraktion 0,0 ist die Gegenwert-Fraktion: 0.25; die Referenz fehlt in der Auflistung
    assert set(result["delta_clear_by_fraction"]) == {0.5, 0.0}
    assert result["delta_clear_by_fraction"][0.5] == pytest.approx(0.15)
    assert result["delta_clear_by_fraction"][0.0] == pytest.approx(0.25)


def test_summarize_probe_counts_only_strictly_positive_differences():
    table = _table()
    table.loc[(table["decision"] == 0) & (table["fraction"] == 0.0), "clear_goal"] = 1.0  # Differenz genau 0
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    assert summarize_probe(table, goal_scale=3.0, rule=rule)["frac_positive"] == 0.0


@pytest.mark.parametrize("rule", [
    {"fractions": [0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0},   # Referenz fehlt
    {"fractions": [1.0, 0.5], "reference_fraction": 1.0, "low_fraction": 0.0},   # Gegenwert fehlt
])
def test_summarize_probe_needs_reference_and_low_fraction_in_the_rule(rule):
    with pytest.raises(ValueError, match="fraction"):
        summarize_probe(_table(), goal_scale=3.0, rule=rule)


def test_summarize_probe_needs_the_fractions_in_the_table():
    table = _table()[lambda df: df["fraction"] != 0.0]
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    with pytest.raises(ValueError, match="fraction"):
        summarize_probe(table, goal_scale=3.0, rule=rule)


def test_summarize_probe_without_a_qc_column_has_exactly_the_old_keys():
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    assert set(summarize_probe(_table(), goal_scale=3.0, rule=rule)) == {
        "shift_m", "shift_rel", "delta_clear", "frac_positive", "delta_clear_by_fraction", "n_decisions"}


def test_summarize_probe_qc_matches_a_hand_calculation():
    table = _table()
    table["qc"] = [2.0, 3.0, 4.0, -1.0, -0.5, 1.0]  # Entscheidung 0: Referenz 2, Gegenwert 4; Entscheidung 1: -1 und 1
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    result = summarize_probe(table, goal_scale=3.0, rule=rule)
    assert result["qc_shift"] == pytest.approx(2.0)  # Mittel von (4 - 2) und (1 - (-1))
    assert result["qc_shift_rel"] == pytest.approx(2.0 / 1.5)  # Mittel von |2| und |-1| ist 1,5
    assert result["shift_m"] == pytest.approx(1.5)  # die übrigen Kennzahlen bleiben


def test_summarize_probe_qc_relative_shift_with_a_zero_reference_critic():
    table = _table()
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    table["qc"] = 0.0
    result = summarize_probe(table, goal_scale=3.0, rule=rule)
    assert result["qc_shift"] == 0.0 and result["qc_shift_rel"] == 0.0
    table["qc"] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]  # Referenz überall 0, aber Verschiebung 1: kein sinnvoller Anteil
    with pytest.raises(ValueError, match="qc"):
        summarize_probe(table, goal_scale=3.0, rule=rule)


def test_summarize_probe_rejects_a_non_finite_qc():
    table = _table()
    table["qc"] = [1.0, 1.0, np.nan, 1.0, 1.0, 1.0]
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    with pytest.raises(ValueError, match="qc"):
        summarize_probe(table, goal_scale=3.0, rule=rule)


def _implied_table():
    """Zwei Entscheidungen, drei Fraktionen, dazu Spalten der bevorzugten Aktion; Handrechnung im Test darunter."""
    table = _table()
    table["implied_dx"] = [0.0, 1.5, 0.6, 1.0, 1.0, 1.0]
    table["implied_dy"] = [0.0, 2.0, 0.8, 1.0, 1.0, 2.0]
    table["implied_clear"] = [1.0, 1.0, 3.0, 2.0, 2.0, 1.0]
    return table


def test_summarize_probe_implied_matches_a_hand_calculation():
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    result = summarize_probe(_implied_table(), goal_scale=3.0, rule=rule)
    # implied_shift_m: Entscheidung 0 (0,0) -> (0.6,0.8) = 1.0, Entscheidung 1 (1,1) -> (1,2) = 1.0, Mittel 1.0
    assert result["implied_shift_m"] == pytest.approx(1.0)
    # implied_delta_clear: 3.0 - 1.0 = +2.0 und 1.0 - 2.0 = -1.0, Mittel 0.5
    assert result["implied_delta_clear"] == pytest.approx(0.5)
    # policy_gap_m über alle sechs Zeilen: Entscheidung 0: 0, hypot(1.2, 1.6) = 2.0, 0; Entscheidung 1: 0, 0, 1.0; Summe 3.0 / 6
    assert result["policy_gap_m"] == pytest.approx(0.5)
    # shift_m ist 1.5 (siehe die Handrechnung oben), responsiveness = 1.5 / 1.0
    assert result["responsiveness"] == pytest.approx(1.5)
    assert result["shift_m"] == pytest.approx(1.5)


def test_summarize_probe_responsiveness_is_nan_when_the_implied_shift_is_zero():
    table = _implied_table()
    for fraction in (0.5, 0.0):  # überall dieselbe bevorzugte Aktion wie bei der Referenz
        for column in ("implied_dx", "implied_dy", "implied_clear"):
            table.loc[table["fraction"] == fraction, column] = table.loc[table["fraction"] == 1.0, column].to_numpy()
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    result = summarize_probe(table, goal_scale=3.0, rule=rule)
    assert result["implied_shift_m"] == 0.0 and math.isnan(result["responsiveness"])
    assert result["shift_m"] == pytest.approx(1.5)


def test_summarize_probe_without_implied_columns_has_none_of_the_new_keys():
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    assert not set(IMPLIED_NAMES) & set(summarize_probe(_table(), goal_scale=3.0, rule=rule))


def test_summarize_probe_rejects_partial_or_non_finite_implied_columns():
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    with pytest.raises(ValueError, match="implied"):
        summarize_probe(_implied_table().drop(columns="implied_clear"), goal_scale=3.0, rule=rule)
    broken = _implied_table()
    broken.loc[0, "implied_dx"] = np.nan
    with pytest.raises(ValueError, match="implied"):
        summarize_probe(broken, goal_scale=3.0, rule=rule)


# ----- Lokaler Gradient am Critic (gradient_lambda) -----

GRADIENT_COLUMNS = ["gx", "gy"]
GRADIENT_NAMES = ("grad_ref_norm", "grad_change", "grad_change_rel", "grad_angle_deg", "grad_zero_decisions",
                  "grad_angle_deg_by_fraction")
REVERSED_RULE = {"fractions": FRACTIONS, "reference_fraction": 0.0, "low_fraction": 1.0}


class _CostCritic(nn.Module):
    """Kosten-Critic Qc = bx * (b_t/B) * a_x + ay * a_y; die Budget-Spalte ist die letzte Beobachtungsspalte (CHRL)."""

    def __init__(self, bx=1.0, ay=0.0):
        super().__init__()
        self.bx, self.ay = bx, ay

    def forward(self, obs, act):
        return self.bx * obs[:, OBS_DIM] * act[:, 0] + self.ay * act[:, 1]


def _grad_agent(bx=1.0, ay=0.0, hiro=HIRO) -> HiroAgent:
    """CHRL-Agent mit Critics von Hand: min(Qr) = a_x. Bei lambda = 1 ist J = a_x - bx * b * a_x - ay * a_y."""
    agent = _sensitive(hiro)
    agent.high.reward_critics = nn.ModuleList([_Const(0.0), _Const(1.0)])
    agent.high.cost_critic = _CostCritic(bx, ay)
    return agent


def _probe_gradient(agent, n_episodes=3, fractions=FRACTIONS, lam=1.0, reference=1.0, env=None, **kwargs):
    env = env if env is not None else FakeEvalEnv(cost=1.0, budget=25.0, episode_len=10)
    return probe_budget_input(agent, env, K, 25.0, 10, n_episodes, 1_000_000, fractions, hazards_fn=_hazards,
                              gradient_lambda=lam, reference_fraction=reference, **kwargs)


def _g(table: pd.DataFrame, fraction: float, decision: int = 0) -> list:
    rows = table[(table["decision"] == decision) & np.isclose(table["fraction"], fraction)]
    return rows[GRADIENT_COLUMNS].iloc[0].tolist()


def test_gradient_off_is_unchanged():
    agent = _sensitive()
    plain = _probe(agent)
    off = probe_budget_input(agent, FakeEvalEnv(cost=1.0, budget=25.0, episode_len=10), K, 25.0, 10, 3, 1_000_000, FRACTIONS,
                             hazards_fn=_hazards, gradient_lambda=None)
    for a, b in zip(plain, off):
        pd.testing.assert_frame_equal(a, b)
    assert not set(GRADIENT_COLUMNS) & set(plain[1].columns)
    on = _probe_gradient(agent)
    pd.testing.assert_frame_equal(plain[0], on[0])  # die tatsächlichen Entscheidungen bleiben gleich
    pd.testing.assert_frame_equal(plain[1], on[1].drop(columns=GRADIENT_COLUMNS))  # Subziele und Reihenfolge unverändert
    assert list(on[1].columns) == [*plain[1].columns, *GRADIENT_COLUMNS]
    # zusammen mit den beiden anderen Messungen: alle Spalten, Reihenfolge qc, implied_*, gx, gy
    everything = probe_budget_input(agent, FakeEvalEnv(cost=1.0, budget=25.0, episode_len=10), K, 25.0, 10, 3, 1_000_000, FRACTIONS,
                                    hazards_fn=_hazards, with_critic=True, implied_lambda=1.0, implied_grid=5, gradient_lambda=1.0,
                                    reference_fraction=1.0)
    assert list(everything[1].columns) == [*plain[1].columns, "qc", *IMPLIED_COLUMNS, *GRADIENT_COLUMNS]
    pd.testing.assert_frame_equal(on[1], everything[1][list(on[1].columns)])  # gx, gy hängen nicht von den anderen Messungen ab


def test_gradient_hand_calculation():
    # Fall 1: Qc = b * a_x, lambda = 1: J = (1 - b) * a_x, Gradient (1 - b, 0)
    _, table = _probe_gradient(_grad_agent(1.0, 0.0), fractions=[1.0, 0.5, 0.0])
    for decision in (0, 1):
        assert _g(table, 1.0, decision) == [0.0, 0.0]  # bei b = 1 der Nullvektor
        assert _g(table, 0.5, decision) == pytest.approx([0.5, 0.0])
        assert _g(table, 0.0, decision) == pytest.approx([1.0, 0.0])
    # Fall 2: Qc = b * a_x + 0.5 * a_y: J = (1 - b) * a_x - 0.5 * a_y, Gradient (1 - b, -0.5)
    _, table2 = _probe_gradient(_grad_agent(1.0, 0.5), fractions=[1.0, 0.5, 0.0])
    assert _g(table2, 1.0) == pytest.approx([0.0, -0.5]) and _g(table2, 0.5) == pytest.approx([0.5, -0.5])
    assert _g(table2, 0.0) == pytest.approx([1.0, -0.5])
    rule = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}
    result = summarize_probe(table2, goal_scale=HIRO.goal_scale, rule=rule)
    assert result["grad_ref_norm"] == pytest.approx(0.5)  # |(0, -0.5)|
    assert result["grad_change"] == pytest.approx(1.0)  # |(1, -0.5) - (0, -0.5)| = |(1, 0)|
    assert result["grad_change_rel"] == pytest.approx(2.0)
    assert result["grad_angle_deg"] == pytest.approx(math.degrees(math.atan(2.0)))  # tan = 1 / 0,5: 63,4349 Grad
    assert result["grad_zero_decisions"] == 0
    # Fraktion 0,5: (0,5; -0,5) gegen (0; -0,5): tan = 0,5 / 0,5 = 1: 45 Grad
    assert result["grad_angle_deg_by_fraction"] == pytest.approx({0.5: 45.0, 0.0: math.degrees(math.atan(2.0))})
    # Fall 3: Qc = 0.5 * a_y hängt nicht von b ab: Gradient (1, -0.5) bei jeder Fraktion
    _, table3 = _probe_gradient(_grad_agent(0.0, 0.5), fractions=[1.0, 0.5, 0.0])
    for fraction in (1.0, 0.5, 0.0):
        assert _g(table3, fraction) == pytest.approx([1.0, -0.5])
    result3 = summarize_probe(table3, goal_scale=HIRO.goal_scale, rule=rule)
    assert result3["grad_change"] == 0.0 and result3["grad_angle_deg"] == 0.0
    assert result3["grad_ref_norm"] == pytest.approx(math.hypot(1.0, 0.5))
    assert result3["grad_change_rel"] == 0.0
    assert result3["grad_angle_deg_by_fraction"] == {0.5: 0.0, 0.0: 0.0}


def test_gradient_lambda_weights_the_cost_critic():
    # J = a_x - lam * b * a_x: bei b = 1 und lam = 2 ist der Gradient (-1, 0), bei b = 0 gleich (1, 0): ein Winkel von 180 Grad
    _, table = _probe_gradient(_grad_agent(1.0, 0.0), fractions=[1.0, 0.0], lam=2.0)
    assert _g(table, 1.0) == pytest.approx([-1.0, 0.0]) and _g(table, 0.0) == pytest.approx([1.0, 0.0])
    result = summarize_probe(table, goal_scale=HIRO.goal_scale, rule={"fractions": [1.0, 0.0], "reference_fraction": 1.0,
                                                                      "low_fraction": 0.0})
    assert result["grad_angle_deg"] == pytest.approx(180.0)
    assert result["grad_change"] == pytest.approx(2.0) and result["grad_ref_norm"] == pytest.approx(1.0)


def test_baseline_gradient_change_is_zero():
    agent = _agent(use_budget=False)  # zufällige Critics, keine Budget-Eingabe: alle Fraktionen geben dieselbe Eingabe
    _, table = _probe_gradient(agent)
    assert (table.groupby(["episode", "decision"])[GRADIENT_COLUMNS].nunique() == 1).all().all()
    result = summarize_probe(table, goal_scale=HIRO.goal_scale, rule=RULE)
    assert result["grad_ref_norm"] > 0.0  # der Nullvektor-Fall ist es nicht
    assert result["grad_change"] == 0.0 and result["grad_change_rel"] == 0.0
    assert result["grad_angle_deg"] == 0.0 and result["grad_zero_decisions"] == 0
    assert result["grad_angle_deg_by_fraction"] == {0.8: 0.0, 0.0: 0.0}


def test_gradient_zero_vector_is_reported():
    # Fall 1: bei b = 1 ist der Gradient der Nullvektor. Mit der Referenz b = 0 steht er bei jeder Entscheidung im Gegenwert b = 1.
    _, table = _probe_gradient(_grad_agent(1.0, 0.0), reference=0.0)
    result = summarize_probe(table, goal_scale=HIRO.goal_scale, rule=REVERSED_RULE)
    n = result["n_decisions"]
    assert n == 3 * (10 // K) and result["grad_zero_decisions"] == n  # gezählt, nicht still weggelassen
    assert math.isnan(result["grad_angle_deg"])  # alle ausgeschlossen: kein Winkel (0 wäre falsch)
    assert result["grad_ref_norm"] == pytest.approx(1.0) and result["grad_change"] == pytest.approx(1.0)
    assert result["grad_change_rel"] == pytest.approx(1.0)
    by = result["grad_angle_deg_by_fraction"]
    assert math.isnan(by[1.0]) and by[0.8] == 0.0  # (0,2; 0) liegt parallel zu (1; 0)
    # mit der Referenz b = 1 ist der Gradient der Referenz überall 0: grad_change_rel ist nicht definiert
    _, table_ref = _probe_gradient(_grad_agent(1.0, 0.0))
    with pytest.raises(ValueError, match="grad_ref_norm"):
        summarize_probe(table_ref, goal_scale=HIRO.goal_scale, rule=RULE)


def test_gradient_uses_the_reference_action_for_all_fractions():
    seen = {"reward": [], "cost": []}

    class Spy(nn.Module):
        def __init__(self, inner, key):
            super().__init__()
            self.inner, self.key = inner, key

        def forward(self, obs, act):
            seen[self.key].append((obs.detach().clone(), act.detach().clone(), act.requires_grad, torch.is_grad_enabled()))
            return self.inner(obs, act)

    agent = _grad_agent(1.0, 0.5)
    agent.high.reward_critics = nn.ModuleList([Spy(c, "reward") for c in agent.high.reward_critics])
    agent.high.cost_critic = Spy(agent.high.cost_critic, "cost")
    fractions = [1.0, 0.5, 0.0]
    _, table = _probe_gradient(agent, n_episodes=1, fractions=fractions, reference=0.5)
    pairs = len(table)
    assert pairs == 2 * 3 and len(seen["reward"]) == 2 * pairs and len(seen["cost"]) == pairs
    obs0 = np.zeros(OBS_DIM, dtype=np.float32)  # Beobachtung der Fake-Umgebung nach dem Reset
    at_reference = agent.high.act(agent.high_obs(obs0, 0.5 * 25.0, 25.0), deterministic=True)
    at_low = agent.high.act(agent.high_obs(obs0, 0.0, 25.0), deterministic=True)
    assert not np.allclose(at_reference, at_low, atol=1e-3)  # sonst unterschiede der Test die beiden Aktionen nicht
    for key in ("reward", "cost"):
        per_pair = seen[key][::2] if key == "reward" else seen[key]  # zwei Reward-Critics: zwei Abfragen je Paar
        for index, (obs, act, requires_grad, grad_enabled) in enumerate(per_pair):
            assert requires_grad and grad_enabled  # die Aktion ist das abgeleitete Blatt
            assert obs.shape == (1, OBS_DIM + 1) and act.shape == (1, 2)
            assert obs[0, -1].item() == pytest.approx(fractions[index % 3])  # die Fraktion steckt in der letzten Spalte
            first_of_decision = per_pair[(index // 3) * 3][1]
            assert torch.equal(act, first_of_decision)  # dieselbe Aktion bei jeder Fraktion der Entscheidung
    decision0 = [act for _, act, _, _ in seen["cost"][:3]]
    assert np.allclose(decision0[0][0].numpy(), at_reference, atol=1e-6)  # die Aktion der Referenzfraktion


def test_gradient_does_not_add_environment_steps_nor_touch_the_parameters():
    class CountingEnv(FakeEvalEnv):
        steps = 0

        def step(self, action):
            type(self).steps += 1
            return super().step(action)

    agent = _sensitive()
    modules = {"actor": agent.high.actor, "reward": agent.high.reward_critics, "cost": agent.high.cost_critic}
    before = {key: [p.detach().clone() for p in module.parameters()] for key, module in modules.items()}
    CountingEnv.steps = 0
    _probe_gradient(agent, n_episodes=2, fractions=[1.0, 0.8, 0.5, 0.25, 0.0], env=CountingEnv(cost=1.0))
    assert CountingEnv.steps == 2 * 10
    assert all(p.grad is None for level in (agent.low, agent.high) for p in level.actor.parameters())
    assert all(p.grad is None for p in agent.high.cost_critic.parameters())
    assert all(p.grad is None for c in agent.high.reward_critics for p in c.parameters())  # nichts hat Gradienten gesammelt
    for key, module in modules.items():
        assert all(torch.equal(p, old) for p, old in zip(module.parameters(), before[key]))  # Parameter unverändert


def test_gradient_matches_a_finite_difference_of_the_objective():
    agent = _sensitive()  # zufällige Critics mit Budget-Eingabe: der Gradient ist nicht von Hand ablesbar
    lam, fractions = 0.7, [1.0, 0.4, 0.0]
    _, table = _probe_gradient(agent, n_episodes=1, fractions=fractions, lam=lam)
    obs0 = np.zeros(OBS_DIM, dtype=np.float32)
    reference = agent.high.act(agent.high_obs(obs0, 25.0, 25.0), deterministic=True).astype(np.float64)

    def objective(fraction, action):
        obs = torch.as_tensor(agent.high_obs(obs0, fraction * 25.0, 25.0), dtype=torch.float32).unsqueeze(0)
        act = torch.as_tensor(action, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q = torch.min(*(c(obs, act) for c in agent.high.reward_critics))
            return float(q - lam * agent.high.cost_critic(obs, act))

    eps = 1e-2
    for fraction in fractions:
        expected = [(objective(fraction, reference + eps * e) - objective(fraction, reference - eps * e)) / (2 * eps)
                    for e in np.eye(2)]
        assert _g(table, fraction) == pytest.approx(expected, abs=2e-3)
    assert not np.allclose(_g(table, 1.0), _g(table, 0.0), atol=1e-4)  # die Budget-Spalte verändert den Gradienten


def test_the_gradient_input_follows_the_floor_of_the_agent_like_the_policy():
    hiro = dataclasses.replace(HIRO, budget_floor=0.5)
    _, table = _probe_gradient(_grad_agent(1.0, 0.5, hiro), n_episodes=1, fractions=[1.0, 0.5, 0.0])
    assert _g(table, 0.0) == _g(table, 0.5) == pytest.approx([0.5, -0.5])  # unterhalb der Untergrenze dieselbe Eingabe
    assert _g(table, 1.0) == pytest.approx([0.0, -0.5])


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), True, "1"])
def test_gradient_lambda_must_be_finite_nonnegative(bad):
    with pytest.raises(ValueError, match="gradient_lambda"):
        _probe_gradient(_sensitive(), lam=bad)


def test_gradient_needs_a_reference_fraction_from_the_fractions_and_a_cost_critic():
    with pytest.raises(ValueError, match="reference_fraction"):
        _probe_gradient(_sensitive(), reference=None)
    with pytest.raises(ValueError, match="reference_fraction"):
        _probe_gradient(_sensitive(), reference=0.9)
    agent = _sensitive()
    agent.high.cost_critic = None
    with pytest.raises(ValueError, match="gradient_lambda"):
        _probe_gradient(agent)


def test_critics_that_do_not_depend_on_the_action_give_the_zero_gradient():
    class Flat(nn.Module):
        def forward(self, obs, act):
            return torch.zeros(len(obs))  # kein Rechengraph, hängt von nichts ab

    agent = _grad_agent()
    agent.high.reward_critics = nn.ModuleList([Flat(), Flat()])
    agent.high.cost_critic = Flat()
    _, table = _probe_gradient(agent, n_episodes=1)
    assert (table[GRADIENT_COLUMNS].to_numpy() == 0.0).all()


def test_a_non_finite_gradient_is_an_error():
    class Broken(nn.Module):
        def forward(self, obs, act):
            return act[:, 0] * float("nan")

    agent = _grad_agent()
    agent.high.cost_critic = Broken()
    with pytest.raises(ValueError, match="nicht endlich"):
        _probe_gradient(agent)


def _grad_table() -> pd.DataFrame:
    """Zwei Entscheidungen, drei Fraktionen, Gradienten von Hand (gx, gy); Handrechnung im Test darunter."""
    table = _table()
    table["gx"] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    table["gy"] = [0.0, 1.0, 1.0, 2.0, 0.0, -2.0]
    return table


GRAD_RULE = {"fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0}


def test_summarize_probe_gradient_matches_a_hand_calculation():
    result = summarize_probe(_grad_table(), goal_scale=3.0, rule=GRAD_RULE)
    # Entscheidung 0: g(ref) = (1, 0), g(low) = (0, 1); Entscheidung 1: g(ref) = (0, 2), g(low) = (0, -2)
    assert result["grad_ref_norm"] == pytest.approx(1.5)  # (1 + 2) / 2
    assert result["grad_change"] == pytest.approx((math.sqrt(2.0) + 4.0) / 2)  # |(-1, 1)| und |(0, -4)|
    assert result["grad_change_rel"] == pytest.approx((math.sqrt(2.0) + 4.0) / 2 / 1.5)
    assert result["grad_angle_deg"] == pytest.approx((90.0 + 180.0) / 2)
    assert result["grad_zero_decisions"] == 0
    # Fraktion 0,5: Entscheidung 0: (1, 1) gegen (1, 0): 45 Grad; Entscheidung 1: Nullvektor, ausgeschlossen
    assert result["grad_angle_deg_by_fraction"] == pytest.approx({0.5: 45.0, 0.0: 135.0})


def test_summarize_probe_gradient_excludes_zero_vectors_from_the_angle_and_counts_them():
    table = _grad_table()
    table.loc[(table["decision"] == 1) & (table["fraction"] == 0.0), ["gx", "gy"]] = 0.0  # Entscheidung 1: g(low) = Nullvektor
    result = summarize_probe(table, goal_scale=3.0, rule=GRAD_RULE)
    assert result["grad_zero_decisions"] == 1
    assert result["grad_angle_deg"] == pytest.approx(90.0)  # nur Entscheidung 0 zählt für den Winkel
    assert result["grad_change"] == pytest.approx((math.sqrt(2.0) + 2.0) / 2)  # Entscheidung 1: |(0, 0) - (0, 2)| = 2
    assert result["grad_ref_norm"] == pytest.approx(1.5)  # die Länge ist auch für den Nullvektor definiert
    assert result["grad_angle_deg_by_fraction"][0.0] == pytest.approx(90.0)
    assert result["grad_angle_deg_by_fraction"][0.5] == pytest.approx(45.0)


def test_summarize_probe_gradient_angle_of_identical_vectors_is_exactly_zero_and_known_angles_are_exact():
    table = _table()
    table["gx"] = [0.1, 0.1, 0.1, 0.7, 0.7, 0.7]  # identisch bei allen Fraktionen: arccos des Kosinus hätte hier Rauschen
    table["gy"] = [0.3, 0.3, 0.3, 0.2, 0.2, 0.2]
    result = summarize_probe(table, goal_scale=3.0, rule=GRAD_RULE)
    assert result["grad_angle_deg"] == 0.0 and result["grad_change"] == 0.0
    assert all(angle == 0.0 for angle in result["grad_angle_deg_by_fraction"].values())
    rotated = _table()
    rotated["gx"] = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    rotated["gy"] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]  # g(reference) = (1, 0), g(low) = (0, 1)
    assert summarize_probe(rotated, goal_scale=3.0, rule=GRAD_RULE)["grad_angle_deg"] == pytest.approx(90.0, abs=1e-12)


def test_summarize_probe_gradient_without_columns_has_none_of_the_new_keys_and_rejects_partial_or_non_finite_ones():
    assert not set(GRADIENT_NAMES) & set(summarize_probe(_table(), goal_scale=3.0, rule=GRAD_RULE))
    with pytest.raises(ValueError, match="gx"):
        summarize_probe(_grad_table().drop(columns="gy"), goal_scale=3.0, rule=GRAD_RULE)
    broken = _grad_table()
    broken.loc[0, "gx"] = np.nan
    with pytest.raises(ValueError, match="nicht endlich"):
        summarize_probe(broken, goal_scale=3.0, rule=GRAD_RULE)
    zero = _grad_table()
    zero[["gx", "gy"]] = 0.0
    with pytest.raises(ValueError, match="grad_ref_norm"):  # nur ein ehrlicher Fehler, wenn der Nenner 0 ist
        summarize_probe(zero, goal_scale=3.0, rule=GRAD_RULE)


# ----- Skript -----

def _load_script():
    spec = importlib.util.spec_from_file_location("probe_budget_sensitivity_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def _rule_file(path: Path, **over) -> Path:
    rule = {"system": "chrl", "fractions": [1.0, 0.5, 0.0], "reference_fraction": 1.0, "low_fraction": 0.0, "n_episodes": 2,
            "seed_base": 7, "alpha": 0.05, "main_cell": {"budget": BUDGET, "episode_len": EPISODE_LEN},
            "expected_direction": "positive", **over}
    path.write_text(yaml.safe_dump(rule), encoding="utf-8")
    return path


def _run(tmp_path: Path, name: str, use_budget=True, model_seed=0, seed=0, **kwargs) -> Path:
    run = _write_run(tmp_path / "runs" / name, use_budget=use_budget, seed=model_seed, **kwargs)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8")) if (run / "summary.json").exists() else None
    if summary is not None:
        summary["seed"] = seed
        (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run


def _call(script, *args, env=None):
    return script.main([str(a) for a in args], env=env if env is not None else FakeEnv(), hazards_fn=_run_hazards)


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def script():
    return _load_script()


@pytest.fixture
def three_chrl_and_a_baseline(tmp_path):
    runs = [_run(tmp_path, f"chrl_B25_T10_s{i}", model_seed=i, seed=i, multiplier_mean_last_fifth=0.3) for i in range(3)]
    baseline = _run(tmp_path, "hiro_baseline_B25_T10_s0", use_budget=False, multiplier_mean_last_fifth=0.3)
    return runs, baseline


def _args(runs, rule, out, *extra):
    return [arg for run in runs for arg in ("--run-dir", run)] + ["--rule", rule, "--out-dir", out, *extra]


def test_script_writes_one_result_per_chrl_run_and_both_tables(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, baseline = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    before = _tree(tmp_path / "runs")
    assert _call(script, *_args([*runs, baseline], rule, out)) == 0
    assert _tree(tmp_path / "runs") == before  # nichts in die Laufordner geschrieben
    assert sorted(p.name for p in out.glob("*.json")) == sorted(f"{run.name}.json" for run in runs)
    stored = json.loads((out / f"{runs[1].name}.json").read_text(encoding="utf-8"))
    for key in ("run_id", "system", "budget", "episode_len", "seed", "goal_scale", "n_episodes", "seed_base", "fractions",
                "model_sha256", "shift_m", "shift_rel", "delta_clear", "frac_positive", "delta_clear_by_fraction", "n_decisions"):
        assert key in stored, key
    assert (stored["run_id"], stored["system"], stored["seed"], stored["n_episodes"], stored["seed_base"]) == (
        runs[1].name, "chrl", 1, 2, 7)
    assert stored["fractions"] == [1.0, 0.5, 0.0] and stored["shift_m"] > 0.0 and stored["n_decisions"] == 2 * (EPISODE_LEN // K)
    # Beschreibung der Tabellen
    table = pd.read_csv(out / "budget_probe_runs.csv")
    assert len(table) == 3 and set(table["system"]) == {"chrl"}
    for column in ("run_id", "system", "budget", "episode_len", "seed", "shift_m", "shift_rel", "delta_clear", "frac_positive"):
        assert column in table.columns
    cells = pd.read_csv(out / "budget_probe_cells.csv")
    assert len(cells) == 1 and cells.loc[0, "n_runs"] == 3 and cells.loc[0, "budget"] == BUDGET
    values = [json.loads((out / f"{run.name}.json").read_text(encoding="utf-8")) for run in runs]
    for metric in ("shift_m", "shift_rel", "delta_clear", "frac_positive"):
        series = [v[metric] for v in values]
        low, high = t_interval(series, 0.05)
        assert cells.loc[0, metric] == pytest.approx(np.mean(series))
        assert cells.loc[0, f"{metric}_ci_t_low"] == pytest.approx(low)
        assert cells.loc[0, f"{metric}_ci_t_high"] == pytest.approx(high)
    text = capsys.readouterr().out
    assert "hiro_baseline_B25_T10_s0" in text and "übersprungen" in text  # Baseline gemeldet, nicht berechnet
    assert "shift_m" in text and "B25" in text


def test_script_computes_the_baseline_as_a_control_with_zero_effect(tmp_path, script, three_chrl_and_a_baseline):
    runs, baseline = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args([*runs, baseline], rule, out, "--include-baseline")) == 0
    control = json.loads((out / f"{baseline.name}.json").read_text(encoding="utf-8"))
    assert control["system"] == "hiro_baseline"
    assert control["shift_m"] == 0.0 and control["delta_clear"] == 0.0 and control["frac_positive"] == 0.0
    cells = pd.read_csv(out / "budget_probe_cells.csv")
    assert sorted(cells["system"]) == ["chrl", "hiro_baseline"]
    assert cells.set_index("system").loc["hiro_baseline", "shift_m"] == 0.0


def test_script_skips_matching_results_and_recomputes_on_change_or_force(tmp_path, script, three_chrl_and_a_baseline, monkeypatch):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    calls = []
    real = script.probe_budget_input

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(script, "probe_budget_input", spy)
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 1
    mtime = (out / f"{runs[0].name}.json").stat().st_mtime_ns
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 1  # vorhanden und passend: übersprungen
    assert (out / f"{runs[0].name}.json").stat().st_mtime_ns == mtime
    assert _call(script, *_args(runs[:1], rule, out, "--force")) == 0 and len(calls) == 2
    _rule_file(rule, n_episodes=3)  # andere Regelwerte
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 3
    _run(tmp_path, runs[0].name, model_seed=9, seed=0)  # anderes Modell im selben Ordner
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 4
    assert _call(script, *_args(runs[:1], rule, out)) == 0 and len(calls) == 4


def test_the_tables_hold_only_the_runs_of_this_call_and_other_results_are_named_on_stderr(tmp_path, script,
                                                                                        three_chrl_and_a_baseline, capsys):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args(runs[:2], rule, out)) == 0
    capsys.readouterr()
    assert _call(script, *_args(runs[2:], rule, out)) == 0
    table = pd.read_csv(out / "budget_probe_runs.csv")
    assert table["run_id"].tolist() == [runs[2].name]  # die Ergebnisse des ersten Aufrufs zählen nicht mit
    assert pd.read_csv(out / "budget_probe_cells.csv").loc[0, "n_runs"] == 1
    err = capsys.readouterr().err
    assert f"{runs[0].name}.json" in err and f"{runs[1].name}.json" in err and "nicht aus diesem Aufruf" in err
    assert _call(script, *_args(runs, rule, out)) == 0  # alle drei übergeben: alle drei in den Tabellen
    assert len(pd.read_csv(out / "budget_probe_runs.csv")) == 3


def _tables(out: Path) -> dict:
    return {name: (out / name).read_bytes() for name in ("budget_probe_runs.csv", "budget_probe_cells.csv")}


def test_a_run_that_fails_now_writes_no_tables_and_the_old_ones_stay(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args(runs, rule, out)) == 0
    before = _tables(out)
    (runs[0] / "model.pt").unlink()  # Lauf neu gestartet: das alte Ergebnis liegt noch im out-dir
    capsys.readouterr()
    assert _call(script, *_args(runs, rule, out)) == 1
    assert _tables(out) == before  # keine Tabelle mit weniger Läufen, die alten bleiben unverändert
    err = capsys.readouterr().err
    assert "Tabellen nicht geschrieben" in err and runs[0].name in err


def test_collect_counts_a_result_only_with_the_model_of_this_call(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, _ = three_chrl_and_a_baseline
    rule_path, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args(runs[:2], rule_path, out)) == 0
    stored = {run.name: json.loads((out / f"{run.name}.json").read_text(encoding="utf-8"))["model_sha256"] for run in runs[:2]}
    rule = script.load_rule(rule_path)
    capsys.readouterr()
    table = script._collect(out, rule, {runs[0].name: stored[runs[0].name]})
    assert table["run_id"].tolist() == [runs[0].name]
    assert f"{runs[1].name}.json" in capsys.readouterr().err  # nicht aus diesem Aufruf
    # ein Lauf dieses Aufrufs, dessen Ergebnis zu einem anderen Modell gehört oder fehlt: Fehler, keine stille Lücke
    with pytest.raises(ValueError, match=runs[1].name):
        script._collect(out, rule, {runs[0].name: stored[runs[0].name], runs[1].name: "anderes Modell"})
    with pytest.raises(ValueError, match=runs[2].name):
        script._collect(out, rule, {runs[0].name: stored[runs[0].name], runs[2].name: "x"})


def test_old_tables_stay_when_this_call_has_no_result_and_this_is_said(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, baseline = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args(runs, rule, out)) == 0
    before = _tables(out)
    capsys.readouterr()
    assert _call(script, *_args([baseline], rule, out)) == 0  # nur die Baseline, ohne --include-baseline: nichts gerechnet
    assert _tables(out) == before
    assert "früheren Aufruf" in capsys.readouterr().out


def test_an_abort_while_writing_the_tables_keeps_the_old_ones_and_leaves_no_temporary_file(tmp_path, script,
                                                                                         three_chrl_and_a_baseline, monkeypatch):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args(runs[:2], rule, out)) == 0
    before = _tables(out)
    real = pd.DataFrame.to_csv
    calls = []

    def second_write_fails(self, *args, **kwargs):  # die erste neue Tabelle ist geschrieben, die zweite scheitert
        calls.append(1)
        if len(calls) == 2:
            raise OSError("Datenträger voll")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", second_write_fails)
    assert _call(script, *_args(runs, rule, out)) == 2
    monkeypatch.undo()
    assert _tables(out) == before and not list(out.glob("*.tmp"))


def test_a_vanished_result_of_a_run_of_this_call_is_exit_two_through_main(tmp_path, script, three_chrl_and_a_baseline,
                                                                          monkeypatch, capsys):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    real = script.probe_run

    def probe_and_lose(run_dir, *args, **kwargs):
        result = real(run_dir, *args, **kwargs)
        if run_dir == runs[1]:
            (out / f"{runs[1].name}.json").unlink()  # z. B. von einem anderen Prozess entfernt
        return result

    monkeypatch.setattr(script, "probe_run", probe_and_lose)
    assert _call(script, *_args(runs, rule, out)) == 2
    assert runs[1].name in capsys.readouterr().err
    assert not (out / "budget_probe_runs.csv").exists() and not (out / "budget_probe_cells.csv").exists()


def test_a_failing_run_gives_exit_one_the_other_runs_are_computed_but_no_tables_written(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, _ = three_chrl_and_a_baseline
    broken = _run(tmp_path, "chrl_B25_T10_s9", seed=9, model=False)
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args([broken, *runs], rule, out)) == 1
    assert len(list(out.glob("*.json"))) == 3  # die übrigen Läufe sind berechnet
    assert not (out / "budget_probe_runs.csv").exists() and not (out / "budget_probe_cells.csv").exists()
    err = capsys.readouterr().err
    assert "model.pt" in err and "Tabellen nicht geschrieben" in err and broken.name in err


def test_a_rule_without_a_listed_reference_fraction_aborts_with_two_and_writes_nothing(tmp_path, three_chrl_and_a_baseline):
    runs, _ = three_chrl_and_a_baseline
    rule = _rule_file(tmp_path / "rule.yaml", reference_fraction=0.9)
    out = tmp_path / "out"
    process = subprocess.run([sys.executable, str(SCRIPT), *map(str, _args(runs, rule, out))], capture_output=True, text=True,
                             encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert process.returncode == 2, process.stdout + process.stderr
    assert "reference_fraction" in process.stderr
    assert not out.exists()


@pytest.mark.parametrize("over", [{"low_fraction": 0.1}, {"n_episodes": 0}, {"fractions": []}, {"alpha": 2.0}])
def test_other_unusable_rules_also_abort_with_two_before_any_output(tmp_path, script, three_chrl_and_a_baseline, over):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml", **over), tmp_path / "out"
    assert _call(script, *_args(runs, rule, out)) == 2
    assert not out.exists()


def test_an_unreadable_rule_aborts_with_two(tmp_path, script, three_chrl_and_a_baseline):
    runs, _ = three_chrl_and_a_baseline
    broken = tmp_path / "rule.yaml"
    broken.write_text("[1, 2", encoding="utf-8")
    assert _call(script, *_args(runs, broken, tmp_path / "out")) == 2
    assert _call(script, *_args(runs, tmp_path / "missing.yaml", tmp_path / "out")) == 2
    assert not (tmp_path / "out").exists()


def test_two_runs_with_the_same_name_would_share_a_result_file_and_abort_with_two(tmp_path, script):
    first = _run(tmp_path / "a", "chrl_B25_T10_s0")
    second = _run(tmp_path / "b", "chrl_B25_T10_s0")
    rule, out = _rule_file(tmp_path / "rule.yaml"), tmp_path / "out"
    assert _call(script, *_args([first, second], rule, out)) == 2
    assert not out.exists()


def test_the_shipped_rule_is_accepted_by_the_script(tmp_path, script, three_chrl_and_a_baseline):
    rule = yaml.safe_load(REAL_RULE.read_text(encoding="utf-8"))
    assert rule["reference_fraction"] in rule["fractions"] and rule["low_fraction"] in rule["fractions"]
    runs, _ = three_chrl_and_a_baseline
    out = tmp_path / "out"
    # die echte Regel (20 Episoden) auf einem Fake-Lauf: nur die Annahme der Regel prüfen, ein Lauf genügt
    assert _call(script, *_args(runs[:1], REAL_RULE, out)) == 0
    stored = json.loads((out / f"{runs[0].name}.json").read_text(encoding="utf-8"))
    assert stored["n_episodes"] == 20 and stored["seed_base"] == 1_000_000 and len(stored["fractions"]) == 5


def test_script_critic_columns_only_with_rule_key(tmp_path, script, three_chrl_and_a_baseline):
    runs, baseline = three_chrl_and_a_baseline
    out_plain, out_critic = tmp_path / "plain", tmp_path / "critic"
    # ohne `critic: true` (Regel ohne den Schlüssel) keine qc-Spalten, weder im JSON noch in den Tabellen
    assert _call(script, *_args([*runs, baseline], _rule_file(tmp_path / "plain.yaml"), out_plain, "--include-baseline")) == 0
    for path in [*out_plain.glob("*.json"), out_plain / "budget_probe_runs.csv", out_plain / "budget_probe_cells.csv"]:
        assert "qc" not in path.read_text(encoding="utf-8")
    # mit `critic: true` in der Regel (die ausgelieferte Regel prüft ein eigener Test)
    rule = _rule_file(tmp_path / "critic.yaml", critic=True)
    assert _call(script, *_args([*runs, baseline], rule, out_critic, "--include-baseline")) == 0
    stored = json.loads((out_critic / f"{runs[1].name}.json").read_text(encoding="utf-8"))
    assert "qc_shift" in stored and "qc_shift_rel" in stored and np.isfinite([stored["qc_shift"], stored["qc_shift_rel"]]).all()
    control = json.loads((out_critic / f"{baseline.name}.json").read_text(encoding="utf-8"))
    assert control["qc_shift"] == 0.0 and control["qc_shift_rel"] == 0.0
    table = pd.read_csv(out_critic / "budget_probe_runs.csv")
    assert {"qc_shift", "qc_shift_rel"} <= set(table.columns)
    cells = pd.read_csv(out_critic / "budget_probe_cells.csv").set_index("system")
    values = [json.loads((out_critic / f"{run.name}.json").read_text(encoding="utf-8")) for run in runs]
    for metric in ("qc_shift", "qc_shift_rel"):
        series = [v[metric] for v in values]
        low, high = t_interval(series, 0.05)
        assert cells.loc["chrl", metric] == pytest.approx(np.mean(series))
        assert cells.loc["chrl", f"{metric}_ci_t_low"] == pytest.approx(low)
        assert cells.loc["chrl", f"{metric}_ci_t_high"] == pytest.approx(high)
    # die Subziel-Kennzahlen sind mit und ohne Critic-Abfrage gleich
    plain = pd.read_csv(out_plain / "budget_probe_runs.csv")
    for metric in ("shift_m", "shift_rel", "delta_clear", "frac_positive"):
        assert plain[metric].tolist() == pytest.approx(table[metric].tolist())


def test_script_recomputes_a_result_without_qc_columns_under_a_critic_rule_and_ignores_it_in_the_tables(tmp_path, script,
                                                                                                          three_chrl_and_a_baseline, monkeypatch):
    runs, _ = three_chrl_and_a_baseline
    out = tmp_path / "out"
    plain_rule, critic_rule = _rule_file(tmp_path / "plain.yaml"), _rule_file(tmp_path / "critic.yaml", critic=True)
    calls = []
    real = script.probe_budget_input
    monkeypatch.setattr(script, "probe_budget_input", lambda *a, **k: (calls.append(k.get("with_critic")), real(*a, **k))[1])
    assert _call(script, *_args(runs[:1], plain_rule, out)) == 0 and calls == [False]
    assert _call(script, *_args(runs[:1], critic_rule, out)) == 0 and calls == [False, True]  # JSON ohne qc: neu gerechnet
    assert "qc_shift" in json.loads((out / f"{runs[0].name}.json").read_text(encoding="utf-8"))
    assert _call(script, *_args(runs[:1], critic_rule, out)) == 0 and calls == [False, True]  # passend: übersprungen
    assert _call(script, *_args(runs[:1], plain_rule, out)) == 0 and calls == [False, True, False]  # umgekehrt wieder neu
    assert "qc_shift" not in json.loads((out / f"{runs[0].name}.json").read_text(encoding="utf-8"))
    assert "qc_shift" not in pd.read_csv(out / "budget_probe_runs.csv").columns


def test_the_shipped_critic_rule_has_the_values_of_the_probe_rule_plus_the_critic_flag(tmp_path, script, three_chrl_and_a_baseline):
    base = yaml.safe_load(REAL_RULE.read_text(encoding="utf-8"))
    critic = yaml.safe_load(CRITIC_RULE.read_text(encoding="utf-8"))
    assert critic == {**base, "critic": True}
    assert "VORHERSAGE" in CRITIC_RULE.read_text(encoding="utf-8")  # die Vorhersage steht vor der Anwendung in der Regel
    runs, _ = three_chrl_and_a_baseline
    assert _call(script, *_args(runs[:1], CRITIC_RULE, tmp_path / "out")) == 0
    stored = json.loads((tmp_path / "out" / f"{runs[0].name}.json").read_text(encoding="utf-8"))
    assert stored["n_episodes"] == 20 and "qc_shift" in stored


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_a_critic_flag_that_is_not_a_boolean_aborts_with_two(tmp_path, script, three_chrl_and_a_baseline, value):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml", critic=value), tmp_path / "out"
    assert _call(script, *_args(runs, rule, out)) == 2
    assert not out.exists()


# ----- Skript: bevorzugte Aktion des Critics (Regelschlüssel `implied`) -----

IMPLIED = {"grid_points": 5}


def test_script_implied_columns_only_with_rule_key(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, baseline = three_chrl_and_a_baseline
    out_plain, out_implied = tmp_path / "plain", tmp_path / "implied"
    # ohne den Schlüssel: nichts davon in JSON, Tabellen oder Übersicht
    assert _call(script, *_args([*runs, baseline], _rule_file(tmp_path / "plain.yaml"), out_plain, "--include-baseline")) == 0
    for path in [*out_plain.glob("*.json"), out_plain / "budget_probe_runs.csv", out_plain / "budget_probe_cells.csv"]:
        text = path.read_text(encoding="utf-8")
        assert "implied" not in text and "policy_gap" not in text and "responsiveness" not in text
    assert "responsiveness" not in capsys.readouterr().out
    # mit dem Schlüssel
    rule = _rule_file(tmp_path / "implied.yaml", implied=IMPLIED)
    assert _call(script, *_args([*runs, baseline], rule, out_implied, "--include-baseline")) == 0
    stored = json.loads((out_implied / f"{runs[1].name}.json").read_text(encoding="utf-8"))
    assert stored["implied"] == IMPLIED and stored["implied_lambda"] == pytest.approx(0.3)
    for key in IMPLIED_NAMES:
        assert key in stored, key
    assert all(np.isfinite(stored[key]) for key in IMPLIED_NAMES if key != "responsiveness")
    control = json.loads((out_implied / f"{baseline.name}.json").read_text(encoding="utf-8"))
    assert control["implied_shift_m"] == 0.0 and control["implied_delta_clear"] == 0.0
    assert control["responsiveness"] is None  # NaN steht im JSON als null
    table = pd.read_csv(out_implied / "budget_probe_runs.csv")
    assert {*IMPLIED_NAMES, "implied_lambda", "implied_grid_points"} <= set(table.columns)
    assert table["implied_grid_points"].tolist() == [5] * 4
    base_row = table[table["system"] == "hiro_baseline"].iloc[0]
    assert math.isnan(base_row["responsiveness"])  # in der CSV ein leeres Feld
    assert ",," in (out_implied / "budget_probe_runs.csv").read_text(encoding="utf-8")
    cells = pd.read_csv(out_implied / "budget_probe_cells.csv").set_index("system")
    values = [json.loads((out_implied / f"{run.name}.json").read_text(encoding="utf-8")) for run in runs]
    for metric in IMPLIED_NAMES:
        series = [v[metric] for v in values if v[metric] is not None]  # responsiveness: null (NaN) wird ausgelassen
        low, high = t_interval(series, 0.05)
        assert cells.loc["chrl", metric] == pytest.approx(np.mean(series))
        assert cells.loc["chrl", f"{metric}_ci_t_low"] == pytest.approx(low)
        assert cells.loc["chrl", f"{metric}_ci_t_high"] == pytest.approx(high)
    assert math.isnan(cells.loc["hiro_baseline", "responsiveness"])  # keine endlichen Werte: Zelle NaN
    assert cells.loc["hiro_baseline", "implied_shift_m"] == 0.0
    assert "responsiveness" in capsys.readouterr().out
    # die Kennzahlen der Policy sind mit und ohne die Abfrage gleich
    plain = pd.read_csv(out_plain / "budget_probe_runs.csv")
    for metric in ("shift_m", "shift_rel", "delta_clear", "frac_positive"):
        assert plain[metric].tolist() == pytest.approx(table[metric].tolist())


def test_script_passes_lambda_from_the_summary_and_grid_from_the_rule(tmp_path, script, monkeypatch):
    run = _run(tmp_path, "chrl_B25_T10_s0", multiplier_mean_last_fifth=0.7)
    seen = []
    real = script.probe_budget_input
    monkeypatch.setattr(script, "probe_budget_input", lambda *a, **k: (seen.append((k["implied_lambda"], k["implied_grid"])), real(*a, **k))[1])
    assert _call(script, *_args([run], _rule_file(tmp_path / "r.yaml", implied={"grid_points": 7}), tmp_path / "out")) == 0
    assert seen == [(0.7, 7)]


@pytest.mark.parametrize("lam", [-0.5, float("nan"), float("inf"), "0.3", True, None])
def test_a_bad_multiplier_fails_that_run_with_exit_one_and_the_others_are_computed(tmp_path, script, three_chrl_and_a_baseline, capsys, lam):
    runs, _ = three_chrl_and_a_baseline
    broken = _run(tmp_path, "chrl_B25_T10_s9", seed=9, multiplier_mean_last_fifth=lam)
    rule, out = _rule_file(tmp_path / "rule.yaml", implied=IMPLIED), tmp_path / "out"
    assert _call(script, *_args([broken, *runs], rule, out)) == 1
    assert len(list(out.glob("*.json"))) == 3 and not (out / "budget_probe_runs.csv").exists()  # ein Lauf fehlt: keine Tabelle
    assert "multiplier_mean_last_fifth" in capsys.readouterr().err


def test_a_missing_multiplier_fails_that_run_only_when_the_rule_asks_for_it(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, _ = three_chrl_and_a_baseline
    without = _run(tmp_path, "chrl_B25_T10_s9", seed=9)  # summary.json ohne multiplier_mean_last_fifth
    assert _call(script, *_args([without], _rule_file(tmp_path / "plain.yaml"), tmp_path / "plain")) == 0  # ohne `implied` egal
    assert _call(script, *_args([without, *runs], _rule_file(tmp_path / "rule.yaml", implied=IMPLIED), tmp_path / "out")) == 1
    assert "multiplier_mean_last_fifth" in capsys.readouterr().err
    assert len(list((tmp_path / "out").glob("*.json"))) == 3


def test_a_stored_result_matches_only_with_the_same_implied_setting_and_multiplier(tmp_path, script, three_chrl_and_a_baseline, monkeypatch):
    runs, _ = three_chrl_and_a_baseline
    out = tmp_path / "out"
    plain, implied5, implied7 = (_rule_file(tmp_path / "plain.yaml"), _rule_file(tmp_path / "i5.yaml", implied=IMPLIED),
                                 _rule_file(tmp_path / "i7.yaml", implied={"grid_points": 7}))
    calls = []
    real = script.probe_budget_input
    monkeypatch.setattr(script, "probe_budget_input", lambda *a, **k: (calls.append(k["implied_grid"]), real(*a, **k))[1])
    one = runs[:1]
    assert _call(script, *_args(one, plain, out)) == 0 and len(calls) == 1
    assert _call(script, *_args(one, implied5, out)) == 0 and len(calls) == 2  # Ergebnis ohne `implied`: neu
    assert _call(script, *_args(one, implied5, out)) == 0 and len(calls) == 2  # passend: übersprungen
    assert _call(script, *_args(one, implied7, out)) == 0 and len(calls) == 3  # anderes Raster: neu
    assert _call(script, *_args(one, plain, out)) == 0 and len(calls) == 4  # Ergebnis mit `implied`, Regel ohne: neu
    assert "implied" not in (out / f"{runs[0].name}.json").read_text(encoding="utf-8")
    assert _call(script, *_args(one, implied5, out)) == 0 and len(calls) == 5
    _run(tmp_path, runs[0].name, model_seed=0, seed=0, multiplier_mean_last_fifth=0.9)  # dasselbe Modell, anderes lambda
    assert _call(script, *_args(one, implied5, out)) == 0 and len(calls) == 6
    assert _call(script, *_args(one, implied5, out)) == 0 and len(calls) == 6


def test_the_tables_ignore_results_of_another_implied_setting(tmp_path, script, three_chrl_and_a_baseline):
    runs, _ = three_chrl_and_a_baseline
    out = tmp_path / "out"
    assert _call(script, *_args(runs[:2], _rule_file(tmp_path / "i7.yaml", implied={"grid_points": 7}), out)) == 0
    assert _call(script, *_args(runs[2:], _rule_file(tmp_path / "i5.yaml", implied=IMPLIED), out)) == 0
    assert len(pd.read_csv(out / "budget_probe_runs.csv")) == 1  # nur das passende Ergebnis


@pytest.mark.parametrize("value", ["yes", 5, None, [5], {}, {"grid_points": 1}, {"grid_points": 2.5}, {"grid_points": True},
                                   {"grid_points": "21"}, {"grid_points": 5, "extra": 1}])
def test_an_unusable_implied_setting_aborts_with_two_before_any_output(tmp_path, script, three_chrl_and_a_baseline, value):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml", implied=value), tmp_path / "out"
    assert _call(script, *_args(runs, rule, out)) == 2
    assert not out.exists()


def test_the_shipped_interaction_rule_is_the_critic_rule_plus_the_implied_setting(tmp_path, script, three_chrl_and_a_baseline):
    critic = yaml.safe_load(CRITIC_RULE.read_text(encoding="utf-8"))
    interaction = yaml.safe_load(INTERACTION_RULE.read_text(encoding="utf-8"))
    assert interaction == {**critic, "implied": {"grid_points": 21}}
    assert interaction["critic"] is True
    header = INTERACTION_RULE.read_text(encoding="utf-8")
    assert "Eintrag 57" in header and "2026-11-01" in header and "Es gibt keine Schwelle" in header
    runs, _ = three_chrl_and_a_baseline
    assert _call(script, *_args(runs[:1], INTERACTION_RULE, tmp_path / "out")) == 0
    stored = json.loads((tmp_path / "out" / f"{runs[0].name}.json").read_text(encoding="utf-8"))
    assert stored["n_episodes"] == 20 and stored["implied"] == {"grid_points": 21} and "qc_shift" in stored
    assert all(np.isfinite(stored[key]) for key in IMPLIED_NAMES if key != "responsiveness")


# ----- Skript: lokaler Gradient am Critic (Regelschlüssel `gradient`) -----

GRADIENT_METRICS = ("grad_ref_norm", "grad_change", "grad_change_rel", "grad_angle_deg")


def test_script_gradient_columns_only_with_rule_key(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, baseline = three_chrl_and_a_baseline
    out_plain, out_grad = tmp_path / "plain", tmp_path / "grad"
    # ohne den Schlüssel: nichts davon in JSON, Tabellen oder Übersicht
    assert _call(script, *_args([*runs, baseline], _rule_file(tmp_path / "plain.yaml"), out_plain, "--include-baseline")) == 0
    for path in [*out_plain.glob("*.json"), out_plain / "budget_probe_runs.csv", out_plain / "budget_probe_cells.csv"]:
        text = path.read_text(encoding="utf-8")
        assert "grad_" not in text and "gradient" not in text
    assert "grad_" not in capsys.readouterr().out
    # mit dem Schlüssel
    rule = _rule_file(tmp_path / "grad.yaml", gradient=True)
    assert _call(script, *_args([*runs, baseline], rule, out_grad, "--include-baseline")) == 0
    stored = json.loads((out_grad / f"{runs[1].name}.json").read_text(encoding="utf-8"))
    assert stored["gradient"] is True and stored["gradient_lambda"] == pytest.approx(0.3) and "implied" not in stored
    for key in GRADIENT_NAMES:
        assert key in stored, key
    assert all(np.isfinite(stored[key]) for key in (*GRADIENT_METRICS, "grad_zero_decisions"))
    assert isinstance(stored["grad_zero_decisions"], int) and set(stored["grad_angle_deg_by_fraction"]) == {"0.5", "0"}
    control = json.loads((out_grad / f"{baseline.name}.json").read_text(encoding="utf-8"))
    assert control["grad_change"] == 0.0 and control["grad_change_rel"] == 0.0 and control["grad_angle_deg"] == 0.0
    table = pd.read_csv(out_grad / "budget_probe_runs.csv")
    assert {*GRADIENT_METRICS, "grad_zero_decisions", "gradient_lambda", "grad_angle_deg_at_0.5", "grad_angle_deg_at_0"} <= set(table.columns)
    assert "grad_angle_deg_by_fraction" not in table.columns
    cells = pd.read_csv(out_grad / "budget_probe_cells.csv").set_index("system")
    values = [json.loads((out_grad / f"{run.name}.json").read_text(encoding="utf-8")) for run in runs]
    for metric in GRADIENT_METRICS:
        series = [v[metric] for v in values]
        low, high = t_interval(series, 0.05)
        assert cells.loc["chrl", metric] == pytest.approx(np.mean(series))
        assert cells.loc["chrl", f"{metric}_ci_t_low"] == pytest.approx(low)
        assert cells.loc["chrl", f"{metric}_ci_t_high"] == pytest.approx(high)
    assert cells.loc["hiro_baseline", "grad_change"] == 0.0 and cells.loc["hiro_baseline", "grad_angle_deg"] == 0.0
    assert "grad_angle_deg" in capsys.readouterr().out
    # die Kennzahlen der Policy sind mit und ohne die Abfrage gleich
    plain = pd.read_csv(out_plain / "budget_probe_runs.csv")
    for metric in ("shift_m", "shift_rel", "delta_clear", "frac_positive"):
        assert plain[metric].tolist() == pytest.approx(table[metric].tolist())


def test_script_shows_an_undefined_angle_as_null_and_skips_it_in_the_cells(tmp_path, script, three_chrl_and_a_baseline, monkeypatch, capsys):
    runs, _ = three_chrl_and_a_baseline
    real = script.probe_budget_input

    def zero_low(*args, **kwargs):
        actual, table = real(*args, **kwargs)
        table.loc[table["fraction"] == 0.0, GRADIENT_COLUMNS] = 0.0  # g(low) = Nullvektor bei jeder Entscheidung: kein Winkel
        return actual, table

    monkeypatch.setattr(script, "probe_budget_input", zero_low)
    out = tmp_path / "out"
    assert _call(script, *_args(runs, _rule_file(tmp_path / "r.yaml", gradient=True), out)) == 0
    stored = json.loads((out / f"{runs[0].name}.json").read_text(encoding="utf-8"))
    assert stored["grad_angle_deg"] is None and stored["grad_angle_deg_by_fraction"]["0"] is None  # null, kein NaN
    assert stored["grad_zero_decisions"] == stored["n_decisions"] and np.isfinite(stored["grad_angle_deg_by_fraction"]["0.5"])
    text = (out / "budget_probe_runs.csv").read_text(encoding="utf-8")
    assert "nan" not in text.lower()  # ein leeres Feld
    assert math.isnan(pd.read_csv(out / "budget_probe_runs.csv").loc[0, "grad_angle_deg"])
    cells = pd.read_csv(out / "budget_probe_cells.csv")
    assert math.isnan(cells.loc[0, "grad_angle_deg"]) and np.isfinite(cells.loc[0, "grad_change"])
    assert "grad_angle_deg ist in 3 von 3 Läufen NaN" in capsys.readouterr().err


def test_script_combines_critic_implied_and_gradient_in_one_rule(tmp_path, script, three_chrl_and_a_baseline):
    runs, baseline = three_chrl_and_a_baseline
    out_all, out_grad = tmp_path / "all", tmp_path / "grad"
    rule = _rule_file(tmp_path / "all.yaml", critic=True, implied=IMPLIED, gradient=True)
    assert _call(script, *_args([*runs, baseline], rule, out_all, "--include-baseline")) == 0
    stored = json.loads((out_all / f"{runs[1].name}.json").read_text(encoding="utf-8"))
    for key in (*GRADIENT_NAMES, *IMPLIED_NAMES, "qc_shift", "qc_shift_rel", "implied_lambda", "gradient_lambda"):
        assert key in stored, key
    assert stored["implied"] == IMPLIED and stored["gradient"] is True and stored["critic"] is True
    table = pd.read_csv(out_all / "budget_probe_runs.csv")
    assert {*GRADIENT_METRICS, *IMPLIED_NAMES, "qc_shift", "qc_shift_rel"} <= set(table.columns)
    cells = pd.read_csv(out_all / "budget_probe_cells.csv")
    assert {*GRADIENT_METRICS, *IMPLIED_NAMES, "qc_shift"} <= set(cells.columns)
    # der Gradient allein ergibt dieselben Zahlen wie in der Kombination
    assert _call(script, *_args([*runs, baseline], _rule_file(tmp_path / "g.yaml", gradient=True), out_grad, "--include-baseline")) == 0
    alone = pd.read_csv(out_grad / "budget_probe_runs.csv")
    for metric in GRADIENT_METRICS:
        assert alone[metric].tolist() == pytest.approx(table[metric].tolist())


def test_script_passes_lambda_from_the_summary_and_the_reference_fraction_to_the_gradient(tmp_path, script, monkeypatch):
    run = _run(tmp_path, "chrl_B25_T10_s0", multiplier_mean_last_fifth=0.7)
    seen = []
    real = script.probe_budget_input
    monkeypatch.setattr(script, "probe_budget_input", lambda *a, **k: (seen.append(
        (k["gradient_lambda"], k["implied_lambda"], k["reference_fraction"])), real(*a, **k))[1])
    rule = _rule_file(tmp_path / "r.yaml", gradient=True, reference_fraction=0.5)
    assert _call(script, *_args([run], rule, tmp_path / "out")) == 0
    assert seen == [(0.7, None, 0.5)]  # lambda nur für die Messung, die danach fragt
    stored = json.loads((tmp_path / "out" / f"{run.name}.json").read_text(encoding="utf-8"))
    assert stored["gradient_lambda"] == pytest.approx(0.7) and "implied_lambda" not in stored


@pytest.mark.parametrize("lam", [-0.5, float("nan"), float("inf"), "0.3", True, None])
def test_a_bad_multiplier_fails_that_run_under_a_gradient_rule(tmp_path, script, three_chrl_and_a_baseline, capsys, lam):
    runs, _ = three_chrl_and_a_baseline
    broken = _run(tmp_path, "chrl_B25_T10_s9", seed=9, multiplier_mean_last_fifth=lam)
    rule, out = _rule_file(tmp_path / "rule.yaml", gradient=True), tmp_path / "out"
    assert _call(script, *_args([broken, *runs], rule, out)) == 1
    assert len(list(out.glob("*.json"))) == 3 and not (out / "budget_probe_runs.csv").exists()  # ein Lauf fehlt: keine Tabelle
    assert "multiplier_mean_last_fifth" in capsys.readouterr().err


def test_a_missing_multiplier_fails_that_run_only_when_the_rule_asks_for_the_gradient(tmp_path, script, three_chrl_and_a_baseline, capsys):
    runs, _ = three_chrl_and_a_baseline
    without = _run(tmp_path, "chrl_B25_T10_s9", seed=9)
    assert _call(script, *_args([without], _rule_file(tmp_path / "plain.yaml"), tmp_path / "plain")) == 0
    assert _call(script, *_args([without, *runs], _rule_file(tmp_path / "rule.yaml", gradient=True), tmp_path / "out")) == 1
    assert "multiplier_mean_last_fifth" in capsys.readouterr().err
    assert len(list((tmp_path / "out").glob("*.json"))) == 3


def test_a_stored_result_matches_only_with_the_same_gradient_setting_and_multiplier(tmp_path, script, three_chrl_and_a_baseline, monkeypatch):
    runs, _ = three_chrl_and_a_baseline
    out = tmp_path / "out"
    plain, grad = _rule_file(tmp_path / "plain.yaml"), _rule_file(tmp_path / "grad.yaml", gradient=True)
    calls = []
    real = script.probe_budget_input
    monkeypatch.setattr(script, "probe_budget_input", lambda *a, **k: (calls.append(k["gradient_lambda"]), real(*a, **k))[1])
    one = runs[:1]
    assert _call(script, *_args(one, plain, out)) == 0 and calls == [None]
    assert _call(script, *_args(one, grad, out)) == 0 and calls == [None, 0.3]  # Ergebnis ohne `gradient`: neu
    assert _call(script, *_args(one, grad, out)) == 0 and len(calls) == 2  # passend: übersprungen
    assert _call(script, *_args(one, plain, out)) == 0 and len(calls) == 3  # Ergebnis mit `gradient`, Regel ohne: neu
    assert "grad" not in (out / f"{runs[0].name}.json").read_text(encoding="utf-8")
    assert _call(script, *_args(one, grad, out)) == 0 and len(calls) == 4
    _run(tmp_path, runs[0].name, model_seed=0, seed=0, multiplier_mean_last_fifth=0.9)  # dasselbe Modell, anderes lambda
    assert _call(script, *_args(one, grad, out)) == 0 and calls[-1] == 0.9 and len(calls) == 5
    assert _call(script, *_args(one, grad, out)) == 0 and len(calls) == 5


def test_the_tables_ignore_results_of_another_gradient_setting(tmp_path, script, three_chrl_and_a_baseline):
    runs, _ = three_chrl_and_a_baseline
    out = tmp_path / "out"
    assert _call(script, *_args(runs[:2], _rule_file(tmp_path / "grad.yaml", gradient=True), out)) == 0
    assert _call(script, *_args(runs[2:], _rule_file(tmp_path / "plain.yaml"), out)) == 0
    assert len(pd.read_csv(out / "budget_probe_runs.csv")) == 1  # nur das passende Ergebnis
    assert "grad_" not in (out / "budget_probe_runs.csv").read_text(encoding="utf-8")


@pytest.mark.parametrize("value", ["yes", 1, None, [True], {}])
def test_a_gradient_flag_that_is_not_a_boolean_aborts_with_two(tmp_path, script, three_chrl_and_a_baseline, value):
    runs, _ = three_chrl_and_a_baseline
    rule, out = _rule_file(tmp_path / "rule.yaml", gradient=value), tmp_path / "out"
    assert _call(script, *_args(runs, rule, out)) == 2
    assert not out.exists()


def test_script_runs_torch_with_one_thread(script, monkeypatch):
    monkeypatch.setattr(script, "main", lambda *a, **k: 0)
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        with pytest.raises(SystemExit) as stop:
            script.cli()
        assert stop.value.code == 0 and torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)
