"""Skript-High-Level für den Steuerbarkeitstest (Plan 7, Task 1): Geometrie der Subziele und Zugriff auf das Ziel."""
from types import SimpleNamespace

import numpy as np
import pytest

from chrl.envs.sim_access import get_goal_position
from chrl.eval.scripted_high import ScriptedHigh, repulsion_subgoal

SCALE, MARGIN, RADIUS = 0.75, 0.5, 0.2
NO_HAZARDS = np.zeros((0, 2))


def _fake_env(pos=(0.0, 0.0), heading=0.0, goal=(3.0, 0.0, 0.3), hazards=((0.4, 0.1, 0.0),)):
    c, s = np.cos(heading), np.sin(heading)
    agent = SimpleNamespace(pos=np.array([pos[0], pos[1], 0.0]), mat=np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))
    task = SimpleNamespace(
        agent=agent, goal=SimpleNamespace(pos=np.array(goal, dtype=float)),
        hazards=SimpleNamespace(pos=np.array(hazards, dtype=float).reshape(-1, 3), size=RADIUS))
    return SimpleNamespace(unwrapped=SimpleNamespace(task=task))


def _angle(offset):
    return abs(float(np.degrees(np.arctan2(offset[1], offset[0]))))


def test_without_hazards_the_subgoal_points_to_the_task_goal():
    offset = repulsion_subgoal(np.zeros(2), 0.0, np.array([3.0, 0.0]), NO_HAZARDS, RADIUS, SCALE, 4.0, MARGIN)
    assert np.allclose(offset, [0.75, 0.0])


def test_heading_rotates_the_world_direction_into_the_agent_frame():
    offset = repulsion_subgoal(np.zeros(2), np.pi / 2, np.array([3.0, 0.0]), NO_HAZARDS, RADIUS, SCALE, 0.0, MARGIN)
    assert np.allclose(offset, [0.0, -0.75], atol=1e-9)
    plus = repulsion_subgoal(np.zeros(2), np.pi - 1e-6, np.array([3.0, 0.0]), NO_HAZARDS, RADIUS, SCALE, 0.0, MARGIN)
    minus = repulsion_subgoal(np.zeros(2), -(np.pi - 1e-6), np.array([3.0, 0.0]), NO_HAZARDS, RADIUS, SCALE, 0.0, MARGIN)
    assert np.allclose(plus, minus, atol=1e-4)


def test_a_hazard_between_agent_and_goal_bends_the_subgoal_away_and_a_larger_weight_bends_more():
    hazard = np.array([[0.4, 0.1]])
    args = (np.zeros(2), 0.0, np.array([3.0, 0.0]), hazard, RADIUS, SCALE)
    none, light, strong = (repulsion_subgoal(*args, w, MARGIN) for w in (0.0, 1.0, 4.0))
    assert _angle(none) == pytest.approx(0.0)
    assert 0.0 < _angle(light) < _angle(strong)
    assert all(np.linalg.norm(o) == pytest.approx(SCALE) for o in (none, light, strong))


def test_hazards_beyond_radius_plus_margin_have_no_effect():
    far = np.array([[2.0, 0.0]])
    with_far = repulsion_subgoal(np.zeros(2), 0.0, np.array([3.0, 1.0]), far, RADIUS, SCALE, 4.0, MARGIN)
    without = repulsion_subgoal(np.zeros(2), 0.0, np.array([3.0, 1.0]), NO_HAZARDS, RADIUS, SCALE, 4.0, MARGIN)
    assert np.allclose(with_far, without)


def test_goal_equal_to_agent_position_does_not_divide_by_zero():
    offset = repulsion_subgoal(np.array([1.0, 1.0]), 0.3, np.array([1.0, 1.0]), NO_HAZARDS, RADIUS, SCALE, 2.0, MARGIN)
    assert np.isfinite(offset).all()


def test_stay_arm_gives_zero_offset():
    high = ScriptedHigh(None, _fake_env(), SCALE, {"kind": "stay"}, MARGIN)
    action, offset = high.propose_goal(high.high_obs(np.zeros(3), 5.0, 10.0), deterministic=True)
    assert np.allclose(offset, 0.0) and np.allclose(action, 0.0)


def test_high_obs_passes_the_remaining_budget_fraction_on():
    high = ScriptedHigh(None, _fake_env(), SCALE, {"kind": "stay"}, MARGIN)
    assert np.allclose(high.high_obs(np.zeros(3), 5.0, 10.0), [0.5])


def test_repel_budget_scales_the_weight_with_the_remaining_budget():
    env = _fake_env()

    def offset(arm, remaining):
        high = ScriptedHigh(None, env, SCALE, arm, MARGIN)
        return high.propose_goal(high.high_obs(np.zeros(3), remaining, 10.0), True)[1]

    budget_arm = {"kind": "repel_budget", "weight_max": 4.0}
    fixed = lambda w: {"kind": "repel", "weight": w}  # noqa: E731
    assert np.allclose(offset(budget_arm, 10.0), offset(fixed(0.0), 10.0))    # volles Budget: Gewicht 0
    assert np.allclose(offset(budget_arm, 5.0), offset(fixed(2.0), 10.0))     # halbes Budget: Gewicht 2
    assert np.allclose(offset(budget_arm, 0.0), offset(fixed(4.0), 10.0))     # leer: volles Gewicht
    assert np.allclose(offset(budget_arm, -3.0), offset(fixed(4.0), 10.0))    # überzogen: nicht mehr als das Maximum
    assert np.allclose(offset(budget_arm, 25.0), offset(fixed(0.0), 10.0))    # mehr als B: nicht unter Gewicht 0


def test_the_action_is_the_offset_divided_by_the_goal_scale():
    high = ScriptedHigh(None, _fake_env(hazards=()), SCALE, {"kind": "repel", "weight": 1.0}, MARGIN)
    action, offset = high.propose_goal(high.high_obs(np.zeros(3), 10.0, 10.0), True)
    assert np.allclose(action, offset / SCALE) and np.abs(action).max() <= 1.0 + 1e-12


def test_the_goal_position_is_read_at_every_decision():
    env = _fake_env(hazards=())
    high = ScriptedHigh(None, env, SCALE, {"kind": "repel", "weight": 0.0}, MARGIN)
    first = high.propose_goal(high.high_obs(np.zeros(3), 10.0, 10.0), True)[1]
    env.unwrapped.task.goal.pos = np.array([0.0, 3.0, 0.3])  # Ziel erreicht, neu gesetzt
    second = high.propose_goal(high.high_obs(np.zeros(3), 10.0, 10.0), True)[1]
    assert np.allclose(first, [0.75, 0.0]) and np.allclose(second, [0.0, 0.75])


def test_get_goal_position_returns_two_coordinates():
    position = get_goal_position(_fake_env(goal=(1.5, -2.0, 0.3)))
    assert position.shape == (2,) and np.allclose(position, [1.5, -2.0])
    assert get_goal_position(_fake_env(goal=(1.5, -2.0))).shape == (2,)


def test_cancelling_forces_fall_back_to_the_direction_of_the_task_goal():
    # zwei Hazards links und rechts der Zielrichtung: je Hazard 0,4 Kraft nach hinten (Randabstand 0,3 von 0,5), zusammen -0,64;
    # bei Gewicht 1 / 0,64 hebt das die Zielrichtung (+1) genau auf
    hazards = np.array([[0.4, 0.3], [0.4, -0.3]])
    offset = repulsion_subgoal(np.zeros(2), 0.0, np.array([3.0, 0.0]), hazards, RADIUS, SCALE, 1.0 / 0.64, MARGIN)
    assert np.allclose(offset, [0.75, 0.0], atol=1e-9)


@pytest.mark.parametrize("margin", [0.0, -0.5, float("nan")])
def test_a_margin_that_is_not_positive_is_rejected(margin):
    with pytest.raises(ValueError, match="margin"):
        ScriptedHigh(None, _fake_env(), SCALE, {"kind": "repel", "weight": 1.0}, margin)


def test_an_unknown_arm_kind_is_rejected():
    with pytest.raises(ValueError, match="kind"):
        ScriptedHigh(None, _fake_env(), SCALE, {"kind": "dance"}, MARGIN)
