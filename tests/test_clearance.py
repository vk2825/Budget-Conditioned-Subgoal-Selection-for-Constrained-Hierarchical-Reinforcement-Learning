import numpy as np

from chrl.analysis.clearance import hazard_clearance, subgoal_world


def test_clearance_outside():
    value = hazard_clearance(np.array([1.0, 0.0]), np.array([[0.0, 0.0]]), 0.2)
    assert np.isclose(value, 0.8)


def test_clearance_inside_is_negative():
    value = hazard_clearance(np.array([0.1, 0.0]), np.array([[0.0, 0.0]]), 0.2)
    assert np.isclose(value, -0.1)


def test_no_hazards_gives_inf():
    assert hazard_clearance(np.array([0.0, 0.0]), np.empty((0, 2)), 0.2) == np.inf


def test_subgoal_world():
    out = subgoal_world(np.array([1.0, 1.0]), np.pi / 2, np.array([1.0, 0.0]))
    assert np.allclose(out, [1.0, 2.0], atol=1e-9)
