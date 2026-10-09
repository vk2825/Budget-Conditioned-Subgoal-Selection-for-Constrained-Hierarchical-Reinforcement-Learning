import pytest

from chrl.agents.lagrange import CostWindow, LagrangeMultiplier


def test_matches_omnisafe_growth():
    # Referenzwerte: OmniSafe-Klasse Lagrange mit Adam, lambda_lr 5e-7, Kosten 50 gegen Grenze 25 (gemessen 2026-10-09)
    lam = LagrangeMultiplier(init=0.0, lr=5e-7)
    for _ in range(40):
        lam.update(50.0, 25.0)
    assert lam.value == pytest.approx(2.0e-5, rel=1e-3)
    for _ in range(360):
        lam.update(50.0, 25.0)
    assert lam.value == pytest.approx(2.0e-4, rel=1e-3)


def test_stays_zero_below_limit_and_never_negative():
    lam = LagrangeMultiplier(init=0.0, lr=1e-3)
    for _ in range(100):
        lam.update(10.0, 25.0)
    assert lam.value == 0.0


def test_nonfinite_cost_is_rejected():
    with pytest.raises(ValueError):
        LagrangeMultiplier(0.0, 1e-3).update(float("nan"), 25.0)


def test_window_mean_none_when_empty_and_keeps_last_50():
    window = CostWindow(50)
    assert window.mean() is None
    for cost in range(60):
        window.add(float(cost))
    assert window.mean() == pytest.approx(sum(range(10, 60)) / 50)
