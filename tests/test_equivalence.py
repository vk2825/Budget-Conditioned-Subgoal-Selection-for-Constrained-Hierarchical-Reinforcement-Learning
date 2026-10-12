import math

import numpy as np
import pytest
from scipy import stats

from chrl.analysis.equivalence import compare_groups, outcome, welch_tost

# Endkosten der Validierung (Protokoll Eintrag 39, 10 eigene gegen 10 Referenz-Seeds)
OWN = [30.2, 7.4, 31.2, 23.0, 29.3, 16.0, 19.6, 33.1, 27.8, 25.1]
REF = [18.2, 24.4, 21.0, 26.8, 7.4, 25.2, 23.4, 20.9, 7.6, 35.6]
RULE = {"margin": 8.0, "alpha": 0.05, "difference_alpha": 0.05, "budget": 25.0, "cost_tolerance": 2.5}


def test_hand_computed_welch_interval_and_degrees_of_freedom():
    # a: Mittel 2, Varianz 4; b: Mittel 1, Varianz 1; se = sqrt(4/3 + 1/3), df = (5/3)^2 / ((4/3)^2/2 + (1/3)^2/2) = 50/17
    result = welch_tost([0.0, 2.0, 4.0], [0.0, 1.0, 2.0], margin=10.0, alpha=0.05)
    se, df = math.sqrt(5 / 3), 50 / 17
    half = stats.t.ppf(0.95, df) * se
    assert result["diff"] == pytest.approx(1.0) and result["se"] == pytest.approx(se) and result["df"] == pytest.approx(df)
    assert result["ci_low"] == pytest.approx(1.0 - half) and result["ci_high"] == pytest.approx(1.0 + half)


def test_both_one_sided_p_values_equal_scipy_welch_tests_on_shifted_data():
    a, b, margin = np.array(OWN), np.array(REF), 8.0
    result = welch_tost(a, b, margin=margin, alpha=0.05)
    lower = stats.ttest_ind(a + margin, b, equal_var=False, alternative="greater").pvalue  # H0: diff <= -margin
    upper = stats.ttest_ind(a - margin, b, equal_var=False, alternative="less").pvalue  # H0: diff >= +margin
    assert result["p_lower"] == pytest.approx(lower) and result["p_upper"] == pytest.approx(upper)
    assert result["p_tost"] == pytest.approx(max(lower, upper))


def test_the_interval_verdict_and_the_p_value_verdict_always_agree():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = rng.normal(0.0, 5.0, 12), rng.normal(rng.uniform(-6, 6), 5.0, 12)
        result = welch_tost(a, b, margin=8.0, alpha=0.05)
        assert result["equivalent"] == (result["ci_low"] > -8.0 and result["ci_high"] < 8.0) == (result["p_tost"] < 0.05)


def test_ten_against_ten_cannot_show_equivalence_within_the_margin_but_forty_can():
    assert welch_tost(OWN, REF, margin=8.0, alpha=0.05)["equivalent"] is False  # gemessen: Intervall reicht über +8
    rng = np.random.default_rng(1)
    a, b = rng.normal(22.0, 8.0, 40), rng.normal(22.0, 8.0, 40)
    assert welch_tost(a, b, margin=8.0, alpha=0.05)["equivalent"] is True


def test_a_clear_shift_is_not_equivalent_and_the_wrong_sign_cannot_pass():
    rng = np.random.default_rng(2)
    a, b = rng.normal(40.0, 3.0, 20), rng.normal(20.0, 3.0, 20)
    for first, second in ((a, b), (b, a)):
        result = welch_tost(first, second, margin=8.0, alpha=0.05)
        assert result["equivalent"] is False and result["p_tost"] > 0.5


def test_inputs_are_checked():
    with pytest.raises(ValueError, match="mindestens 2"):
        welch_tost([1.0], [1.0, 2.0], margin=8.0, alpha=0.05)
    with pytest.raises(ValueError, match="nicht endlich"):
        welch_tost([1.0, np.nan, 3.0], [1.0, 2.0, 3.0], margin=8.0, alpha=0.05)
    with pytest.raises(ValueError, match="Streuung"):
        welch_tost([5.0, 5.0, 5.0], [5.0, 5.0, 5.0], margin=8.0, alpha=0.05)
    with pytest.raises(ValueError, match="margin"):
        welch_tost([1.0, 2.0], [1.0, 2.0], margin=0.0, alpha=0.05)
    with pytest.raises(ValueError, match="alpha"):
        welch_tost([1.0, 2.0], [1.0, 2.0], margin=8.0, alpha=0.7)


def test_outcome_table_is_fixed_in_advance():
    assert outcome(equivalent=True, different=False) == "äquivalent"
    assert outcome(equivalent=True, different=True) == "verschieden, aber innerhalb des Rands"
    assert outcome(equivalent=False, different=True) == "verschieden"
    assert outcome(equivalent=False, different=False) == "unentschieden"


def test_compare_groups_reproduces_the_ten_against_ten_numbers_of_the_protocol():
    result = compare_groups(OWN, REF, RULE)
    # die Endkosten oben sind auf eine Nachkommastelle gerundet, das Protokoll nennt p = 0,397 und 0,141
    assert result["welch_p"] == pytest.approx(0.397, abs=3e-3) and result["fisher_p"] == pytest.approx(0.141, abs=3e-3)
    assert (result["own_feasible"], result["ref_feasible"], result["limit"]) == (5, 9, 27.5)
    assert result["different"] is False and result["outcome"] == "unentschieden"


def test_a_difference_in_the_feasible_count_alone_counts_as_different():
    own = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]
    ref = [28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0]
    result = compare_groups(own, ref, RULE)
    assert result["fisher_p"] < 0.05 and result["different"] is True
