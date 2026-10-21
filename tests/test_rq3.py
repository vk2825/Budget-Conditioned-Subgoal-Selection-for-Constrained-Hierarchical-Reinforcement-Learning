import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.stats import spearmanr

from chrl.analysis.metrics import bootstrap_ci
from chrl.analysis.rq3 import bin_by_budget, compare_systems, goal_density, trend_support, within_run_trend

RULE = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "rq3_rule.yaml").read_text(encoding="utf-8"))
EDGES = [-math.inf, 0.0, 0.25, 0.5, 0.75, math.inf]
BOOT = {"n_boot": 2000, "alpha": 0.05, "seed": 0}


# ---------- Hilfen ----------

def _decisions(rows, run_id="r0"):
    """Tabelle im Format von eval_decisions.csv (nur die Spalten der Analyse): Zeilen (b_frac, clear_goal, clear_agent)."""
    return pd.DataFrame([{"run_id": run_id, "episode": 0, "decision": i, "b_frac": b, "clear_goal": g, "clear_agent": a,
                          "goal_dx": 0.0, "goal_dy": 0.0} for i, (b, g, a) in enumerate(rows)])


def _runs(per_run: dict):
    """Mehrere Läufe: {run_id: [(b_frac, clear_goal, clear_agent), ...]}."""
    return pd.concat([_decisions(rows, run_id) for run_id, rows in per_run.items()], ignore_index=True)


def _bin(table, label_lo):
    row = table[table["lo"] == label_lo]
    assert len(row) == 1, table
    return row.iloc[0]


# ---------- Regeldatei ----------

def test_committed_rule_has_the_registered_values():
    assert RULE == {
        "edges": [-math.inf, 0.0, 0.25, 0.5, 0.75, 1.0, math.inf], "min_count": 50, "min_runs": 3, "time_bins": None,
        "metrics": ["clear_goal", "clear_delta"],
        "trend_ranges": {"all": {"min_b_frac": None, "max_b_frac": None},
                         "nonnegative": {"min_b_frac": 0.0, "max_b_frac": None},
                         "informative": {"min_b_frac": None, "max_b_frac": 1.0}},
        "min_informative": 30, "alpha": 0.05, "n_boot": 10000, "bootstrap_seed": 0, "min_seeds": 5,
        "effect_interval": "t", "expected_direction_of_difference": "negative", "hypothesis_confirmed": True,
        "primary_metric": "clear_delta", "primary_range": "all", "main_cell": {"budget": 25, "episode_len": 1000},
    }
    assert RULE["hypothesis_confirmed"] is True  # Vanessa hat die Erwartung am 2026-10-21 vor Sicht der Ergebnisse bestätigt
    assert RULE["primary_metric"] in RULE["metrics"] and RULE["primary_range"] in RULE["trend_ranges"]


def test_the_committed_edges_give_the_cost_free_decisions_their_own_bin():
    # b_frac = 1,0 (jeder Episodenstart, jede Episode ohne Kosten) liegt allein in [1, inf), nicht mehr in [0.75, ...)
    rows = [(1.0, 9.0, 0.0)] * 4 + [(0.9, 1.0, 0.0)] * 2 + [(0.75, 1.0, 0.0)]
    table = bin_by_budget(_runs({"r0": rows}), RULE["edges"], min_count=1, min_runs=1, **BOOT)
    assert table["bin"].tolist()[-2:] == ["[0.75, 1)", "[1, inf)"]
    assert table["n_decisions"].tolist() == [0, 0, 0, 0, 3, 4]
    assert table["clear_goal_mean"].tolist()[-2:] == [1.0, 9.0]



# ---------- bin_by_budget ----------

def test_bins_under_the_minimum_count_are_nan_and_not_a_trend():
    # drei Läufe; Behälter [0.5, 0.75) bekommt 49 Entscheidungen (zu wenig), Behälter [0.75, inf) genau 50
    per_run = {"r0": [(0.6, 1.0, 0.5)] * 17 + [(0.9, 2.0, 1.0)] * 17, "r1": [(0.6, 1.0, 0.5)] * 16 + [(0.9, 2.0, 1.0)] * 17,
               "r2": [(0.6, 1.0, 0.5)] * 16 + [(0.9, 2.0, 1.0)] * 16}
    table = bin_by_budget(_runs(per_run), EDGES, min_count=50, **BOOT)
    low, enough = _bin(table, 0.5), _bin(table, 0.75)
    assert low["n_decisions"] == 49 and low["n_runs"] == 3
    assert low[[c for c in table.columns if c.endswith(("_mean", "_ci_low", "_ci_high"))]].isna().all()
    assert enough["n_decisions"] == 50 and enough["clear_goal_mean"] == pytest.approx(2.0)
    assert enough["clear_agent_mean"] == pytest.approx(1.0) and enough["clear_delta_mean"] == pytest.approx(1.0)


def test_negative_budget_has_its_own_bin_and_edges_are_half_open():
    rows = [(-0.3, 1, 0), (-1e-9, 1, 0), (0.0, 2, 0), (0.24, 2, 0), (0.25, 3, 0), (0.5, 4, 0), (0.75, 5, 0), (1.0, 5, 0)]
    table = bin_by_budget(_runs({"r0": rows}), EDGES, min_count=1, min_runs=1, **BOOT)
    assert table["n_decisions"].tolist() == [2, 2, 1, 1, 2]
    assert table["clear_goal_mean"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert table["lo"].tolist() == EDGES[:-1] and table["hi"].tolist() == EDGES[1:]
    assert table["n_decisions"].sum() == len(rows)


def test_bin_means_are_taken_per_run_and_not_per_decision():
    # Behälter [0.5, 0.75): Lauf a 90 Entscheidungen mit Abstand 0, Lauf b 10 mit Abstand 10, Lauf c 10 mit Abstand 0
    per_run = {"a": [(0.6, 0.0, 0.0)] * 90, "b": [(0.6, 10.0, 0.0)] * 10, "c": [(0.6, 0.0, 0.0)] * 10}
    row = _bin(bin_by_budget(_runs(per_run), EDGES, min_count=50, **BOOT), 0.5)
    assert row["n_decisions"] == 110 and row["n_runs"] == 3
    assert row["clear_goal_mean"] == pytest.approx(10.0 / 3.0)  # Mittel der Laufmittel; über Entscheidungen wären es 0,91
    low, high = bootstrap_ci([0.0, 10.0, 0.0], BOOT["n_boot"], BOOT["alpha"], BOOT["seed"])  # Bootstrap über Läufe
    assert (row["clear_goal_ci_low"], row["clear_goal_ci_high"]) == pytest.approx((low, high))
    assert row["clear_goal_ci_low"] == 0.0 and row["clear_goal_ci_high"] > 6.0  # über 110 Entscheidungen wäre es sehr eng


def test_a_bin_with_many_decisions_but_too_few_runs_is_nan():
    per_run = {"a": [(0.6, 1.0, 0.0)] * 500, "b": [(0.6, 2.0, 0.0)] * 500}
    row = _bin(bin_by_budget(_runs(per_run), EDGES, min_count=50, **BOOT), 0.5)
    assert row["n_decisions"] == 1000 and row["n_runs"] == 2
    assert math.isnan(row["clear_goal_mean"]) and math.isnan(row["clear_goal_ci_low"])
    ok = _bin(bin_by_budget(_runs(per_run), EDGES, min_count=50, min_runs=2, **BOOT), 0.5)
    assert ok["clear_goal_mean"] == pytest.approx(1.5) and ok["clear_goal_ci_low"] <= 1.5 <= ok["clear_goal_ci_high"]


def test_a_single_run_gives_a_mean_but_no_interval():
    row = _bin(bin_by_budget(_runs({"a": [(0.6, 3.0, 1.0)] * 5}), EDGES, min_count=1, min_runs=1, **BOOT), 0.5)
    assert row["clear_goal_mean"] == 3.0 and row["clear_delta_mean"] == 2.0
    assert math.isnan(row["clear_goal_ci_low"]) and math.isnan(row["clear_goal_ci_high"])


def test_clear_delta_is_goal_minus_agent_clearance():
    rows = [(0.6, 5.0, 2.0), (0.6, 1.0, 4.0)]
    row = _bin(bin_by_budget(_runs({"a": rows}), EDGES, min_count=1, min_runs=1, **BOOT), 0.5)
    assert row["clear_goal_mean"] == 3.0 and row["clear_agent_mean"] == 3.0 and row["clear_delta_mean"] == 0.0
    negative = _bin(bin_by_budget(_runs({"a": [(0.6, 1.0, 4.0)]}), EDGES, min_count=1, min_runs=1, **BOOT), 0.5)
    assert negative["clear_delta_mean"] == -3.0


def test_empty_bins_are_listed_with_zero_counts_and_nan():
    table = bin_by_budget(_runs({"a": [(0.6, 1.0, 0.0)]}), EDGES, min_count=1, min_runs=1, **BOOT)
    assert len(table) == 5
    empty = _bin(table, 0.0)
    assert empty["n_decisions"] == 0 and empty["n_runs"] == 0 and math.isnan(empty["clear_goal_mean"])
    assert {"bin", "lo", "hi", "n_decisions", "n_runs", "clear_goal_mean", "clear_goal_ci_low", "clear_goal_ci_high",
            "clear_agent_mean", "clear_agent_ci_low", "clear_agent_ci_high", "clear_delta_mean", "clear_delta_ci_low",
            "clear_delta_ci_high"} == set(table.columns)
    assert len(set(table["bin"])) == 5 and all(isinstance(label, str) and label for label in table["bin"])


def test_a_decision_outside_every_bin_is_an_error():
    with pytest.raises(ValueError, match="Behälter"):
        bin_by_budget(_runs({"a": [(-0.5, 1.0, 0.0)]}), [0.0, 0.5, 1.0], min_count=1, **BOOT)
    with pytest.raises(ValueError, match="Behälter"):
        bin_by_budget(_runs({"a": [(1.0, 1.0, 0.0)]}), [0.0, 0.5, 1.0], min_count=1, **BOOT)  # [lo, hi): 1.0 gehört nicht dazu
    inside = bin_by_budget(_runs({"a": [(0.99, 1.0, 0.0)]}), [0.0, 0.5, 1.0], min_count=1, min_runs=1, **BOOT)
    assert inside["n_decisions"].tolist() == [0, 1]


@pytest.mark.parametrize("column,value", [("b_frac", math.nan), ("b_frac", math.inf), ("clear_goal", math.inf),
                                          ("clear_agent", math.inf), ("clear_goal", math.nan)])
def test_non_finite_values_are_an_error(column, value):
    table = _runs({"a": [(0.6, 1.0, 0.0), (0.6, 1.0, 0.0)]})
    table.loc[1, column] = value
    with pytest.raises(ValueError, match=column):
        bin_by_budget(table, EDGES, min_count=1, **BOOT)


def test_bad_edges_and_missing_columns_are_errors():
    table = _runs({"a": [(0.6, 1.0, 0.0)]})
    for edges in ([0.0], [0.5, 0.2, 1.0], [0.0, 0.0, 1.0]):
        with pytest.raises(ValueError, match="edges"):
            bin_by_budget(table, edges, min_count=1, **BOOT)
    with pytest.raises(ValueError, match="clear_agent"):
        bin_by_budget(table.drop(columns=["clear_agent"]), EDGES, min_count=1, **BOOT)


def test_baseline_control_uses_the_same_analysis_for_a_single_system():
    rows = {f"r{i}": [(0.1 * j, 1.0 + j + i, 0.5) for j in range(10)] for i in range(3)}
    plain = _runs(rows)
    reference = bin_by_budget(plain, EDGES, min_count=1, **BOOT)
    for system, use_budget in (("hiro_baseline", False), ("chrl", True)):  # eine einheitliche Systemspalte stört nicht
        labelled = plain.assign(system=system, use_budget=use_budget, cell="B25_T1000")
        pd.testing.assert_frame_equal(bin_by_budget(labelled, EDGES, min_count=1, **BOOT), reference)
        assert within_run_trend(labelled[labelled["run_id"] == "r0"], 2) == within_run_trend(
            plain[plain["run_id"] == "r0"], 2)


def test_mixed_systems_or_cells_in_one_table_are_an_error():
    table = _runs({"a": [(0.6, 1.0, 0.0)] * 3, "b": [(0.6, 1.0, 0.0)] * 3})
    table["system"] = ["hiro_baseline"] * 3 + ["chrl"] * 3
    with pytest.raises(ValueError, match="system"):
        bin_by_budget(table, EDGES, min_count=1, **BOOT)
    with pytest.raises(ValueError, match="system"):
        goal_density(table, bins=2, edges=EDGES, extent=1.0)
    cells = table.drop(columns="system").assign(cell=["B25_T1000"] * 3 + ["B25_T500"] * 3)
    with pytest.raises(ValueError, match="cell"):
        bin_by_budget(cells, EDGES, min_count=1, **BOOT)
    with pytest.raises(ValueError, match="cell"):
        goal_density(cells, bins=2, edges=EDGES, extent=1.0)


def test_missing_run_ids_are_an_error():
    table = _runs({"a": [(0.6, 1.0, 0.0)] * 3, "b": [(0.6, 1.0, 0.0)] * 3})
    table.loc[2, "run_id"] = None
    with pytest.raises(ValueError, match="run_id"):
        bin_by_budget(table, EDGES, min_count=1, **BOOT)
    with pytest.raises(ValueError, match="run_id"):
        within_run_trend(table, time_bins=1)
    with pytest.raises(ValueError, match="run_id"):
        goal_density(table, bins=2, edges=EDGES, extent=1.0)


# ---------- within_run_trend ----------

def _grid(episodes=5, decisions=4, clear=lambda e, d: 10.0 * d + e, g_rank=None):
    """Ein Lauf: je Episode die Entscheidungen 0..decisions-1; b_frac fällt mit der Zeit und mit dem Episodenindex."""
    rows = []
    for e in range(episodes):
        for d in range(decisions):
            rows.append({"run_id": "r0", "episode": e, "decision": d, "b_frac": 1.0 - 0.2 * d - 0.02 * e,
                         "clear_goal": clear(e, d), "clear_agent": 0.0})
    return pd.DataFrame(rows)


def test_trend_is_zero_when_clearance_depends_only_on_time():
    rank = [2, 5, 3, 1, 4]  # Rangkorrelation mit dem Episodenindex exakt 0 (Summe der Rangdifferenzquadrate 20 bei n = 5)
    table = _grid(clear=lambda e, d: 10.0 * d + 0.1 * rank[e])
    pooled = spearmanr(table["b_frac"], table["clear_goal"])[0]
    assert pooled < -0.8  # über alle Entscheidungen sähe der Zeitverlauf wie ein starker Effekt aus
    assert within_run_trend(table, time_bins=4) == pytest.approx(0.0, abs=1e-12)


def test_trend_detects_a_dependence_on_budget_at_fixed_time():
    table = _grid(clear=lambda e, d: 10.0 * d + e)  # im Zeitabschnitt steigt der Abstand mit fallendem b_frac
    assert within_run_trend(table, time_bins=4) == pytest.approx(-1.0)
    flipped = _grid(clear=lambda e, d: 10.0 * d - e)
    assert within_run_trend(flipped, time_bins=4) == pytest.approx(1.0)


def _stratum_run(parts):
    """parts: Liste (Entscheidungsindizes, b_frac-Liste, clear_goal-Liste); eine Zeile je Entscheidung."""
    rows = []
    for indices, bs, gs in parts:
        for index, b, g in zip(indices, bs, gs):
            rows.append({"run_id": "r0", "episode": 0, "decision": index, "b_frac": b, "clear_goal": g, "clear_agent": 0.0})
    return pd.DataFrame(rows)


def test_strata_split_the_decision_index_into_equal_parts_and_are_weighted_by_size():
    # Entscheidungen 0..9, 3 Zeitabschnitte: floor(d * 3 / 10) -> {0..3}, {4..6}, {7..9}
    table = _stratum_run([
        ([0, 1, 2, 3], [0.9, 0.8, 0.7, 0.6], [1, 2, 3, 4]),    # rho = -1, Gewicht 4
        ([4, 5, 6], [0.5, 0.4, 0.3], [3, 2, 1]),                # rho = +1, Gewicht 3
        ([7, 8, 9], [0.2, 0.1, 0.0], [5, 5, 5]),                # konstant: übersprungen
    ])
    assert within_run_trend(table, time_bins=3) == pytest.approx((4 * -1.0 + 3 * 1.0) / 7.0)


def test_the_last_decision_belongs_to_the_last_stratum():
    table = _stratum_run([([0, 1, 2], [0.9, 0.8, 0.7], [1, 2, 3]), ([3, 4, 5], [0.6, 0.5, 0.4], [3, 2, 1])])
    assert within_run_trend(table, time_bins=2) == pytest.approx(0.0)  # -1 und +1 mit gleichem Gewicht
    assert math.isnan(within_run_trend(table, time_bins=3))  # drei Abschnitte {0,1}, {2,3}, {4,5}: je nur 2 verschiedene b_frac


def test_strata_with_too_few_distinct_budgets_or_constant_clearance_are_skipped_without_warning():
    two_values = _stratum_run([([0, 1, 2, 3], [0.5, 0.5, 0.4, 0.4], [1, 2, 3, 4])])
    constant = _stratum_run([([0, 1, 2, 3], [0.9, 0.8, 0.7, 0.6], [2, 2, 2, 2])])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(within_run_trend(two_values, time_bins=1))
        assert math.isnan(within_run_trend(constant, time_bins=1))
        usable = _stratum_run([([0, 1, 2], [0.5, 0.4, 0.3], [1, 2, 3]), ([3, 4, 5], [0.5, 0.5, 0.4], [1, 2, 3])])
        assert within_run_trend(usable, time_bins=2) == pytest.approx(-1.0)  # nur der erste Abschnitt zählt


def test_clear_delta_metric_and_invalid_metric():
    table = _grid(clear=lambda e, d: 7.0)  # clear_goal konstant
    table["clear_agent"] = [10.0 * d - e for e in range(5) for d in range(4)]  # Agentenabstand steigt mit fallendem b_frac nicht
    assert math.isnan(within_run_trend(table, 4, metric="clear_goal"))
    # clear_delta = 7 - clear_agent = 7 - 10 d + e: im Abschnitt steigt delta mit dem Episodenindex, b_frac fällt: rho = -1
    assert within_run_trend(table, 4, metric="clear_delta") == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="metric"):
        within_run_trend(table, 4, metric="clear_agent")


def test_min_b_frac_restricts_to_decisions_with_non_negative_budget():
    b = [0.6, 0.4, 0.2, 0.0, -0.2, -0.4]
    clear = [1.0, 2.0, 3.0, 4.0, 3.0, 2.0]  # für b >= 0 streng fallend in b (rho -1), darunter wieder fallend im Abstand
    table = _decisions([(bb, g, 0.0) for bb, g in zip(b, clear)])
    assert within_run_trend(table, time_bins=1, min_b_frac=0.0) == pytest.approx(-1.0)  # b = 0.0 zählt dazu
    expected_all = spearmanr(b, clear)[0]
    assert within_run_trend(table, time_bins=1) == pytest.approx(expected_all)
    assert expected_all > -1.0 + 0.1


def test_no_usable_stratum_or_empty_run_gives_nan_and_bad_input_is_an_error():
    empty = _decisions([(0.5, 1.0, 0.0)]).iloc[0:0]
    assert math.isnan(within_run_trend(empty, time_bins=2))
    negative_only = _decisions([(-0.1, 1.0, 0.0), (-0.2, 2.0, 0.0), (-0.3, 3.0, 0.0)])
    assert math.isnan(within_run_trend(negative_only, time_bins=1, min_b_frac=0.0))
    with pytest.raises(ValueError, match="time_bins"):
        within_run_trend(negative_only, time_bins=0)
    bad = negative_only.copy()
    bad.loc[0, "clear_goal"] = math.inf
    with pytest.raises(ValueError, match="clear_goal"):
        within_run_trend(bad, time_bins=1)
    two_runs = pd.concat([negative_only, negative_only.assign(run_id="other")], ignore_index=True)
    with pytest.raises(ValueError, match="run_id"):
        within_run_trend(two_runs, time_bins=1)


# ---------- Trend je Entscheidungsindex (R19), Datenbasis (R20) ----------

def _simulate(seed, clear, episodes=100, n_dec=40, cost_scale=1.0, share_with_costs=1.0, budget=25.0):
    """Ein Lauf: `episodes` Episoden mit `n_dec` Entscheidungen; b_frac fällt monoton durch zufällige Kosten (nur in dem Anteil
    `share_with_costs` der Episoden gibt es überhaupt Kosten). `clear(b_frac, decision, rng)` liefert den Abstand des Subziels."""
    rng = np.random.default_rng(seed)
    rows = []
    for episode in range(episodes):
        has_costs = rng.random() < share_with_costs
        spent = 0.0
        for decision in range(n_dec):
            b_frac = 1.0 - spent / budget
            rows.append({"run_id": "r0", "episode": episode, "decision": decision, "b_frac": b_frac,
                         "clear_goal": clear(b_frac, decision, rng), "clear_agent": 0.0})
            if has_costs:
                spent += rng.exponential(cost_scale)
    return pd.DataFrame(rows)


def _time_only(b_frac, decision, rng):
    return 0.5 * decision + rng.normal(0.0, 1.0)  # hängt nur vom Entscheidungsindex ab


def _budget_effect(b_frac, decision, rng):
    return -6.0 * b_frac + rng.normal(0.0, 1.0)  # hängt nur vom Budget ab


def test_exact_decision_index_strata_remove_a_pure_time_effect_that_wide_strata_leave_in():
    table = _simulate(1, _time_only)  # ~40 Entscheidungen je Episode, 100 Episoden, kein Budgeteffekt
    assert abs(within_run_trend(table, time_bins=None)) < 0.05
    # vier gleich breite Abschnitte à 10 Indizes: b_frac fällt innerhalb des Abschnitts mit dem Index, der Abstand steigt mit ihm
    assert within_run_trend(table, time_bins=4) < -0.05


def test_a_budget_effect_at_fixed_decision_index_is_detected_with_exact_strata():
    trend = within_run_trend(_simulate(2, _budget_effect), time_bins=None)
    assert -0.8 < trend < -0.4  # Vorzeichen und grobe Größe (wahre Abhängigkeit -6 * b_frac plus Rauschen)


def test_exact_strata_skip_decision_zero_and_give_the_same_trend_with_a_constant_decision_zero():
    table = _simulate(3, _budget_effect, episodes=60, n_dec=10)
    without_zero = table[table["decision"] > 0]
    assert within_run_trend(table, time_bins=None) == pytest.approx(within_run_trend(without_zero, time_bins=None))
    assert trend_support(table)["n_strata_used"] == 9  # Index 0 hat nur b_frac = 1,0


def _support_table():
    rows = [(0, 1.0, 1.0)] * 4                                              # Index 0: nur b_frac 1,0 -> übersprungen
    rows += [(1, 1.0, 1.0), (1, 0.9, 2.0), (1, 0.8, 3.0), (1, 0.7, 4.0)]    # Index 1: 4 Entscheidungen, rho = -1
    rows += [(2, 1.0, 1.0), (2, 1.0, 2.0), (2, 0.5, 3.0), (2, 0.4, 4.0)]    # Index 2: 3 verschiedene b_frac
    rows += [(3, 0.5, 1.0), (3, 0.4, 2.0)]                                  # Index 3: nur 2 verschiedene -> übersprungen
    return pd.DataFrame([{"run_id": "r0", "episode": i, "decision": d, "b_frac": b, "clear_goal": g, "clear_agent": 0.0}
                         for i, (d, b, g) in enumerate(rows)])


def test_trend_support_counts_the_decisions_behind_a_trend():
    table = _support_table()
    support = trend_support(table)
    assert set(support) == {"n_decisions_used", "n_strata_used", "n_informative", "share_at_one"}
    assert support["n_decisions_used"] == 8 and support["n_strata_used"] == 2
    assert support["n_informative"] == 5 and support["share_at_one"] == pytest.approx(3 / 8)
    rho_two = -4.5 / math.sqrt(4.5 * 5.0)  # Index 2: Ränge von b_frac [3,5; 3,5; 2; 1] gegen [1; 2; 3; 4]
    assert within_run_trend(table) == pytest.approx((4 * -1.0 + 4 * rho_two) / 8)


def test_trend_support_uses_the_same_selection_as_the_trend():
    table = _support_table()
    below_one = trend_support(table, max_b_frac=1.0)  # b_frac = 1,0 fällt weg (exklusive Obergrenze)
    assert below_one["n_decisions_used"] == 3 and below_one["n_strata_used"] == 1 and below_one["n_informative"] == 3
    assert below_one["share_at_one"] == 0.0
    assert within_run_trend(table, max_b_frac=1.0) == pytest.approx(-1.0)
    exclusive = trend_support(table.assign(b_frac=table["b_frac"].replace(0.9, 0.95)), max_b_frac=0.95)
    assert exclusive["n_decisions_used"] == 0  # 0,95 selbst ist ausgeschlossen, darunter bleiben zu wenige verschiedene Werte
    negative = _decisions([(0.2, 1.0, 0.0), (0.1, 2.0, 0.0), (0.0, 3.0, 0.0), (-0.1, 4.0, 0.0)]).assign(decision=0)
    assert trend_support(negative)["n_decisions_used"] == 4
    assert trend_support(negative, min_b_frac=0.0)["n_decisions_used"] == 3  # untere Grenze inklusive, Negatives fällt weg
    assert within_run_trend(negative, min_b_frac=0.0) == pytest.approx(-1.0)
    none_used = trend_support(table, min_b_frac=2.0)
    assert none_used["n_decisions_used"] == 0 and none_used["n_strata_used"] == 0 and none_used["n_informative"] == 0
    assert math.isnan(none_used["share_at_one"])


def test_min_informative_turns_a_thin_trend_into_nan():
    table = _support_table()  # 5 Entscheidungen mit b_frac < 1 in brauchbaren Abschnitten
    assert math.isnan(within_run_trend(table, min_informative=6))
    assert not math.isnan(within_run_trend(table, min_informative=5))
    assert not math.isnan(within_run_trend(table, min_informative=0))


def test_time_bins_none_and_integer_both_validate_and_integer_strata_still_work():
    table = _grid(clear=lambda e, d: 10.0 * d + e)
    assert within_run_trend(table, time_bins=4) == pytest.approx(-1.0)
    assert within_run_trend(table, time_bins=None) == pytest.approx(-1.0)  # 4 Entscheidungen: Abschnitt = Index
    with pytest.raises(ValueError, match="time_bins"):
        trend_support(table, time_bins=0)
    with pytest.raises(ValueError, match="metric"):
        trend_support(table, metric="clear_agent")


def test_cost_frequency_changes_the_share_at_one_and_the_informative_range_keeps_the_sign():
    every = _simulate(4, _budget_effect, share_with_costs=1.0)
    few = _simulate(5, _budget_effect, share_with_costs=0.2)  # 80 % der Episoden bleiben bei b_frac = 1,0
    assert trend_support(every)["share_at_one"] == 0.0 and trend_support(few)["share_at_one"] > 0.6
    informative = [within_run_trend(table, max_b_frac=1.0, min_informative=30) for table in (every, few)]
    assert all(-0.9 < value < -0.4 for value in informative)  # gleiche wahre Abhängigkeit, gleiches Vorzeichen
    assert abs(informative[0] - informative[1]) < 0.2
    assert all(trend_support(table, max_b_frac=1.0)["share_at_one"] == 0.0 for table in (every, few))
    assert trend_support(few, max_b_frac=1.0)["n_informative"] < trend_support(every, max_b_frac=1.0)["n_informative"]


# ---------- compare_systems ----------

BASE = [0.0, 0.1, -0.1, 0.05, -0.05]
SHIFT = [0.3, 0.35, 0.25, 0.3, 0.32]


def _trends(base, chrl, cell="B25_T1000", base_seeds=None, chrl_seeds=None):
    rows = [{"system": "hiro_baseline", "seed": s, "cell": cell, "trend": v}
            for s, v in zip(base_seeds if base_seeds is not None else range(len(base)), base)]
    rows += [{"system": "chrl", "seed": s, "cell": cell, "trend": v}
             for s, v in zip(chrl_seeds if chrl_seeds is not None else range(len(chrl)), chrl)]
    return pd.DataFrame(rows)


def _rule(**over):
    return {**RULE, **over}


def test_paired_comparison_reports_the_difference_interval_and_effect_sizes():
    chrl = [b - s for b, s in zip(BASE, SHIFT)]
    result = compare_systems(_trends(BASE, chrl), RULE)["B25_T1000"]
    diffs = -np.array(SHIFT)
    assert result["mean_diff"] == pytest.approx(diffs.mean())
    low, high = bootstrap_ci(diffs, RULE["n_boot"], RULE["alpha"], RULE["bootstrap_seed"])
    assert (result["ci_low"], result["ci_high"]) == pytest.approx((low, high))
    assert result["d_z"] == pytest.approx(diffs.mean() / diffs.std(ddof=1))
    assert result["hedges_g"] == pytest.approx(0.8 * result["d_z"])  # J = 0,8 bei 5 Paaren
    assert result["baseline_mean"] == pytest.approx(np.mean(BASE)) and result["chrl_mean"] == pytest.approx(np.mean(chrl))
    b_low, b_high = bootstrap_ci(BASE, RULE["n_boot"], RULE["alpha"], RULE["bootstrap_seed"])
    assert (result["baseline_ci_low"], result["baseline_ci_high"]) == pytest.approx((b_low, b_high))
    c_low, c_high = bootstrap_ci(chrl, RULE["n_boot"], RULE["alpha"], RULE["bootstrap_seed"])
    assert (result["chrl_ci_low"], result["chrl_ci_high"]) == pytest.approx((c_low, c_high))
    assert (result["n_baseline"], result["n_chrl"], result["n_pairs"]) == (5, 5, 5)
    assert result["incomplete"] is False
    assert result["effect"] is True and result["direction"] == -1


def test_meets_expected_direction_depends_on_the_expected_direction_of_the_difference():
    lower = _trends(BASE, [b - s for b, s in zip(BASE, SHIFT)])
    higher = _trends(BASE, [b + s for b, s in zip(BASE, SHIFT)])
    cell = "B25_T1000"
    assert compare_systems(lower, _rule(expected_direction_of_difference="negative"))[cell]["meets_expected_direction"] is True
    assert compare_systems(lower, _rule(expected_direction_of_difference="positive"))[cell]["meets_expected_direction"] is False
    assert compare_systems(higher, _rule(expected_direction_of_difference="positive"))[cell]["meets_expected_direction"] is True
    wrong_way = compare_systems(higher, _rule(expected_direction_of_difference="negative"))[cell]
    assert wrong_way["effect"] is True and wrong_way["direction"] == 1 and wrong_way["meets_expected_direction"] is False


def test_a_difference_whose_interval_contains_zero_is_no_effect():
    diffs = [-0.1, 0.1, -0.2, 0.25, 0.0]
    result = compare_systems(_trends(BASE, [b + d for b, d in zip(BASE, diffs)]), RULE)["B25_T1000"]
    assert result["ci_low"] < 0 < result["ci_high"]
    assert result["effect"] is False and result["meets_expected_direction"] is False
    assert result["direction"] == 1  # Vorzeichen des Mittels (0,01), unabhängig vom Effekturteil


def test_hypothesis_confirmed_is_copied_from_the_rule():
    trends = _trends(BASE, BASE)
    assert compare_systems(trends, _rule(hypothesis_confirmed=True))["B25_T1000"]["hypothesis_confirmed"] is True
    assert compare_systems(trends, _rule(hypothesis_confirmed=False))["B25_T1000"]["hypothesis_confirmed"] is False


def test_paired_comparison_needs_seeds_in_both_systems():
    # Baseline Seeds 0..4, CHRL Seeds 2..6: gepaart sind nur 2, 3, 4 (Paarung nach Seed, nicht nach Position)
    chrl = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = compare_systems(_trends(BASE, chrl, chrl_seeds=[2, 3, 4, 5, 6]), RULE)["B25_T1000"]
    expected = [1.0 - BASE[2], 2.0 - BASE[3], 3.0 - BASE[4]]
    assert result["n_pairs"] == 3 and result["incomplete"] is True
    assert result["mean_diff"] == pytest.approx(np.mean(expected))
    assert (result["n_baseline"], result["n_chrl"]) == (5, 5)
    assert result["chrl_mean"] == pytest.approx(3.0)  # die Gruppenmittel nutzen alle Seeds des Systems
    # ... die gepaarten Mittel nur die Seeds 2, 3, 4; ihre Differenz ist mean_diff
    assert result["mean_paired_baseline"] == pytest.approx(np.mean(BASE[2:])) and result["mean_paired_chrl"] == pytest.approx(2.0)
    assert result["mean_paired_chrl"] - result["mean_paired_baseline"] == pytest.approx(result["mean_diff"])
    assert result["chrl_mean"] - result["baseline_mean"] != pytest.approx(result["mean_diff"])
    # deutlicher Abstand, aber nur 3 von 5 Paaren: kein Effekturteil
    assert result["effect"] is False and result["meets_expected_direction"] is False
    assert result["verdict"] == "unvollständig" and result["direction"] == 1


def test_nan_trends_are_dropped_from_groups_and_pairs():
    chrl = [b - 0.3 for b in BASE]
    chrl[1] = math.nan
    result = compare_systems(_trends(BASE, chrl), RULE)["B25_T1000"]
    assert (result["n_baseline"], result["n_chrl"], result["n_pairs"]) == (5, 4, 4)
    assert result["incomplete"] is True and result["mean_diff"] == pytest.approx(-0.3)
    assert result["chrl_mean"] == pytest.approx(np.mean([b - 0.3 for i, b in enumerate(BASE) if i != 1]))


def test_a_cell_in_only_one_system_gives_nan_and_does_not_crash():
    only_baseline = _trends(BASE, [], chrl_seeds=[])
    both = pd.concat([_trends(BASE, [b - 0.3 for b in BASE]), _trends(BASE, [], cell="B10_T1000")], ignore_index=True)
    result = compare_systems(both, RULE)
    solo = result["B10_T1000"]
    assert solo["n_baseline"] == 5 and solo["n_chrl"] == 0 and solo["n_pairs"] == 0
    assert solo["incomplete"] is True and solo["effect"] is False and solo["direction"] == 0
    assert solo["meets_expected_direction"] is False
    for key in ("chrl_mean", "chrl_ci_low", "chrl_ci_high", "mean_diff", "ci_low", "ci_high", "d_z", "hedges_g"):
        assert math.isnan(solo[key]), key
    assert solo["baseline_mean"] == pytest.approx(np.mean(BASE))
    assert result["B25_T1000"]["n_pairs"] == 5  # die andere Zelle bleibt unberührt
    assert compare_systems(only_baseline, RULE)["B25_T1000"]["n_pairs"] == 0


def test_incomplete_follows_min_seeds_and_one_pair_has_no_interval():
    assert compare_systems(_trends(BASE, BASE), _rule(min_seeds=5))["B25_T1000"]["incomplete"] is False
    assert compare_systems(_trends(BASE, BASE), _rule(min_seeds=6))["B25_T1000"]["incomplete"] is True
    one = compare_systems(_trends(BASE[:1], [0.5]), RULE)["B25_T1000"]
    assert one["n_pairs"] == 1 and one["mean_diff"] == pytest.approx(0.5)
    assert all(math.isnan(one[k]) for k in ("ci_low", "ci_high", "d_z", "hedges_g"))
    assert one["effect"] is False and one["direction"] == 1


T_975_4 = 2.7764451051977987  # t(0,975; 4) aus der Tabelle, nicht aus scipy
SPLIT = [-0.5, 0.5, 1.5, 2.5, 3.5]  # Bootstrap-Intervall schließt die Null aus, das t-Intervall nicht (im Test nachgerechnet)


def _t_half(values):
    return T_975_4 * np.std(values, ddof=1) / math.sqrt(len(values))


def test_the_comparison_reports_t_intervals_for_both_means_and_the_difference():
    chrl = [b + d for b, d in zip(BASE, [1.0, 2.0, 3.0, 4.0, 5.0])]
    result = compare_systems(_trends(BASE, chrl), RULE)["B25_T1000"]
    half = T_975_4 * math.sqrt(2.5) / math.sqrt(5)  # Differenzen 1..5
    assert half == pytest.approx(1.9632431614775605)
    assert (result["ci_t_low"], result["ci_t_high"]) == pytest.approx((3.0 - half, 3.0 + half), rel=1e-9)
    base_half = T_975_4 * math.sqrt(0.025 / 4) / math.sqrt(5)  # Streuung von BASE: Quadratsumme 0,025, n - 1 = 4
    assert (result["baseline_ci_t_low"], result["baseline_ci_t_high"]) == pytest.approx((-base_half, base_half), abs=1e-12)
    chrl_mean = np.mean(chrl)
    assert (result["chrl_ci_t_low"], result["chrl_ci_t_high"]) == pytest.approx(
        (chrl_mean - _t_half(chrl), chrl_mean + _t_half(chrl)), rel=1e-9)
    low, high = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], RULE["n_boot"], RULE["alpha"], RULE["bootstrap_seed"])
    assert (result["ci_low"], result["ci_high"]) == pytest.approx((low, high), abs=1e-9)  # Bootstrap bleibt daneben


def test_t_intervals_are_nan_below_two_values():
    one = compare_systems(_trends(BASE[:1], [0.5]), RULE)["B25_T1000"]
    for key in ("ci_t_low", "ci_t_high", "baseline_ci_t_low", "baseline_ci_t_high", "chrl_ci_t_low", "chrl_ci_t_high"):
        assert math.isnan(one[key]), key
    solo = compare_systems(_trends(BASE, [], chrl_seeds=[]), RULE)["B25_T1000"]
    assert math.isnan(solo["chrl_ci_t_low"]) and not math.isnan(solo["baseline_ci_t_low"])
    assert math.isnan(solo["mean_paired_baseline"]) and math.isnan(solo["mean_paired_chrl"])


def test_the_effect_of_the_comparison_follows_the_interval_named_by_the_rule():
    boot_low, _ = bootstrap_ci(SPLIT, RULE["n_boot"], RULE["alpha"], RULE["bootstrap_seed"])
    t_low = np.mean(SPLIT) - _t_half(SPLIT)
    assert boot_low > 0 and t_low < 0  # Voraussetzung: die beiden Intervalle urteilen verschieden
    trends = _trends(BASE, [b + d for b, d in zip(BASE, SPLIT)])
    rule = _rule(expected_direction_of_difference="positive")
    by_t = compare_systems(trends, {**rule, "effect_interval": "t"})["B25_T1000"]
    by_boot = compare_systems(trends, {**rule, "effect_interval": "bootstrap"})["B25_T1000"]
    assert by_t["ci_t_low"] == pytest.approx(t_low) and by_t["ci_low"] == pytest.approx(boot_low, abs=1e-9)
    assert by_t["effect"] is False and by_t["meets_expected_direction"] is False and by_t["verdict"] == "kein Effekt"
    assert by_boot["effect"] is True and by_boot["meets_expected_direction"] is True
    assert by_boot["verdict"] == "Effekt in erwarteter Richtung"
    for bad in ("T", "percentile", None):
        with pytest.raises(ValueError, match="effect_interval"):
            compare_systems(trends, {**rule, "effect_interval": bad})


def test_an_incomplete_comparison_has_no_positive_verdict_but_keeps_its_numbers():
    # 4 Paare mit klarem Abstand (Differenzen -1..-4): t-Intervall schließt die Null aus
    trends = _trends(BASE[:4], [b - d for b, d in zip(BASE[:4], [1.0, 2.0, 3.0, 4.0])])
    strict = compare_systems(trends, RULE)["B25_T1000"]  # min_seeds 5
    assert strict["incomplete"] is True and strict["ci_t_high"] < 0 and strict["mean_diff"] == pytest.approx(-2.5)
    assert strict["effect"] is False and strict["meets_expected_direction"] is False
    assert strict["verdict"] == "unvollständig" and strict["direction"] == -1
    lenient = compare_systems(trends, _rule(min_seeds=4))["B25_T1000"]
    assert lenient["incomplete"] is False and lenient["effect"] is True and lenient["meets_expected_direction"] is True
    assert lenient["verdict"] == "Effekt in erwarteter Richtung"


def test_the_verdict_names_exactly_one_of_four_outcomes():
    lower = _trends(BASE, [b - s for b, s in zip(BASE, SHIFT)])
    cell = "B25_T1000"
    assert compare_systems(lower, _rule(expected_direction_of_difference="negative"))[cell]["verdict"] == (
        "Effekt in erwarteter Richtung")
    assert compare_systems(lower, _rule(expected_direction_of_difference="positive"))[cell]["verdict"] == (
        "Effekt entgegen der Erwartung")
    no_effect = _trends(BASE, [b + d for b, d in zip(BASE, [-0.1, 0.1, -0.2, 0.25, 0.0])])
    assert compare_systems(no_effect, RULE)[cell]["verdict"] == "kein Effekt"
    assert compare_systems(_trends(BASE, [], chrl_seeds=[]), RULE)[cell]["verdict"] == "unvollständig"
    # hypothesis_confirmed bleibt davon getrennt
    confirmed = compare_systems(lower, _rule(hypothesis_confirmed=True))[cell]
    assert confirmed["hypothesis_confirmed"] is True and confirmed["verdict"] == "Effekt in erwarteter Richtung"


def test_cells_are_independent_and_input_errors_are_loud():
    two = pd.concat([_trends(BASE, [b - 0.3 for b in BASE], cell="B25_T1000"),
                     _trends(BASE, [b + 0.3 for b in BASE], cell="B25_T500")], ignore_index=True)
    result = compare_systems(two, RULE)
    assert result["B25_T1000"]["direction"] == -1 and result["B25_T500"]["direction"] == 1
    duplicated = pd.concat([_trends(BASE, BASE), _trends(BASE, BASE).iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="doppelt"):
        compare_systems(duplicated, RULE)
    unknown = _trends(BASE, BASE).assign(system="other")
    with pytest.raises(ValueError, match="system"):
        compare_systems(unknown, RULE)
    with pytest.raises(ValueError, match="expected_direction_of_difference"):
        compare_systems(_trends(BASE, BASE), _rule(expected_direction_of_difference="up"))
    with pytest.raises(ValueError, match="cell"):
        compare_systems(_trends(BASE, BASE).drop(columns=["cell"]), RULE)


# ---------- goal_density ----------

def _goals(rows):
    """Zeilen (b_frac, goal_dx, goal_dy)."""
    return pd.DataFrame([{"run_id": "r0", "decision": i, "b_frac": b, "goal_dx": x, "goal_dy": y}
                         for i, (b, x, y) in enumerate(rows)])


def test_density_counts_every_decision_once():
    rng = np.random.default_rng(3)
    rows = [(float(b), float(x), float(y)) for b, x, y in zip(rng.uniform(-0.5, 1.0, 400), rng.uniform(-1, 1, 400),
                                                               rng.uniform(-1, 1, 400))]
    rows += [(1.0, 1.0, -1.0), (0.0, -1.0, 1.0), (-0.0001, 0.0, 0.0)]  # Ränder des Quadrats und der Behälter
    table = _goals(rows)
    density = goal_density(table, bins=8, edges=EDGES, extent=1.0)
    assert density.shape == (5, 8, 8) and density.sum() == len(rows)
    per_bin = bin_by_budget(table.assign(clear_goal=0.0, clear_agent=0.0), EDGES, min_count=1, min_runs=1, **BOOT)
    assert density.sum(axis=(1, 2)).tolist() == per_bin["n_decisions"].tolist()  # dieselbe halboffene Zuordnung


def test_density_axes_are_dx_then_dy_and_the_first_axis_is_the_budget_bin():
    density = goal_density(_goals([(0.6, 0.9, -0.9)]), bins=4, edges=EDGES, extent=1.0)
    assert density.sum() == 1 and density[3, 3, 0] == 1  # b_frac 0,6 -> Behälter 3, dx 0,9 -> 3, dy -0,9 -> 0
    other = goal_density(_goals([(-0.2, -0.9, 0.9)]), bins=4, edges=EDGES, extent=1.0)
    assert other[0, 0, 3] == 1 and other.sum() == 1


def test_density_handles_the_borders_of_the_square_and_other_columns():
    density = goal_density(_goals([(0.6, 1.0, 1.0), (0.6, -1.0, -1.0)]), bins=2, edges=EDGES, extent=1.0)
    assert density[3, 1, 1] == 1 and density[3, 0, 0] == 1 and density.sum() == 2
    table = _goals([(0.6, 0.5, 0.5), (0.6, 0.5, 0.5)]).assign(step=[5, 15])
    by_step = goal_density(table, bins=2, edges=[0, 10, 20], extent=1.0, by="step")
    assert by_step.shape == (2, 2, 2) and by_step[0, 1, 1] == 1 and by_step[1, 1, 1] == 1


def test_density_with_a_decision_outside_the_square_or_the_bins_is_an_error():
    with pytest.raises(ValueError, match="extent"):
        goal_density(_goals([(0.6, 1.01, 0.0)]), bins=4, edges=EDGES, extent=1.0)
    with pytest.raises(ValueError, match="extent"):
        goal_density(_goals([(0.6, 0.0, -1.5)]), bins=4, edges=EDGES, extent=1.0)
    with pytest.raises(ValueError, match="Behälter"):
        goal_density(_goals([(2.0, 0.0, 0.0)]), bins=4, edges=[0.0, 1.0], extent=1.0)
    with pytest.raises(ValueError, match="goal_dx"):
        goal_density(_goals([(0.6, math.nan, 0.0)]), bins=4, edges=EDGES, extent=1.0)
    with pytest.raises(ValueError, match="bins"):
        goal_density(_goals([(0.6, 0.0, 0.0)]), bins=0, edges=EDGES, extent=1.0)
    with pytest.raises(ValueError, match="extent"):
        goal_density(_goals([(0.6, 0.0, 0.0)]), bins=4, edges=EDGES, extent=0.0)
    assert goal_density(_goals([(0.6, 0.0, 0.0)]).iloc[0:0], bins=4, edges=EDGES, extent=1.0).sum() == 0
