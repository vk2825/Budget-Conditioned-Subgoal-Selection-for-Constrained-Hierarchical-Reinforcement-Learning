"""Steuerbarkeitstest, zweiter Budget-Regeltyp: Schwellen-Arm, Vergleich mit der Hülle der festen Arme, Zusammenführen der Läufe.

Alle Zahlen sind synthetisch (wie in `test_controllability_analysis.py`) und lassen sich von Hand nachrechnen.
"""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chrl.analysis.controllability import frontier_gain, load_probe, validate_verdicts, verdicts, write_report
from chrl.eval.controllability import check_manifest, validate_rule, write_manifest
from chrl.eval.controllability_merge import merge_probe_dirs
from chrl.eval.scripted_high import ScriptedHigh
from test_controllability_analysis import BASE, VERDICT_RULE, _frame, _one_run, _rule, _run_frame
from test_scripted_high import MARGIN, SCALE, _fake_env

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
THRESHOLD_ARM = {"name": "repel_thr", "kind": "repel_threshold", "threshold": 0.5, "weight_above": 0.0, "weight_below": 4.0}


def _rule_with_threshold(**kwargs):
    rule = _rule(**kwargs)
    rule["arms"].append(dict(THRESHOLD_ARM))
    return rule


def _thr_frame(**per_arm):
    return _frame(repel_thr=per_arm.pop("repel_thr", (8.5, 15.0)), **per_arm)


# ---------------------------------------------------------------- Schwellen-Arm im Skript-High-Level


def test_repel_threshold_switches_the_weight_at_the_threshold_fraction():
    env = _fake_env()

    def offset(arm, remaining):
        high = ScriptedHigh(None, env, SCALE, arm, MARGIN)
        return high.propose_goal(high.high_obs(np.zeros(3), remaining, 10.0), True)[1]

    arm = {"kind": "repel_threshold", "threshold": 0.5, "weight_above": 0.0, "weight_below": 2.0}
    fixed = lambda w: {"kind": "repel", "weight": w}  # noqa: E731
    assert not np.allclose(offset(fixed(0.0), 10.0), offset(fixed(2.0), 10.0))   # die beiden Gewichte unterscheiden sich hier
    assert np.allclose(offset(arm, 10.0), offset(fixed(0.0), 10.0))   # volles Budget: Gewicht oberhalb
    assert np.allclose(offset(arm, 5.1), offset(fixed(0.0), 10.0))    # knapp über der Schwelle
    assert np.allclose(offset(arm, 5.0), offset(fixed(2.0), 10.0))    # genau auf der Schwelle: schon vorsichtig
    assert np.allclose(offset(arm, 0.0), offset(fixed(2.0), 10.0))
    assert np.allclose(offset(arm, -3.0), offset(fixed(2.0), 10.0))   # überzogen


# ---------------------------------------------------------------- Prüfung der Regel


@pytest.mark.parametrize("change, message", [
    (lambda a: a.pop("threshold"), "threshold"),
    (lambda a: a.update(threshold=0.0), "threshold"),
    (lambda a: a.update(threshold=1.0), "threshold"),
    (lambda a: a.update(threshold=float("nan")), "threshold"),
    (lambda a: a.pop("weight_above"), "weight_above"),
    (lambda a: a.update(weight_above=-1.0), "weight_above"),
    (lambda a: a.pop("weight_below"), "weight_below"),
    (lambda a: a.update(weight_below=float("inf")), "weight_below"),
])
def test_validate_rule_rejects_unusable_threshold_arms(change, message):
    rule = _rule_with_threshold()
    change(rule["arms"][-1])
    with pytest.raises(ValueError, match=message):
        validate_rule(rule)
    assert validate_rule(_rule_with_threshold())["arms"][-1]["kind"] == "repel_threshold"


def test_validate_verdicts_needs_at_least_one_budget_arm_of_either_kind():
    rule = _rule()
    rule["arms"] = [a for a in rule["arms"] if a["kind"] != "repel_budget"]
    with pytest.raises(ValueError, match="Budget-Arm"):
        validate_verdicts(rule)
    rule["arms"].append(dict(THRESHOLD_ARM))
    validate_verdicts(rule)  # ein Schwellen-Arm genügt


# ---------------------------------------------------------------- Linie und Hülle


def test_frontier_gain_reports_the_gain_over_the_upper_hull_next_to_the_gain_over_the_line():
    # feste Arme (Kosten, Return): (4, 3), (10, 5), (20, 10); die Kurve ist konvex, die Hülle ist die Sehne von (4, 3) nach (20, 10)
    # bei Kosten 15: Linie 7,5, Hülle 3 + 7 * 11 / 16 = 7,8125
    result = frontier_gain(_one_run(repel_w1=(5.0, 10.0), repel_budget=(8.0, 15.0)), _rule())
    assert result["reason"] == "ok"
    assert result["gain"] == pytest.approx(0.5)
    assert result["hull_gain"] == pytest.approx(8.0 - (3.0 + 7.0 * 11.0 / 16.0))


def test_the_hull_equals_the_line_for_a_concave_set_of_fixed_arms():
    result = frontier_gain(_one_run(repel_budget=(9.5, 15.0)), _rule())  # BASE: (4, 3), (10, 7), (20, 10) ist konkav
    assert result["hull_gain"] == pytest.approx(result["gain"]) and result["gain"] == pytest.approx(1.0)


def test_the_hull_gain_is_nan_when_the_line_is_not_determinable():
    result = frontier_gain(_one_run(repel_budget=(9.5, 30.0)), _rule())
    assert result["reason"] == "outside" and math.isnan(result["hull_gain"])


# ---------------------------------------------------------------- V2 mit mehreren Budget-Armen


def test_a_rule_with_one_budget_arm_keeps_the_flat_v2_format():
    cell = verdicts(_frame(), _rule())["B10"]["V2"]
    assert {"gain_mean", "gain_low", "n_valid", "needed_valid", "passed"} <= set(cell) and "arms" not in cell


def test_v2_with_two_budget_arms_reports_each_arm_against_the_hull_and_passes_if_one_passes():
    good = [(9.5, 15.0), (9.6, 15.0), (9.4, 15.0)]   # Gewinne 1,0 / 1,1 / 0,9 über der (hier konkaven) Linie, Hülle gleich der Linie
    cell = verdicts(_thr_frame(repel_thr=good), _rule_with_threshold())["B10"]["V2"]
    assert cell["benchmark"] == "hull" and set(cell["arms"]) == {"repel_budget", "repel_thr"}
    assert cell["arms"]["repel_thr"]["passed"] is True
    assert cell["arms"]["repel_budget"]["passed"] is False   # der alte Budget-Arm liegt genau auf der Linie, Gewinn 0
    assert cell["passed"] is True


def test_v2_with_two_budget_arms_splits_alpha_between_them():
    # Gewinne 0,2 / 0,3 / 0,4: Untergrenze bei alpha 0,05 über 0, bei alpha 0,025 darunter (t = 4,30 und 6,21, s = 0,1)
    weak = [(8.7, 15.0), (8.8, 15.0), (8.9, 15.0)]
    one = verdicts(_frame(repel_budget=weak), _rule())["B10"]["V2"]
    assert one["passed"] is True
    two = verdicts(_thr_frame(repel_budget=weak), _rule_with_threshold())["B10"]["V2"]
    assert two["alpha"] == pytest.approx(VERDICT_RULE["alpha"] / 2)
    assert two["arms"]["repel_budget"]["hull_gain_low"] < 0 and two["arms"]["repel_budget"]["passed"] is False
    assert two["passed"] is False


def test_v2_judges_against_the_hull_and_shows_the_gain_over_the_line_as_description():
    # konvexe feste Arme: (4, 3), (10, 5), (20, 10); der Arm liegt über der Linie (+0,2), aber unter der Hülle (-0,1125)
    df = _thr_frame(repel_w1=(5.0, 10.0), repel_budget=(7.0, 15.0), repel_thr=(7.7, 15.0))
    arm = verdicts(df, _rule_with_threshold())["B10"]["V2"]["arms"]["repel_thr"]
    assert arm["gain_mean"] == pytest.approx(0.2)
    assert arm["hull_gain_mean"] == pytest.approx(7.7 - (3.0 + 7.0 * 11.0 / 16.0))
    assert arm["passed"] is False


def test_v2_with_two_budget_arms_is_undetermined_when_no_arm_has_a_line():
    seeds = [0, 1]
    df = _thr_frame(seeds=seeds, repel_budget=[(9.5, 30.0)] * 2, repel_thr=[(9.5, 30.0)] * 2)
    cell = verdicts(df, _rule_with_threshold(seeds=seeds))["B10"]
    assert cell["V2"]["passed"] is None and "nicht bestimmbar" in cell["reading"]


def test_the_text_report_names_every_budget_arm_and_the_hull(tmp_path):
    for run, part in _thr_frame().groupby("run"):
        part.to_csv(tmp_path / f"controllability_{run}.csv", index=False)
    write_manifest(tmp_path, _rule_with_threshold())
    text = write_report(tmp_path, _rule_with_threshold(), tmp_path / "urteile.json")
    assert "repel_thr" in text and "repel_budget" in text and "Hülle" in text
    stored = json.loads((tmp_path / "urteile.json").read_text(encoding="utf-8"))
    assert set(stored["verdicts"]["B10"]["V2"]["arms"]) == {"repel_budget", "repel_thr"}


# ---------------------------------------------------------------- Zusammenführen zweier Läufe-Ordner


def _write_dir(path: Path, df: pd.DataFrame, rule: dict) -> Path:
    path.mkdir()
    for run, part in df.groupby("run"):
        part.to_csv(path / f"controllability_{run}.csv", index=False)
    write_manifest(path, rule)
    return path


def _extra_rule():
    rule = _rule(seeds=[0, 1])
    rule["arms"] = [a for a in rule["arms"] if a["name"] == "repel_w0"] + [dict(THRESHOLD_ARM)]
    return rule


def _extra_frame(w0=BASE["repel_w0"], thr=(8.5, 15.0)):
    return pd.concat([_run_frame(10, seed, {"repel_w0": w0, "repel_thr": thr}) for seed in (0, 1)], ignore_index=True)


def test_merge_combines_base_and_extra_arms_and_checks_the_shared_arm(tmp_path):
    base_rule, extra_rule, rule = _rule(seeds=[0, 1]), _extra_rule(), _rule_with_threshold(seeds=[0, 1])
    base = _write_dir(tmp_path / "base", _frame(seeds=[0, 1]), base_rule)
    extra = _write_dir(tmp_path / "extra", _extra_frame(), extra_rule)
    names = merge_probe_dirs(base, base_rule, extra, extra_rule, rule, tmp_path / "merged")
    assert names == ["hiro_baseline_B10_T1000_s0", "hiro_baseline_B10_T1000_s1"]
    check_manifest(tmp_path / "merged", rule)
    df, missing = load_probe(tmp_path / "merged", rule)
    assert missing == [] and set(df["arm"]) == {a["name"] for a in rule["arms"]} | {"trained"}
    assert len(df) == 2 * len(set(df["arm"])) * 2   # 2 Läufe, alle Arme, 2 Episoden


def test_merge_stops_when_the_shared_arm_differs_between_the_two_folders(tmp_path):
    base_rule, extra_rule, rule = _rule(seeds=[0, 1]), _extra_rule(), _rule_with_threshold(seeds=[0, 1])
    base = _write_dir(tmp_path / "base", _frame(seeds=[0, 1]), base_rule)
    extra = _write_dir(tmp_path / "extra", _extra_frame(w0=(10.5, 20.0)), extra_rule)
    with pytest.raises(ValueError, match="repel_w0"):
        merge_probe_dirs(base, base_rule, extra, extra_rule, rule, tmp_path / "merged")
    assert not (tmp_path / "merged").exists() or not list((tmp_path / "merged").glob("controllability_*.csv"))


def test_merge_stops_when_an_arm_is_defined_differently_in_the_combined_rule(tmp_path):
    base_rule, extra_rule, rule = _rule(seeds=[0, 1]), _extra_rule(), _rule_with_threshold(seeds=[0, 1])
    base = _write_dir(tmp_path / "base", _frame(seeds=[0, 1]), base_rule)
    extra = _write_dir(tmp_path / "extra", _extra_frame(), extra_rule)
    changed = copy.deepcopy(rule)
    next(a for a in changed["arms"] if a["name"] == "repel_budget")["weight_max"] = 2.0
    with pytest.raises(ValueError, match="repel_budget"):
        merge_probe_dirs(base, base_rule, extra, extra_rule, changed, tmp_path / "merged")


def test_merge_stops_when_the_combined_rule_names_an_arm_that_neither_folder_has(tmp_path):
    base_rule, extra_rule, rule = _rule(seeds=[0, 1]), _extra_rule(), _rule_with_threshold(seeds=[0, 1])
    base = _write_dir(tmp_path / "base", _frame(seeds=[0, 1]), base_rule)
    extra = _write_dir(tmp_path / "extra", _extra_frame(), extra_rule)
    rule["arms"].append({"name": "repel_thr2", "kind": "repel_threshold", "threshold": 0.25, "weight_above": 0.0, "weight_below": 4.0})
    with pytest.raises(ValueError, match="repel_thr2"):
        merge_probe_dirs(base, base_rule, extra, extra_rule, rule, tmp_path / "merged")


def test_merge_stops_when_the_repulsion_differs(tmp_path):
    base_rule, extra_rule, rule = _rule(seeds=[0, 1]), _extra_rule(), _rule_with_threshold(seeds=[0, 1])
    extra_rule["repulsion"] = {"margin": 0.7}
    base = _write_dir(tmp_path / "base", _frame(seeds=[0, 1]), base_rule)
    extra = _write_dir(tmp_path / "extra", _extra_frame(), extra_rule)
    with pytest.raises(ValueError, match="repulsion"):
        merge_probe_dirs(base, base_rule, extra, extra_rule, rule, tmp_path / "merged")


def test_merge_names_missing_runs_in_either_folder(tmp_path):
    base_rule, extra_rule, rule = _rule(seeds=[0, 1]), _extra_rule(), _rule_with_threshold(seeds=[0, 1])
    base = _write_dir(tmp_path / "base", _frame(seeds=[0, 1]), base_rule)
    extra = _write_dir(tmp_path / "extra", _extra_frame().query("seed == 0"), extra_rule)
    with pytest.raises(FileNotFoundError, match="s1"):
        merge_probe_dirs(base, base_rule, extra, extra_rule, rule, tmp_path / "merged")


def test_merge_refuses_a_target_folder_that_already_holds_runs(tmp_path):
    base_rule, extra_rule, rule = _rule(seeds=[0, 1]), _extra_rule(), _rule_with_threshold(seeds=[0, 1])
    base = _write_dir(tmp_path / "base", _frame(seeds=[0, 1]), base_rule)
    extra = _write_dir(tmp_path / "extra", _extra_frame(), extra_rule)
    merge_probe_dirs(base, base_rule, extra, extra_rule, rule, tmp_path / "merged")
    with pytest.raises(ValueError, match="merged"):
        merge_probe_dirs(base, base_rule, extra, extra_rule, rule, tmp_path / "merged")


# ---------------------------------------------------------------- die eingecheckten Regeln


def _committed(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_the_committed_combined_rule_extends_the_frozen_rule_without_changing_its_arms():
    frozen, combined, run = (_committed(n) for n in
                             ("controllability_rule.yaml", "controllability_rule_budget2.yaml", "controllability_run_budget2.yaml"))
    validate_verdicts(combined)
    by_name = {a["name"]: a for a in combined["arms"]}
    for arm in frozen["arms"]:
        assert by_name[arm["name"]] == arm                      # die alten Arme sind unverändert
    new = [a for a in combined["arms"] if a["kind"] == "repel_threshold"]
    assert len(new) == 3 and all(a["weight_above"] == 0.0 and a["weight_below"] == 16.0 for a in new)
    assert sorted(a["threshold"] for a in new) == [0.25, 0.5, 0.75]
    for key in ("systems", "cells", "seed_ids", "n_episodes", "seed_base", "repulsion", "verdicts"):
        assert combined[key] == frozen[key]
    # die zu rechnende Regel: der Prüfarm (repel_w0, schon gerechnet) und genau die neuen Arme
    assert [a["name"] for a in run["arms"]] == ["repel_w0"] + [a["name"] for a in new]
    for key in ("systems", "cells", "seed_ids", "n_episodes", "seed_base", "repulsion"):
        assert run[key] == frozen[key]
    validate_rule(run)
