"""Auswertung des k-Vergleichs nach einer vorab festgelegten Regel (configs/k_probe_rule.yaml)."""
import json
import math
from pathlib import Path

import pandas as pd

_TIE_BREAKS = {"larger_k": max, "smaller_k": min}


def _describe(k: int, runs: pd.DataFrame, rule: dict) -> dict:
    """Kennzahlen eines k und ob es zulässig ist: alle Läufe fertig und genug Seeds unter der Kostengrenze."""
    ok = runs[runs["status"] == "ok"].dropna(subset=["final_return", "final_cost"])
    info = {"n_runs": len(runs), "n_ok": len(ok), "feasible_seeds": 0, "mean_return": math.nan,
            "std_return": math.nan, "mean_cost": math.nan, "eligible": False, "reason": ""}
    if len(ok) < len(runs) or ok.empty:
        info["reason"] = f"unvollständig: {len(ok)} von {len(runs)} Läufen gültig"
        return info
    limit = rule["budget"] + rule["cost_tolerance"]
    info.update(
        feasible_seeds=int((ok["final_cost"] <= limit).sum()),
        mean_return=float(ok["final_return"].mean()),
        std_return=float(ok["final_return"].std(ddof=1)) if len(ok) > 1 else 0.0,
        mean_cost=float(ok["final_cost"].mean()),
    )
    if info["feasible_seeds"] < rule["min_seeds_feasible"]:
        info["reason"] = (f"Constraint verletzt: {info['feasible_seeds']} von {len(ok)} Seeds mit Kosten <= {limit:g} "
                          f"(verlangt: {rule['min_seeds_feasible']})")
        return info
    info["eligible"] = True
    return info


def choose_k(tables: dict[int, pd.DataFrame], rule: dict) -> dict:
    """Zulässige k (alle Läufe gültig, genug Seeds unter der Kostengrenze) nach mittlerem Return ordnen.

    Gleichstand: zulässige k, deren mittlerer Return höchstens `tie_margin_std` Seed-Streuungen (des besten k) unter dem
    besten liegt. Dort entscheidet `tie_break` (`larger_k` oder `smaller_k`). Ohne zulässiges k wird nichts gewählt.
    """
    if rule["tie_break"] not in _TIE_BREAKS:
        raise ValueError(f"Unbekannter tie_break {rule['tie_break']!r}, erlaubt: {sorted(_TIE_BREAKS)}")
    per_k = {k: _describe(k, runs, rule) for k, runs in tables.items()}
    incomplete = sorted(k for k, info in per_k.items() if info["n_ok"] < info["n_runs"] or info["n_ok"] == 0)
    result = {"chosen_k": None, "tied": [], "per_k": per_k, "rule": rule, "incomplete": incomplete,
              "final": not incomplete}  # mit fehlenden Läufen ist jede Wahl vorläufig
    eligible = {k: info for k, info in per_k.items() if info["eligible"]}
    if not eligible:
        return result
    best = max(eligible, key=lambda k: eligible[k]["mean_return"])
    threshold = eligible[best]["mean_return"] - rule["tie_margin_std"] * eligible[best]["std_return"]
    result["tied"] = sorted(k for k, info in eligible.items() if info["mean_return"] >= threshold - 1e-12 or k == best)
    result["chosen_k"] = _TIE_BREAKS[rule["tie_break"]](result["tied"])
    return result


def _matches(found, wanted) -> bool:
    if isinstance(wanted, float):
        return isinstance(found, (int, float)) and not isinstance(found, bool) and math.isclose(found, wanted, rel_tol=1e-9)
    return found == wanted and type(found) is type(wanted)


def verify_runs(runs: pd.DataFrame, runs_dir: Path, expected: dict) -> pd.DataFrame:
    """Läufe, deren `summary.json` nicht zu `expected` passt (k, goal_scale, Algorithmus, use_budget, Episodenlänge),
    zählen nicht (Status `mismatch`). Der Ordnername allein sagt nichts darüber, mit welcher Konfiguration gelaufen wurde.
    """
    runs = runs.copy()
    for index, row in runs[runs["status"] == "ok"].iterrows():
        try:
            summary = json.loads((Path(runs_dir) / row["run_id"] / "summary.json").read_text(encoding="utf-8"))
            good = isinstance(summary, dict) and all(
                key in summary and _matches(summary[key], wanted) for key, wanted in expected.items())
        except (OSError, ValueError):
            good = False
        if not good:
            runs.loc[index, "status"] = "mismatch"
            runs.loc[index, ["final_return", "final_cost"]] = math.nan
    return runs
