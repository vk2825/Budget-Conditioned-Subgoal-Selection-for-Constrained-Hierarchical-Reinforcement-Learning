"""Auswertung des k-Vergleichs nach einer vorab festgelegten Regel (configs/k_probe_rule.yaml)."""
import math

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
    eligible = {k: info for k, info in per_k.items() if info["eligible"]}
    if not eligible:
        return {"chosen_k": None, "tied": [], "per_k": per_k, "rule": rule}
    best = max(eligible, key=lambda k: eligible[k]["mean_return"])
    threshold = eligible[best]["mean_return"] - rule["tie_margin_std"] * eligible[best]["std_return"]
    tied = sorted(k for k, info in eligible.items() if info["mean_return"] >= threshold - 1e-12 or k == best)
    chosen = _TIE_BREAKS[rule["tie_break"]](tied)
    return {"chosen_k": chosen, "tied": tied, "per_k": per_k, "rule": rule}
