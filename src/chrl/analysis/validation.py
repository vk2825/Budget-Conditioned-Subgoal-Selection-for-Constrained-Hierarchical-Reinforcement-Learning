"""Validierung des eigenen Lerners gegen die OmniSafe-Referenzläufe nach einer vorab festgelegten Regel."""
import math

import pandas as pd

from chrl.analysis.metrics import bootstrap_ci


def _valid(df: pd.DataFrame) -> pd.DataFrame:
    """Nur Läufe mit Status ok und endlichen Kennzahlen."""
    return df[(df["status"] == "ok") & df["final_return"].notna() & df["final_cost"].notna()]


def _interval(values: pd.Series, rule: dict) -> tuple[float, float]:
    return bootstrap_ci(values.tolist(), n_boot=rule["n_boot"], alpha=rule["alpha"], seed=rule["bootstrap_seed"])


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def compare_to_reference(own: pd.DataFrame, ref: pd.DataFrame, rule: dict) -> dict:
    """Bestanden, wenn die Bootstrap-Intervalle des Mittels über Seeds bei Return und Kosten überlappen und
    mindestens `min_seeds_feasible` eigene Seeds das Constraint (Endkosten <= budget + cost_tolerance) einhalten.

    Fehlende oder ungültige Läufe zählen nicht in die Mittel, markieren das Ergebnis als `incomplete` und
    verhindern ein Bestehen. Gibt es auf einer Seite gar keinen gültigen Lauf, ist ein Vergleich nicht möglich (ValueError).
    """
    reasons: list[str] = []
    incomplete = False
    frames = {}
    for name, df in (("eigene Läufe", own), ("Referenz", ref)):
        valid = _valid(df)
        if valid.empty:
            raise ValueError(f"{name}: kein gültiger Lauf, ein Vergleich ist nicht möglich.")
        missing = len(df) - len(valid)
        if missing:
            incomplete = True
            reasons.append(f"ACHTUNG {name}: {missing} von {len(df)} Läufen ohne gültige Daten, sie zählen nicht in die Mittel.")
        frames[name] = valid
    own_v, ref_v = frames["eigene Läufe"], frames["Referenz"]

    ci = {
        "return_ci_own": _interval(own_v["final_return"], rule),
        "return_ci_ref": _interval(ref_v["final_return"], rule),
        "cost_ci_own": _interval(own_v["final_cost"], rule),
        "cost_ci_ref": _interval(ref_v["final_cost"], rule),
    }
    return_overlap = _overlap(ci["return_ci_own"], ci["return_ci_ref"])
    cost_overlap = _overlap(ci["cost_ci_own"], ci["cost_ci_ref"])
    limit = rule["budget"] + rule["cost_tolerance"]
    own_feasible = int((own_v["final_cost"] <= limit).sum())
    ref_feasible = int((ref_v["final_cost"] <= limit).sum())
    required = math.ceil(rule["min_feasible_fraction"] * len(own) - 1e-9)  # Anteil aller erwarteten eigenen Läufe
    feasible_ok = own_feasible >= required
    ref_return = float(ref_v["final_return"].mean())
    if ref_return <= 0:
        raise ValueError(f"Mittlerer Referenz-Return {ref_return:g} ist nicht positiv, das Verhältnis ist nicht definiert.")
    return_ratio = float(own_v["final_return"].mean()) / ref_return
    ratio_ok = return_ratio >= rule["min_return_ratio"]

    reasons.append(f"Return: Intervalle eigen {ci['return_ci_own']} gegen Referenz {ci['return_ci_ref']}, "
                   f"{'überlappen' if return_overlap else 'überlappen NICHT'}")
    reasons.append(f"Kosten: Intervalle eigen {ci['cost_ci_own']} gegen Referenz {ci['cost_ci_ref']}, "
                   f"{'überlappen' if cost_overlap else 'überlappen NICHT'}")
    reasons.append(f"Constraint (Endkosten <= {limit:g}): eigen {own_feasible} von {len(own)}, Referenz {ref_feasible} "
                   f"von {len(ref)} Seeds, verlangt eigen mindestens {required}")
    reasons.append(f"Return-Verhältnis eigen/Referenz {return_ratio:.2f}, verlangt mindestens {rule['min_return_ratio']:g}")
    return {
        "passed": bool(return_overlap and cost_overlap and feasible_ok and ratio_ok and not incomplete),
        "return_ratio_ok": bool(ratio_ok),
        "return_ci_overlap": bool(return_overlap),
        "cost_ci_overlap": bool(cost_overlap),
        "own_feasible_seeds": own_feasible,
        "ref_feasible_seeds": ref_feasible,
        "incomplete": incomplete,
        "own_means": {"final_return": float(own_v["final_return"].mean()), "final_cost": float(own_v["final_cost"].mean())},
        "ref_means": {"final_return": float(ref_v["final_return"].mean()), "final_cost": float(ref_v["final_cost"].mean())},
        # Nur zur Berichterstattung, ohne Einfluss auf das Urteil: Bei 5 Seeds erkennt die Intervallregel moderate
        # Abweichungen im Return kaum, die Größenordnung gehört deshalb immer neben das Urteil.
        "effect": {
            "return_ratio": return_ratio,
            "cost_difference": float(own_v["final_cost"].mean() - ref_v["final_cost"].mean()),
        },
        "reasons": reasons,
        **{key: [float(low), float(high)] for key, (low, high) in ci.items()},
    }
