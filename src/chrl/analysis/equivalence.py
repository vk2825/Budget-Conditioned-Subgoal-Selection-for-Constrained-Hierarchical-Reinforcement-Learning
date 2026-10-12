"""Äquivalenztest (TOST mit Welch-Fehler) für die Validierung des eigenen flachen Lerners gegen die OmniSafe-Referenz.

Der Unterschiedstest aus der ersten Validierung (Welch-t, Fisher) kann Gleichheit nicht zeigen: "kein signifikanter
Unterschied" ist bei 10 gegen 10 Seeds auch mit einer Kostendifferenz von etwa 5 vereinbar. Der Äquivalenztest dreht die
Frage um: Er zeigt, dass die Differenz der mittleren Endkosten innerhalb von +-`margin` liegt (zwei einseitige Tests, beide
zum Niveau `alpha`; gleichbedeutend damit, dass das (1 - 2 alpha)-Intervall der Differenz ganz in (-margin, margin) liegt).
"""
import math

import numpy as np
from scipy import stats

# Ergebnisfelder der vier Fälle, vorab festgelegt (configs/equivalence_rule.yaml)
_OUTCOMES = {
    (True, False): "äquivalent",
    (True, True): "verschieden, aber innerhalb des Rands",
    (False, True): "verschieden",
    (False, False): "unentschieden",
}


def _clean(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) < 2:
        raise ValueError(f"{name}: mindestens 2 Werte nötig, gefunden {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: Werte nicht endlich")
    return array


def welch_tost(own, ref, margin: float, alpha: float) -> dict:
    """TOST für `mean(own) - mean(ref)` gegen den Rand +-`margin` mit Welch-Standardfehler und Welch-Satterthwaite-df."""
    if not (math.isfinite(margin) and margin > 0):
        raise ValueError(f"margin muss eine positive Zahl sein: {margin}")
    if not 0 < alpha < 0.5:
        raise ValueError(f"alpha muss in (0, 0.5) liegen: {alpha}")
    a, b = _clean(own, "own"), _clean(ref, "ref")
    var_a, var_b = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if var_a + var_b == 0:
        raise ValueError("Keine Streuung in beiden Gruppen, der Standardfehler ist 0")
    diff = float(a.mean() - b.mean())
    se = math.sqrt(var_a + var_b)
    df = (var_a + var_b) ** 2 / (var_a**2 / (len(a) - 1) + var_b**2 / (len(b) - 1))
    half = stats.t.ppf(1 - alpha, df) * se
    p_lower = float(stats.t.sf((diff + margin) / se, df))  # H0: diff <= -margin
    p_upper = float(stats.t.cdf((diff - margin) / se, df))  # H0: diff >= +margin
    p_tost = max(p_lower, p_upper)
    return {
        "diff": diff, "se": se, "df": float(df), "ci_low": diff - half, "ci_high": diff + half,
        "p_lower": p_lower, "p_upper": p_upper, "p_tost": p_tost, "equivalent": bool(p_tost < alpha),
        "margin": float(margin), "alpha": float(alpha), "n_own": len(a), "n_ref": len(b),
    }


def outcome(equivalent: bool, different: bool) -> str:
    """Eines der vier vorab festgelegten Urteile aus Äquivalenz und Unterschied."""
    return _OUTCOMES[(bool(equivalent), bool(different))]


def compare_groups(own_cost, ref_cost, rule: dict) -> dict:
    """Äquivalenztest und die beiden Unterschiedstests (Welch-t auf die Endkosten, Fisher auf Seeds im Constraint).

    `different` gilt, wenn mindestens einer der beiden Unterschiedstests p < `difference_alpha` liefert (wie in Eintrag 39).
    """
    a, b = _clean(own_cost, "own"), _clean(ref_cost, "ref")
    limit = float(rule["budget"] + rule["cost_tolerance"])
    own_feasible, ref_feasible = int((a <= limit).sum()), int((b <= limit).sum())
    result = welch_tost(a, b, rule["margin"], rule["alpha"])
    welch_p = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    fisher_p = float(stats.fisher_exact([[own_feasible, len(a) - own_feasible], [ref_feasible, len(b) - ref_feasible]])[1])
    different = bool(welch_p < rule["difference_alpha"] or fisher_p < rule["difference_alpha"])
    result.update(
        own_mean=float(a.mean()), ref_mean=float(b.mean()), own_sd=float(a.std(ddof=1)), ref_sd=float(b.std(ddof=1)),
        limit=limit, own_feasible=own_feasible, ref_feasible=ref_feasible, welch_p=welch_p, fisher_p=fisher_p,
        different=different, outcome=outcome(result["equivalent"], different),
    )
    return result
