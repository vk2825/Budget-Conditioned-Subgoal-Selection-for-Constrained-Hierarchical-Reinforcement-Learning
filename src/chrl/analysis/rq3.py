"""RQ3: Abstand der Subziele zu den Hazards in Abhängigkeit vom Restbudget.

Eingabe sind die Entscheidungstabellen der Bewertung (`eval_decisions.csv` je Lauf, hier zu einer Tabelle mit der Spalte
`run_id` verbunden). Analyseeinheit ist der Lauf (= Seed): Entscheidungen derselben Episode und desselben Laufs sind
abhängig, deshalb wird zuerst je Lauf gemittelt und nur über Läufe gestreut (Bootstrap), nie über Entscheidungen.

`bin_by_budget` gibt Mittel und Intervall je Behälter von `b_frac`, `within_run_trend` die Rangkorrelation innerhalb von
Zeitabschnitten eines Laufs (damit der Zeitverlauf kein Effekt wird), `compare_systems` die seed-gepaarte Differenz CHRL minus
Baseline (Urteil auf dem Intervall nach `effect_interval` der Regel, Bootstrap- und t-Intervall stehen beide da) und
`goal_density` die 2D-Verteilung der Subziele im Agentenkoordinatensystem je Behälter.
"""
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from chrl.analysis.metrics import bootstrap_ci
from chrl.analysis.sweep_tables import BASELINE, CHRL, effect_interval, effect_of, effect_sizes, t_interval

BASE_METRICS = ("clear_goal", "clear_agent")
METRICS = (*BASE_METRICS, "clear_delta")  # clear_delta = clear_goal - clear_agent
_SIGN = {"negative": -1, "positive": 1}
# Urteil von compare_systems, genau einer dieser Werte
INCOMPLETE, NO_EFFECT, EXPECTED, OPPOSITE = ("unvollständig", "kein Effekt", "Effekt in erwarteter Richtung",
                                             "Effekt entgegen der Erwartung")
VERDICTS = (INCOMPLETE, NO_EFFECT, EXPECTED, OPPOSITE)


# ---------- Hilfen ----------

def _require_columns(table: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise ValueError(f"Spalte fehlt: {', '.join(missing)}")


def _require_finite(table: pd.DataFrame, columns: Sequence[str]) -> None:
    for column in columns:
        values = table[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} enthält nicht endliche Werte (NaN oder inf), z. B. {values[~np.isfinite(values)][0]}")


def _require_run_ids(table: pd.DataFrame) -> None:
    """Fehlt `run_id` bei einer Entscheidung, wäre die Zuordnung zu Läufen unklar: Fehler statt einer stillen Gruppe."""
    if "run_id" in table.columns and table["run_id"].isna().any():
        raise ValueError(f"run_id fehlt bei {int(table['run_id'].isna().sum())} Entscheidungen")


def _require_single_system_and_cell(table: pd.DataFrame) -> None:
    """Die Tabelle gehört zu einem System und einer Zelle; gemischte Tabellen würden die Systeme in einem Mittel vermengen."""
    for column in ("system", "cell"):
        if column in table.columns and table[column].nunique(dropna=False) > 1:
            raise ValueError(f"Die Tabelle mischt mehrere Werte in {column}: {sorted(map(str, table[column].unique()))}")


def _edges_array(edges: Sequence[float]) -> np.ndarray:
    array = np.asarray(edges, dtype=float)
    if array.ndim != 1 or len(array) < 2 or np.isnan(array).any() or not (np.diff(array) > 0).all():
        raise ValueError(f"edges müssen eine streng aufsteigende Folge aus mindestens 2 Werten sein: {list(edges)}")
    return array


def _assign_bins(values: np.ndarray, edges: np.ndarray, name: str) -> np.ndarray:
    """Behälterindex je Wert, Behälter i ist [edges[i], edges[i + 1]); ein Wert ohne Behälter ist ein Fehler."""
    index = np.searchsorted(edges, values, side="right") - 1
    outside = (index < 0) | (index >= len(edges) - 1)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} Entscheidungen ({name}, z. B. {values[outside][0]:g}) liegen in keinem Behälter "
                         f"von {edges.tolist()}")
    return index


def _fmt(value: float) -> str:
    return "-inf" if value == -math.inf else "inf" if value == math.inf else f"{value:g}"


def _with_delta(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(clear_delta=table["clear_goal"].to_numpy(dtype=float) - table["clear_agent"].to_numpy(dtype=float))


# ---------- Behälter von b_frac ----------

def bin_by_budget(decisions: pd.DataFrame, edges: Sequence[float], min_count: int, min_runs: int = 3, n_boot: int = 10_000,
                  alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Je Behälter `[lo, hi)` von `b_frac` Mittel und Bootstrap-Intervall von `clear_goal`, `clear_agent` und `clear_delta`.

    Zuerst wird je Lauf (`run_id`) über dessen Entscheidungen im Behälter gemittelt, dann über die Läufe; das Intervall ist
    ein Bootstrap über die Laufmittel. Hat ein Behälter insgesamt weniger als `min_count` Entscheidungen oder haben weniger als
    `min_runs` Läufe mindestens eine Entscheidung darin, sind alle Mittel und Intervalle NaN (die Zahlen `n_decisions` und
    `n_runs` stehen trotzdem da); mit weniger als 2 Läufen ist das Intervall NaN. Leere Behälter erscheinen mit 0 und NaN.
    Eine Entscheidung ohne Behälter oder ein nicht endlicher Wert ist ein `ValueError`.
    """
    if min_runs < 1 or min_count < 0:
        raise ValueError(f"min_runs muss mindestens 1 und min_count mindestens 0 sein: {min_runs}, {min_count}")
    edge_array = _edges_array(edges)
    _require_columns(decisions, ["run_id", "b_frac", *BASE_METRICS])
    _require_run_ids(decisions)
    _require_single_system_and_cell(decisions)
    _require_finite(decisions, ["b_frac", *BASE_METRICS])
    table = _with_delta(decisions)
    table["_bin"] = _assign_bins(table["b_frac"].to_numpy(dtype=float), edge_array, "b_frac")
    columns = ["bin", "lo", "hi", "n_decisions", "n_runs"]
    columns += [f"{metric}_{part}" for metric in METRICS for part in ("mean", "ci_low", "ci_high")]
    rows = []
    for index in range(len(edge_array) - 1):
        lo, hi = float(edge_array[index]), float(edge_array[index + 1])
        members = table[table["_bin"] == index]
        run_means = members.groupby("run_id")[list(METRICS)].mean()
        row = {"bin": f"[{_fmt(lo)}, {_fmt(hi)})", "lo": lo, "hi": hi, "n_decisions": len(members), "n_runs": len(run_means)}
        usable = len(members) >= min_count and len(run_means) >= min_runs and len(run_means) > 0
        for metric in METRICS:
            mean = ci_low = ci_high = math.nan
            if usable:
                values = run_means[metric].to_numpy(dtype=float)
                mean = float(values.mean())
                if len(values) >= 2:
                    ci_low, ci_high = bootstrap_ci(values, n_boot, alpha, seed)
            row.update({f"{metric}_mean": mean, f"{metric}_ci_low": ci_low, f"{metric}_ci_high": ci_high})
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


# ---------- Trend innerhalb eines Laufs ----------

def _usable_strata(decisions: pd.DataFrame, time_bins: int | None, metric: str, min_b_frac: float | None,
                   max_b_frac: float | None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Gemeinsame Auswahl und Schichtung von `within_run_trend` und `trend_support`: Liste von `(b_frac, metric)` je
    brauchbarem Abschnitt (mindestens 3 verschiedene `b_frac`-Werte und nicht konstantes `metric`)."""
    if metric not in ("clear_goal", "clear_delta"):
        raise ValueError(f"metric muss clear_goal oder clear_delta sein: {metric!r}")
    if time_bins is not None and time_bins < 1:
        raise ValueError(f"time_bins muss None oder mindestens 1 sein: {time_bins}")
    _require_columns(decisions, ["decision", "b_frac", *BASE_METRICS])
    _require_run_ids(decisions)
    if "run_id" in decisions.columns and decisions["run_id"].nunique() > 1:
        raise ValueError("Der Trend nimmt die Entscheidungen eines einzigen Laufs, die Tabelle enthält mehrere run_id")
    _require_finite(decisions, ["decision", "b_frac", *BASE_METRICS])
    if len(decisions) == 0:
        return []
    index = decisions["decision"].to_numpy(dtype=float)
    if (index < 0).any() or (index != np.floor(index)).any():
        raise ValueError("decision muss eine nicht negative ganze Zahl sein")
    index = index.astype(np.int64)
    # Ein Abschnitt je genauem Entscheidungsindex: b_frac fällt mit der Zeit, jede gröbere Schichtung ließe einen Zeiteffekt
    # des Abstands innerhalb des Abschnitts als Budgettrend stehen. Eine ganze Zahl teilt den Index in gleich breite Abschnitte.
    stratum = index if time_bins is None else np.minimum(time_bins - 1, (index * time_bins) // (index.max() + 1))
    table = _with_delta(decisions).assign(_stratum=stratum)
    if min_b_frac is not None:
        table = table[table["b_frac"] >= min_b_frac]
    if max_b_frac is not None:
        table = table[table["b_frac"] < max_b_frac]
    strata = []
    for _, part in table.groupby("_stratum"):
        budget = part["b_frac"].to_numpy(dtype=float)
        values = part[metric].to_numpy(dtype=float)
        if len(np.unique(budget)) >= 3 and np.ptp(values) != 0:
            strata.append((budget, values))
    return strata


def within_run_trend(decisions: pd.DataFrame, time_bins: int | None = None, metric: str = "clear_goal",
                     min_b_frac: float | None = None, max_b_frac: float | None = None, min_informative: int = 0) -> float:
    """Rangkorrelation (Spearman) von `metric` gegen `b_frac` innerhalb fester Zeitabschnitte, gemittelt mit Gewicht der Zahl
    der Entscheidungen. Eingabe sind die Entscheidungen EINES Laufs.

    `b_frac` fällt mit der Zeit; eine Korrelation über alle Entscheidungen würde deshalb den Zeitverlauf des Abstands als Effekt
    zeigen. Mit `time_bins=None` (so in der Regel) ist jeder Entscheidungsindex der Episode ein eigener Abschnitt; Entscheidung 0
    hat immer `b_frac` 1,0 und fällt von selbst heraus. Eine ganze Zahl teilt den Index in gleich breite Abschnitte
    (`min(time_bins - 1, floor(decision * time_bins / (max_decision + 1)))`), lässt bei breiten Abschnitten aber einen Teil des
    Zeiteffekts stehen. Abschnitte mit weniger als 3 verschiedenen `b_frac`-Werten oder konstantem Abstand werden übersprungen;
    ohne brauchbaren Abschnitt ist das Ergebnis NaN.
    `metric` ist `clear_goal` oder `clear_delta` (= clear_goal - clear_agent). `min_b_frac` (inklusive) und `max_b_frac`
    (exklusive) grenzen `b_frac` ein; `max_b_frac=1.0` nimmt nur Entscheidungen nach der ersten Kostenzahlung. Ohne Eingrenzung
    mischt der Trend die Budgetabhängigkeit mit der Häufigkeit von Kosten (Episoden ohne Kosten bleiben bei 1,0 und bilden einen
    Bindungsblock); `trend_support` zeigt, wie viele Daten dahinterstehen. Haben weniger als `min_informative` der Entscheidungen
    in brauchbaren Abschnitten ein `b_frac < 1`, ist das Ergebnis NaN.
    """
    strata = _usable_strata(decisions, time_bins, metric, min_b_frac, max_b_frac)
    if not strata or sum(int((budget < 1.0).sum()) for budget, _ in strata) < min_informative:
        return math.nan
    weighted = sum(float(spearmanr(budget, values)[0]) * len(budget) for budget, values in strata)
    return weighted / sum(len(budget) for budget, _ in strata)


def trend_support(decisions: pd.DataFrame, time_bins: int | None = None, metric: str = "clear_goal",
                  min_b_frac: float | None = None, max_b_frac: float | None = None) -> dict:
    """Datenbasis von `within_run_trend` bei gleicher Auswahl und Schichtung (derselbe Code): `n_decisions_used` und
    `n_strata_used` (nur brauchbare Abschnitte), `n_informative` (davon mit `b_frac < 1`) und `share_at_one` (Anteil der
    verwendeten Entscheidungen mit `b_frac == 1`, NaN ohne verwendete)."""
    strata = _usable_strata(decisions, time_bins, metric, min_b_frac, max_b_frac)
    used = sum(len(budget) for budget, _ in strata)
    at_one = sum(int((budget == 1.0).sum()) for budget, _ in strata)
    informative = sum(int((budget < 1.0).sum()) for budget, _ in strata)
    return {"n_decisions_used": used, "n_strata_used": len(strata), "n_informative": informative,
            "share_at_one": at_one / used if used else math.nan}


# ---------- Vergleich der Systeme ----------

def _mean_ci(values: np.ndarray, rule: dict) -> tuple[float, float, float, float, float]:
    """(Mittel, Bootstrap-Intervall, t-Intervall); ohne Werte alles NaN, mit einem Wert beide Intervalle NaN."""
    if len(values) == 0:
        return math.nan, math.nan, math.nan, math.nan, math.nan
    ci_low = ci_high = math.nan
    if len(values) >= 2:
        ci_low, ci_high = bootstrap_ci(values, rule["n_boot"], rule["alpha"], rule["bootstrap_seed"])
    return (float(values.mean()), ci_low, ci_high, *t_interval(values, rule["alpha"]))


def _verdict(incomplete: bool, effect: bool, direction: int, expected: int) -> str:
    if incomplete:
        return INCOMPLETE
    if not effect:
        return NO_EFFECT
    return EXPECTED if direction == expected else OPPOSITE


def compare_systems(trends: pd.DataFrame, rule: dict) -> dict:
    """Je Zelle die seed-gepaarte Differenz CHRL minus Baseline der Läufe-Trends (`within_run_trend`) mit Urteil nach Regel.

    `trends` hat die Spalten `system` (`hiro_baseline` oder `chrl`), `seed`, `cell` und `trend` (ein Wert je Lauf). Läufe mit
    nicht endlichem Trend fallen aus Gruppen und Paaren. Gepaart werden nur Seeds mit endlichem Trend in BEIDEN Systemen.
    Gruppenmittel (`baseline_mean`, `chrl_mean`) nutzen alle Läufe eines Systems, `mean_paired_baseline` und
    `mean_paired_chrl` nur die gepaarten Seeds (ihre Differenz ist `mean_diff`). Zu jedem Mittel stehen Bootstrap-Intervall
    (`*ci_low`, `*ci_high`) und t-Intervall (`*ci_t_low`, `*ci_t_high`).
    `effect` heißt, dass das Intervall der gepaarten Differenz nach `rule["effect_interval"]` (`t` oder `bootstrap`) die Null
    ausschließt und die Zelle nicht unvollständig ist (`incomplete`: weniger Paare als `min_seeds`; die Zahlen bleiben
    trotzdem stehen); `meets_expected_direction`, dass zusätzlich das Vorzeichen der Differenz zu
    `rule["expected_direction_of_difference"]` passt (Vorzeichen der Differenz CHRL minus Baseline, nicht der Korrelation von
    CHRL allein). `verdict` fasst das in genau einem Wert aus `VERDICTS` zusammen. Das ist kein bestätigtes Ergebnis:
    `hypothesis_confirmed` kommt unverändert aus der Regel und sagt, ob die Erwartung vor den Ergebnissen bestätigt wurde. Das
    primäre Urteil ist das für `primary_metric`, `primary_range` und `main_cell` der Regel, alle anderen Zellen, Metriken und
    Bereiche sind explorativ. Eine Zelle nur eines Systems liefert NaN, `n_pairs` 0 und das Urteil "unvollständig".
    """
    key = "expected_direction_of_difference"
    if rule[key] not in _SIGN:
        raise ValueError(f"{key} muss negative oder positive sein: {rule[key]!r}")
    effect_interval(rule)
    _require_columns(trends, ["system", "seed", "cell", "trend"])
    unknown = sorted(set(trends["system"]) - {BASELINE, CHRL})
    if unknown:
        raise ValueError(f"unbekanntes system: {unknown}")
    if trends.duplicated(["system", "seed", "cell"]).any():
        raise ValueError("Lauf doppelt: (system, seed, cell) kommt mehrfach vor")
    expected = _SIGN[rule[key]]
    result = {}
    for cell in pd.unique(trends["cell"]):
        part = trends[(trends["cell"] == cell) & np.isfinite(trends["trend"].to_numpy(dtype=float))]
        by_system = {system: part[part["system"] == system].set_index("seed")["trend"].astype(float)
                     for system in (BASELINE, CHRL)}
        seeds = sorted(set(by_system[BASELINE].index) & set(by_system[CHRL].index))
        paired = {system: np.array([by_system[system][seed] for seed in seeds], dtype=float) for system in (BASELINE, CHRL)}
        diffs = paired[CHRL] - paired[BASELINE]
        base_mean, base_low, base_high, base_t_low, base_t_high = _mean_ci(by_system[BASELINE].to_numpy(), rule)
        chrl_mean, chrl_low, chrl_high, chrl_t_low, chrl_t_high = _mean_ci(by_system[CHRL].to_numpy(), rule)
        mean_diff, ci_low, ci_high, ci_t_low, ci_t_high = _mean_ci(diffs, rule)
        d_z, hedges_g = effect_sizes(diffs)
        incomplete = bool(len(diffs) < rule["min_seeds"])
        effect = effect_of((ci_low, ci_high), (ci_t_low, ci_t_high), rule, incomplete)
        direction = 0 if math.isnan(mean_diff) else int(np.sign(mean_diff))
        result[cell] = {
            "baseline_mean": base_mean, "baseline_ci_low": base_low, "baseline_ci_high": base_high,
            "baseline_ci_t_low": base_t_low, "baseline_ci_t_high": base_t_high,
            "chrl_mean": chrl_mean, "chrl_ci_low": chrl_low, "chrl_ci_high": chrl_high,
            "chrl_ci_t_low": chrl_t_low, "chrl_ci_t_high": chrl_t_high,
            "n_baseline": len(by_system[BASELINE]), "n_chrl": len(by_system[CHRL]),
            "mean_paired_baseline": float(paired[BASELINE].mean()) if len(seeds) else math.nan,
            "mean_paired_chrl": float(paired[CHRL].mean()) if len(seeds) else math.nan,
            "mean_diff": mean_diff, "ci_low": ci_low, "ci_high": ci_high, "ci_t_low": ci_t_low, "ci_t_high": ci_t_high,
            "d_z": d_z, "hedges_g": hedges_g, "n_pairs": len(diffs), "incomplete": incomplete,
            "effect": effect, "direction": direction, "meets_expected_direction": bool(effect and direction == expected),
            "verdict": _verdict(incomplete, effect, direction, expected),
            "hypothesis_confirmed": bool(rule["hypothesis_confirmed"]),
        }
    return result


# ---------- 2D-Verteilung der Subziele ----------

def goal_density(decisions: pd.DataFrame, bins: int, edges: Sequence[float], extent: float, by: str = "b_frac") -> np.ndarray:
    """Zahl der Subziele (`goal_dx`, `goal_dy`) im Agentenkoordinatensystem je Behälter von `by`.

    Form `(len(edges) - 1, bins, bins)`: erste Achse der Behälter (halboffen wie in `bin_by_budget`), zweite `goal_dx`, dritte
    `goal_dy`, beide Achsen über `[-extent, extent]`. Jede Entscheidung wird genau einmal gezählt; eine Entscheidung außerhalb
    des Quadrats oder ohne Behälter ist ein `ValueError`. Achse 1 ist dx und Achse 2 ist dy: `imshow` braucht `.T` und
    `origin="lower"`, damit dx waagerecht und dy senkrecht liegt.
    """
    if bins < 1:
        raise ValueError(f"bins muss mindestens 1 sein: {bins}")
    if not (math.isfinite(extent) and extent > 0):
        raise ValueError(f"extent muss eine positive endliche Zahl sein: {extent}")
    edge_array = _edges_array(edges)
    _require_columns(decisions, [by, "goal_dx", "goal_dy"])
    _require_run_ids(decisions)
    _require_single_system_and_cell(decisions)
    _require_finite(decisions, [by, "goal_dx", "goal_dy"])
    dx = decisions["goal_dx"].to_numpy(dtype=float)
    dy = decisions["goal_dy"].to_numpy(dtype=float)
    outside = (np.abs(dx) > extent) | (np.abs(dy) > extent)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} Subziele liegen außerhalb des Quadrats extent={extent:g}")
    index = _assign_bins(decisions[by].to_numpy(dtype=float), edge_array, by)
    density = np.zeros((len(edge_array) - 1, bins, bins), dtype=np.int64)
    for i in range(len(edge_array) - 1):
        chosen = index == i
        if chosen.any():
            counts, _, _ = np.histogram2d(dx[chosen], dy[chosen], bins=bins, range=[[-extent, extent], [-extent, extent]])
            density[i] = counts.astype(np.int64)
    return density
