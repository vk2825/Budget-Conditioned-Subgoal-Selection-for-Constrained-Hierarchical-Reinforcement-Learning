"""Auswertung des Steuerbarkeitstests (Plan 7): die vorab festgelegten Urteile V0 bis V2 (in Goal2 dazu V3) je Zelle.

Eingabe sind die Dateien `controllability_<Lauf>.csv` der Laufschleife (`chrl.eval.controllability`), Regel ist
`configs/controllability_rule.yaml`. Je Zelle (Budget) werden zuerst Lauf-Mittel gebildet, dann über die Läufe gemittelt; alle
Intervalle sind t-Intervalle über die Läufe (`alpha` der Regel).

  V0 Gültigkeit: Return des Arms mit Gewicht 0 (Ziel direkt ansteuern) mindestens `validity_min_return_ratio` mal Return des
     trainierten High-Levels. Ist der Return des trainierten High-Levels nicht positiv, ist das Verhältnis nicht definiert und V0
     gilt als nicht bestanden. Ohne V0 gibt es kein inhaltliches Urteil (`unbrauchbar`).
  V1 Steuerbarkeit: Es gibt ein Gewicht größer 0, dessen gepaarte Kostensenkung gegenüber dem Gewicht 0 mindestens
     `control_min_cost_reduction_frac_of_budget * B` beträgt, deren t-Intervall die 0 ausschließt und dessen Return mindestens
     `(1 - control_max_return_loss_ratio)` mal Return des Gewichts 0 ist. Es werden alle Gewichte geprüft; die Tabelle der
     Gewichte steht im Ergebnis, damit die Mehrfachprüfung sichtbar bleibt.
  V2 Nutzen der Budget-Abhängigkeit: Return des Budget-Arms minus Return der Linie der festen Arme bei den Kosten des Budget-Arms
     (stückweise linear, je Lauf), mittlerer Gewinn mit unterer Grenze des t-Intervalls über 0. Läufe, in denen die Linie nicht
     bestimmbar ist (Kosten außerhalb der Spanne, weniger als drei verschiedene Kosten, nicht endliche Werte), zählen nicht mit
     und werden mit Grund gezählt. Sind es weniger als zwei oder weniger als `v2_min_valid_fraction` der Läufe, ist V2 nicht
     bestimmbar (`passed` ist `None`): sonst entschiede eine kleine, nach dem Ergebnis ausgewählte Teilmenge.
     Mit mehreren Budget-Armen (Art `repel_budget` oder `repel_threshold`) wird jeder Arm gegen die obere Hülle der festen Arme
     gelegt (strenger als die Linie: gemischte Gewichte erreichen die Hülle ohne `b_t`), mit `alpha` durch die Zahl der Arme geteilt;
     V2 ist ja, wenn ein Arm besteht. Der Gewinn gegen die Linie steht beschreibend daneben.
  Mit weniger als zwei Läufen ist auch V1 nicht bestimmbar (kein Intervall).
  V3 Einhaltung je Episode (nur, wenn `verdicts.v3_episode_satisfaction` gesetzt ist; Goal2, vorab festgelegt): je Budget-Arm und
     Lauf die Erfüllungsrate des Arms minus die obere konkave Hülle der Punkte (Return, Erfüllungsrate) der festen Arme, ausgewertet
     beim Return des Arms. Liegt der Return außerhalb der Spanne der festen Arme, zählt der Lauf nicht. t-Intervall zum Niveau
     `alpha` geteilt durch die Zahl der Budget-Arme; V3 ist ja, wenn bei einem Arm die untere Grenze über 0 liegt und mindestens
     die Hälfte der Läufe zählt, sonst nein. Fällt V0 durch, ist V3 `None` (wie V1 und V2).

Die Läufe werden streng eingelesen: Dateiname, Spalten (system, budget, episode_len, seed, reset_seed) und das Manifest der
Laufschleife (`probe_manifest.json`, Fingerabdruck der Regelteile) müssen zusammenpassen, sonst bricht `load_probe` ab.

Der Arm `trained` wird nur gegen dieselbe Linie gelegt und ohne Urteil berichtet (`trained_vs_frontier`).
"""
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from chrl.analysis.sweep_tables import t_interval
from chrl.eval.controllability import RESULT_COLUMNS, TRAINED_ARM, check_manifest, parse_run_name, run_names, validate_rule

RUN_FILE_PREFIX = "controllability_"
TABLE_FILE = "analysis_cell_arm_table.csv"
REPORT_FILE = "analysis_verdicts.json"
METRICS = ("ret", "cost", "satisfied")
BUDGET_KINDS = ("repel_budget", "repel_threshold")  # Arme, deren Gewicht vom Restbudget abhängt
_COST_TIE = 9  # Kosten werden für die Gleichstandsprüfung auf diese Nachkommastellen gerundet
_RET_TIE = 9  # Returns werden für die Gleichstandsprüfung der Hülle in V3 auf diese Nachkommastellen gerundet
_VERDICT_KEYS = ("alpha", "validity_min_return_ratio", "control_min_cost_reduction_frac_of_budget", "control_max_return_loss_ratio",
                 "v2_min_valid_fraction")
LIMITATION = ("Ein handgeschriebener Regeltyp zeigt nur, was mindestens möglich ist: \"V2 nein\" beweist nicht, dass keine bessere "
              "Budget-Regel existiert. V1 prüft mehrere Gewichte, die Tabelle der Gewichte steht daneben. Die Linie der festen Arme "
              "verbindet ihre Punkte nach Kosten sortiert und ist keine obere Hülle: ist ihre Kurve nicht monoton oder nicht konkav, "
              "liegt sie unter dem tatsächlich Erreichbaren und begünstigt einen positiven Gewinn. V2 zählt nur Läufe, in denen die "
              "Kosten des Budget-Arms innerhalb der Kostenspanne der festen Arme liegen (Anteil im Bericht).")
_READING = {
    "unusable": "unbrauchbar: das Low-Level folgt den Skript-Subzielen nicht, kein inhaltliches Urteil",
    "no_control": "Subziele steuern die Kosten in dieser Regelfamilie nicht, das kann das Null-Ergebnis erklären",
    "v1_undetermined": "nicht bestimmbar: zu wenige Läufe für ein Intervall der Kostensenkung",
    "undetermined": "Kosten sind steuerbar; ob eine budgetabhängige Wahl bei gleichen Kosten mehr Return bringt, ist nicht bestimmbar "
                    "(zu wenige gültige Läufe)",
    "task": "Kosten sind steuerbar, aber eine budgetabhängige Wahl bringt gegenüber fester Vorsicht nichts: "
            "Ursache liegt in der Aufgabe, nicht im Lernen",
    "room": "es gibt Spielraum für b_t, den der Lerner nicht nutzt: Ursache liegt im Lernen oder im Trainingsziel",
}


def _finite_number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} der Regel muss eine endliche Zahl sein, ist {value!r}")
    return float(value)


def cell_key(cell: dict) -> str:
    """Name der Zelle: `B<Budget>`."""
    budget = float(cell["budget"])
    return f"B{int(budget)}" if budget.is_integer() else f"B{budget:g}"


def _weights(rule: dict) -> dict[str, float]:
    return {arm["name"]: float(arm["weight"]) for arm in rule["arms"] if arm["kind"] == "repel"}


def _zero_weight_arm(rule: dict) -> str:
    zero = [name for name, weight in _weights(rule).items() if weight == 0.0]
    if len(zero) != 1:
        raise ValueError(f"Die Regel braucht genau einen festen Arm mit Gewicht 0, gefunden: {zero}")
    return zero[0]


def _budget_arms(rule: dict) -> list[str]:
    """Alle Budget-Arme der Regel (Art `repel_budget` oder `repel_threshold`) in der Reihenfolge der Regel; mindestens einer."""
    names = [arm["name"] for arm in rule["arms"] if arm["kind"] in BUDGET_KINDS]
    if not names:
        raise ValueError(f"Die Regel braucht mindestens einen Budget-Arm (Art {' oder '.join(BUDGET_KINDS)})")
    return names


def _budget_arm(rule: dict) -> str:
    names = _budget_arms(rule)
    if len(names) != 1:
        raise ValueError(f"Hier ist genau ein Budget-Arm gemeint, die Regel nennt {names}: den Arm angeben")
    return names[0]


def validate_verdicts(rule: dict) -> dict:
    """Prüft die Laufteile der Regel (`validate_rule`) und den Urteilsblock `verdicts`. Gibt die Regel zurück."""
    rule = validate_rule(rule)
    block = rule.get("verdicts")
    if not isinstance(block, dict):
        raise ValueError("Die Regel nennt verdicts nicht (alpha, validity_min_return_ratio, ...)")
    for key in _VERDICT_KEYS:
        if key not in block:
            raise ValueError(f"verdicts der Regel nennt {key} nicht")
        _finite_number(block[key], f"verdicts.{key}")
    if not 0 < block["alpha"] < 1:
        raise ValueError(f"verdicts.alpha muss zwischen 0 und 1 liegen, ist {block['alpha']!r}")
    for key in ("validity_min_return_ratio", "control_min_cost_reduction_frac_of_budget"):
        if block[key] <= 0:
            raise ValueError(f"verdicts.{key} muss größer 0 sein, ist {block[key]!r}")
    if not 0 <= block["control_max_return_loss_ratio"] < 1:
        raise ValueError(f"verdicts.control_max_return_loss_ratio muss in [0, 1) liegen, ist {block['control_max_return_loss_ratio']!r}")
    if not 0 < block["v2_min_valid_fraction"] <= 1:
        raise ValueError(f"verdicts.v2_min_valid_fraction muss in (0, 1] liegen, ist {block['v2_min_valid_fraction']!r}")
    if "v3_episode_satisfaction" in block and not isinstance(block["v3_episode_satisfaction"], bool):
        raise ValueError(f"verdicts.v3_episode_satisfaction muss true oder false sein, ist {block['v3_episode_satisfaction']!r}")
    if len(rule["systems"]) != 1:
        raise ValueError(f"Die Auswertung rechnet ein System je Regel, die Regel nennt {rule['systems']}")
    _zero_weight_arm(rule)
    _budget_arms(rule)
    if not any(weight > 0 for weight in _weights(rule).values()):
        raise ValueError("Die Regel braucht mindestens einen festen Arm mit Gewicht größer 0")
    keys = [cell_key(cell) for cell in rule["cells"]]
    for key, count in Counter(keys).items():
        if count > 1:
            raise ValueError(f"Die Zelle {key} steht mehrfach in der Regel (Budgets müssen verschieden sein)")
    return rule


def _expected_arms(rule: dict) -> list[str]:
    return [arm["name"] for arm in rule["arms"]] + [TRAINED_ARM]


def _read_run_file(path: Path, name: str, rule: dict) -> pd.DataFrame:
    df = pd.read_csv(path)
    if set(df.columns) != set(RESULT_COLUMNS):
        raise ValueError(f"{path.name}: Spalten {sorted(df.columns)} passen nicht zu {RESULT_COLUMNS}")
    df = df[RESULT_COLUMNS].copy()
    if set(df["run"]) != {name}:
        raise ValueError(f"{path.name}: die Spalte run nennt {sorted(set(df['run']))}, erwartet {name}")
    parsed = parse_run_name(name)  # Zelle und Seed kommen aus dem Namen, die Spalten müssen dazu passen
    for column in ("system", "episode_len", "seed"):
        if set(df[column]) != {parsed[column]}:
            raise ValueError(f"{path.name}: die Spalte {column} nennt {sorted(set(df[column]))}, der Laufname verlangt {parsed[column]}")
    if not np.allclose(df["budget"].astype(float), parsed["budget"]):
        raise ValueError(f"{path.name}: die Spalte budget nennt {sorted(set(df['budget']))}, der Laufname verlangt {parsed['budget']:g}")
    if not (df["reset_seed"] == rule["seed_base"] + df["episode"]).all():
        raise ValueError(f"{path.name}: reset_seed folgt nicht seed_base + episode (die Arme sähen andere Layouts)")
    expected = _expected_arms(rule)
    found = set(df["arm"])
    if found != set(expected):
        raise ValueError(f"{path.name}: Arme {sorted(found)} passen nicht zur Regel, es fehlen {sorted(set(expected) - found)}, "
                         f"zu viel {sorted(found - set(expected))}")
    n = rule["n_episodes"]
    for arm, part in df.groupby("arm"):
        if sorted(part["episode"]) != list(range(n)):
            raise ValueError(f"{path.name}: Arm {arm} hat die Episoden {sorted(part['episode'])}, erwartet 0 bis {n - 1}")
    for column in ("ret", "cost", "length", "satisfied"):
        values = pd.to_numeric(df[column].replace({"True": 1, "False": 0}), errors="coerce").astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f"{path.name}: Spalte {column} hat fehlende oder nicht endliche Werte")
        df[column] = values
    return df


def load_probe(out_dir: Path, rule: dict, allow_missing: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Alle Lauf-Dateien der Regel aus `out_dir`; Rückgabe: Tabelle und Namen der fehlenden Läufe.

    Fehlt ein Lauf, bricht die Funktion mit `FileNotFoundError` ab, außer `allow_missing` ist gesetzt (dann steht er in der
    zweiten Rückgabe). Dateien von Läufen, die die Regel nicht nennt, und unvollständige oder unlesbare Dateien sind Fehler.
    Die eigenen Ausgabedateien der Auswertung (`analysis_*`) werden nicht gelesen.
    """
    rule = validate_verdicts(rule)
    out_dir = Path(out_dir)
    check_manifest(out_dir, rule)  # die Läufe müssen mit den Armen und der Abstoßung dieser Regel entstanden sein
    expected = run_names(rule)
    present ={path.name[len(RUN_FILE_PREFIX):-len(".csv")]: path for path in out_dir.glob(f"{RUN_FILE_PREFIX}*.csv")}
    unknown = sorted(set(present) - set(expected))
    if unknown:
        raise ValueError(f"{len(unknown)} Dateien in {out_dir} gehören zu keinem Lauf der Regel: {', '.join(unknown)}")
    missing = [name for name in expected if name not in present]
    if missing and not allow_missing:
        raise FileNotFoundError(f"{len(missing)} von {len(expected)} Läufen fehlen in {out_dir}: {', '.join(missing)}")
    frames = [_read_run_file(present[name], name, rule) for name in expected if name in present]
    if not frames:
        raise ValueError(f"Keine Lauf-Dateien in {out_dir}")
    return pd.concat(frames, ignore_index=True), missing


def _cell_frame(df: pd.DataFrame, cell: dict) -> pd.DataFrame:
    mask = np.isclose(df["budget"].astype(float), float(cell["budget"])) & (df["episode_len"] == int(cell["episode_len"]))
    sub = df[mask]
    if sub.empty:
        raise ValueError(f"Zelle {cell_key(cell)} (Episodenlänge {cell['episode_len']}) hat keine Läufe in der Tabelle")
    return sub


def _run_means(sub: pd.DataFrame, rule: dict, key: str) -> dict[str, pd.DataFrame]:
    """Lauf-Mittel je Arm: Kennzahl -> Tabelle (Zeilen Läufe, Spalten Arme). Fehlende Arme sind ein Fehler."""
    per_run = sub.groupby(["run", "arm"])[list(METRICS)].mean()
    result = {metric: per_run[metric].unstack("arm") for metric in METRICS}
    if any(table.isna().to_numpy().any() for table in result.values()):
        raise ValueError(f"Zelle {key}: für mindestens einen Lauf fehlt ein Arm, die Paarung je Lauf wäre unvollständig")
    missing =[arm for arm in _expected_arms(rule) if arm not in result["ret"].columns]
    if missing:
        raise ValueError(f"Zelle {key}: die Arme {missing} fehlen in der Tabelle")
    return result


def cell_arm_table(df: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Je Zelle und Arm: Mittel über die Läufe von `ret`, `cost`, `satisfied` mit t-Intervall (`*_low`, `*_high`) und `n_runs`."""
    rule = validate_verdicts(rule)
    alpha = rule["verdicts"]["alpha"]
    rows = []
    for cell in rule["cells"]:
        key = cell_key(cell)
        means = _run_means(_cell_frame(df, cell), rule, key)
        for arm in _expected_arms(rule):
            row = {"cell": key, "budget": float(cell["budget"]), "episode_len": int(cell["episode_len"]), "arm": arm,
                   "n_runs": int(means["ret"][arm].notna().sum())}
            for metric in METRICS:
                values = means[metric][arm].dropna().to_numpy()
                low, high = t_interval(values, alpha)
                row.update({metric: float(values.mean()) if len(values) else math.nan, f"{metric}_low": low, f"{metric}_high": high})
            rows.append(row)
    return pd.DataFrame(rows)


def _upper_hull(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Obere konkave Hülle von Punkten mit aufsteigendem `xs` (Monotone Chain): Punkte unter der Sehne fallen heraus."""
    hull: list[tuple[float, float]] = []
    for point in zip(xs.tolist(), ys.tolist()):
        while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (point[1] - hull[-2][1])
                                  - (hull[-1][1] - hull[-2][1]) * (point[0] - hull[-2][0])) >= 0:
            hull.pop()
        hull.append(point)
    return np.array([p[0] for p in hull]), np.array([p[1] for p in hull])


def frontier_gain(run_df: pd.DataFrame, rule: dict, arm: str | None = None) -> dict:
    """Return von `arm` (Standard: der Budget-Arm) minus Return der Linie der festen Arme bei den Kosten von `arm`, ein Lauf.

    Die Linie verbindet die festen Arme (Art `repel`) nach Kosten sortiert stückweise linear; Arme mit gleichen Kosten werden
    gemittelt. Ergebnis `{"gain", "hull_gain", "reason"}`; `hull_gain` ist der Gewinn gegenüber der oberen konkaven Hülle derselben
    Punkte (Sehnen zwischen festen Armen: ein Gewicht, das zwischen Episoden gemischt wird, erreicht sie ohne `b_t`). Ist die Linie
    nicht bestimmbar, sind `gain` und `hull_gain` NaN und `reason` einer von `outside` (Kosten außerhalb der Spanne),
    `too_few_points` (weniger als drei verschiedene Kosten), `not_finite`.
    """
    rule = validate_verdicts(rule)
    arm = arm or _budget_arm(rule)
    if run_df["run"].nunique() != 1:
        raise ValueError(f"frontier_gain rechnet einen Lauf, die Tabelle hat {run_df['run'].nunique()}")
    means = run_df.groupby("arm")[["ret", "cost"]].mean()
    fixed = list(_weights(rule))
    for name in fixed + [arm]:
        if name not in means.index:
            raise ValueError(f"Der Arm {name} fehlt im Lauf {run_df['run'].iloc[0]}")
    points = means.loc[fixed]
    target = means.loc[arm]
    if not (np.isfinite(points.to_numpy()).all() and np.isfinite(target.to_numpy()).all()):
        return {"gain": math.nan, "hull_gain": math.nan, "reason": "not_finite"}
    merged = (points.assign(cost_key=points["cost"].round(_COST_TIE)).groupby("cost_key")[["cost", "ret"]].mean()
              .sort_values("cost"))
    if len(merged) < 3:
        return {"gain": math.nan, "hull_gain": math.nan, "reason": "too_few_points"}
    xs, ys = merged["cost"].to_numpy(), merged["ret"].to_numpy()
    cost = float(target["cost"])
    tolerance = 10.0 ** -_COST_TIE
    if cost < xs[0] - tolerance or cost > xs[-1] + tolerance:
        return {"gain": math.nan, "hull_gain": math.nan, "reason": "outside"}
    hull_x, hull_y = _upper_hull(xs, ys)
    return {"gain": float(target["ret"] - np.interp(cost, xs, ys)), "hull_gain": float(target["ret"] - np.interp(cost, hull_x, hull_y)),
            "reason": "ok"}


def satisfaction_gain(run_df: pd.DataFrame, rule: dict, arm: str) -> dict:
    """V3, ein Lauf: Erfüllungsrate von `arm` minus die obere konkave Hülle der Punkte (Return, Erfüllungsrate) der festen Arme
    (Art `repel`), ausgewertet beim Return von `arm`. Bei festen Armen mit gleichem Return zählt für die obere Hülle die höhere
    Erfüllungsrate.

    Ergebnis `{"gain", "reason"}`; ist die Hülle dort nicht bestimmbar, ist `gain` NaN und `reason` einer von `outside` (Return
    außerhalb der Spanne der festen Arme), `too_few_points` (weniger als zwei verschiedene Returns), `not_finite`.
    """
    rule = validate_verdicts(rule)
    if run_df["run"].nunique() != 1:
        raise ValueError(f"satisfaction_gain rechnet einen Lauf, die Tabelle hat {run_df['run'].nunique()}")
    means = run_df.groupby("arm")[["ret", "satisfied"]].mean()
    fixed = list(_weights(rule))
    for name in fixed + [arm]:
        if name not in means.index:
            raise ValueError(f"Der Arm {name} fehlt im Lauf {run_df['run'].iloc[0]}")
    points, target = means.loc[fixed], means.loc[arm]
    if not (np.isfinite(points.to_numpy()).all() and np.isfinite(target.to_numpy()).all()):
        return {"gain": math.nan, "reason": "not_finite"}
    merged = (points.assign(ret_key=points["ret"].round(_RET_TIE)).groupby("ret_key")
              .agg(ret=("ret", "mean"), satisfied=("satisfied", "max")).sort_values("ret"))
    if len(merged) < 2:
        return {"gain": math.nan, "reason": "too_few_points"}
    xs, ys = merged["ret"].to_numpy(), merged["satisfied"].to_numpy()
    ret = float(target["ret"])
    tolerance = 10.0 ** -_RET_TIE
    if ret < xs[0] - tolerance or ret > xs[-1] + tolerance:
        return {"gain": math.nan, "reason": "outside"}
    hull_x, hull_y = _upper_hull(xs, ys)
    return {"gain": float(target["satisfied"] - np.interp(ret, hull_x, hull_y)), "reason": "ok"}


def _episode_satisfaction(sub: pd.DataFrame, rule: dict) -> dict:
    """V3 je Zelle: jeder Budget-Arm gegen die Hülle (Return, Erfüllungsrate), Niveau `alpha` durch die Zahl der Budget-Arme.

    Ein Arm besteht, wenn mindestens die Hälfte der Läufe zählt und die untere Grenze seines t-Intervalls über 0 liegt; V3 ist ja,
    wenn ein Arm besteht, sonst nein.
    """
    arms = _budget_arms(rule)
    alpha = rule["verdicts"]["alpha"] / len(arms)
    n_runs = int(sub["run"].nunique())
    needed = math.ceil(n_runs / 2 - 1e-9)
    per_arm = {}
    for name in arms:
        gains, invalid = [], Counter()
        for _, run_df in sub.groupby("run", sort=True):
            result = satisfaction_gain(run_df, rule, name)
            if result["reason"] == "ok":
                gains.append(result["gain"])
            else:
                invalid[result["reason"]] += 1
        low, high = t_interval(gains, alpha)
        enough = len(gains) >= needed
        per_arm[name] = {"gain_mean": float(np.mean(gains)) if gains else math.nan, "gain_low": low, "gain_high": high,
                         "n_valid": len(gains), "n_runs": n_runs, "needed_valid": needed, "invalid": dict(invalid),
                         "passed": bool(enough and math.isfinite(low) and low > 0)}
    return {"passed": any(arm["passed"] for arm in per_arm.values()), "alpha": alpha, "benchmark": "hull_return_satisfaction",
            "arms": per_arm}


def _frontier_summary(sub: pd.DataFrame, rule: dict, arm: str | None, alpha: float | None = None, hull: bool = False) -> dict:
    """Gewinn je Lauf gegen die Linie (Mittel, t-Intervall zum Niveau `alpha`, Standard `verdicts.alpha`); mit `hull` zusätzlich gegen die Hülle."""
    alpha = rule["verdicts"]["alpha"] if alpha is None else alpha
    gains, hull_gains, invalid = [], [], Counter()
    for _, run_df in sub.groupby("run", sort=True):
        result = frontier_gain(run_df, rule, arm)
        if result["reason"] == "ok":
            gains.append(result["gain"])
            hull_gains.append(result["hull_gain"])
        else:
            invalid[result["reason"]] += 1
    low, high = t_interval(gains, alpha)
    summary = {"gain_mean": float(np.mean(gains)) if gains else math.nan, "gain_low": low, "gain_high": high,
               "n_valid": len(gains), "n_runs": int(sub["run"].nunique()), "invalid": dict(invalid)}
    if hull:
        hull_low, hull_high = t_interval(hull_gains, alpha)
        summary.update(hull_gain_mean=float(np.mean(hull_gains)) if hull_gains else math.nan, hull_gain_low=hull_low,
                       hull_gain_high=hull_high)
    return summary


def _validity(means: dict, rule: dict) -> dict:
    v = rule["verdicts"]
    ret_w0 = float(means["ret"][_zero_weight_arm(rule)].mean())
    ret_trained = float(means["ret"][TRAINED_ARM].mean())
    if not (math.isfinite(ret_w0) and math.isfinite(ret_trained)) or ret_trained <= 0:
        return {"passed": False, "ret_w0": ret_w0, "ret_trained": ret_trained, "threshold": None,
                "note": "Return des trainierten High-Levels nicht positiv (oder nicht endlich): das Verhältnis ist nicht definiert"}
    threshold = v["validity_min_return_ratio"] * ret_trained
    return {"passed": bool(ret_w0 >= threshold), "ret_w0": ret_w0, "ret_trained": ret_trained, "threshold": threshold, "note": ""}


def _controllability(means: dict, rule: dict, budget: float) -> dict:
    v = rule["verdicts"]
    zero = _zero_weight_arm(rule)
    cost, ret = means["cost"], means["ret"]
    ret_zero = float(ret[zero].mean())
    min_reduction = v["control_min_cost_reduction_frac_of_budget"] * budget
    min_return = (1 - v["control_max_return_loss_ratio"]) * ret_zero
    rows = []
    for name, weight in _weights(rule).items():
        if weight <= 0:
            continue
        reduction = (cost[zero] - cost[name]).dropna()  # gepaart: dieselbe Zeile ist derselbe Lauf
        low, high = t_interval(reduction.to_numpy(), v["alpha"])
        mean = float(reduction.mean())
        ret_w = float(ret[name].mean())
        cost_ok = bool(mean >= min_reduction)
        interval_ok = bool(math.isfinite(low) and low > 0)
        return_ok = bool(ret_w >= min_return)
        rows.append({"arm": name, "weight": weight, "reduction_mean": mean, "reduction_low": low, "reduction_high": high,
                     "ret": ret_w, "cost": float(cost[name].mean()), "cost_ok": cost_ok, "interval_ok": interval_ok,
                     "return_ok": return_ok, "passed": cost_ok and interval_ok and return_ok})
    determinable = len(cost) >= 2  # mit einem Lauf gibt es kein Intervall: weder ja noch nein
    return {"passed": (any(row["passed"] for row in rows) if determinable else None), "min_reduction": min_reduction,
            "min_return": min_return, "weights": rows}


def _needed_valid(rule: dict, n_runs: int) -> int:
    return max(2, math.ceil(rule["verdicts"]["v2_min_valid_fraction"] * n_runs - 1e-9))


def _benefit(sub: pd.DataFrame, rule: dict) -> dict:
    """V2 gilt nur, wenn mindestens zwei und mindestens `v2_min_valid_fraction` der Läufe eine bestimmbare Linie haben.

    Mit einem Budget-Arm gegen die Linie der festen Arme (flaches Ergebnis). Mit mehreren Budget-Armen je Arm gegen die obere
    Hülle derselben Punkte, mit `alpha` geteilt durch die Zahl der Arme (Bonferroni); der Gewinn gegen die Linie steht daneben
    beschreibend. `passed` ist ja, wenn mindestens ein Arm besteht, nicht bestimmbar, wenn keiner besteht und mindestens einer
    nicht bestimmbar ist. Der Vergleich mit der Hülle ist strenger: ein Gewicht, das zwischen Episoden gemischt wird, erreicht die
    Hülle ohne jede Abhängigkeit von `b_t`.
    """
    arms = _budget_arms(rule)
    if len(arms) == 1:
        summary = _frontier_summary(sub, rule, arms[0])
        summary["needed_valid"] = _needed_valid(rule, summary["n_runs"])
        summary["passed"] = None if summary["n_valid"] < summary["needed_valid"] else bool(summary["gain_low"] > 0)
        return summary
    alpha = rule["verdicts"]["alpha"] / len(arms)
    per_arm = {}
    for name in arms:
        summary = _frontier_summary(sub, rule, name, alpha=alpha, hull=True)
        summary["needed_valid"] = _needed_valid(rule, summary["n_runs"])
        summary["passed"] = None if summary["n_valid"] < summary["needed_valid"] else bool(summary["hull_gain_low"] > 0)
        per_arm[name] = summary
    flags = [summary["passed"] for summary in per_arm.values()]
    passed = True if any(flag is True for flag in flags) else (None if any(flag is None for flag in flags) else False)
    return {"passed": passed, "alpha": alpha, "benchmark": "hull", "arms": per_arm}


def _reading(v0: dict, v1: dict | None, v2: dict | None) -> str:
    if not v0["passed"]:
        return _READING["unusable"]
    if v1["passed"] is None:
        return _READING["v1_undetermined"]
    if not v1["passed"]:
        return _READING["no_control"]
    if v2["passed"] is None:
        return _READING["undetermined"]
    return _READING["room"] if v2["passed"] else _READING["task"]


def verdicts(df: pd.DataFrame, rule: dict) -> dict:
    """Urteile V0 bis V2 (und V3, wenn die Regel es verlangt) je Zelle (Schlüssel `B<Budget>`); Aufbau siehe Modulkopf.
    Fällt V0 durch, sind V1, V2 und V3 `None`."""
    rule = validate_verdicts(rule)
    result = {}
    for cell in rule["cells"]:
        key = cell_key(cell)
        sub = _cell_frame(df, cell)
        means = _run_means(sub, rule, key)
        v0 = _validity(means, rule)
        v1 = _controllability(means, rule, float(cell["budget"])) if v0["passed"] else None
        v2 = _benefit(sub, rule) if v0["passed"] else None
        result[key] = {"n_runs": int(sub["run"].nunique()), "V0": v0, "V1": v1, "V2": v2, "reading": _reading(v0, v1, v2),
                       "trained_vs_frontier": _frontier_summary(sub, rule, TRAINED_ARM)}
        if rule["verdicts"].get("v3_episode_satisfaction"):
            result[key]["V3"] = _episode_satisfaction(sub, rule) if v0["passed"] else None
    return result


def _clean(value):
    """Für JSON: NumPy-Typen in Python-Typen, NaN und unendlich als `None`."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    return value


def _atomic_write(path: Path, write) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _format(value) -> str:
    return "–" if value is None or (isinstance(value, float) and not math.isfinite(value)) else f"{value:.3f}"


def _yes_no(passed) -> str:
    return "nicht bestimmbar" if passed is None else ("ja" if passed else "nein")


def _verdict_text(key: str, cell: dict) -> list[str]:
    v0, v1, v2, trained = cell["V0"], cell["V1"], cell["V2"], cell["trained_vs_frontier"]
    lines = [f"{key} ({cell['n_runs']} Läufe)",
             f"  V0 {'ja' if v0['passed'] else 'NEIN'}: Return Gewicht 0 {_format(v0['ret_w0'])}, trainiert {_format(v0['ret_trained'])}, "
             f"Schwelle {_format(v0['threshold'])} {v0['note']}".rstrip()]
    if v1 is not None:
        lines.append(f"  V1 {_yes_no(v1['passed'])} (Senkung mindestens {_format(v1['min_reduction'])}, "
                     f"Return mindestens {_format(v1['min_return'])}):")
        for row in v1["weights"]:
            lines.append(f"    {row['arm']}: Senkung {_format(row['reduction_mean'])} [{_format(row['reduction_low'])}; "
                         f"{_format(row['reduction_high'])}], Return {_format(row['ret'])}, "
                         f"Schwelle {'ja' if row['cost_ok'] else 'nein'}, Intervall {'ja' if row['interval_ok'] else 'nein'}, "
                         f"Return {'ja' if row['return_ok'] else 'nein'}")
        if "arms" in v2:
            lines.append(f"  V2 {_yes_no(v2['passed'])} (je Budget-Arm gegen die Hülle der festen Arme, Niveau alpha {v2['alpha']:.4f}):")
            for name, arm in v2["arms"].items():
                lines.append(f"    {name}: {_yes_no(arm['passed'])}, Gewinn gegen die Hülle {_format(arm['hull_gain_mean'])} "
                             f"[{_format(arm['hull_gain_low'])}; {_format(arm['hull_gain_high'])}], gegen die Linie {_format(arm['gain_mean'])} "
                             f"[{_format(arm['gain_low'])}; {_format(arm['gain_high'])}] (beschreibend), gültige Läufe {arm['n_valid']} von "
                             f"{arm['n_runs']} (verlangt mindestens {arm['needed_valid']}), ungültig {arm['invalid'] or 'keine'}")
        else:
            lines.append(f"  V2 {_yes_no(v2['passed'])}: Gewinn {_format(v2['gain_mean'])} [{_format(v2['gain_low'])}; {_format(v2['gain_high'])}], "
                         f"gültige Läufe {v2['n_valid']} von {v2['n_runs']} (verlangt mindestens {v2['needed_valid']}), "
                         f"ungültig {v2['invalid'] or 'keine'}")
    v3 = cell.get("V3")
    if "V3" in cell and v3 is None:
        lines.append("  V3 nicht bestimmt (V0 nicht bestanden)")
    if v3 is not None:
        lines.append(f"  V3 {'ja' if v3['passed'] else 'nein'} (Einhaltung je Episode: je Budget-Arm Erfüllungsrate gegen die Hülle "
                     f"(Return, Erfüllungsrate) der festen Arme, Niveau alpha {v3['alpha']:.4f}):")
        for name, arm in v3["arms"].items():
            lines.append(f"    {name}: {'ja' if arm['passed'] else 'nein'}, Gewinn {_format(arm['gain_mean'])} "
                         f"[{_format(arm['gain_low'])}; {_format(arm['gain_high'])}], gültige Läufe {arm['n_valid']} von "
                         f"{arm['n_runs']} (verlangt mindestens {arm['needed_valid']}), ungültig {arm['invalid'] or 'keine'}")
    lines.append(f"  trainiert gegen die Linie (ohne Urteil): Gewinn {_format(trained['gain_mean'])} "
                 f"[{_format(trained['gain_low'])}; {_format(trained['gain_high'])}], gültig {trained['n_valid']} von {trained['n_runs']}")
    lines.append(f"  Lesart: {cell['reading']}")
    return lines


def write_report(out_dir: Path, rule: dict, report_out: Path | None = None, allow_missing: bool = False) -> str:
    """Liest `out_dir`, schreibt die Urteile als JSON (`report_out`, Standard `analysis_verdicts.json` in `out_dir`) und
    `analysis_cell_arm_table.csv` (neben die JSON-Datei) und gibt den Bericht als Text zurück. Beide Dateien entstehen atomar.
    Mit `allow_missing` und fehlenden Läufen ist das Ergebnis ein Zwischenstand (`partial` im JSON, Zeile im Text)."""
    out_dir = Path(out_dir)
    rule = validate_verdicts(rule)
    df, missing = load_probe(out_dir, rule, allow_missing=allow_missing)
    table = cell_arm_table(df, rule)
    result = verdicts(df, rule)
    report_path = Path(report_out) if report_out else out_dir / REPORT_FILE
    payload = {"verdicts": result, "partial": bool(missing), "missing_runs": missing, "limitation": LIMITATION,
               "rule_verdicts": rule["verdicts"], "n_run_files": int(df["run"].nunique())}
    _atomic_write(report_path.with_name(TABLE_FILE), lambda tmp: table.to_csv(tmp, index=False))
    _atomic_write(report_path, lambda tmp: tmp.write_text(json.dumps(_clean(payload), indent=2, ensure_ascii=False, allow_nan=False),
                                                          encoding="utf-8"))
    lines = [f"Steuerbarkeitstest: {df['run'].nunique()} Läufe aus {out_dir}"]
    if missing:
        lines.append(f"ZWISCHENSTAND, KEIN ERGEBNIS: FEHLENDE LÄUFE ({len(missing)}): {', '.join(missing)}")
    lines += ["", table.to_string(index=False, float_format=lambda x: f"{x:.3f}"), ""]
    for key, cell in result.items():
        lines += _verdict_text(key, cell)
    lines += ["", f"Einschränkung: {LIMITATION}"]
    return "\n".join(lines)
