"""Ergebnistabellen für RQ1 und RQ2 aus den `eval_summary.json` der Sweep-Läufe.

`load_sweep` liest je erwartetem Lauf die Bewertung und prüft sie gegen Matrix und Regel (configs/sweep_analysis.yaml),
`cell_table` mittelt je Zelle und System über die Seeds (Bootstrap-Intervall), `paired_difference` bildet je Zelle die
Differenz CHRL minus Baseline je Seed mit Effektgröße. Nur Läufe mit Status `ok` zählen; fehlen Seeds, wird das
ausgewiesen (`n_seeds`, `incomplete`) und nie stillschweigend über weniger Seeds gemittelt.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from chrl.analysis.metrics import bootstrap_ci
from chrl.launch.matrix import expand_matrix

SUMMARY_FILE = "eval_summary.json"  # wie in chrl.eval.run (dort nicht importiert: das lädt torch)
BASELINE, CHRL = "hiro_baseline", "chrl"
# Spalte der Tabelle -> Schlüssel in eval_summary.json
_METRIC_KEYS = {"ret": "mean_return", "cost": "mean_cost", "satisfaction_rate": "satisfaction_rate"}
_REQUIRED_KEYS = ("mean_return", "mean_cost", "satisfaction_rate", "n_episodes", "seed_base", "k", "goal_scale",
                  "use_budget", "model_total_steps", "model_sha256", "episode_len", "budget", "env_id")
_NUMERIC_KEYS = ("mean_return", "mean_cost", "satisfaction_rate", "n_episodes", "seed_base", "model_total_steps",
                 "episode_len", "budget")
RUN_COLUMNS = ["run_id", "system", "budget", "episode_len", "seed", "status", "reason", "ret", "cost", "satisfaction_rate"]
CELL_COLUMNS = ["system", "budget", "episode_len", "metric", "mean", "ci_low", "ci_high", "n_seeds", "n_expected",
                "incomplete"]
PAIRED_COLUMNS = ["budget", "episode_len", "metric", "mean_diff", "ci_low", "ci_high", "d_z", "hedges_g", "n_pairs",
                  "incomplete"]


def csv_fingerprint(data: bytes) -> tuple[int, str]:
    """(Zahl der Datenzeilen, SHA-256) einer CSV-Datei aus ihren Bytes; die Kopfzeile zählt nicht mit.

    Dieselbe Prüfung nutzen `chrl.eval.run` (Wiederverwendung einer Bewertung) und `load_sweep`.
    """
    return len(data.splitlines()) - 1, hashlib.sha256(data).hexdigest()


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _read_summary(path: Path) -> tuple[dict | None, str]:
    """(Inhalt, Grund): Inhalt ist `None`, wenn die Datei fehlt (Grund beginnt dann mit `fehlt`) oder unbrauchbar ist."""
    if not path.is_file():
        return None, f"fehlt: {path}"
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:  # UnicodeDecodeError und JSONDecodeError sind ValueError
        return None, f"nicht lesbar: {type(error).__name__}: {error}"
    if not isinstance(content, dict):
        return None, "kein JSON-Objekt"
    missing = [key for key in _REQUIRED_KEYS if key not in content]
    if missing:
        return None, f"Schlüssel fehlt: {', '.join(missing)}"
    bad = [key for key in _NUMERIC_KEYS if not _is_finite_number(content[key])]
    if not isinstance(content["use_budget"], bool):
        bad.append("use_budget")
    if bad:
        return None, f"kein gültiger Wert (Zahl bzw. true/false erwartet): {', '.join(bad)}"
    return content, ""


def _mismatches(content: dict, spec, rule: dict) -> list[str]:
    reasons = []
    if content["budget"] != spec.budget:
        reasons.append(f"budget {content['budget']} statt {spec.budget:g}")
    if content["episode_len"] != spec.episode_len:
        reasons.append(f"episode_len {content['episode_len']} statt {spec.episode_len}")
    if content["use_budget"] != (spec.system == CHRL):
        reasons.append(f"use_budget {content['use_budget']} passt nicht zu {spec.system}")
    if content["n_episodes"] != rule["n_episodes"]:
        reasons.append(f"n_episodes {content['n_episodes']} statt {rule['n_episodes']}")
    if content["seed_base"] != rule["seed_base"]:
        reasons.append(f"seed_base {content['seed_base']} statt {rule['seed_base']}")
    if rule["steps"] is not None and content["model_total_steps"] < rule["steps"]:
        reasons.append(f"model_total_steps {content['model_total_steps']} unter {rule['steps']}")
    return reasons


def load_sweep(runs_dir: Path, matrix: dict, rule: dict) -> pd.DataFrame:
    """Eine Zeile je Lauf der Matrix. Status: `ok`, `missing` (Ordner oder Datei fehlt), `corrupt` (unlesbar oder unvollständig
    oder keine endliche Zahl) oder `mismatch` (gültig, passt aber nicht zu Matrixzeile oder Regel). Kennzahlen nur bei `ok`."""
    runs_dir = Path(runs_dir)
    rows = []
    for spec in expand_matrix(matrix):
        content, reason = _read_summary(runs_dir / spec.run_id / SUMMARY_FILE)
        if content is None:
            status = "missing" if reason.startswith("fehlt") else "corrupt"
        elif reasons := _mismatches(content, spec, rule):
            status, reason, content = "mismatch", "; ".join(reasons), None
        else:
            status = "ok"
        metrics = {column: float(content[key]) if content else math.nan for column, key in _METRIC_KEYS.items()}
        rows.append({"run_id": spec.run_id, "system": spec.system, "budget": spec.budget,
                     "episode_len": spec.episode_len, "seed": spec.seed, "status": status, "reason": reason, **metrics})
    return pd.DataFrame(rows, columns=RUN_COLUMNS)


def cell_table(df: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Je (System, Budget, Episodenlänge) und Metrik: Mittel über die gültigen Seeds mit Bootstrap-Intervall.

    `n_seeds` zählt die Läufe mit Status `ok`, `n_expected` alle Läufe der Zelle, `incomplete` ist `n_seeds < min_seeds`.
    Mit weniger als 2 gültigen Seeds ist das Intervall NaN, ohne gültigen Seed auch das Mittel.
    """
    rows = []
    for (system, budget, episode_len), group in df.groupby(["system", "budget", "episode_len"], sort=False):
        valid = group[group["status"] == "ok"]
        for metric in rule["metrics"]:
            values = valid[metric].to_numpy(dtype=float)
            ci_low = ci_high = math.nan
            if len(values) >= 2:
                ci_low, ci_high = bootstrap_ci(values, rule["n_boot"], rule["alpha"], rule["bootstrap_seed"])
            rows.append({"system": system, "budget": budget, "episode_len": episode_len, "metric": metric,
                         "mean": float(values.mean()) if len(values) else math.nan, "ci_low": ci_low, "ci_high": ci_high,
                         "n_seeds": len(values), "n_expected": len(group), "incomplete": len(values) < rule["min_seeds"]})
    return pd.DataFrame(rows, columns=CELL_COLUMNS)


def effect_sizes(diffs: np.ndarray) -> tuple[float, float]:
    """(d_z, Hedges g) der Differenzen: d_z = Mittel / Streuung (ddof 1), g = d_z * J mit J = 1 - 3 / (4 (n - 1) - 1).

    Weniger als 2 Paare: NaN. Haben alle Differenzen denselben Wert, ist die Streuung 0: d_z = 0 bei Differenz 0,
    sonst NaN (keine unendliche Effektgröße).
    """
    n = len(diffs)
    if n < 2:
        return math.nan, math.nan
    if np.ptp(diffs) == 0:  # exakt gleiche Werte; ein Vergleich der Streuung mit 0 wäre durch Rundung unsicher
        return (0.0, 0.0) if diffs[0] == 0 else (math.nan, math.nan)
    d_z = float(diffs.mean() / diffs.std(ddof=1))
    return d_z, d_z * (1 - 3 / (4 * (n - 1) - 1))


def paired_difference(df: pd.DataFrame, metric: str, rule: dict) -> pd.DataFrame:
    """Je Zelle die Differenz CHRL minus Baseline je Seed, nur über Seeds, die in beiden Systemen `ok` sind.

    Liefert Mittel der Differenzen mit Bootstrap-Intervall über die Differenzen, `d_z` und Hedges g sowie `n_pairs`;
    `incomplete` ist `n_pairs < min_seeds`.
    """
    rows = []
    for (budget, episode_len), group in df.groupby(["budget", "episode_len"], sort=False):
        valid = group[group["status"] == "ok"]
        by_system = {system: valid[valid["system"] == system].set_index("seed")[metric] for system in (BASELINE, CHRL)}
        seeds = sorted(set(by_system[BASELINE].index) & set(by_system[CHRL].index))
        diffs = np.array([by_system[CHRL][seed] - by_system[BASELINE][seed] for seed in seeds], dtype=float)
        ci_low = ci_high = math.nan
        if len(diffs) >= 2:
            ci_low, ci_high = bootstrap_ci(diffs, rule["n_boot"], rule["alpha"], rule["bootstrap_seed"])
        d_z, hedges_g = effect_sizes(diffs)
        rows.append({"budget": budget, "episode_len": episode_len, "metric": metric,
                     "mean_diff": float(diffs.mean()) if len(diffs) else math.nan, "ci_low": ci_low, "ci_high": ci_high,
                     "d_z": d_z, "hedges_g": hedges_g, "n_pairs": len(diffs), "incomplete": len(diffs) < rule["min_seeds"]})
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)
