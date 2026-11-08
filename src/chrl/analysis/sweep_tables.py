"""Ergebnistabellen für RQ1 und RQ2 aus den `eval_summary.json` der Sweep-Läufe.

`load_sweep` liest je erwartetem Lauf die Bewertung und prüft sie gegen Matrix und Regel (configs/sweep_analysis.yaml),
`cell_table` mittelt je Zelle und System über die Seeds (Bootstrap- und t-Intervall), `paired_difference` bildet je Zelle
die Differenz CHRL minus Baseline je Seed mit Effektgröße und Effekturteil, `scaling_difference` für RQ2 die Differenz dieser
Differenzen zwischen zwei Zellen (Skalierungstest, seed-gepaart). Nur Läufe mit Status `ok` zählen; fehlen Seeds, wird das
ausgewiesen (`n_seeds`, `incomplete`) und nie stillschweigend über weniger Seeds gemittelt.

Das Effekturteil stützt sich auf das Intervall, das die Regel in `effect_interval` nennt (`t` oder `bootstrap`). Das
Perzentil-Bootstrap-Intervall eines Mittels deckt bei 5 Seeds den wahren Wert nur in etwa 82 % der Fälle (gemessen), das
t-Intervall in etwa 93 %; beide Intervalle stehen in den Tabellen.

Das Folgeexperiment mit dem Überschreitungssignal (configs/overshoot_analysis.yaml) nutzt dieselben Werkzeuge. Steht
`overshoot` in `metrics` der Regel, kommt die Kennzahl aus `eval_episodes.csv` (`chrl.analysis.overshoot`) als weitere
Spalte in die Tabellen. Ein Block `constraint` der Regel ergänzt `cell_table` um `constraint_met` und setzt die Deutung der
primären Kennzahl auf `nicht vergleichbar`, wenn ein beteiligtes System die Bedingung verfehlt. Ohne beides sind alle Tabellen
Spalte für Spalte die des Hauptsweeps.

Mit Block `constraint` prüft `load_sweep` zusätzlich je Lauf `hiro_config.json`: `cost_signal` muss `overshoot` und
`overshoot_limit_frac` gleich `limit_frac` der Regel sein (sonst `mismatch`; fehlt oder ist die Datei unbrauchbar, `corrupt`).
Ohne Block wird die Datei nicht gelesen.

Der Exit-Code des Skripts bedeutet wie im Hauptsweep nur die Vollständigkeit der Zellen. Eine verfehlte Gültigkeitsbedingung
ändert ihn nicht; sie steht in `constraint_met` und `comparable` (und in der Deutung `nicht vergleichbar`).
"""
import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from chrl.analysis.metrics import bootstrap_ci
from chrl.analysis.overshoot import episode_overshoot
from chrl.launch.matrix import expand_matrix

SUMMARY_FILE = "eval_summary.json"  # wie in chrl.eval.run (dort nicht importiert: das lädt torch)
# Tabellen der Bewertung: Präfix der Schlüssel in eval_summary.json -> Dateiname (wie in chrl.eval.run)
_TABLES = (("episodes", "eval_episodes.csv"), ("decisions", "eval_decisions.csv"))
BASELINE, CHRL = "hiro_baseline", "chrl"
# Spalte der Tabelle -> Schlüssel in eval_summary.json
_METRIC_KEYS = {"ret": "mean_return", "cost": "mean_cost", "satisfaction_rate": "satisfaction_rate"}
_REQUIRED_KEYS = ("mean_return", "mean_cost", "satisfaction_rate", "n_episodes", "seed_base", "k", "goal_scale",
                  "use_budget", "model_total_steps", "model_sha256", "episode_len", "budget", "env_id",
                  "eval_version", "config_hash", "hiro_config_hash", "git_commit", "git_dirty", "algo", "episodes_rows",
                  "decisions_rows", "episodes_sha256", "decisions_sha256")
_NUMERIC_KEYS = ("mean_return", "mean_cost", "satisfaction_rate", "n_episodes", "seed_base", "model_total_steps",
                 "episode_len", "budget", "k", "goal_scale", "eval_version", "episodes_rows", "decisions_rows")
_TEXT_KEYS = ("model_sha256", "env_id", "config_hash", "hiro_config_hash", "algo", "episodes_sha256", "decisions_sha256")
_BOOL_KEYS = ("use_budget",)
# Nur festgehalten, nicht geprüft: null heißt, git war beim Training nicht abfragbar (chrl.runinfo), das ist zulässig.
_OPTIONAL_KEYS = {"git_commit": str, "git_dirty": bool}
# Angaben, die nur geprüft werden, wenn die Regel einen Wert nennt (null: nur Einheitlichkeit über die Matrix)
_RULE_PINNED_KEYS = ("k", "goal_scale", "env_id")
# Müssen unter den sonst gültigen Läufen über die ganze Matrix gleich sein; git_commit und git_dirty werden nur
# festgehalten, nicht geprüft.
UNIFORM_KEYS = ("config_hash", "hiro_config_hash", "k", "goal_scale", "env_id", "model_total_steps")
RUN_COLUMNS = ["run_id", "system", "budget", "episode_len", "seed", "status", "reason", "ret", "cost", "satisfaction_rate"]
CELL_COLUMNS = ["system", "budget", "episode_len", "metric", "mean", "ci_low", "ci_high", "ci_t_low", "ci_t_high",
                "n_seeds", "n_expected", "incomplete"]
PAIRED_COLUMNS = ["budget", "episode_len", "metric", "mean_paired_baseline", "mean_paired_chrl", "mean_diff", "ci_low",
                  "ci_high", "ci_t_low", "ci_t_high", "d_z", "hedges_g", "n_pairs", "incomplete", "effect", "direction"]
SCALING_COLUMNS = ["pair", "metric", "budget_a", "episode_len_a", "budget_b", "episode_len_b", "mean_diff_a", "mean_diff_b",
                   "mean_dod", "ci_low", "ci_high", "ci_t_low", "ci_t_high", "d_z", "hedges_g", "n_pairs", "incomplete",
                   "effect", "direction"]
EFFECT_INTERVALS = ("t", "bootstrap")  # erlaubte Werte von effect_interval in der Regel
BETTER_DIRECTIONS = ("higher", "lower")  # erlaubte Werte von better in der Regel
READING_KINDS = ("paired", "scaling")
ROLE_PRIMARY, ROLE_COMPANION, ROLE_DESCRIPTIVE = "primär", "Begleiter", "beschreibend"
OVERSHOOT = "overshoot"  # zusätzliche Kennzahl aus eval_episodes.csv, nur wenn die Regel sie in metrics nennt
CONSTRAINT_MET = "constraint_met"  # Spalte von cell_table, nur mit Block `constraint` in der Regel
NOT_COMPARABLE = "nicht vergleichbar"  # Deutung der primären Kennzahl, wenn ein beteiligtes System die Bedingung verfehlt
COMPARABLE = "comparable"  # Spalte von paired/scaling, nur mit Block `constraint`: False = Bedingung verfehlt (Tor)
# Letzte Spalten von sweep_paired.csv und sweep_scaling.csv (`add_completeness`): Paare laut Matrix und ob alle gültig sind
N_EXPECTED_PAIRS, COMPLETE = "n_expected_pairs", "complete"


def run_columns(rule: dict) -> list[str]:
    """Spalten der Lauftabelle: `RUN_COLUMNS`, dazu `overshoot`, wenn die Regel die Kennzahl in `metrics` nennt."""
    return RUN_COLUMNS + [OVERSHOOT] if OVERSHOOT in rule.get("metrics", ()) else list(RUN_COLUMNS)


def cell_columns(rule: dict) -> list[str]:
    """Spalten von `cell_table`: `CELL_COLUMNS`, dazu `constraint_met`, wenn die Regel einen Block `constraint` hat."""
    return CELL_COLUMNS + [CONSTRAINT_MET] if "constraint" in rule else list(CELL_COLUMNS)


def _signal_problems(run_dir: Path, limit_frac: float) -> tuple[str, list[str]]:
    """(Status, Gründe) der Prüfung, dass der Lauf mit dem Überschreitungssignal und dem festgelegten f trainiert wurde.

    Nur mit Block `constraint`. `hiro_config.json` fehlt, ist unlesbar oder kein Objekt: `corrupt`. `cost_signal` ist nicht
    `overshoot` (ein fehlender Schlüssel heißt Standardmodus, `HiroConfig.to_dict` lässt Standardwerte weg) oder
    `overshoot_limit_frac` weicht von `limit_frac` ab (`math.isclose`, rel_tol 1e-9): `mismatch`. Sonst `("ok", [])`.
    """
    path = run_dir / "hiro_config.json"
    if not path.is_file():
        return "corrupt", [f"hiro_config.json fehlt: {path}"]
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return "corrupt", [f"hiro_config.json nicht lesbar: {type(error).__name__}: {error}"]
    if not isinstance(config, dict):
        return "corrupt", ["hiro_config.json ist kein JSON-Objekt"]
    reasons = []
    signal = config.get("cost_signal", "expected")
    if signal != "overshoot":
        reasons.append(f"cost_signal {signal!r} statt 'overshoot' (Lauf ohne --hiro-set cost_signal=overshoot gestartet?)")
    found = config.get("overshoot_limit_frac")
    if not _is_finite_number(found) or not math.isclose(found, limit_frac, rel_tol=1e-9):
        reasons.append(f"overshoot_limit_frac {found!r} statt {limit_frac!r} (dem f der Regel)")
    return "mismatch", reasons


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
    bad += [key for key in _TEXT_KEYS if not isinstance(content[key], str)]
    bad += [key for key in _BOOL_KEYS if not isinstance(content[key], bool)]
    bad += [key for key, kind in _OPTIONAL_KEYS.items() if content[key] is not None and type(content[key]) is not kind]
    if bad:
        return None, f"kein gültiger Wert (Zahl, Text bzw. true/false erwartet): {', '.join(bad)}"
    return content, ""


def _table_problems(run_dir: Path, content: dict) -> list[str]:
    """Gründe, warum die Tabellen nicht die sind, die zur Zusammenfassung geschrieben wurden (leer: sie sind es)."""
    reasons = []
    for prefix, name in _TABLES:
        path = run_dir / name
        if not path.is_file():
            reasons.append(f"{name} fehlt")
            continue
        try:
            rows, sha = csv_fingerprint(path.read_bytes())
        except OSError as error:
            reasons.append(f"{name} nicht lesbar: {type(error).__name__}: {error}")
            continue
        if rows != content[f"{prefix}_rows"]:
            reasons.append(f"{name} hat {rows} Datenzeilen, eval_summary.json nennt {content[f'{prefix}_rows']}")
        elif sha != content[f"{prefix}_sha256"]:
            reasons.append(f"{name}: SHA-256 weicht von eval_summary.json ab (Datei verändert)")
    return reasons


def _stale_reasons(run_dir: Path, content: dict) -> list[str]:
    """Gründe, warum die Bewertung nicht zum jetzigen Trainingsstand gehört (leer: sie gehört dazu).

    Jedes `model.pt` wird dabei genau einmal gelesen.
    """
    reasons = []
    model = run_dir / "model.pt"
    if not model.is_file():
        reasons.append("model.pt fehlt (Lauf neu gestartet oder nicht fertig)")
    else:
        try:
            if hashlib.sha256(model.read_bytes()).hexdigest() != content["model_sha256"]:
                reasons.append("model.pt hat einen anderen SHA-256 als das bewertete Modell (neu trainiert?)")
        except OSError as error:
            reasons.append(f"model.pt nicht lesbar: {type(error).__name__}: {error}")
    train_path = run_dir / "summary.json"
    if not train_path.is_file():
        reasons.append("summary.json des Trainings fehlt (Lauf neu gestartet oder nicht fertig)")
        return reasons
    try:
        train = json.loads(train_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        reasons.append(f"summary.json des Trainings nicht lesbar: {type(error).__name__}: {error}")
        return reasons
    if not isinstance(train, dict) or "total_steps" not in train:
        reasons.append("summary.json des Trainings nennt total_steps nicht")
    elif train["total_steps"] != content["model_total_steps"]:
        reasons.append(f"total_steps {train['total_steps']} in summary.json, die Bewertung nennt model_total_steps "
                       f"{content['model_total_steps']}")
    return reasons


def _same(value, wanted) -> bool:
    """Gleich; Zahlen bis auf Rundung (goal_scale = 0,03 * k ist nicht exakt 0,75)."""
    if _is_finite_number(value) and _is_finite_number(wanted):
        return math.isclose(value, wanted, rel_tol=1e-9)
    return value == wanted


def _identity_problems(run_dir: Path, spec) -> list[str]:
    """Gründe, warum der Lauf im Ordner nicht der Lauf der Matrixzeile ist: `seed` und `algo` der `summary.json` des
    Trainings (scripts/train_hiro.py schreibt beide) müssen Seed und System der Zeile sein. Fängt kopierte oder umbenannte
    Ordner ab, deren Bewertung zum Modell passt. Die Datei ist hier schon lesbar (`_stale_reasons` lief vorher)."""
    path = run_dir / "summary.json"
    try:
        train = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"summary.json des Trainings nicht lesbar: {type(error).__name__}: {error}"]
    reasons = []
    for key, wanted in (("seed", spec.seed), ("algo", spec.system)):
        if not isinstance(train, dict) or key not in train:
            reasons.append(f"summary.json des Trainings nennt {key} nicht")
        elif type(train[key]) is not type(wanted) or train[key] != wanted:
            reasons.append(f"{key} {train[key]!r} in summary.json des Trainings statt {wanted!r} (Ordner eines anderen Laufs?)")
    return reasons


def _duplicate_models(entries: list[tuple[int, dict]], rows: list[dict]) -> dict[int, str]:
    """Zeile -> Grund für die `ok`-Läufe, deren `model_sha256` auch ein anderer `ok`-Lauf hat (dasselbe Modell unter zwei
    run_ids, z. B. eine Kopie). Welcher der echte Lauf ist, lässt sich nicht entscheiden: alle Beteiligten werden `mismatch`."""
    by_sha: dict[str, list[int]] = {}
    for index, content in entries:
        by_sha.setdefault(content["model_sha256"], []).append(index)
    reasons = {}
    for indices in by_sha.values():
        if len(indices) > 1:
            for index in indices:
                others = ", ".join(rows[i]["run_id"] for i in indices if i != index)
                reasons[index] = f"model.pt identisch mit {others} (dasselbe Modell in mehreren Laufordnern, Kopie?)"
    return reasons


def _mismatches(content: dict, spec, rule: dict) -> list[str]:
    reasons = []
    if content["algo"] != spec.system:
        reasons.append(f"algo {content['algo']} in eval_summary.json statt {spec.system}")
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
    if rule["steps"] is not None and content["model_total_steps"] != rule["steps"]:
        reasons.append(f"model_total_steps {content['model_total_steps']} statt {rule['steps']}")
    if content["eval_version"] != rule["eval_version"]:
        reasons.append(f"eval_version {content['eval_version']} statt {rule['eval_version']}")
    for key in _RULE_PINNED_KEYS:
        if rule[key] is not None and not _same(content[key], rule[key]):
            reasons.append(f"{key} {content[key]} statt {rule[key]}")
    return reasons


def _uniformity_problems(contents: list[dict]) -> list[str]:
    """Schlüssel aus `UNIFORM_KEYS`, die über die Läufe mehr als einen Wert haben, mit den Werten und ihrer Häufigkeit."""
    problems = []
    for key in UNIFORM_KEYS:
        counts: dict = {}
        for content in contents:
            counts[content[key]] = counts.get(content[key], 0) + 1
        if len(counts) > 1:
            values = ", ".join(f"{value} ({n} Läufe)" for value, n in sorted(counts.items(), key=lambda item: str(item[0])))
            problems.append(f"{key} nicht einheitlich über die Matrix: {values}")
    return problems


def load_sweep(runs_dir: Path, matrix: dict, rule: dict) -> pd.DataFrame:
    """Eine Zeile je Lauf der Matrix mit Status und Grund; Kennzahlen nur bei `ok`.

    Status, in dieser Reihenfolge geprüft:
    - `missing`: Ordner oder `eval_summary.json` fehlt,
    - `corrupt`: `eval_summary.json` unlesbar, unvollständig oder mit ungültigem Wert, oder eine der beiden Tabellen fehlt
      bzw. hat eine andere Zeilenzahl oder einen anderen SHA-256 als in `eval_summary.json`,
    - `stale`: die Bewertung gehört nicht zum jetzigen Trainingsstand (`model.pt` oder `summary.json` fehlt, anderer
      SHA-256 von `model.pt`, `total_steps` der `summary.json` ungleich `model_total_steps`),
    - `mismatch`: passt nicht zu Matrixzeile oder Regel (`algo` der Bewertung, `seed` und `algo` der `summary.json` des
      Trainings gleich Seed und System der Zeile, `n_episodes`, `seed_base`, `eval_version`, `steps` und `k`, `goal_scale`,
      `env_id`, wenn die Regel sie nennt),
    - `ok`: sonst (mit Block `constraint` der Regel zuvor noch `hiro_config.json`: `cost_signal` `overshoot` und
      `overshoot_limit_frac` gleich `limit_frac`, sonst `mismatch`, fehlende oder unbrauchbare Datei `corrupt`). Nennt die Regel `overshoot` in `metrics`, wird die Kennzahl für jeden sonst gültigen Lauf aus der
      (geprüften) `eval_episodes.csv` berechnet; ist das nicht möglich (z. B. Spalte `cost` fehlt), ist der Lauf `corrupt`.
      Haben danach zwei oder mehr `ok`-Läufe denselben `model_sha256` (dasselbe Modell unter mehreren run_ids), werden
      alle Beteiligten `mismatch` mit Verweis auf die anderen.
      Zuletzt müssen die `ok`-Läufe in `UNIFORM_KEYS` übereinstimmen; hat ein Schlüssel mehrere Werte, werden
      alle `ok`-Läufe `mismatch` (streng mit Absicht: welcher Lauf der falsche ist, lässt sich nicht entscheiden).
    """
    runs_dir = Path(runs_dir)
    columns = run_columns(rule)
    settings = constraint_settings(rule)  # None ohne Block: dann wird hiro_config.json nicht gelesen
    rows, ok_entries = [], []
    for spec in expand_matrix(matrix):
        run_dir = runs_dir / spec.run_id
        content, reason = _read_summary(run_dir / SUMMARY_FILE)
        status = "ok"
        if content is None:
            status = "missing" if reason.startswith("fehlt") else "corrupt"
        else:
            for name, check in (("corrupt", lambda: _table_problems(run_dir, content)),
                                ("stale", lambda: _stale_reasons(run_dir, content)),
                                ("mismatch", lambda: _mismatches(content, spec, rule) + _identity_problems(run_dir, spec))):
                if reasons := check():
                    status, reason = name, "; ".join(reasons)
                    break
            if status == "ok" and settings is not None:
                name, reasons = _signal_problems(run_dir, settings["limit_frac"])
                if reasons:
                    status, reason = name, "; ".join(reasons)
        extra = {}
        if status == "ok" and OVERSHOOT in columns:
            # Die Tabelle ist hier schon gegen Zeilenzahl und SHA-256 der eval_summary.json geprüft (`_table_problems`).
            try:
                extra[OVERSHOOT] = episode_overshoot(run_dir / "eval_episodes.csv", spec.budget)
            except (OSError, ValueError) as error:
                status, reason = "corrupt", f"{OVERSHOOT} nicht berechenbar: {type(error).__name__}: {error}"
        if status == "ok":
            ok_entries.append((len(rows), content))
        metrics = {column: float(content[key]) if status == "ok" else math.nan for column, key in _METRIC_KEYS.items()}
        if OVERSHOOT in columns:
            metrics[OVERSHOOT] = extra.get(OVERSHOOT, math.nan)
        rows.append({"run_id": spec.run_id, "system": spec.system, "budget": spec.budget,
                     "episode_len": spec.episode_len, "seed": spec.seed, "status": status, "reason": reason, **metrics})
    duplicates = _duplicate_models(ok_entries, rows)
    for index, reason in duplicates.items():
        rows[index].update(status="mismatch", reason=reason,
                           **{column: math.nan for column in columns if column in _METRIC_KEYS or column == OVERSHOOT})
    ok_contents = [content for index, content in ok_entries if index not in duplicates]
    df = pd.DataFrame(rows, columns=columns)
    if problems := _uniformity_problems(ok_contents):
        ok = df["status"] == "ok"
        df.loc[ok, "status"] = "mismatch"
        df.loc[ok, "reason"] = "; ".join(problems)
        df.loc[ok, [column for column in columns if column in _METRIC_KEYS or column == OVERSHOOT]] = math.nan
    return df


def t_interval(values: Sequence[float], alpha: float) -> tuple[float, float]:
    """Student-t-Intervall (1 - alpha) des Mittels: Mittel ± t(1 - alpha/2; n - 1) * s / sqrt(n), s mit ddof 1.

    Weniger als 2 Werte: NaN.
    """
    array = np.asarray(values, dtype=float)
    n = len(array)
    if n < 2:
        return math.nan, math.nan
    mean = float(array.mean())
    half = float(student_t.ppf(1 - alpha / 2, n - 1) * array.std(ddof=1) / math.sqrt(n))
    return mean - half, mean + half


def effect_interval(rule: dict) -> str:
    """Das Intervall, auf das sich das Effekturteil stützt (`rule["effect_interval"]`); jeder andere Wert ist ein Fehler."""
    choice = rule.get("effect_interval")
    if choice not in EFFECT_INTERVALS:
        raise ValueError(f"effect_interval muss t oder bootstrap sein: {choice!r}")
    return choice


def effect_of(bootstrap: tuple[float, float], t: tuple[float, float], rule: dict, incomplete: bool) -> bool:
    """Effekt heißt: das Intervall nach `effect_interval` der Regel schließt die Null aus (NaN: kein Effekt). Eine
    unvollständige Zelle (weniger Paare als `min_seeds`) hat nie einen Effekt; ihre Zahlen bleiben trotzdem stehen."""
    low, high = {"bootstrap": bootstrap, "t": t}[effect_interval(rule)]
    return bool(not incomplete and math.isfinite(low) and math.isfinite(high) and (low > 0 or high < 0))


def _mean_or_nan(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else math.nan


CONSTRAINT_KEYS = ("metric", "limit_frac", "tolerance")


def constraint_settings(rule: dict) -> dict | None:
    """Der geprüfte Block `constraint` der Regel (`metric`, `limit_frac`, `tolerance`) oder `None`, wenn die Regel keinen hat.

    Die Bedingung lautet: Mittel von `metric` über die gültigen Seeds eines Systems in einer Zelle höchstens
    `tolerance * limit_frac * budget`. Fehler (`ValueError`): kein Block der Form Zuordnung, unbekannter Schlüssel, `metric`
    steht nicht in `metrics` oder hat in `better` nicht die Richtung `lower`, `limit_frac` fehlt oder ist `null` (der Pilot muss zuerst ausgewertet werden, es gibt keinen
    stillen Ersatzwert), `limit_frac` oder `tolerance` keine endliche Zahl größer 0.
    """
    if "constraint" not in rule:
        return None
    block = rule["constraint"]
    if not isinstance(block, dict):
        raise ValueError(f"constraint muss eine Zuordnung {', '.join(CONSTRAINT_KEYS)} sein: {block!r}")
    if unknown := sorted(set(block) - set(CONSTRAINT_KEYS)):
        raise ValueError(f"constraint: unbekannte Schlüssel {unknown}, erlaubt sind {list(CONSTRAINT_KEYS)}")
    metric = block.get("metric")
    if metric not in rule["metrics"]:
        raise ValueError(f"constraint: metric {metric!r} steht nicht in metrics {rule['metrics']}")
    if rule.get("better", {}).get(metric) != "lower":
        raise ValueError(f"constraint: metric {metric!r} muss in better die Richtung lower haben (kleiner ist besser), "
                         f"gefunden {rule.get('better', {}).get(metric)!r}")
    if block.get("limit_frac") is None:
        raise ValueError("constraint: limit_frac fehlt, der Pilot muss zuerst ausgewertet werden "
                         "(configs/overshoot_pilot_rule.yaml), dann wird der Wert in einem eigenen Commit eingetragen")
    for key in ("limit_frac", "tolerance"):
        value = block.get(key)
        if not _is_finite_number(value) or value <= 0:
            raise ValueError(f"constraint: {key} muss eine endliche Zahl größer 0 sein: {value!r}")
    return {"metric": metric, "limit_frac": block["limit_frac"], "tolerance": block["tolerance"]}


def _constraint_met(valid: pd.DataFrame, budget: float, settings: dict) -> bool:
    """Mittel der Kennzahl über die gültigen Seeds höchstens `tolerance * limit_frac * budget` (Gleichheit zählt, bis auf
    Rundung); ohne gültigen Seed nie."""
    values = valid[settings["metric"]].to_numpy(dtype=float)
    if len(values) == 0:
        return False
    limit = settings["tolerance"] * settings["limit_frac"] * budget
    mean = float(values.mean())
    return bool(mean <= limit or math.isclose(mean, limit, rel_tol=1e-9))


def cell_table(df: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Je (System, Budget, Episodenlänge) und Metrik: Mittel über die gültigen Seeds mit Bootstrap- und t-Intervall.

    `n_seeds` zählt die Läufe mit Status `ok`, `n_expected` alle Läufe der Zelle, `incomplete` ist `n_seeds < min_seeds`.
    Mit weniger als 2 gültigen Seeds sind die Intervalle NaN, ohne gültigen Seed auch das Mittel. Hat die Regel einen Block
    `constraint`, kommt die Spalte `constraint_met` hinzu (je System und Zelle, in jeder Metrikzeile wiederholt; siehe
    `constraint_settings`).
    """
    settings = constraint_settings(rule)
    rows = []
    for (system, budget, episode_len), group in df.groupby(["system", "budget", "episode_len"], sort=False):
        valid = group[group["status"] == "ok"]
        met = {} if settings is None else {CONSTRAINT_MET: _constraint_met(valid, float(budget), settings)}
        for metric in rule["metrics"]:
            values = valid[metric].to_numpy(dtype=float)
            ci_low = ci_high = math.nan
            if len(values) >= 2:
                ci_low, ci_high = bootstrap_ci(values, rule["n_boot"], rule["alpha"], rule["bootstrap_seed"])
            ci_t_low, ci_t_high = t_interval(values, rule["alpha"])
            rows.append({"system": system, "budget": budget, "episode_len": episode_len, "metric": metric,
                         "mean": _mean_or_nan(values), "ci_low": ci_low, "ci_high": ci_high, "ci_t_low": ci_t_low,
                         "ci_t_high": ci_t_high, "n_seeds": len(values), "n_expected": len(group),
                         "incomplete": len(values) < rule["min_seeds"], **met})
    return pd.DataFrame(rows, columns=cell_columns(rule))


def effect_sizes(diffs: np.ndarray) -> tuple[float, float]:
    """(d_z, Hedges g) der Differenzen: d_z = Mittel / Streuung (ddof 1), g = d_z * J mit J = 1 - 3 / (4 (n - 1) - 1).

    Weniger als 2 Paare: beide NaN. Hedges g braucht mindestens 3 Paare (bei 2 Paaren ist J = 0 und g sähe wie "kein
    Effekt" aus), sonst NaN. Haben alle Differenzen denselben Wert, ist die Streuung 0: d_z = 0 bei Differenz 0, sonst NaN
    (keine unendliche Effektgröße).
    """
    n = len(diffs)
    if n < 2:
        return math.nan, math.nan
    if np.ptp(diffs) == 0:  # exakt gleiche Werte; ein Vergleich der Streuung mit 0 wäre durch Rundung unsicher
        d_z = 0.0 if diffs[0] == 0 else math.nan
    else:
        d_z = float(diffs.mean() / diffs.std(ddof=1))
    return d_z, (d_z * (1 - 3 / (4 * (n - 1) - 1)) if n >= 3 else math.nan)


def paired_difference(df: pd.DataFrame, metric: str, rule: dict) -> pd.DataFrame:
    """Je Zelle die Differenz CHRL minus Baseline je Seed, nur über Seeds, die in beiden Systemen `ok` sind.

    Liefert die Mittel beider Systeme über genau diese Seeds (`mean_paired_baseline`, `mean_paired_chrl`; ihre Differenz ist
    `mean_diff`, die Mittel von `cell_table` nutzen dagegen alle gültigen Seeds eines Systems), das Mittel der Differenzen
    mit Bootstrap- und t-Intervall, `d_z` und Hedges g sowie `n_pairs`; `incomplete` ist `n_pairs < min_seeds`. `effect`
    folgt `effect_of` (Intervall nach `effect_interval`, nie bei `incomplete`), `direction` ist das Vorzeichen von
    `mean_diff` (0 ohne Paare).
    """
    effect_interval(rule)  # falscher Wert der Regel: Fehler auch dann, wenn keine Zelle Paare hat
    rows = []
    for (budget, episode_len), group in df.groupby(["budget", "episode_len"], sort=False):
        valid = group[group["status"] == "ok"]
        by_system = {system: valid[valid["system"] == system].set_index("seed")[metric] for system in (BASELINE, CHRL)}
        seeds = sorted(set(by_system[BASELINE].index) & set(by_system[CHRL].index))
        paired = {system: np.array([by_system[system][seed] for seed in seeds], dtype=float) for system in (BASELINE, CHRL)}
        diffs = paired[CHRL] - paired[BASELINE]
        rows.append({"budget": budget, "episode_len": episode_len, "metric": metric,
                     "mean_paired_baseline": _mean_or_nan(paired[BASELINE]), "mean_paired_chrl": _mean_or_nan(paired[CHRL]),
                     "mean_diff": _mean_or_nan(diffs), **_difference_statistics(diffs, rule)})
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def _difference_statistics(diffs: np.ndarray, rule: dict) -> dict:
    """Spalten einer Differenzenreihe (`paired_difference`, `scaling_difference`): Bootstrap- und t-Intervall des Mittels,
    d_z, Hedges g, Zahl der Paare, `incomplete`, `effect` (nach `effect_of`) und `direction` (Vorzeichen des Mittels, 0 ohne)."""
    ci_low = ci_high = math.nan
    if len(diffs) >= 2:
        ci_low, ci_high = bootstrap_ci(diffs, rule["n_boot"], rule["alpha"], rule["bootstrap_seed"])
    ci_t_low, ci_t_high = t_interval(diffs, rule["alpha"])
    d_z, hedges_g = effect_sizes(diffs)
    mean = _mean_or_nan(diffs)
    incomplete = len(diffs) < rule["min_seeds"]
    return {"ci_low": ci_low, "ci_high": ci_high, "ci_t_low": ci_t_low, "ci_t_high": ci_t_high, "d_z": d_z,
            "hedges_g": hedges_g, "n_pairs": len(diffs), "incomplete": incomplete,
            "effect": effect_of((ci_low, ci_high), (ci_t_low, ci_t_high), rule, incomplete),
            "direction": 0 if math.isnan(mean) else int(np.sign(mean))}


def scaling_difference(df: pd.DataFrame, metric: str, rule: dict) -> pd.DataFrame:
    """RQ2: je Paar in `rule["scaling_pairs"]` die Differenz der Differenzen, seed-gepaart.

    Pro Seed ist `diff_a` = CHRL minus Baseline in Zelle a, `diff_b` dasselbe in Zelle b und `dod = diff_b - diff_a`
    (Zelle b minus Zelle a). Es zählen nur Seeds, die in allen vier Läufen (beide Systeme, beide Zellen) `ok` sind;
    `mean_diff_a`, `mean_diff_b` und `mean_dod` mitteln über genau diese Seeds. Intervalle, Effektgrößen, `incomplete`, `effect`
    und `direction` wie in `paired_difference`, bezogen auf `dod`. Eine Zelle ohne Zeilen oder ohne gemeinsame Seeds gibt
    `n_pairs` 0 mit NaN, `incomplete` und ohne Effekt (kein Fehler).
    """
    effect_interval(rule)  # falscher Wert der Regel: Fehler auch dann, wenn kein Paar gemeinsame Seeds hat
    valid = df[df["status"] == "ok"]

    def values(cell: dict) -> dict:  # System -> Kennzahl je Seed in dieser Zelle
        in_cell = valid[(valid["budget"] == float(cell["budget"])) & (valid["episode_len"] == int(cell["episode_len"]))]
        return {system: in_cell[in_cell["system"] == system].set_index("seed")[metric] for system in (BASELINE, CHRL)}

    rows = []
    for pair in rule["scaling_pairs"]:
        a, b = values(pair["a"]), values(pair["b"])
        seeds = sorted(set(a[BASELINE].index) & set(a[CHRL].index) & set(b[BASELINE].index) & set(b[CHRL].index))
        diff_a = np.array([a[CHRL][seed] - a[BASELINE][seed] for seed in seeds], dtype=float)
        diff_b = np.array([b[CHRL][seed] - b[BASELINE][seed] for seed in seeds], dtype=float)
        dod = diff_b - diff_a
        rows.append({"pair": pair["name"], "metric": metric, "budget_a": float(pair["a"]["budget"]),
                     "episode_len_a": int(pair["a"]["episode_len"]), "budget_b": float(pair["b"]["budget"]),
                     "episode_len_b": int(pair["b"]["episode_len"]), "mean_diff_a": _mean_or_nan(diff_a),
                     "mean_diff_b": _mean_or_nan(diff_b), "mean_dod": _mean_or_nan(dod),
                     **_difference_statistics(dod, rule)})
    return pd.DataFrame(rows, columns=SCALING_COLUMNS)


def _matrix_seeds(df: pd.DataFrame, system: str, budget: float, episode_len: int) -> set:
    """Seeds der Matrix (jeder Status) für ein System in einer Zelle; `df` ist die Tabelle von `load_sweep`."""
    in_cell = df[(df["system"] == system) & (df["budget"] == float(budget)) & (df["episode_len"] == int(episode_len))]
    return set(in_cell["seed"])


def add_completeness(table: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Kopie von `table` (von `paired_difference` oder `scaling_difference`, auch schon beschriftet) mit zwei Spalten am Ende.

    `n_expected_pairs` zählt die Paare, die die Matrix vorsieht: Seeds, die in beiden Systemen der Zelle (bei der Skalierung in
    allen vier Läufen der Zellen a und b) als Lauf der Matrix vorkommen, gleich welcher Status. `df` ist die Tabelle von
    `load_sweep`, die je Lauf der Matrix eine Zeile hat. `complete` ist `n_pairs == n_expected_pairs` (und nie bei 0 erwarteten
    Paaren). Anders als `incomplete` (weniger Paare als `min_seeds` der Regel) heißt `complete` False schon dann, wenn nur ein
    Seed fehlt; die Zahlen und das Urteil der Zeile ändern sich dadurch nicht.
    """
    expected = []
    for _, row in table.iterrows():
        if "pair" in table.columns:
            cells = [(row["budget_a"], row["episode_len_a"]), (row["budget_b"], row["episode_len_b"])]
        else:
            cells = [(row["budget"], row["episode_len"])]
        seeds = [_matrix_seeds(df, system, budget, episode_len) for budget, episode_len in cells for system in (BASELINE, CHRL)]
        expected.append(len(set.intersection(*seeds)))
    complete = [n > 0 and int(n_pairs) == n for n, n_pairs in zip(expected, table["n_pairs"])]
    return table.assign(**{N_EXPECTED_PAIRS: expected, COMPLETE: complete})


def reading(kind: str, mean_value: float, effect: bool, incomplete: bool, n_pairs: int, better: str, min_seeds: int) -> str:
    """Deutung einer Zeile von `sweep_paired.csv` (`kind` = `paired`) oder `sweep_scaling.csv` (`kind` = `scaling`) in Worten.

    `mean_value` ist das Mittel der Differenz (`mean_diff` bzw. `mean_dod`), `better` die Richtung, in der die Kennzahl für
    CHRL ein Vorteil ist (`higher` oder `lower`, `rule["better"]`). Der Vorteil ist die Differenz in diese Richtung gelesen:
    `mean_value` bei `higher`, `-mean_value` bei `lower`. Geprüft wird in dieser Reihenfolge: keine Paare, unvollständig,
    kein Effekt (oder Mittel NaN), dann das Vorzeichen des Vorteils. Bei `scaling` ist der Vorteil die Differenz der
    Differenzen (Zelle b minus Zelle a), die Deutung vergleicht also den CHRL-Vorteil der beiden Zellen.
    """
    if kind not in READING_KINDS:
        raise ValueError(f"kind muss paired oder scaling sein: {kind!r}")
    if better not in BETTER_DIRECTIONS:
        raise ValueError(f"better muss higher oder lower sein: {better!r}")
    if n_pairs == 0:
        return "keine Paare"
    if incomplete:
        return f"unvollständig ({n_pairs} Paare, verlangt {min_seeds}): keine Aussage"
    if not effect or math.isnan(mean_value):
        return "kein nachweisbarer Unterschied"
    advantage = mean_value if better == "higher" else -mean_value
    if kind == "paired":
        return "CHRL besser als Baseline" if advantage > 0 else "CHRL schlechter als Baseline"
    return ("CHRL-Vorteil in Zelle b größer als in Zelle a" if advantage > 0
            else "CHRL-Vorteil in Zelle b kleiner als in Zelle a")


def _role(metric: str, rule: dict, in_rq1_cell: bool = True) -> str:
    """`primär` für `primary_metric`, `Begleiter` für `safety_metrics`, jeweils nur in der Zelle von RQ1 bzw. in der
    Skalierung (`in_rq1_cell`); alles andere ist `beschreibend`."""
    if in_rq1_cell and metric == rule["primary_metric"]:
        return ROLE_PRIMARY
    if in_rq1_cell and metric in rule["safety_metrics"]:
        return ROLE_COMPANION
    return ROLE_DESCRIPTIVE


def paired_role(metric: str, budget: float, episode_len: int, rule: dict) -> str:
    """Rolle einer Zeile von `sweep_paired.csv`: die Rollen der Regel gelten nur in `rq1_cell`, jede andere Zelle ist
    beschreibend."""
    rq1 = rule["rq1_cell"]
    return _role(metric, rule, float(budget) == float(rq1["budget"]) and int(episode_len) == int(rq1["episode_len"]))


def scaling_is_primary(rule: dict) -> bool:
    """Ob die Skalierungszeile der `primary_metric` ein primäres Urteil ist (optionaler Schlüssel `scaling_primary` der
    Regel, Standard `True`). Mit `False` ist sie beschreibend, auch für Exit-Code und Konsole des Skripts; das Folgeexperiment
    mit dem Überschreitungssignal hat genau ein Urteil (den Return in `rq1_cell`). Ein Wert, der kein bool ist, ist ein Fehler."""
    value = rule.get("scaling_primary", True)
    if not isinstance(value, bool):
        raise ValueError(f"scaling_primary muss true oder false sein: {value!r}")
    return value


def scaling_role(metric: str, rule: dict) -> str:
    """Rolle einer Zeile von `sweep_scaling.csv`: `primär` für `primary_metric` (mit `scaling_primary: false` in der Regel
    `beschreibend`), `Begleiter` für `safety_metrics`, eine andere Kennzahl ist beschreibend."""
    if metric == rule["primary_metric"] and not scaling_is_primary(rule):
        return ROLE_DESCRIPTIVE
    return _role(metric, rule)


def _constraint_lookup(cells: pd.DataFrame | None) -> dict:
    """(System, Budget, Episodenlänge) -> `constraint_met` aus der Tabelle von `cell_table`."""
    if cells is None or CONSTRAINT_MET not in cells.columns:
        raise ValueError(f"Die Regel hat einen Block constraint: die Tabelle von cell_table mit der Spalte {CONSTRAINT_MET} "
                         "wird zum Beschriften gebraucht")
    return {(row["system"], float(row["budget"]), int(row["episode_len"])): bool(row[CONSTRAINT_MET])
            for _, row in cells.drop_duplicates(["system", "budget", "episode_len"]).iterrows()}


def _both_systems_meet(met: dict, *cells: tuple[float, int]) -> bool:
    """Beide Systeme erfüllen die Bedingung in allen genannten Zellen (eine Zelle ohne Eintrag gilt als verfehlt)."""
    return all(met.get((system, float(budget), int(episode_len)), False)
               for system in (BASELINE, CHRL) for budget, episode_len in cells)


def _label(table: pd.DataFrame, kind: str, mean_column: str, roles: list[str], rule: dict,
           cell_blocked: list[bool] | None) -> pd.DataFrame:
    """`cell_blocked` (None: kein Block `constraint`) sagt je Zeile, ob die Bedingung in der Zelle verfehlt ist. Daraus folgt
    für die primäre Kennzahl `comparable = False` (Tor, nur mit Block als Spalte) und, außer die Zeile ist unvollständig
    (`keine Paare`/`unvollständig` gelten weiter), die Deutung `nicht vergleichbar`. `effect` bleibt die reine Statistik."""
    readings, comparable = [], []
    for position, (_, row) in enumerate(table.iterrows()):
        blocked = cell_blocked is not None and cell_blocked[position] and row["metric"] == rule["primary_metric"]
        comparable.append(not blocked)
        if blocked and not bool(row["incomplete"]):
            readings.append(NOT_COMPARABLE)
        else:
            readings.append(reading(kind, row[mean_column], bool(row["effect"]), bool(row["incomplete"]),
                                    int(row["n_pairs"]), rule["better"][row["metric"]], rule["min_seeds"]))
    labelled = table.assign(role=roles, reading=readings)
    return labelled if cell_blocked is None else labelled.assign(**{COMPARABLE: comparable})


def label_paired(paired: pd.DataFrame, rule: dict, cells: pd.DataFrame | None = None) -> pd.DataFrame:
    """Kopie der Tabelle von `paired_difference` mit den Spalten `role` und `reading` am Ende.

    Hat die Regel einen Block `constraint`, braucht die Funktion die Tabelle von `cell_table` (`cells`) und ergänzt die
    Spalte `comparable` (das Tor): sie ist False in den Zeilen der primären Kennzahl, in deren Zelle eines der beiden Systeme
    `constraint_met` verfehlt, sonst True. Die Deutung dieser Zeilen ist `nicht vergleichbar`, außer sie sind unvollständig
    (dann gelten `keine Paare`/`unvollständig`). `effect` bleibt die reine Statistik, Rolle und Zahlen ändern sich nicht.
    Ohne Block ist `cells` ohne Wirkung und es gibt keine Spalte `comparable`.
    """
    roles = [paired_role(row["metric"], row["budget"], row["episode_len"], rule) for _, row in paired.iterrows()]
    blocked = None
    if constraint_settings(rule) is not None:
        met = _constraint_lookup(cells)
        blocked = [not _both_systems_meet(met, (row["budget"], row["episode_len"])) for _, row in paired.iterrows()]
    return _label(paired, "paired", "mean_diff", roles, rule, blocked)


def label_scaling(scaling: pd.DataFrame, rule: dict, cells: pd.DataFrame | None = None) -> pd.DataFrame:
    """Kopie der Tabelle von `scaling_difference` mit den Spalten `role` und `reading` am Ende (nach `primary`, falls
    vorhanden). Mit Block `constraint` in der Regel wie bei `label_paired` (Spalte `comparable`, Deutung): maßgeblich ist, ob
    eine der vier Kombinationen aus System und Zelle (a, b) die Bedingung verfehlt."""
    roles = [scaling_role(metric, rule) for metric in scaling["metric"]]
    blocked = None
    if constraint_settings(rule) is not None:
        met = _constraint_lookup(cells)
        blocked = [not _both_systems_meet(met, (row["budget_a"], row["episode_len_a"]),
                                          (row["budget_b"], row["episode_len_b"])) for _, row in scaling.iterrows()]
    return _label(scaling, "scaling", "mean_dod", roles, rule, blocked)
