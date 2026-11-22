"""Zusammenführen zweier Ergebnisordner des Steuerbarkeitstests (Plan 7, zweiter Budget-Regeltyp).

Der Basisordner enthält Arme, die schon gerechnet sind (feste Arme, alter Budget-Arm, `trained`), der Zusatzordner die neuen Arme.
Die Regel des Ergebnisses nennt alle Arme. Ein Arm, der in beiden Ordnern vorkommt, ist ein Prüfarm: seine Zeilen müssen in beiden
gleich sein (die Fahrt ist bei festen Reset-Seeds deterministisch), sonst bricht das Zusammenführen ab. Jeder Arm muss in jeder Regel,
in der er vorkommt, gleich definiert sein, und Abstoßung, Episodenzahl und `seed_base` müssen übereinstimmen: sonst wären die Zeilen
nicht von derselben Messung. Das Ergebnis ist ein neuer Ordner im Format der Laufschleife, mit Manifest der gemeinsamen Regel.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from chrl.eval.controllability import (
    RESULT_COLUMNS, TRAINED_ARM, check_manifest, run_names, validate_rule, write_manifest)

_SAME_IN_ALL_RULES = ("repulsion", "n_episodes", "seed_base")
_COMPARED_COLUMNS = ("ret", "cost", "length", "satisfied")


def _arm_definitions(rule: dict) -> dict[str, dict]:
    return {arm["name"]: arm for arm in rule["arms"]}


def _check_rules(base_rule: dict, extra_rule: dict, rule: dict) -> None:
    for key in _SAME_IN_ALL_RULES:
        if not (base_rule[key] == extra_rule[key] == rule[key]):
            raise ValueError(f"{key} ist in den drei Regeln nicht gleich (Basis {base_rule[key]!r}, Zusatz {extra_rule[key]!r}, "
                             f"gemeinsam {rule[key]!r}): die Zeilen wären nicht von derselben Messung")
    base_defs, extra_defs = _arm_definitions(base_rule), _arm_definitions(extra_rule)
    for arm in rule["arms"]:
        name = arm["name"]
        sources = [defs[name] for defs in (base_defs, extra_defs) if name in defs]
        if not sources:
            raise ValueError(f"Der Arm {name} der gemeinsamen Regel steht in keiner der beiden Regeln, es gibt keine Zeilen dafür")
        if any(source != arm for source in sources):
            raise ValueError(f"Der Arm {name} ist in der gemeinsamen Regel anders definiert als in der Regel, mit der er gerechnet wurde")


def _read(path: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if set(df.columns) != set(RESULT_COLUMNS):
        raise ValueError(f"{path}: Spalten {sorted(df.columns)} passen nicht zu {RESULT_COLUMNS}")
    if set(df["run"]) != {name}:
        raise ValueError(f"{path}: die Spalte run nennt {sorted(set(df['run']))}, erwartet {name}")
    return df[RESULT_COLUMNS]


def _numeric(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[list(_COMPARED_COLUMNS)].replace({"True": 1, "False": 0}).astype(float)


def _check_shared_arm(base: pd.DataFrame, extra: pd.DataFrame, arm: str, run: str) -> None:
    left = base[base["arm"] == arm].sort_values("episode").reset_index(drop=True)
    right = extra[extra["arm"] == arm].sort_values("episode").reset_index(drop=True)
    same = (len(left) == len(right) and list(left["episode"]) == list(right["episode"])
            and np.allclose(_numeric(left).to_numpy(), _numeric(right).to_numpy(), rtol=0.0, atol=1e-9))
    if not same:
        raise ValueError(f"Prüfarm {arm} in {run}: die Zeilen beider Ordner sind nicht gleich, die Fahrt ist nicht reproduzierbar "
                         "oder die Ordner gehören nicht zur selben Messung")


def merge_probe_dirs(base_dir: Path, base_rule: dict, extra_dir: Path, extra_rule: dict, rule: dict, out_dir: Path) -> list[str]:
    """Schreibt nach `out_dir` je Lauf der gemeinsamen Regel eine Datei mit allen Armen; Rückgabe: Namen der Läufe.

    Fehlt in einem Ordner ein Lauf, nennt `FileNotFoundError` alle fehlenden vor jeder Arbeit. Ein Zielordner, der schon
    Lauf-Dateien enthält, ist ein Fehler. Die Dateien entstehen atomar.
    """
    base_rule, extra_rule, rule = validate_rule(base_rule), validate_rule(extra_rule), validate_rule(rule)
    base_dir, extra_dir, out_dir = Path(base_dir), Path(extra_dir), Path(out_dir)
    check_manifest(base_dir, base_rule)
    check_manifest(extra_dir, extra_rule)
    _check_rules(base_rule, extra_rule, rule)
    names = run_names(rule)
    missing = [f"{folder.name}/{name}" for folder in (base_dir, extra_dir) for name in names
               if not (folder / f"controllability_{name}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} Lauf-Dateien fehlen: {', '.join(missing)}")
    if out_dir.exists() and any(out_dir.glob("controllability_*.csv")):
        raise ValueError(f"{out_dir} enthält schon Lauf-Dateien: neuen Zielordner verwenden")
    base_arms, extra_arms = set(_arm_definitions(base_rule)), set(_arm_definitions(extra_rule))
    wanted = [arm["name"] for arm in rule["arms"]]
    merged = {}
    for name in names:  # erst alles prüfen und zusammensetzen, dann schreiben: ein Fehler hinterlässt keine halbe Ausgabe
        base = _read(base_dir / f"controllability_{name}.csv", name)
        extra = _read(extra_dir / f"controllability_{name}.csv", name)
        for arm in sorted(base_arms & extra_arms & set(wanted)):
            _check_shared_arm(base, extra, arm, name)
        parts = [base[base["arm"].isin(wanted + [TRAINED_ARM])], extra[extra["arm"].isin(wanted) & ~extra["arm"].isin(base_arms)]]
        frame = pd.concat(parts, ignore_index=True)
        found = set(frame["arm"])
        if found != set(wanted) | {TRAINED_ARM}:
            raise ValueError(f"{name}: nach dem Zusammenführen fehlen die Arme {sorted(set(wanted) | {TRAINED_ARM} - found)}")
        merged[name] = frame
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in merged.items():
        target = out_dir / f"controllability_{name}.csv"
        tmp = target.with_name(target.name + ".tmp")
        frame.to_csv(tmp, index=False)
        os.replace(tmp, target)
    write_manifest(out_dir, rule)
    return names
