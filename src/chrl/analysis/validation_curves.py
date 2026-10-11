"""Verlaufsvergleich der Validierung: Kosten, Return und Multiplikator je Epoche, eigene Läufe gegen OmniSafe-Referenz.

Ergänzt `validation.py` (Endwerte). Gefragt wird nicht nach dem Endwert, sondern ob sich der Verlauf systematisch
unterscheidet, etwa weil der Multiplikator später oder anders wächst. Die Seeds werden je Epoche per Bootstrap neu
gezogen, mit denselben Indizes in allen Epochen, damit die zeitliche Abhängigkeit innerhalb eines Laufs erhalten bleibt.
"""
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd


def load_curves(dirs: Sequence[Path], column: str) -> pd.DataFrame:
    """Eine Spalte aus den `progress.csv` aller Läufe in `dirs/*/`: eine Zeile je Epoche, eine Spalte je Lauf."""
    columns: dict[str, np.ndarray] = {}
    for directory in dirs:
        for progress in sorted(Path(directory).glob("*/progress.csv")):
            name = progress.parent.name
            if name in columns:
                raise ValueError(f"Lauf {name} kommt mehrfach vor")
            frame = pd.read_csv(progress)
            if column not in frame.columns:
                raise ValueError(f"Spalte {column} fehlt in {progress}")
            values = frame[column].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{progress}: {column} enthält Werte, die nicht endlich sind")
            columns[name] = values
    if not columns:
        raise ValueError(f"keine Läufe (progress.csv) in {[str(d) for d in dirs]}")
    lengths = {len(values) for values in columns.values()}
    if len(lengths) > 1:
        raise ValueError(f"Die Läufe haben verschieden viele Epochen: {sorted(lengths)}")
    return pd.DataFrame({name: columns[name] for name in sorted(columns)})


def compare_curves(own: pd.DataFrame, ref: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Differenz der Seed-Mittel (eigen minus Referenz) je Epoche mit Bootstrap-95-%-Intervall.

    `separated` heißt: das Intervall enthält die Null nicht. Bei vielen Epochen sind einzelne getrennte Epochen auch bei
    gleichen Verfahren zu erwarten (rund 5 %), aussagekräftig sind längere Folgen mit gleichem Vorzeichen.
    """
    if len(own) != len(ref):
        raise ValueError(f"Verschieden viele Epochen: eigen {len(own)}, Referenz {len(ref)}")
    rng = np.random.default_rng(seed)
    own_values, ref_values = own.to_numpy(dtype=float), ref.to_numpy(dtype=float)
    own_idx = rng.integers(0, own_values.shape[1], size=(n_boot, own_values.shape[1]))
    ref_idx = rng.integers(0, ref_values.shape[1], size=(n_boot, ref_values.shape[1]))
    boot = own_values[:, own_idx].mean(axis=2) - ref_values[:, ref_idx].mean(axis=2)  # (Epochen, n_boot)
    low, high = np.percentile(boot, [2.5, 97.5], axis=1)
    own_mean, ref_mean = own_values.mean(axis=1), ref_values.mean(axis=1)
    return pd.DataFrame({
        "epoch": np.arange(len(own)), "own_mean": own_mean, "ref_mean": ref_mean, "diff": own_mean - ref_mean,
        "ci_low": low, "ci_high": high, "separated": (low > 0) | (high < 0),
    })


def summarize_differences(table: pd.DataFrame) -> dict:
    """Kennzahlen eines Verlaufsvergleichs: getrennte Epochen und längste Folge getrennter Epochen mit gleichem Vorzeichen."""
    separated = table["separated"].to_numpy(dtype=bool)
    signs = np.sign(table["diff"].to_numpy(dtype=float))
    best_len = best_start = best_sign = 0
    start = None
    for i in range(len(table)):
        continues = separated[i] and start is not None and signs[i] == signs[start]
        if not continues:
            start = i if separated[i] else None
        if start is not None and i - start + 1 > best_len:
            best_len, best_start, best_sign = i - start + 1, start, int(signs[start])
    worst = int(np.argmax(np.abs(table["diff"].to_numpy(dtype=float))))
    return {
        "n_epochs": len(table), "n_separated": int(separated.sum()), "longest_run": best_len,
        "longest_run_start": best_start if best_len else None, "longest_run_sign": best_sign if best_len else None,
        "mean_diff": float(table["diff"].mean()), "max_abs_diff": float(abs(table["diff"].iloc[worst])),
        "max_abs_diff_epoch": int(table["epoch"].iloc[worst]),
    }


def is_systematic(summary: dict, min_run: int = 10) -> bool:
    """Vorab festgelegt: ein Verlaufsunterschied gilt als systematisch ab `min_run` getrennten Epochen in Folge mit gleichem Vorzeichen."""
    return summary["longest_run"] >= min_run


def onset_epoch(multiplier: pd.DataFrame) -> int | None:
    """Erste Epoche, in der der mittlere Multiplikator über die Läufe größer als null ist."""
    positive = np.flatnonzero(multiplier.mean(axis=1).to_numpy(dtype=float) > 0)
    return int(positive[0]) if len(positive) else None
