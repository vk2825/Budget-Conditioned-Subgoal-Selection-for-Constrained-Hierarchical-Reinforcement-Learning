"""Lernkurven je Zelle des Sweeps: Mittel über die Seeds mit Bootstrap-95-%-Band, beide Systeme in einer Abbildung.

Gelesen wird die `progress.csv` je Lauf (eine Zeile je Epoche). Die Schrittachse kommt aus `TotalEnvSteps` und muss für alle
Läufe einer Gruppe und für beide Systeme einer Zelle gleich sein, sonst ist das ein Fehler (es wird nie interpoliert). Das
Band entsteht wie in `validation_curves.compare_curves`: die Läufe werden neu gezogen, mit denselben Indizes in allen
Epochen, damit die zeitliche Abhängigkeit innerhalb eines Laufs erhalten bleibt. Welche Läufe zählen, gibt der Aufrufer vor
(`cell_bands(..., run_ids)`, im Skript die gültigen Läufe nach `sweep_tables.load_sweep`); nicht gewählte Läufe fehlen,
`n_runs` weist die Zahl aus und eine Warnung nennt sie. Eine unbrauchbare `progress.csv` eines gewählten Laufs (fehlt,
Spalte fehlt, Werte nicht endlich, andere Epochenzahl) bricht dagegen ab.
"""
import warnings
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from chrl.launch.matrix import expand_matrix

STEP_COLUMN = "TotalEnvSteps"
RETURN_COLUMN, COST_COLUMN, MULTIPLIER_COLUMN = "Metrics/EpRet", "Metrics/EpCost", "Metrics/LagrangeMultiplier"
DEFAULT_COLUMNS = (RETURN_COLUMN, COST_COLUMN, MULTIPLIER_COLUMN)
BAND_COLUMNS = ["system", "column", "step", "mean", "ci_low", "ci_high", "n_runs"]
# Farben fest je System (Okabe-Ito, farbenblindsicher), Reihenfolge Baseline, dann CHRL
SYSTEMS = {"hiro_baseline": ("Baseline", "#0072B2"), "chrl": ("CHRL", "#D55E00")}
_CHUNK = 500  # Bootstrap-Ziehungen je Rechenschritt, begrenzt den Speicher (Epochen x Ziehungen x Läufe)


def curve_band(curves: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Mittel und Bootstrap-95-%-Band über die Läufe je Epoche (`curves`: Epochen x Läufe).

    Die Indizes der gezogenen Läufe sind in allen Epochen dieselben. Bei einem einzigen Lauf hat das Band keine Breite.
    """
    if curves.shape[1] == 0:
        raise ValueError("Keine Läufe für das Band")
    if n_boot < 1:
        raise ValueError(f"n_boot muss mindestens 1 sein, ist {n_boot}")
    values = curves.to_numpy(dtype=float)
    n_epochs, n_runs = values.shape
    idx = np.random.default_rng(seed).integers(0, n_runs, size=(n_boot, n_runs))
    means = np.empty((n_epochs, n_boot))
    for start in range(0, n_boot, _CHUNK):
        means[:, start:start + _CHUNK] = values[:, idx[start:start + _CHUNK]].mean(axis=2)
    low, high = np.percentile(means, [2.5, 97.5], axis=1)
    return pd.DataFrame({"epoch": np.arange(n_epochs), "mean": values.mean(axis=1), "ci_low": low, "ci_high": high,
                         "n_runs": n_runs})


def load_group_curves(runs_dir: Path, run_ids: Sequence[str], column: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Schrittachse und Tabelle (Epochen x Läufe) einer Spalte für die vorhandenen Läufe `runs_dir/<run_id>/progress.csv`.

    Fehlende Läufe werden übergangen (ohne Läufe: leere Achse und leere Tabelle). Eine fehlende Spalte, nicht endliche
    Werte, keine Epoche, eine andere Epochenzahl oder eine andere Schrittachse als bei den übrigen Läufen ist ein Fehler.
    """
    steps: np.ndarray | None = None
    first = ""
    columns: dict[str, np.ndarray] = {}
    for run_id in run_ids:
        path = Path(runs_dir) / run_id / "progress.csv"
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        for needed in (STEP_COLUMN, column):
            if needed not in frame.columns:
                raise ValueError(f"Spalte {needed} fehlt in {path}")
        if len(frame) == 0:
            raise ValueError(f"{path}: keine Epochen")
        run_steps = frame[STEP_COLUMN].to_numpy(dtype=float)
        values = frame[column].to_numpy(dtype=float)
        if not (np.isfinite(run_steps).all() and np.isfinite(values).all()):
            raise ValueError(f"{path}: {STEP_COLUMN} oder {column} enthält Werte, die nicht endlich sind")
        if steps is None:
            steps, first = run_steps, run_id
        elif len(run_steps) != len(steps):
            raise ValueError(f"Verschieden viele Epochen: {first} hat {len(steps)}, {run_id} hat {len(run_steps)}")
        elif not np.array_equal(run_steps, steps):
            raise ValueError(f"Verschiedene Schrittachse ({STEP_COLUMN}): {first} und {run_id}")
        columns[run_id] = values
    if steps is None:
        return np.empty(0), pd.DataFrame()
    return steps, pd.DataFrame(columns)


def _empty_bands() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype=object if name in ("system", "column") else float) for name in BAND_COLUMNS})


def cell_bands(runs_dir: Path, matrix: dict, budget: float, episode_len: int, run_ids: Collection[str],
               columns: Sequence[str] = DEFAULT_COLUMNS, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Bänder aller Spalten und Systeme einer Zelle im Langformat (`BAND_COLUMNS`).

    Es zählen nur die Läufe der Zelle, die in `run_ids` stehen (der Aufrufer wählt sie, z. B. die Läufe mit Status `ok`
    nach `sweep_tables.load_sweep`); eine `progress.csv` allein macht einen Lauf nicht gültig. Fehlt einem gewählten Lauf
    die `progress.csv`, ist das ein Fehler. Ein System ohne gewählte Läufe fehlt in der Tabelle, eine Zelle ohne gewählte
    Läufe ergibt eine leere Tabelle; beides mit Warnung. Die Schrittachse muss für beide Systeme gleich sein.
    """
    cell = f"Zelle B = {budget:g}, T = {episode_len}"
    specs = [run for run in expand_matrix(matrix) if run.budget == float(budget) and run.episode_len == int(episode_len)]
    if not specs:
        raise ValueError(f"{cell} steht nicht in der Matrix")
    chosen = set(run_ids)
    ids: dict[str, list[str]] = {}
    for spec in specs:
        ids.setdefault(spec.system, []).append(spec.run_id)
    present = {system: [i for i in system_ids if i in chosen] for system, system_ids in ids.items()}
    without = [i for system_ids in present.values() for i in system_ids if not (Path(runs_dir) / i / "progress.csv").is_file()]
    if without:
        raise ValueError(f"{cell}: progress.csv fehlt bei gültigen Läufen: {', '.join(without)}")
    if not any(present.values()):
        warnings.warn(f"{cell}: keine Läufe, die Zelle wird übersprungen", UserWarning, stacklevel=2)
        return _empty_bands()
    for system, system_ids in ids.items():
        missing = [i for i in system_ids if i not in present[system]]
        if not present[system]:
            warnings.warn(f"{cell}: System {system} hat keine Läufe und fehlt in der Abbildung", UserWarning, stacklevel=2)
        elif missing:
            warnings.warn(f"{cell}: System {system} nutzt {len(present[system])} von {len(system_ids)} Läufen, es fehlen "
                          f"{', '.join(missing)}", UserWarning, stacklevel=2)
    frames, axis, axis_system = [], None, ""
    for system in ids:
        if not present[system]:
            continue
        for column in columns:
            steps, curves = load_group_curves(runs_dir, present[system], column)
            if axis is None:
                axis, axis_system = steps, system
            elif len(steps) != len(axis):
                raise ValueError(f"{cell}: Verschieden viele Epochen: {axis_system} hat {len(axis)}, {system} hat {len(steps)} "
                                 "(Schrittachse)")
            elif not np.array_equal(steps, axis):
                raise ValueError(f"{cell}: {axis_system} und {system} haben eine verschiedene Schrittachse")
            band = curve_band(curves, n_boot, seed).drop(columns="epoch")
            band.insert(0, "step", steps)
            band.insert(0, "column", column)
            band.insert(0, "system", system)
            frames.append(band)
    return pd.concat(frames, ignore_index=True)[BAND_COLUMNS]


def plot_cell(bands: pd.DataFrame, budget: float, episode_len: int) -> Figure:
    """Abbildung einer Zelle: Return, Kosten (Linie bei `budget`) und Lagrange-Multiplikator untereinander, beide Systeme.

    Mittel als Linie, Bootstrap-Band als halbtransparente Fläche. Der Aufrufer schließt die Abbildung (`plt.close`).
    """
    if bands.empty:
        raise ValueError("Keine Bänder zum Zeichnen")
    fig = Figure(figsize=(8.0, 9.0), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    panels = [(RETURN_COLUMN, "Return je Episode"), (COST_COLUMN, "Kosten je Episode"),
              (MULTIPLIER_COLUMN, "Lagrange-Multiplikator")]
    for ax, (column, ylabel) in zip(axes, panels):
        for system, (name, colour) in SYSTEMS.items():
            part = bands[(bands["system"] == system) & (bands["column"] == column)]
            if part.empty:
                continue
            x = part["step"].to_numpy(dtype=float) / 1e6
            label = f"{name} (n = {int(part['n_runs'].iloc[0])})"
            ax.fill_between(x, part["ci_low"], part["ci_high"], color=colour, alpha=0.2, linewidth=0, label="_nolegend_")
            ax.plot(x, part["mean"], color=colour, linewidth=1.8, label=label)
        ax.set_ylabel(ylabel)
        ax.grid(True, color="#d9d9d9", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if column == COST_COLUMN:
            ax.axhline(budget, color="#444444", linestyle="--", linewidth=1.2, label="_nolegend_")
            ax.annotate(f"Budget B = {budget:g}", xy=(1.0, budget), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                        textcoords="offset points", ha="right", va="bottom", fontsize=9, color="#444444")
    axes[-1].set_xlabel("Trainingsschritte (Mio.)")
    axes[0].legend(loc="best", frameon=False)
    fig.suptitle(f"B = {budget:g}, T = {episode_len}")
    return fig
