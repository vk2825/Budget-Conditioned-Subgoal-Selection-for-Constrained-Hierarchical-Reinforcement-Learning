"""Abbildungen der RQ3-Analyse: Abstand der Subziele zu den Hazards über dem Restbudget und die 2D-Verteilung der Subziele.

`plot_clearance` nimmt die Tabelle von `rq3.bin_by_budget` (mit Spalte `system`), `plot_density` die Zählungen von
`rq3.goal_density`. Beide geben eine `Figure` zurück (Objekt-API, kein pyplot); der Aufrufer speichert sie.
"""
import math
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from chrl.analysis.curves import SYSTEMS

_PANELS = (("clear_goal", "Abstand zum Hazard-Rand (m)\n(Subziel)"), ("clear_agent", "Abstand zum Hazard-Rand (m)\n(Agent)"))
_GREY = "#555555"
_SLOT = 0.36  # Abstand der Systeme innerhalb eines Behälters auf der x-Achse
_EXCEEDED = "überschritten"
_COST_FREE = "noch keine Kosten"  # Behälter mit lo >= 1: b_frac = 1, jeder Episodenstart und jede Episode ohne Kosten
_NOT_ENOUGH = "n zu klein"
_NO_DATA = "keine Daten"
# Die Abbildungen werden auf Textbreite verkleinert (etwa 6,1 Zoll): schmal anlegen und die Schrift groß wählen.
_WIDTH = 9.6
_TEXT = 10
_AXIS = 11
_HEAD = 12


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _bin_prefix(lo: float, hi: float) -> str:
    """Zusatz vor der Behälterbeschriftung: Budget überschritten (`hi <= 0`) oder noch keine Kosten (`lo >= 1`)."""
    return _EXCEEDED if hi <= 0 else _COST_FREE if lo >= 1 else ""


def _cell_label(cell: str) -> str:
    """`B25_T1000` als `B = 25, T = 1000`; andere Namen bleiben, wie sie sind."""
    match = re.fullmatch(r"B(\d+)_T(\d+)", cell)
    return f"B = {match[1]}, T = {match[2]}" if match else cell


def _number(value: float) -> str:
    """Zahl mit Dezimalkomma und typografischem Minus."""
    return f"{value + 0.0:g}".replace(".", ",").replace("-", "−")


def _comma_ticks() -> FuncFormatter:
    return FuncFormatter(lambda value, _: _number(round(value, 6)))


def _range_label(lo: float, hi: float) -> str:
    """Bereich von `b_frac` mit Dezimalkomma, aus den Kanten (die Spalte `bin` der Tabellen bleibt unverändert)."""
    if lo == -math.inf:
        return f"< {_number(hi)}"
    if hi == math.inf:
        return f"≥ {_number(lo)}"
    return f"[{_number(lo)}; {_number(hi)})"


def plot_clearance(bins: pd.DataFrame, cell: str) -> Figure:
    """Mittlerer Abstand zum Hazard-Rand je Behälter von `b_frac`, zwei Felder untereinander (Subziel, Agent selbst).

    `bins` ist die Tabelle von `bin_by_budget` einer Zelle mit einer Spalte `system` (`hiro_baseline`, `chrl`), eventuell
    mehrere Systeme untereinander; hat sie eine Spalte `cell` mit mehr als einem Wert, ist das ein `ValueError`. Je System
    ein Punkt mit Fehlerbalken (Bootstrap-Intervall über die Läufe) je Behälter, die Systeme nebeneinander; Behälter mit NaN
    (zu wenige Daten) bleiben ohne Punkt und tragen den Text "n zu klein". Unter den Beschriftungen der x-Achse stehen je
    System die Zahl der Entscheidungen und darunter die Zahl der Läufe (einmal, wenn sie bei allen Systemen gleich ist,
    sonst je System mit Schrägstrich). Der Behälter mit überschrittenem Budget (`hi <= 0`) ist grau hinterlegt, durch eine
    Linie abgesetzt und so beschriftet; der Behälter ohne bisherige Kosten (`lo >= 1`) ist ebenfalls durch eine Linie
    abgesetzt und beschriftet. Das untere Feld zeigt den Abstand des Agenten selbst, damit sichtbar bleibt, ob das Subziel
    nur der eigenen Position folgt. Der Aufrufer schließt die Abbildung.
    """
    _require(len(bins) > 0, "Keine Behälter zum Zeichnen")
    columns = ["system", "bin", "lo", "hi", "n_decisions", "n_runs"]
    for metric, _ in _PANELS:
        columns += [f"{metric}_{part}" for part in ("mean", "ci_low", "ci_high")]
    missing = [c for c in columns if c not in bins.columns]
    _require(not missing, f"Spalte fehlt: {', '.join(missing)}")
    if "cell" in bins.columns:
        cells = sorted(map(str, bins["cell"].unique()))
        _require(len(cells) == 1, f"Die Tabelle enthält mehrere Zellen in cell: {cells}; je Abbildung eine Zelle")
    unknown = sorted(set(bins["system"]) - set(SYSTEMS))
    _require(not unknown, f"unbekanntes system: {unknown}")
    systems = [system for system in SYSTEMS if system in set(bins["system"])]
    layout = bins.drop_duplicates("lo").sort_values("lo")[["lo", "hi", "bin"]].reset_index(drop=True)
    n_bins = len(layout)
    offsets = (np.arange(len(systems)) - (len(systems) - 1) / 2) * _SLOT
    by_system = {system: bins[bins["system"] == system].set_index("lo").reindex(layout["lo"]) for system in systems}

    fig = Figure(figsize=(_WIDTH, 8.0), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    for ax, (metric, ylabel) in zip(axes, _PANELS):
        for index, (lo, hi) in enumerate(zip(layout["lo"], layout["hi"])):
            if hi <= 0:  # Budget überschritten: eigener Bereich, grau und durch eine Linie von den übrigen getrennt
                ax.axvspan(index - 0.5, index + 0.5, color="#eeeeee", linewidth=0, zorder=0)
                ax.axvline(index + 0.5, color="#888888", linestyle="--", linewidth=1.0, zorder=1)
            elif lo >= 1 and index > 0:  # noch keine Kosten (Episodenstarts): durch eine Linie abgesetzt
                ax.axvline(index - 0.5, color="#888888", linestyle="--", linewidth=1.0, zorder=1)
        for system, offset in zip(systems, offsets):
            name, colour = SYSTEMS[system]
            part = by_system[system]
            mean = part[f"{metric}_mean"].to_numpy(dtype=float)
            low = np.clip(mean - part[f"{metric}_ci_low"].to_numpy(dtype=float), 0.0, None)
            high = np.clip(part[f"{metric}_ci_high"].to_numpy(dtype=float) - mean, 0.0, None)
            x = np.arange(n_bins) + offset
            ax.errorbar(x, mean, yerr=[low, high], fmt="o", color=colour, markersize=7, markeredgecolor="white",
                        markeredgewidth=1.0, elinewidth=1.6, capsize=0, label=name, zorder=3)
            for position in x[np.isnan(mean)]:
                ax.text(position, 0.5, _NOT_ENOUGH, transform=ax.get_xaxis_transform(), rotation=90, ha="center",
                        va="center", fontsize=_TEXT, color=_GREY)
        ax.set_ylabel(ylabel, fontsize=_AXIS)
        ax.tick_params(labelsize=_TEXT)
        ax.yaxis.set_major_formatter(_comma_ticks())
        ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    labels = []
    for index, row in layout.iterrows():
        lines = [line for line in (_bin_prefix(row["lo"], row["hi"]), _range_label(row["lo"], row["hi"])) if line]
        runs = []
        for system in systems:
            n = by_system[system]["n_decisions"].iloc[index]
            lines.append(f"{SYSTEMS[system][0]}: {0 if pd.isna(n) else int(n)}")
            count = by_system[system]["n_runs"].iloc[index]
            runs.append(str(0 if pd.isna(count) else int(count)))
        lines.append(f"({runs[0] if len(set(runs)) == 1 else ' / '.join(runs)} L.)")
        labels.append("\n".join(lines))
    axes[-1].set_xticks(np.arange(n_bins), labels, fontsize=_TEXT)
    axes[-1].set_xlim(-0.5, n_bins - 0.5)
    axes[-1].set_xlabel("Restbudget $b_t / B$ (darunter: Entscheidungen je System und Zahl der Läufe)", fontsize=_AXIS)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, frameon=False, fontsize=_AXIS)  # über dem Feld: verdeckt nichts
    fig.suptitle(f"Abstand zum Hazard-Rand nach Restbudget, {_cell_label(cell)}", fontsize=_HEAD)
    return fig


def plot_density(counts: np.ndarray, edges: Sequence[float], extent: float, system_labels: Sequence[str],
                 bin_labels: Sequence[str], cell: str, *, valid: np.ndarray, n_runs: np.ndarray) -> Figure:
    """Raster aus Wärmebildern der Subziele im Agentenkoordinatensystem: Zeilen = Systeme, Spalten = Behälter von `b_frac`.

    `counts` hat die Form `(Systeme, Behälter, bins, bins)` mit Achse 2 = dx und Achse 3 = dy (wie `rq3.goal_density`),
    `edges` sind die Behälterkanten von `b_frac`; aus ihnen entsteht die Beschriftung, von `bin_labels` wird nur die Zahl
    geprüft. Jedes Feld ist auf die eigene Summe normiert (Anteil statt Zahl), alle
    Felder teilen eine Farbskala und eine Farbleiste. dx liegt waagerecht, dy senkrecht (deshalb `.T` und `origin="lower"`).
    `valid` (bool) und `n_runs` haben die Form `(Systeme, Behälter)`: `valid` sagt, ob der Behälter die Mindestzahlen der Regel
    (`min_count` Entscheidungen, `min_runs` Läufe) erreicht, `n_runs` ist die Zahl der Läufe mit mindestens einer Entscheidung
    darin. Ein Feld mit `valid == False` bekommt kein Bild, sondern den Text "n zu klein", und geht nicht in die gemeinsame
    Farbskala ein. Der Titel jedes Feldes zeigt den Bereich von `b_frac`, `n = <Entscheidungen>` und `<Läufe> Läufe`. Ein
    leeres Feld bleibt ohne Bild und trägt "keine Daten". Der Aufrufer schließt die Abbildung.
    """
    counts = np.asarray(counts)
    _require(counts.ndim == 4 and counts.shape[2] == counts.shape[3] and counts.shape[2] >= 1,
             f"Form von counts muss (Systeme, Behälter, bins, bins) sein: {counts.shape}")
    _require(math.isfinite(extent) and extent > 0, f"extent muss eine positive endliche Zahl sein: {extent}")
    n_systems, n_bins = counts.shape[:2]
    _require(len(system_labels) == n_systems, f"Zahl der Systeme passt nicht: {len(system_labels)} Namen für {n_systems}")
    _require(len(edges) - 1 == n_bins, f"Zahl der Kanten passt nicht zu den Behältern: {len(edges)} Kanten für {n_bins}")
    _require(len(bin_labels) == n_bins, f"Zahl der Behälter passt nicht: {len(bin_labels)} Namen für {n_bins}")
    _require(np.isfinite(counts.astype(float)).all() and (counts >= 0).all(), "counts enthält negative oder nicht endliche Zahlen")
    valid = np.asarray(valid)
    n_runs = np.asarray(n_runs)
    _require(valid.dtype == bool and valid.shape == (n_systems, n_bins),
             f"valid muss ein bool-Feld der Form (Systeme, Behälter) = {(n_systems, n_bins)} sein: {valid.dtype}, {valid.shape}")
    _require(n_runs.shape == (n_systems, n_bins) and np.issubdtype(n_runs.dtype, np.integer) and (n_runs >= 0).all(),
             f"n_runs muss ganze Zahlen >= 0 der Form (Systeme, Behälter) = {(n_systems, n_bins)} enthalten: {n_runs.dtype}, {n_runs.shape}")
    totals = counts.sum(axis=(2, 3))
    shares = np.zeros(counts.shape, dtype=float)
    filled = totals > 0
    shares[filled] = counts[filled] / totals[filled][:, None, None]
    drawn = filled & valid  # nur gültige, nicht leere Felder bekommen ein Bild und bestimmen die gemeinsame Farbskala
    norm = Normalize(0.0, float(shares[drawn].max()) if drawn.any() else 1.0)

    fig = Figure(figsize=(1.4 * n_bins + 1.2, 1.85 * n_systems + 1.3), layout="constrained")
    axes = fig.subplots(n_systems, n_bins, sharex=True, sharey=True, squeeze=False)
    ticks = [-extent / 2, 0.0, extent / 2]  # nicht an den Rändern: die Beschriftungen der Nachbarfelder stoßen sonst aneinander
    for i in range(n_systems):
        for j in range(n_bins):
            ax = axes[i, j]
            lines = (_bin_prefix(edges[j], edges[j + 1]), _range_label(edges[j], edges[j + 1]),
                     f"n = {int(totals[i, j])}", f"{int(n_runs[i, j])} Läufe")
            ax.set_title("\n".join(line for line in lines if line), fontsize=_TEXT)
            if drawn[i, j]:
                ax.imshow(shares[i, j].T, origin="lower", extent=[-extent, extent, -extent, extent], cmap="viridis",
                          norm=norm, interpolation="nearest")
            else:
                ax.text(0.5, 0.5, _NO_DATA if not filled[i, j] else _NOT_ENOUGH, transform=ax.transAxes, ha="center",
                        va="center", fontsize=_TEXT, color=_GREY)
            ax.set_xlim(-extent, extent)
            ax.set_ylim(-extent, extent)
            ax.set_aspect("equal")
            ax.set_xticks(ticks, [_number(tick) for tick in ticks])
            ax.set_yticks(ticks, [_number(tick) for tick in ticks])
            ax.tick_params(labelsize=_TEXT)
            ax.tick_params(axis="x", labelrotation=90)
            if j == 0:
                ax.set_ylabel(f"{system_labels[i]}\nSubziel dy", fontsize=_AXIS)
            if i == n_systems - 1:
                ax.set_xlabel("Subziel dx", fontsize=_AXIS)
            ax.label_outer()
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=axes.ravel().tolist(), shrink=0.8)
    bar.set_label("Anteil der Subziele im Feld", fontsize=_AXIS)
    bar.ax.tick_params(labelsize=_TEXT)
    bar.ax.yaxis.set_major_formatter(_comma_ticks())
    fig.suptitle(f"Verteilung der Subziele im Agentenkoordinatensystem, {_cell_label(cell)}", fontsize=_HEAD)
    return fig
