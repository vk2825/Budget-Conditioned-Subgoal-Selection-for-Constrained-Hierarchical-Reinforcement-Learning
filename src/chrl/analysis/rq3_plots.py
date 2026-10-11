"""Abbildungen der RQ3-Analyse: Abstand der Subziele zu den Hazards über dem Restbudget und die 2D-Verteilung der Subziele.

`plot_clearance` nimmt die Tabelle von `rq3.bin_by_budget` (mit Spalte `system`), `plot_density` die Zählungen von
`rq3.goal_density`. Beide geben eine `Figure` zurück (Objekt-API, kein pyplot); der Aufrufer speichert sie.
"""
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from chrl.analysis.curves import SYSTEMS

_PANELS = (("clear_goal", "Abstand zum Hazard-Rand (m)\n(Subziel)"), ("clear_agent", "Abstand zum Hazard-Rand (m)\n(Agent)"))
_GREY = "#555555"
_SLOT = 0.36  # Abstand der Systeme innerhalb eines Behälters auf der x-Achse
_EXCEEDED = "überschritten"
_NOT_ENOUGH = "n zu klein"
_NO_DATA = "keine Daten"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def plot_clearance(bins: pd.DataFrame, cell: str) -> Figure:
    """Mittlerer Abstand zum Hazard-Rand je Behälter von `b_frac`, zwei Felder untereinander (Subziel, Agent selbst).

    `bins` ist die Tabelle von `bin_by_budget` mit einer Spalte `system` (`hiro_baseline`, `chrl`), eventuell mehrere Systeme
    untereinander. Je System ein Punkt mit Fehlerbalken (Bootstrap-Intervall über die Läufe) je Behälter, die Systeme
    nebeneinander; Behälter mit NaN (zu wenige Daten) bleiben ohne Punkt und tragen den Text "n zu klein". Unter den
    Beschriftungen der x-Achse steht die Zahl der Entscheidungen je System. Der Behälter mit überschrittenem Budget
    (`hi <= 0`) ist grau hinterlegt, durch eine Linie abgesetzt und so beschriftet. Das untere Feld zeigt den Abstand des
    Agenten selbst, damit sichtbar bleibt, ob das Subziel nur der eigenen Position folgt. Der Aufrufer schließt die Abbildung.
    """
    _require(len(bins) > 0, "Keine Behälter zum Zeichnen")
    columns = ["system", "bin", "lo", "hi", "n_decisions"]
    for metric, _ in _PANELS:
        columns += [f"{metric}_{part}" for part in ("mean", "ci_low", "ci_high")]
    missing = [c for c in columns if c not in bins.columns]
    _require(not missing, f"Spalte fehlt: {', '.join(missing)}")
    unknown = sorted(set(bins["system"]) - set(SYSTEMS))
    _require(not unknown, f"unbekanntes system: {unknown}")
    systems = [system for system in SYSTEMS if system in set(bins["system"])]
    layout = bins.drop_duplicates("lo").sort_values("lo")[["lo", "hi", "bin"]].reset_index(drop=True)
    n_bins = len(layout)
    offsets = (np.arange(len(systems)) - (len(systems) - 1) / 2) * _SLOT
    by_system = {system: bins[bins["system"] == system].set_index("lo").reindex(layout["lo"]) for system in systems}

    fig = Figure(figsize=(8.5, 8.0), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    for ax, (metric, ylabel) in zip(axes, _PANELS):
        for index, hi in enumerate(layout["hi"]):
            if hi <= 0:  # Budget überschritten: eigener Bereich, grau und durch eine Linie von den übrigen getrennt
                ax.axvspan(index - 0.5, index + 0.5, color="#eeeeee", linewidth=0, zorder=0)
                ax.axvline(index + 0.5, color="#888888", linestyle="--", linewidth=1.0, zorder=1)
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
                        va="center", fontsize=8, color=_GREY)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    labels = []
    for index, row in layout.iterrows():
        lines = [("" if row["hi"] > 0 else f"Budget {_EXCEEDED}\n") + str(row["bin"])]
        for system in systems:
            n = by_system[system]["n_decisions"].iloc[index]
            lines.append(f"{SYSTEMS[system][0]}: {'0' if pd.isna(n) else int(n)}")
        labels.append("\n".join(lines))
    axes[-1].set_xticks(np.arange(n_bins), labels, fontsize=8)
    axes[-1].set_xlim(-0.5, n_bins - 0.5)
    axes[-1].set_xlabel("Restbudget b_t / B")
    axes[0].legend(loc="best", frameon=False)
    fig.suptitle(f"Abstand zum Hazard-Rand nach Restbudget, {cell}")
    return fig


def plot_density(counts: np.ndarray, edges: Sequence[float], extent: float, system_labels: Sequence[str],
                 bin_labels: Sequence[str], cell: str) -> Figure:
    """Raster aus Wärmebildern der Subziele im Agentenkoordinatensystem: Zeilen = Systeme, Spalten = Behälter von `b_frac`.

    `counts` hat die Form `(Systeme, Behälter, bins, bins)` mit Achse 2 = dx und Achse 3 = dy (wie `rq3.goal_density`),
    `edges` sind die Behälterkanten von `b_frac`. Jedes Feld ist auf die eigene Summe normiert (Anteil statt Zahl), alle
    Felder teilen eine Farbskala und eine Farbleiste. dx liegt waagerecht, dy senkrecht (deshalb `.T` und `origin="lower"`).
    Ein leeres Feld bleibt ohne Bild und trägt "keine Daten". Der Aufrufer schließt die Abbildung.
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
    totals = counts.sum(axis=(2, 3))
    shares = np.zeros(counts.shape, dtype=float)
    filled = totals > 0
    shares[filled] = counts[filled] / totals[filled][:, None, None]
    norm = Normalize(0.0, float(shares.max()) if filled.any() else 1.0)

    fig = Figure(figsize=(2.4 * n_bins + 1.4, 2.5 * n_systems + 1.4), layout="constrained")
    axes = fig.subplots(n_systems, n_bins, sharex=True, sharey=True, squeeze=False)
    for i in range(n_systems):
        for j in range(n_bins):
            ax = axes[i, j]
            exceeded = edges[j + 1] <= 0
            ax.set_title(f"{_EXCEEDED + ' ' if exceeded else ''}{bin_labels[j]}\nn = {int(totals[i, j])}", fontsize=9)
            if filled[i, j]:
                ax.imshow(shares[i, j].T, origin="lower", extent=[-extent, extent, -extent, extent], cmap="viridis",
                          norm=norm, interpolation="nearest")
            else:
                ax.text(0.5, 0.5, _NO_DATA, transform=ax.transAxes, ha="center", va="center", fontsize=9, color=_GREY)
            ax.set_xlim(-extent, extent)
            ax.set_ylim(-extent, extent)
            ax.set_aspect("equal")
            ax.set_xticks([-extent / 2, 0.0, extent / 2])  # nicht an den Rändern: die Beschriftungen der Nachbarfelder stoßen sonst aneinander
            ax.set_yticks([-extent / 2, 0.0, extent / 2])
            ax.tick_params(labelsize=8)
            if j == 0:
                ax.set_ylabel(f"{system_labels[i]}\nSubziel dy")
            if i == n_systems - 1:
                ax.set_xlabel("Subziel dx")
            ax.label_outer()
    fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=axes.ravel().tolist(), shrink=0.8,
                 label="Anteil der Subziele im Feld")
    fig.suptitle(f"Verteilung der Subziele im Agentenkoordinatensystem, {cell}")
    return fig
