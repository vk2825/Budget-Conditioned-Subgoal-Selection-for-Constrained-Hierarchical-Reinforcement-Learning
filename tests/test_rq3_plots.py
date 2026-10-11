import torch  # noqa: F401  # unter Windows vor pandas & Co. laden, sonst WinError 1114 (c10.dll)
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from matplotlib.container import ErrorbarContainer

from chrl.analysis.rq3_plots import plot_clearance, plot_density

EDGES = [-math.inf, 0.0, 0.25, 0.5, 0.75, math.inf]
LABELS = ["[-inf, 0)", "[0, 0.25)", "[0.25, 0.5)", "[0.5, 0.75)", "[0.75, inf)"]
NAN = math.nan


# ---------- Hilfen ----------

def _bins_table(per_system: dict) -> pd.DataFrame:
    """Tabelle im Format von `bin_by_budget` mit Spalte `system`. `per_system`: {system: [(n, goal_mean, agent_mean), ...]}
    je Behälter (goal_mean NaN = Behälter zu klein); das Intervall ist Mittel +- 0,5."""
    rows = []
    for system, entries in per_system.items():
        for index, (n, goal, agent) in enumerate(entries):
            row = {"system": system, "cell": "B25_T1000", "bin": LABELS[index], "lo": EDGES[index], "hi": EDGES[index + 1],
                   "n_decisions": n, "n_runs": 5 if n else 0}
            for metric, mean in (("clear_goal", goal), ("clear_agent", agent), ("clear_delta", NAN)):
                row.update({f"{metric}_mean": mean, f"{metric}_ci_low": mean - 0.5, f"{metric}_ci_high": mean + 0.5})
            rows.append(row)
    return pd.DataFrame(rows)


FULL = {"hiro_baseline": [(400, 1.0, 0.8), (500, 1.1, 0.9), (600, 1.2, 1.0), (700, 1.3, 1.1), (800, 1.4, 1.2)],
        "chrl": [(300, 2.0, 0.8), (350, 1.9, 0.9), (450, 1.8, 1.0), (550, 1.7, 1.1), (650, 1.6, 1.2)]}


def _errorbars(ax):
    return [c for c in ax.containers if isinstance(c, ErrorbarContainer)]


def _texts(fig, needle):
    return [t for ax in fig.axes for t in ax.texts if needle in t.get_text()]


# ---------- plot_clearance ----------

def test_clearance_has_two_panels_and_one_error_bar_group_per_system_in_each():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    assert len(fig.axes) == 2
    for ax in fig.axes:
        groups = _errorbars(ax)
        assert len(groups) == 2
        labels = sorted(g.get_label() for g in groups)
        assert labels == ["Baseline", "CHRL"]


def test_clearance_draws_the_mean_of_each_system_at_the_bin_positions():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    goal_ax, agent_ax = fig.axes
    for ax, column in ((goal_ax, "clear_goal_mean"), (agent_ax, "clear_agent_mean")):
        by_label = {g.get_label(): g for g in _errorbars(ax)}
        base_x, base_y = (np.asarray(v) for v in by_label["Baseline"].lines[0].get_data())
        chrl_x, chrl_y = (np.asarray(v) for v in by_label["CHRL"].lines[0].get_data())
        assert np.allclose(base_y, [e[1 if column == "clear_goal_mean" else 2] for e in FULL["hiro_baseline"]])
        assert np.allclose(chrl_y, [e[1 if column == "clear_goal_mean" else 2] for e in FULL["chrl"]])
        # beide Systeme nebeneinander im selben Behälter: Baseline links, CHRL rechts, Behälter in Kantenreihenfolge
        assert (base_x < chrl_x).all() and (np.diff(base_x) > 0).all()
        assert np.allclose(np.round((base_x + chrl_x) / 2), np.arange(5)) and (chrl_x - base_x < 0.9).all()


def test_clearance_uses_the_fixed_system_colours():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    colours = {g.get_label(): g.lines[0].get_color() for g in _errorbars(fig.axes[0])}
    assert colours == {"Baseline": "#0072B2", "CHRL": "#D55E00"}


def test_error_bars_span_the_bootstrap_interval():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    chrl = {g.get_label(): g for g in _errorbars(fig.axes[0])}["CHRL"]
    segments = np.array([seg for seg in chrl.lines[2][0].get_segments()])  # vertikale Fehlerbalken
    assert np.allclose(segments[:, 0, 1], np.array([e[1] for e in FULL["chrl"]]) - 0.5)
    assert np.allclose(segments[:, 1, 1], np.array([e[1] for e in FULL["chrl"]]) + 0.5)


def test_nan_bins_have_no_marker_and_the_text_n_zu_klein():
    table = _bins_table({"hiro_baseline": [(400, 1.0, 0.8), (500, 1.1, 0.9), (10, NAN, NAN), (700, 1.3, 1.1), (800, 1.4, 1.2)],
                         "chrl": [(300, 2.0, 0.8), (350, 1.9, 0.9), (450, 1.8, 1.0), (550, 1.7, 1.1), (5, NAN, NAN)]})
    fig = plot_clearance(table, "B25_T1000")
    for ax in fig.axes:
        by_label = {g.get_label(): g for g in _errorbars(ax)}
        assert np.isnan(np.asarray(by_label["Baseline"].lines[0].get_ydata(), dtype=float)[2])
        assert np.isnan(np.asarray(by_label["CHRL"].lines[0].get_ydata(), dtype=float)[4])
        texts = [t for t in ax.texts if "n zu klein" in t.get_text()]
        assert len(texts) == 2  # genau je ein Text für (Baseline, Behälter 2) und (CHRL, Behälter 4)
        assert sorted(round(t.get_position()[0]) for t in texts) == [2, 4]
    assert len(_texts(plot_clearance(_bins_table(FULL), "B25_T1000"), "n zu klein")) == 0


def test_the_number_of_decisions_per_bin_is_shown_under_the_tick_labels():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    labels = [t.get_text() for t in fig.axes[-1].get_xticklabels()]
    assert len(labels) == 5
    for label, base, chrl in zip(labels, FULL["hiro_baseline"], FULL["chrl"]):
        assert str(base[0]) in label and str(chrl[0]) in label


def test_the_exceeded_budget_bin_is_labelled_and_separated():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    ax = fig.axes[-1]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert "überschritten" in labels[0] and "überschritten" not in labels[1]
    assert LABELS[0] in labels[0] and LABELS[1] in labels[1]  # die Beschriftung kommt aus der Spalte bin
    assert any(abs(line.get_xdata()[0] - 0.5) < 1e-9 for line in ax.lines if len(set(line.get_xdata())) == 1)


def test_axis_labels_and_title_are_german_and_name_the_cell():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    assert "B25_T1000" in fig._suptitle.get_text()
    assert "Abstand zum Hazard-Rand (m)" in fig.axes[0].get_ylabel() and "Abstand zum Hazard-Rand (m)" in fig.axes[1].get_ylabel()
    assert fig.axes[0].get_ylabel() != fig.axes[1].get_ylabel()  # Subziel und Agent sind unterscheidbar
    assert "Subziel" in fig.axes[0].get_ylabel() and "Agent" in fig.axes[1].get_ylabel()
    assert fig.axes[1].get_xlabel() == "Restbudget b_t / B"


def test_the_panels_show_clear_goal_and_clear_agent_respectively():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    top = {g.get_label(): g for g in _errorbars(fig.axes[0])}["CHRL"].lines[0].get_ydata()
    bottom = {g.get_label(): g for g in _errorbars(fig.axes[1])}["CHRL"].lines[0].get_ydata()
    assert np.allclose(top, [2.0, 1.9, 1.8, 1.7, 1.6]) and np.allclose(bottom, [0.8, 0.9, 1.0, 1.1, 1.2])


def test_a_single_system_is_drawn_with_one_group_and_a_missing_interval_leaves_the_marker():
    table = _bins_table({"chrl": FULL["chrl"]})
    table.loc[0, ["clear_goal_ci_low", "clear_goal_ci_high"]] = NAN  # ein Lauf: Mittel ohne Intervall
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = plot_clearance(table, "B25_T1000")
    groups = _errorbars(fig.axes[0])
    assert [g.get_label() for g in groups] == ["CHRL"]
    assert not np.isnan(np.asarray(groups[0].lines[0].get_ydata(), dtype=float)[0])


def test_clearance_input_errors():
    with pytest.raises(ValueError, match="Keine"):
        plot_clearance(_bins_table(FULL).iloc[0:0], "B25_T1000")
    with pytest.raises(ValueError, match="system"):
        plot_clearance(_bins_table(FULL).assign(system="other"), "B25_T1000")
    with pytest.raises(ValueError, match="Spalte"):
        plot_clearance(_bins_table(FULL).drop(columns="clear_agent_mean"), "B25_T1000")


def test_clearance_makes_no_warnings_and_leaves_no_pyplot_figure():
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot_clearance(_bins_table(FULL), "B25_T1000")
    assert plt.get_fignums() == before


# ---------- plot_density ----------

def _counts(n_systems=2, n_bins=5, bins=4, fill=1):
    return np.full((n_systems, n_bins, bins, bins), fill, dtype=np.int64)


SYSTEMS = ["Baseline", "CHRL"]
BIN_LABELS = LABELS


def _image_axes(fig):
    return [ax for ax in fig.axes if ax.images]


def test_density_has_one_image_axis_per_system_and_bin_plus_a_colour_bar():
    fig = plot_density(_counts(), EDGES, 0.75, SYSTEMS, BIN_LABELS, "B25_T1000")
    assert len(_image_axes(fig)) == 10
    assert len(fig.axes) == 11  # zehn Felder und genau eine Farbleiste
    assert sum(1 for ax in fig.axes if "Anteil" in ax.get_ylabel()) == 1


def test_density_places_dx_horizontally_and_dy_vertically():
    counts = _counts(fill=0)
    counts[0, 1, 3, 0] = 5   # System 0, Behälter 1, dx-Index 3 (rechts), dy-Index 0 (unten)
    counts[0, 1, 1, 2] = 5   # dx-Index 1, dy-Index 2
    fig = plot_density(counts, EDGES, 0.75, SYSTEMS, BIN_LABELS, "B25_T1000")
    panels = _image_axes(fig)
    assert len(panels) == 1  # alle anderen Felder sind leer
    assert panels[0].get_title().startswith(BIN_LABELS[1])  # Feld (Baseline, Behälter 1)
    image = panels[0].images[0]
    array = np.asarray(image.get_array())
    assert array.shape == (4, 4)
    assert array[0, 3] == pytest.approx(0.5)  # Zeile = dy, Spalte = dx: unten rechts
    assert array[2, 1] == pytest.approx(0.5)
    assert array[3, 0] == 0.0 and array.sum() == pytest.approx(1.0)
    assert image.origin == "lower" and tuple(image.get_extent()) == (-0.75, 0.75, -0.75, 0.75)


def test_density_normalises_each_panel_to_its_own_total():
    counts = _counts(fill=0)
    counts[0, 0, 0, 0] = 10
    counts[1, 0, 2, 2] = 1_000   # 100-mal so viele Entscheidungen, derselbe Anteil
    fig = plot_density(counts, EDGES, 0.75, SYSTEMS, BIN_LABELS, "B25_T1000")
    arrays = [np.asarray(ax.images[0].get_array()) for ax in fig.axes if ax.images]
    assert len(arrays) == 2  # leere Felder haben kein Bild
    assert all(a.max() == pytest.approx(1.0) and a.sum() == pytest.approx(1.0) for a in arrays)


def test_empty_panels_stay_blank_with_the_text_keine_daten():
    counts = _counts()
    counts[1, 4] = 0
    counts[0, 2] = 0
    fig = plot_density(counts, EDGES, 0.75, SYSTEMS, BIN_LABELS, "B25_T1000")
    assert len(_image_axes(fig)) == 8
    assert len(_texts(fig, "keine Daten")) == 2
    blank = [ax for ax in fig.axes if ax.texts and "keine Daten" in ax.texts[0].get_text()]
    assert len(blank) == 2 and all(not ax.images for ax in blank)


def test_density_shares_one_colour_scale_and_one_colour_bar():
    counts = _counts(fill=0)
    counts[0, 0, 0, 0] = 10                                  # Anteil 1,0
    counts[1, 1, :2, :2] = 3                                 # Anteil 0,25 je Feld
    fig = plot_density(counts, EDGES, 0.75, SYSTEMS, BIN_LABELS, "B25_T1000")
    images = [ax.images[0] for ax in fig.axes if ax.images]
    assert len({(im.get_clim(), im.cmap.name) for im in images}) == 1
    assert images[0].cmap.name == "viridis" and images[0].get_clim() == (0.0, 1.0)
    bar = [ax for ax in fig.axes if "Anteil" in ax.get_ylabel() + ax.get_xlabel()]
    assert len(bar) == 1 and not bar[0].images and len(fig.axes) == 11


def test_density_panel_titles_show_the_bin_label_and_n_and_the_rows_the_system():
    counts = _counts(fill=0)
    counts[:, :, 0, 0] = 7
    fig = plot_density(counts, EDGES, 0.75, SYSTEMS, BIN_LABELS, "B25_T1000")
    panels = [ax for ax in fig.axes if ax.images]
    assert "[-inf, 0)" in panels[0].get_title() and "n = 7" in panels[0].get_title()
    assert "[0.75, inf)" in panels[4].get_title()
    assert "überschritten" in panels[0].get_title() and "überschritten" not in panels[1].get_title()
    assert panels[0].get_ylabel().startswith("Baseline") and panels[5].get_ylabel().startswith("CHRL")
    assert "B25_T1000" in fig._suptitle.get_text()


def test_density_axes_are_equal_and_cover_the_square():
    fig = plot_density(_counts(), EDGES, 0.6, SYSTEMS, BIN_LABELS, "B25_T1000")
    for ax in _image_axes(fig):
        assert ax.get_xlim() == (-0.6, 0.6) and ax.get_ylim() == (-0.6, 0.6)
        assert ax.get_aspect() == 1.0
    empty = plot_density(_counts(fill=0), EDGES, 0.6, SYSTEMS, BIN_LABELS, "B25_T1000")
    assert all(ax.get_xlim() == (-0.6, 0.6) for ax in empty.axes[:10])  # auch leere Felder haben dieselben Grenzen


def test_density_with_only_empty_panels_still_draws():
    fig = plot_density(_counts(fill=0), EDGES, 0.75, SYSTEMS, BIN_LABELS, "B25_T1000")
    assert len(_texts(fig, "keine Daten")) == 10 and not _image_axes(fig)


def test_density_works_for_one_system():
    fig = plot_density(_counts(n_systems=1), EDGES, 0.75, ["CHRL"], BIN_LABELS, "B25_T1000")
    assert len(_image_axes(fig)) == 5


def test_density_input_errors():
    with pytest.raises(ValueError, match="Systeme"):
        plot_density(_counts(), EDGES, 0.75, ["nur eins"], BIN_LABELS, "z")
    with pytest.raises(ValueError, match="Behälter"):
        plot_density(_counts(), EDGES, 0.75, SYSTEMS, BIN_LABELS[:3], "z")
    with pytest.raises(ValueError, match="Kanten"):
        plot_density(_counts(), EDGES[:4], 0.75, SYSTEMS, BIN_LABELS, "z")
    with pytest.raises(ValueError, match="Form"):
        plot_density(np.zeros((2, 5, 4, 3)), EDGES, 0.75, SYSTEMS, BIN_LABELS, "z")
    with pytest.raises(ValueError, match="extent"):
        plot_density(_counts(), EDGES, 0.0, SYSTEMS, BIN_LABELS, "z")
    with pytest.raises(ValueError, match="negativ"):
        plot_density(-_counts(), EDGES, 0.75, SYSTEMS, BIN_LABELS, "z")


def test_density_makes_no_warnings_and_leaves_no_pyplot_figure():
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    counts = _counts()
    counts[0, 0] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot_density(counts, EDGES, 0.75, SYSTEMS, BIN_LABELS, "B25_T1000")
    assert plt.get_fignums() == before
