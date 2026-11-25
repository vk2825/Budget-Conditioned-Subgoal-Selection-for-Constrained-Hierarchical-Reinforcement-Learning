import torch  # noqa: F401  # unter Windows vor pandas & Co. laden, sonst WinError 1114 (c10.dll)
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from matplotlib.container import ErrorbarContainer

from chrl.analysis.rq3_plots import plot_clearance, plot_density

EDGES = [-math.inf, 0.0, 0.25, 0.5, 0.75, 1.0, math.inf]  # wie configs/rq3_rule.yaml
LABELS = ["[-inf, 0)", "[0, 0.25)", "[0.25, 0.5)", "[0.5, 0.75)", "[0.75, 1)", "[1, inf)"]
N_BINS = len(LABELS)
SHOWN = ["< 0", "[0; 0,25)", "[0,25; 0,5)", "[0,5; 0,75)", "[0,75; 1)", "≥ 1"]  # Schreibweise wie im Text der Arbeit
NAN = math.nan


# ---------- Hilfen ----------

def _bins_table(per_system: dict, runs: dict | None = None) -> pd.DataFrame:
    """Tabelle im Format von `bin_by_budget` mit Spalte `system`. `per_system`: {system: [(n, goal_mean, agent_mean), ...]}
    je Behälter (goal_mean NaN = Behälter zu klein); das Intervall ist Mittel +- 0,5. `runs`: Zahl der Läufe je System
    (Vorgabe 5, bei n = 0 immer 0)."""
    rows = []
    for system, entries in per_system.items():
        for index, (n, goal, agent) in enumerate(entries):
            row = {"system": system, "cell": "B25_T1000", "bin": LABELS[index], "lo": EDGES[index], "hi": EDGES[index + 1],
                   "n_decisions": n, "n_runs": (runs or {}).get(system, 5) if n else 0}
            for metric, mean in (("clear_goal", goal), ("clear_agent", agent), ("clear_delta", NAN)):
                row.update({f"{metric}_mean": mean, f"{metric}_ci_low": mean - 0.5, f"{metric}_ci_high": mean + 0.5})
            rows.append(row)
    return pd.DataFrame(rows)


FULL = {"hiro_baseline": [(400, 1.0, 0.8), (500, 1.1, 0.9), (600, 1.2, 1.0), (700, 1.3, 1.1), (800, 1.4, 1.2),
                          (900, 1.5, 1.3)],
        "chrl": [(300, 2.0, 0.8), (350, 1.9, 0.9), (450, 1.8, 1.0), (550, 1.7, 1.1), (650, 1.6, 1.2), (750, 1.5, 1.3)]}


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
        assert np.allclose(np.round((base_x + chrl_x) / 2), np.arange(N_BINS)) and (chrl_x - base_x < 0.9).all()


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
    table = _bins_table({"hiro_baseline": [(400, 1.0, 0.8), (500, 1.1, 0.9), (10, NAN, NAN), (700, 1.3, 1.1), (800, 1.4, 1.2),
                                           (900, 1.5, 1.3)],
                         "chrl": [(300, 2.0, 0.8), (350, 1.9, 0.9), (450, 1.8, 1.0), (550, 1.7, 1.1), (5, NAN, NAN),
                                  (750, 1.5, 1.3)]})
    fig = plot_clearance(table, "B25_T1000")
    for ax in fig.axes:
        by_label = {g.get_label(): g for g in _errorbars(ax)}
        assert np.isnan(np.asarray(by_label["Baseline"].lines[0].get_ydata(), dtype=float)[2])
        assert np.isnan(np.asarray(by_label["CHRL"].lines[0].get_ydata(), dtype=float)[4])
        texts = [t for t in ax.texts if "n zu klein" in t.get_text()]
        assert len(texts) == 2  # genau je ein Text für (Baseline, Behälter 2) und (CHRL, Behälter 4)
        assert sorted(round(t.get_position()[0]) for t in texts) == [2, 4]
    assert len(_texts(plot_clearance(_bins_table(FULL), "B25_T1000"), "n zu klein")) == 0


def test_the_number_of_decisions_and_runs_per_bin_is_shown_under_the_tick_labels():
    fig = plot_clearance(_bins_table(FULL, runs={"hiro_baseline": 5, "chrl": 3}), "B25_T1000")
    labels = [t.get_text() for t in fig.axes[-1].get_xticklabels()]
    assert len(labels) == N_BINS
    for label, base, chrl in zip(labels, FULL["hiro_baseline"], FULL["chrl"]):
        assert f"Baseline: {base[0]}\n" in label and f"CHRL: {chrl[0]}\n" in label and label.endswith("(5 / 3 L.)")


def test_a_bin_without_decisions_shows_zero_decisions_and_zero_runs():
    entries = {system: [(0, NAN, NAN)] + values[1:] for system, values in FULL.items()}
    labels = [t.get_text() for t in plot_clearance(_bins_table(entries), "B25_T1000").axes[-1].get_xticklabels()]
    assert "Baseline: 0\n" in labels[0] and "CHRL: 0\n" in labels[0] and labels[0].endswith("(0 L.)")
    assert labels[1].endswith("(5 L.)")  # gleiche Zahl bei beiden Systemen steht nur einmal


def test_the_exceeded_budget_bin_is_labelled_and_separated():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    ax = fig.axes[-1]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert "überschritten" in labels[0] and "überschritten" not in labels[1]
    assert SHOWN[0] in labels[0] and SHOWN[1] in labels[1]
    assert any(abs(line.get_xdata()[0] - 0.5) < 1e-9 for line in ax.lines if len(set(line.get_xdata())) == 1)


def test_the_cost_free_bin_is_labelled_and_separated():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    ax = fig.axes[-1]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert "noch keine Kosten" in labels[-1] and SHOWN[-1] in labels[-1]
    assert not any("noch keine Kosten" in label for label in labels[:-1])
    divider = N_BINS - 1.5  # Linie zwischen [0.75, 1) und [1, inf)
    assert any(abs(line.get_xdata()[0] - divider) < 1e-9 for line in ax.lines if len(set(line.get_xdata())) == 1)


def test_axis_labels_and_title_are_german_and_name_the_cell():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    assert fig._suptitle.get_text().endswith("B = 25, T = 1000")
    assert "Abstand zum Hazard-Rand (m)" in fig.axes[0].get_ylabel() and "Abstand zum Hazard-Rand (m)" in fig.axes[1].get_ylabel()
    assert fig.axes[0].get_ylabel() != fig.axes[1].get_ylabel()  # Subziel und Agent sind unterscheidbar
    assert "Subziel" in fig.axes[0].get_ylabel() and "Agent" in fig.axes[1].get_ylabel()
    assert fig.axes[1].get_xlabel().startswith("Restbudget $b_t / B$")


def test_the_panels_show_clear_goal_and_clear_agent_respectively():
    fig = plot_clearance(_bins_table(FULL), "B25_T1000")
    top = {g.get_label(): g for g in _errorbars(fig.axes[0])}["CHRL"].lines[0].get_ydata()
    bottom = {g.get_label(): g for g in _errorbars(fig.axes[1])}["CHRL"].lines[0].get_ydata()
    assert np.allclose(top, [2.0, 1.9, 1.8, 1.7, 1.6, 1.5]) and np.allclose(bottom, [0.8, 0.9, 1.0, 1.1, 1.2, 1.3])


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
    with pytest.raises(ValueError, match="n_runs"):
        plot_clearance(_bins_table(FULL).drop(columns="n_runs"), "B25_T1000")


def test_clearance_refuses_a_table_with_more_than_one_cell():
    table = _bins_table(FULL)
    two = pd.concat([table, table.assign(cell="B25_T500")], ignore_index=True)
    with pytest.raises(ValueError, match="cell"):
        plot_clearance(two, "B25_T1000")
    plot_clearance(table.drop(columns="cell"), "B25_T1000")  # ohne Spalte cell: eine Zelle angenommen


def test_clearance_makes_no_warnings_and_leaves_no_pyplot_figure():
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot_clearance(_bins_table(FULL), "B25_T1000")
    assert plt.get_fignums() == before


# ---------- Lesbarkeit in der Arbeit ----------

def _all_texts(fig):
    texts = [fig._suptitle.get_text()]
    for ax in fig.axes:
        texts += [ax.get_title(), ax.get_xlabel(), ax.get_ylabel()] + [t.get_text() for t in ax.texts]
        texts += [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels()]
    return texts


def test_no_raw_names_appear_in_either_figure():
    for fig in (plot_clearance(_bins_table(FULL), "B25_T1000"), _density(_counts())):
        fig.canvas.draw()  # erst danach stehen die Tick-Beschriftungen fest
        joined = " ".join(_all_texts(fig))
        assert "inf" not in joined and "B25_T1000" not in joined and "0.375" not in joined and "0.25" not in joined


def test_an_unknown_cell_name_is_shown_unchanged():
    table = _bins_table(FULL).drop(columns="cell")
    assert plot_clearance(table, "Pilotzelle")._suptitle.get_text().endswith("Pilotzelle")


def test_density_tick_labels_use_the_decimal_comma():
    fig = _density(_counts(), extent=0.75)
    fig.canvas.draw()
    ax = _image_axes(fig)[-N_BINS]  # untere Zeile, linkes Feld: mit beiden Tick-Beschriftungen
    assert [t.get_text() for t in ax.get_xticklabels()] == ["−0,375", "0", "0,375"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["−0,375", "0", "0,375"]


def test_the_figures_stay_readable_at_text_width():
    """Bei Einbau auf Textbreite (6,1 Zoll) bleibt jede Schrift mindestens etwa 6 pt groß."""
    for fig in (plot_clearance(_bins_table(FULL), "B25_T1000"), _density(_counts())):
        fig.canvas.draw()
        scale = 6.1 / fig.get_figwidth()
        sizes = [t.get_fontsize() for ax in fig.axes for t in
                 [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts, *ax.get_xticklabels(), *ax.get_yticklabels()]
                 if t.get_text()]
        assert min(sizes) * scale >= 5.9


# ---------- plot_density ----------

def _counts(n_systems=2, n_bins=N_BINS, bins=4, fill=1):
    return np.full((n_systems, n_bins, bins, bins), fill, dtype=np.int64)


SYSTEMS = ["Baseline", "CHRL"]
BIN_LABELS = LABELS


def _density(counts, edges=EDGES, extent=0.75, systems=SYSTEMS, labels=BIN_LABELS, cell="B25_T1000", valid=None,
             n_runs=None):
    """plot_density mit Vorgabe: alle Felder gültig, 5 Läufe je Feld."""
    shape = np.asarray(counts).shape[:2]
    valid = np.ones(shape, dtype=bool) if valid is None else valid
    n_runs = np.full(shape, 5) if n_runs is None else n_runs
    return plot_density(counts, edges, extent, systems, labels, cell, valid=valid, n_runs=n_runs)


def _image_axes(fig):
    return [ax for ax in fig.axes if ax.images]


def test_density_has_one_image_axis_per_system_and_bin_plus_a_colour_bar():
    fig = _density(_counts())
    assert len(_image_axes(fig)) == 2 * N_BINS
    assert len(fig.axes) == 2 * N_BINS + 1  # die Felder und genau eine Farbleiste
    assert sum(1 for ax in fig.axes if "Anteil" in ax.get_ylabel()) == 1


def test_density_places_dx_horizontally_and_dy_vertically():
    counts = _counts(fill=0)
    counts[0, 1, 3, 0] = 5   # System 0, Behälter 1, dx-Index 3 (rechts), dy-Index 0 (unten)
    counts[0, 1, 1, 2] = 5   # dx-Index 1, dy-Index 2
    fig = _density(counts)
    panels = _image_axes(fig)
    assert len(panels) == 1  # alle anderen Felder sind leer
    assert panels[0].get_title().startswith(SHOWN[1])  # Feld (Baseline, Behälter 1)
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
    fig = _density(counts)
    arrays = [np.asarray(ax.images[0].get_array()) for ax in fig.axes if ax.images]
    assert len(arrays) == 2  # leere Felder haben kein Bild
    assert all(a.max() == pytest.approx(1.0) and a.sum() == pytest.approx(1.0) for a in arrays)


def test_empty_panels_stay_blank_with_the_text_keine_daten():
    counts = _counts()
    counts[1, 4] = 0
    counts[0, 2] = 0
    fig = _density(counts)
    assert len(_image_axes(fig)) == 2 * N_BINS - 2
    assert len(_texts(fig, "keine Daten")) == 2
    blank = [ax for ax in fig.axes if ax.texts and "keine Daten" in ax.texts[0].get_text()]
    assert len(blank) == 2 and all(not ax.images for ax in blank)


def test_density_shares_one_colour_scale_and_one_colour_bar():
    counts = _counts(fill=0)
    counts[0, 0, 0, 0] = 10                                  # Anteil 1,0
    counts[1, 1, :2, :2] = 3                                 # Anteil 0,25 je Feld
    fig = _density(counts)
    images = [ax.images[0] for ax in fig.axes if ax.images]
    assert len({(im.get_clim(), im.cmap.name) for im in images}) == 1
    assert images[0].cmap.name == "viridis" and images[0].get_clim() == (0.0, 1.0)
    bar = [ax for ax in fig.axes if "Anteil" in ax.get_ylabel() + ax.get_xlabel()]
    assert len(bar) == 1 and not bar[0].images and len(fig.axes) == 2 * N_BINS + 1


def test_density_panel_titles_show_the_bin_label_decisions_and_runs_and_the_rows_the_system():
    counts = _counts(fill=0)
    counts[:, :, 0, 0] = 7
    n_runs = np.array([[5, 4, 5, 5, 5, 5], [3, 5, 5, 5, 5, 5]])
    fig = _density(counts, n_runs=n_runs)
    panels = [ax for ax in fig.axes if ax.images]
    assert SHOWN[0] in panels[0].get_title() and "n = 7\n5 Läufe" in panels[0].get_title()
    assert "n = 7\n4 Läufe" in panels[1].get_title() and "n = 7\n3 Läufe" in panels[N_BINS].get_title()
    assert SHOWN[N_BINS - 1] in panels[N_BINS - 1].get_title()
    assert "überschritten" in panels[0].get_title() and "überschritten" not in panels[1].get_title()
    assert "noch keine Kosten" in panels[N_BINS - 1].get_title()
    assert not any("noch keine Kosten" in ax.get_title() for ax in panels[:N_BINS - 1])
    assert panels[0].get_ylabel().startswith("Baseline") and panels[N_BINS].get_ylabel().startswith("CHRL")
    assert fig._suptitle.get_text().endswith("B = 25, T = 1000")


def test_panels_below_the_rule_minimum_are_masked_with_n_zu_klein():
    counts = _counts()
    valid = np.ones((2, N_BINS), dtype=bool)
    valid[0, 0] = valid[1, 3] = False
    n_runs = np.full((2, N_BINS), 5)
    n_runs[0, 0] = 2
    fig = _density(counts, valid=valid, n_runs=n_runs)
    assert len(_image_axes(fig)) == 2 * N_BINS - 2
    masked = [ax for ax in fig.axes if any("n zu klein" in t.get_text() for t in ax.texts)]
    assert len(masked) == 2 and all(not ax.images for ax in masked)
    assert "n = 16\n2 Läufe" in masked[0].get_title()  # die Zahlen stehen auch im maskierten Feld
    assert len(_texts(fig, "keine Daten")) == 0


def test_masked_panels_do_not_set_the_shared_colour_scale():
    counts = _counts(fill=0)
    counts[0, 0, 0, 0] = 10                                  # Anteil 1,0, aber zu wenige Daten
    counts[1, 1, :2, :2] = 3                                 # Anteil 0,25 je Feld, gültig
    valid = np.ones((2, N_BINS), dtype=bool)
    valid[0, 0] = False
    fig = _density(counts, valid=valid)
    images = [ax.images[0] for ax in fig.axes if ax.images]
    assert len(images) == 1 and images[0].get_clim() == (0.0, 0.25)
    bar = [ax for ax in fig.axes if "Anteil" in ax.get_ylabel()][0]
    assert bar.get_ylim()[1] == pytest.approx(0.25)


def test_density_with_only_masked_panels_still_draws():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = _density(_counts(), valid=np.zeros((2, N_BINS), dtype=bool))
    assert not _image_axes(fig) and len(_texts(fig, "n zu klein")) == 2 * N_BINS


def test_density_axes_are_equal_and_cover_the_square():
    fig = _density(_counts(), extent=0.6)
    for ax in _image_axes(fig):
        assert ax.get_xlim() == (-0.6, 0.6) and ax.get_ylim() == (-0.6, 0.6)
        assert ax.get_aspect() == 1.0
    empty = _density(_counts(fill=0), extent=0.6)
    assert all(ax.get_xlim() == (-0.6, 0.6) for ax in empty.axes[:2 * N_BINS])  # auch leere Felder haben dieselben Grenzen


def test_density_with_only_empty_panels_still_draws():
    fig = _density(_counts(fill=0))
    assert len(_texts(fig, "keine Daten")) == 2 * N_BINS and not _image_axes(fig)


def test_density_works_for_one_system():
    fig = _density(_counts(n_systems=1), systems=["CHRL"])
    assert len(_image_axes(fig)) == N_BINS


def test_density_input_errors():
    with pytest.raises(ValueError, match="Systeme"):
        _density(_counts(), systems=["nur eins"], cell="z")
    with pytest.raises(ValueError, match="Behälter"):
        _density(_counts(), labels=BIN_LABELS[:3], cell="z")
    with pytest.raises(ValueError, match="Kanten"):
        _density(_counts(), edges=EDGES[:4], cell="z")
    with pytest.raises(ValueError, match="Form"):
        _density(np.zeros((2, N_BINS, 4, 3)), cell="z")
    with pytest.raises(ValueError, match="extent"):
        _density(_counts(), extent=0.0, cell="z")
    with pytest.raises(ValueError, match="negativ"):
        _density(-_counts(), cell="z")
    with pytest.raises(ValueError, match="valid"):
        _density(_counts(), valid=np.ones((2, N_BINS - 1), dtype=bool))
    with pytest.raises(ValueError, match="valid"):
        _density(_counts(), valid=np.ones((2, N_BINS)))  # Zahlen statt true/false
    with pytest.raises(ValueError, match="n_runs"):
        _density(_counts(), n_runs=np.full((1, N_BINS), 5))
    with pytest.raises(TypeError):
        plot_density(_counts(), EDGES, 0.75, SYSTEMS, BIN_LABELS, "z")  # valid und n_runs sind Pflicht


def test_density_makes_no_warnings_and_leaves_no_pyplot_figure():
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    counts = _counts()
    counts[0, 0] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _density(counts)
    assert plt.get_fignums() == before
