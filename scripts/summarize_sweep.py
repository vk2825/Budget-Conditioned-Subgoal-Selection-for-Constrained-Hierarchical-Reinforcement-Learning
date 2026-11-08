"""Sweep-Ergebnisse zu Tabellen für RQ1 und RQ2 zusammenfassen (Regel: configs/sweep_analysis.yaml).

Liest `eval_summary.json` aller Läufe der Matrix aus `--runs-dir` und schreibt nach `--out-dir`: `sweep_runs.csv`
(Status und Kennzahlen je Lauf), `sweep_cells.csv` (je Zelle und System Mittel mit Bootstrap- und t-Intervall) und
`sweep_paired.csv` (je Zelle Differenz CHRL minus Baseline mit beiden Intervallen, Effektgröße und Effekturteil nach
`effect_interval` der Regel) und `sweep_scaling.csv` (RQ2-Skalierungstest: je Paar der Regel `scaling_pairs` die Differenz
der Differenzen zwischen zwei Zellen, seed-gepaart, für alle Kennzahlen; die Spalte `primary` markiert die primäre
Kennzahl). Beide Tabellen tragen `role` (`primär`, `Begleiter` oder `beschreibend`) und `reading` (Deutung des Effekts
in Worten, unter Beachtung der Richtung `better` je Kennzahl) und enden mit `n_expected_pairs` (Paare laut Matrix) und
`complete` (alle diese Paare gültig; `incomplete` misst dagegen nur gegen `min_seeds`). Nicht vorhandene Werte (NaN) stehen als
leeres CSV-Feld.

Mit der Regel des Folgeexperiments (configs/overshoot_analysis.yaml, Matrix configs/sweep_overshoot.yaml) kommt die Kennzahl
`overshoot` (mittlere Überschreitung des Budgets je Episode, aus `eval_episodes.csv`) in die Tabellen. Der Block `constraint`
der Regel fügt `sweep_cells.csv` die Spalte `constraint_met` hinzu und setzt die Deutung der primären Kennzahl auf
`nicht vergleichbar`, wenn in der Zelle eines der beiden Systeme die Bedingung verfehlt; die Konsole nennt die Bedingung je
System und Zelle. Mit Block tragen `sweep_paired.csv` und `sweep_scaling.csv` die Spalte `comparable` (das Tor: False in den
Zeilen der primären Kennzahl, deren Zelle die Bedingung verfehlt); `effect` bleibt die reine Statistik, die Konsole schreibt in
solchen Zeilen "Effekt: nicht bewertet (Bedingung verfehlt)". Der Schlüssel `scaling_primary: false` der Regel macht die
Skalierungszeile der primären Kennzahl beschreibend (Rolle, Konsole, Exit-Code; Spalte `primary` dann überall False).
Ohne `overshoot`, ohne Block und ohne `scaling_primary` sind Tabellen und Konsolenausgabe die des Hauptsweeps.

Das vorab festgelegte Urteil (Effekt ja/nein) gilt nur für `primary_metric` der Regel in `rq1_cell` und für die primäre
Kennzahl der Skalierung. Die Sicherheitsbegleiter (`safety_metrics`) zeigen auf der Konsole ebenfalls Effekt und Deutung,
aber ausdrücklich als `beschreibend`.

Der Exit-Code bedeutet nur die Vollständigkeit der Zellen (wie im Hauptsweep); eine verfehlte Gültigkeitsbedingung ändert ihn
nicht, sie steht in `constraint_met`, `comparable` und in der Deutung `nicht vergleichbar`.

Exit-Code 0: vollständig (alle Läufe gültig, keine unvollständige Zelle, kein unvollständiges Paar und keine
unvollständige Skalierungszeile der primären Kennzahl; mit `--allow-incomplete` auch sonst).
Exit-Code 1: unvollständig oder teilweise fehlgeschlagen (Läufe nicht gültig, Zellen oder Paare mit zu wenigen Seeds,
Skalierungszeile der primären Kennzahl mit zu wenigen Seeds, die in allen vier Läufen gültig sind).
Exit-Code 2: Abbruch (Regel oder Matrix unlesbar, eine Zelle der Regel steht nicht in der Matrix, `primary_metric` oder
`safety_metrics` passen nicht zu `metrics`, `better` passt nicht zu `metrics`, doppelter Paarname, Block `constraint` falsch oder
ohne `limit_frac`, kein einziger Laufordner), Traceback auf stderr; es
bleibt keine Ausgabedatei zurück.
"""
import argparse
import sys
import traceback
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.sweep_tables import (BETTER_DIRECTIONS, COMPARABLE, CONSTRAINT_MET, add_completeness, cell_table,
                                        constraint_settings, label_paired, label_scaling, load_sweep, paired_difference, scaling_difference,
                                        scaling_is_primary)

REPO = Path(__file__).resolve().parents[1]
OUTPUT_FILES = ("sweep_runs.csv", "sweep_cells.csv", "sweep_paired.csv", "sweep_scaling.csv")


def _format(row: pd.Series) -> str:
    if row["n_seeds"] == 0:
        return "keine gültigen Läufe"
    interval = "" if pd.isna(row["ci_low"]) else f" [{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
    return f"{row['mean']:.2f}{interval} (n={row['n_seeds']}/{row['n_expected']})"


def _intervals(row: pd.Series) -> str:
    """t- und Bootstrap-Intervall einer Zeile (nur die vorhandenen), jeweils mit vorangestelltem Komma."""
    return "".join(f", {name} [{row[low]:+.2f}, {row[high]:+.2f}]"
                   for name, low, high in (("t", "ci_t_low", "ci_t_high"), ("Bootstrap", "ci_low", "ci_high"))
                   if not pd.isna(row[low]))


def _metric_roles(rule: dict, scaling: bool = False) -> list[tuple[str, str]]:
    """Die primäre Kennzahl zuerst, danach die Sicherheitsbegleiter; weitere Kennzahlen aus `metrics` kommen nicht vor.
    Für die Skalierung (`scaling`) ist die primäre Kennzahl mit `scaling_primary: false` beschreibend."""
    primary = "beschreibend" if scaling and not scaling_is_primary(rule) else "primär"
    return [(rule["primary_metric"], primary)] + [(metric, "Begleiter") for metric in rule["safety_metrics"]]


def _gated(row: pd.Series) -> bool:
    """Die Zeile ist durch die Bedingung gesperrt (`comparable` False; die Spalte gibt es nur mit Block `constraint`)."""
    return COMPARABLE in row.index and not row[COMPARABLE]


def _effect(row: pd.Series, note: str) -> str:
    """"ja"/"nein" mit Zusatz (`note`, z. B. "t-Intervall"), in gesperrten Zeilen stattdessen "nicht bewertet"."""
    if _gated(row):
        return "nicht bewertet (Bedingung verfehlt)"
    return f"{'ja' if row['effect'] else 'nein'} ({note})"


def _verdict(row: pd.Series, rule: dict, primary: bool) -> str:
    """Effektgröße und Effekt (ja/nein, nach dem Intervall der Regel); bei den Begleitern ausdrücklich als beschreibend."""
    size = "g = n/a" if pd.isna(row["hedges_g"]) else f"g = {row['hedges_g']:.2f}"
    note = f"{rule['effect_interval']}-Intervall" + ("" if primary else ", beschreibend")
    return f"{size}, Effekt: {_effect(row, note)}"


def _print_scaling(scaling: pd.DataFrame, rule: dict) -> None:
    print("RQ2, Skalierung (Differenz der Differenzen: CHRL minus Baseline in Zelle b minus in Zelle a):")
    for pair in rule["scaling_pairs"]:
        a, b = pair["a"], pair["b"]
        for metric, label in _metric_roles(rule, scaling=True):
            row = scaling[(scaling["pair"] == pair["name"]) & (scaling["metric"] == metric)].iloc[0]
            head = f"{pair['name']} {metric} ({label}):"
            reading = f"Deutung: {row['reading']}"
            if row["n_pairs"] == 0:
                print(f"  {head} {reading}" if label == "primär" else f"    {head} {reading}")
            elif label == "primär":
                print(f"  {head} Differenz in a (B={a['budget']:g} T={a['episode_len']}) {row['mean_diff_a']:+.2f}"
                      f" | Differenz in b (B={b['budget']:g} T={b['episode_len']}) {row['mean_diff_b']:+.2f}"
                      f" | Differenz der Differenzen {row['mean_dod']:+.2f}{_intervals(row)}, {_verdict(row, rule, True)}"
                      f" ({row['n_pairs']} Paare{', unvollständig' if row['incomplete'] else ''}) | {reading}")
            else:
                print(f"    {head} Differenz in a {row['mean_diff_a']:+.2f} | Differenz in b {row['mean_diff_b']:+.2f}"
                      f" | Differenz der Differenzen {row['mean_dod']:+.2f}"
                      f" | Effekt: {_effect(row, 'beschreibend')} | {reading}")


def _print_constraint(cells: pd.DataFrame, rule: dict) -> None:
    """Die Bedingung des Blocks `constraint` je System und Zelle: Mittel der Kennzahl gegen die Grenze, erfüllt oder verfehlt."""
    settings = constraint_settings(rule)
    metric, frac, tolerance = settings["metric"], settings["limit_frac"], settings["tolerance"]
    print(f"Bedingung ({metric} höchstens {tolerance:g} * {frac:g} * B; nur bei erfüllter Bedingung sind die Systeme "
          f"vergleichbar):")
    for _, row in cells[cells["metric"] == metric].drop_duplicates(["system", "budget", "episode_len"]).iterrows():
        mean = "n/a" if pd.isna(row["mean"]) else f"{row['mean']:.2f}"
        print(f"  {row['system']} B={row['budget']:g} T={row['episode_len']}: {'erfüllt' if row[CONSTRAINT_MET] else 'verfehlt'}"
              f" ({metric} {mean}, Grenze {tolerance * frac * row['budget']:.2f}, n={row['n_seeds']}/{row['n_expected']})")


def _print_summary(runs: pd.DataFrame, cells: pd.DataFrame, paired: pd.DataFrame, scaling: pd.DataFrame, rule: dict) -> None:
    counts = runs["status"].value_counts()
    print("Läufe:", ", ".join(f"{status} {counts.get(status, 0)}" for status in ("ok", "missing", "corrupt", "stale", "mismatch")),
          f"(erwartet {len(runs)})")
    for _, run in runs[runs["status"] != "ok"].iterrows():
        print(f"  {run['run_id']}: {run['status']} ({run['reason']})")
    unfinished = cells[cells["incomplete"]].drop_duplicates(["system", "budget", "episode_len"])
    if len(unfinished):
        print(f"unvollständige Zellen (weniger als {rule['min_seeds']} gültige Seeds):")
        for _, cell in unfinished.iterrows():
            print(f"  {cell['system']} B={cell['budget']:g} T={cell['episode_len']}: {cell['n_seeds']}/{cell['n_expected']}")
    else:
        print("alle Zellen vollständig")
    if constraint_settings(rule) is not None:
        _print_constraint(cells, rule)
    rq1 = rule["rq1_cell"]
    select = lambda table: (table["budget"] == rq1["budget"]) & (table["episode_len"] == rq1["episode_len"])
    print(f"RQ1, Zelle B={rq1['budget']:g} T={rq1['episode_len']}:")
    # die primäre Kennzahl zuerst; die Sicherheitsbegleiter danach, mit Effekt, aber als beschreibend (weitere Kennzahlen
    # entfallen hier)
    for metric, label in _metric_roles(rule):
        parts = [f"{system} {_format(cells[select(cells) & (cells['system'] == system) & (cells['metric'] == metric)].iloc[0])}"
                 for system in ("hiro_baseline", "chrl")]
        diff = paired[select(paired) & (paired["metric"] == metric)].iloc[0]
        change = ("" if diff["n_pairs"] == 0 else
                  f" | CHRL minus Baseline {diff['mean_diff']:+.2f}{_intervals(diff)}, {_verdict(diff, rule, label == 'primär')}"
                  f" ({diff['n_pairs']} Paare)")
        print(f"  {metric} ({label}): {parts[0]} | {parts[1]}{change} | Deutung: {diff['reading']}")
    _print_scaling(scaling, rule)


def _remove_outputs(out_dir: Path) -> None:
    for name in OUTPUT_FILES:
        (out_dir / name).unlink(missing_ok=True)


def _check_rule_cells(rule: dict, matrix: dict) -> None:
    """Jede Zelle der Fragestellungen (`rq1_cell`, `rq2_budget_cells`, `rq2_length_cells`) muss in der Matrix stehen."""
    cells = {(float(c["budget"]), int(c["episode_len"])) for c in matrix["cells"]}
    named = [("rq1_cell", rule["rq1_cell"])] + [(key, cell) for key in ("rq2_budget_cells", "rq2_length_cells")
                                                 for cell in rule[key]]
    wrong = [f"{key} B={cell['budget']} T={cell['episode_len']}" for key, cell in named
             if (float(cell["budget"]), int(cell["episode_len"])) not in cells]
    if wrong:
        raise ValueError(f"Zellen der Regel stehen nicht in der Matrix: {'; '.join(wrong)}")


def _check_rule_better(rule: dict) -> None:
    """`better` ordnet jeder Kennzahl aus `metrics` genau eine Richtung (`higher` oder `lower`) zu: die Schlüssel sind genau
    die `metrics`, die Werte nur `higher` oder `lower`."""
    better, metrics = rule.get("better"), rule["metrics"]
    if not isinstance(better, dict):
        raise ValueError(f"better fehlt oder ist keine Zuordnung Kennzahl -> {'/'.join(BETTER_DIRECTIONS)}: {better!r}")
    if set(better) != set(metrics):
        raise ValueError(f"better: Schlüssel {sorted(better)} sind nicht genau die metrics {sorted(metrics)}")
    if wrong := {metric: value for metric, value in better.items() if value not in BETTER_DIRECTIONS}:
        raise ValueError(f"better: nur {' oder '.join(BETTER_DIRECTIONS)} erlaubt, gefunden {wrong}")


def _check_rule_roles(rule: dict, matrix: dict) -> None:
    """Kennzahlen und Skalierungspaare der Regel müssen stimmig sein.

    `primary_metric` steht in `metrics`; `safety_metrics` ist eine Teilmenge von `metrics` und enthält `primary_metric`
    nicht; jede Zelle (a und b) der `scaling_pairs` steht in der Matrix; die Paarnamen sind eindeutig.
    """
    metrics, primary, safety = rule["metrics"], rule["primary_metric"], rule["safety_metrics"]
    if primary not in metrics:
        raise ValueError(f"primary_metric {primary!r} steht nicht in metrics {metrics}")
    if unknown := [m for m in safety if m not in metrics]:
        raise ValueError(f"safety_metrics ist keine Teilmenge von metrics: {unknown} fehlen in {metrics}")
    if primary in safety:
        raise ValueError(f"safety_metrics enthält die primäre Kennzahl {primary!r}")
    cells = {(float(c["budget"]), int(c["episode_len"])) for c in matrix["cells"]}
    names = [pair["name"] for pair in rule["scaling_pairs"]]
    if doubled := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"scaling_pairs: Name doppelt vergeben: {doubled}")
    wrong = [f"scaling_pairs {pair['name']} {side} B={pair[side]['budget']} T={pair[side]['episode_len']}"
             for pair in rule["scaling_pairs"] for side in ("a", "b")
             if (float(pair[side]["budget"]), int(pair[side]["episode_len"])) not in cells]
    if wrong:
        raise ValueError(f"Zellen der Regel stehen nicht in der Matrix: {'; '.join(wrong)}")


def summarize(args: argparse.Namespace) -> int:
    _remove_outputs(args.out_dir)  # schlägt das fehl (z. B. Datei in Excel offen), ist das ein Abbruch mit Exit-Code 2
    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    matrix = yaml.safe_load(args.matrix.read_text(encoding="utf-8"))
    _check_rule_cells(rule, matrix)  # vor jeder Rechnung: sonst bricht die Ausgabe erst nach dem Schreiben ab
    _check_rule_roles(rule, matrix)
    _check_rule_better(rule)
    scaling_is_primary(rule)  # kein bool: Abbruch vor jeder Rechnung
    constraint_settings(rule)  # Block constraint ohne limit_frac (Pilot noch nicht ausgewertet) bricht hier ab, ohne Ausgabe
    if not args.runs_dir.is_dir():
        raise FileNotFoundError(f"{args.runs_dir} ist kein Ordner")
    runs = load_sweep(args.runs_dir, matrix, rule)
    if (runs["status"] == "missing").all() and not any((args.runs_dir / run_id).is_dir() for run_id in runs["run_id"]):
        raise FileNotFoundError(f"{args.runs_dir} enthält keinen einzigen Laufordner der Matrix {args.matrix}")
    cells = cell_table(runs, rule)
    paired = pd.concat([paired_difference(runs, metric, rule) for metric in rule["metrics"]], ignore_index=True)
    scaling = pd.concat([scaling_difference(runs, metric, rule) for metric in rule["metrics"]], ignore_index=True)
    scaling["primary"] = (scaling["metric"] == rule["primary_metric"]) & scaling_is_primary(rule)
    paired, scaling = label_paired(paired, rule, cells), label_scaling(scaling, rule, cells)  # Spalten role und reading am Ende
    # danach n_expected_pairs (Paare laut Matrix) und complete (alle da) als letzte Spalten
    paired, scaling = add_completeness(paired, runs), add_completeness(scaling, runs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out_dir / "sweep_runs.csv", index=False)
    cells.to_csv(args.out_dir / "sweep_cells.csv", index=False)
    paired.to_csv(args.out_dir / "sweep_paired.csv", index=False)
    scaling.to_csv(args.out_dir / "sweep_scaling.csv", index=False)
    _print_summary(runs, cells, paired, scaling, rule)
    primary_scaling_incomplete = scaling.loc[scaling["primary"], "incomplete"].any()
    complete = ((runs["status"] == "ok").all() and not cells["incomplete"].any() and not paired["incomplete"].any()
                and not primary_scaling_incomplete)
    return 0 if complete or args.allow_incomplete else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, required=True, help="enthält einen Ordner je Lauf (run_id) mit eval_summary.json")
    p.add_argument("--matrix", type=Path, default=REPO / "configs" / "sweep.yaml")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "sweep_analysis.yaml")
    p.add_argument("--out-dir", type=Path, default=REPO / "results")
    p.add_argument("--allow-incomplete", action="store_true", help="auch mit unvollständigen Zellen oder ungültigen Läufen Exit-Code 0")
    args = p.parse_args()
    try:
        code = summarize(args)
    except Exception:
        traceback.print_exc()
        try:  # nach einem Abbruch darf keine Tabelle gültig aussehen, auch keine halb geschriebene Menge
            _remove_outputs(args.out_dir)
        except OSError:
            print("Hinweis: die Ausgabedateien konnten nicht entfernt werden und sind nicht gültig.", file=sys.stderr)
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
