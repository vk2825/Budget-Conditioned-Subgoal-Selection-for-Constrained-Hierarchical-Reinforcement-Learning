"""Sweep-Ergebnisse zu Tabellen für RQ1 und RQ2 zusammenfassen (Regel: configs/sweep_analysis.yaml).

Liest `eval_summary.json` aller Läufe der Matrix aus `--runs-dir` und schreibt nach `--out-dir`: `sweep_runs.csv`
(Status und Kennzahlen je Lauf), `sweep_cells.csv` (je Zelle und System Mittel mit Bootstrap- und t-Intervall) und
`sweep_paired.csv` (je Zelle Differenz CHRL minus Baseline mit beiden Intervallen, Effektgröße und Effekturteil nach
`effect_interval` der Regel). Nicht vorhandene Werte (NaN) stehen als leeres CSV-Feld.

Exit-Code 0: vollständig (alle Läufe gültig, keine unvollständige Zelle; mit `--allow-incomplete` auch sonst).
Exit-Code 1: unvollständig oder teilweise fehlgeschlagen (Läufe nicht gültig oder Zellen mit zu wenigen Seeds).
Exit-Code 2: Abbruch (Regel oder Matrix unlesbar, eine Zelle der Regel steht nicht in der Matrix, kein einziger
Laufordner), Traceback auf stderr; es bleibt keine Ausgabedatei zurück.
"""
import argparse
import sys
import traceback
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.sweep_tables import cell_table, load_sweep, paired_difference

REPO = Path(__file__).resolve().parents[1]
OUTPUT_FILES = ("sweep_runs.csv", "sweep_cells.csv", "sweep_paired.csv")


def _format(row: pd.Series) -> str:
    if row["n_seeds"] == 0:
        return "keine gültigen Läufe"
    interval = "" if pd.isna(row["ci_low"]) else f" [{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
    return f"{row['mean']:.2f}{interval} (n={row['n_seeds']}/{row['n_expected']})"


def _print_summary(runs: pd.DataFrame, cells: pd.DataFrame, paired: pd.DataFrame, rule: dict) -> None:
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
    rq1 = rule["rq1_cell"]
    select = lambda table: (table["budget"] == rq1["budget"]) & (table["episode_len"] == rq1["episode_len"])
    print(f"RQ1, Zelle B={rq1['budget']:g} T={rq1['episode_len']}:")
    for metric in rule["metrics"]:
        parts = [f"{system} {_format(cells[select(cells) & (cells['system'] == system) & (cells['metric'] == metric)].iloc[0])}"
                 for system in ("hiro_baseline", "chrl")]
        diff = paired[select(paired) & (paired["metric"] == metric)].iloc[0]
        size = "g = n/a" if pd.isna(diff["hedges_g"]) else f"g = {diff['hedges_g']:.2f}"
        intervals = "".join(f", {name} [{diff[low]:+.2f}, {diff[high]:+.2f}]"
                            for name, low, high in (("t", "ci_t_low", "ci_t_high"), ("Bootstrap", "ci_low", "ci_high"))
                            if not pd.isna(diff[low]))
        verdict = f"Effekt: {'ja' if diff['effect'] else 'nein'} ({rule['effect_interval']}-Intervall)"
        change = ("keine Paare" if diff["n_pairs"] == 0
                  else f"CHRL minus Baseline {diff['mean_diff']:+.2f}{intervals}, {size}, {verdict}")
        print(f"  {metric}: {parts[0]} | {parts[1]} | {change} ({diff['n_pairs']} Paare)")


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


def summarize(args: argparse.Namespace) -> int:
    _remove_outputs(args.out_dir)  # schlägt das fehl (z. B. Datei in Excel offen), ist das ein Abbruch mit Exit-Code 2
    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    matrix = yaml.safe_load(args.matrix.read_text(encoding="utf-8"))
    _check_rule_cells(rule, matrix)  # vor jeder Rechnung: sonst bricht die Ausgabe erst nach dem Schreiben ab
    if not args.runs_dir.is_dir():
        raise FileNotFoundError(f"{args.runs_dir} ist kein Ordner")
    runs = load_sweep(args.runs_dir, matrix, rule)
    if (runs["status"] == "missing").all() and not any((args.runs_dir / run_id).is_dir() for run_id in runs["run_id"]):
        raise FileNotFoundError(f"{args.runs_dir} enthält keinen einzigen Laufordner der Matrix {args.matrix}")
    cells = cell_table(runs, rule)
    paired = pd.concat([paired_difference(runs, metric, rule) for metric in rule["metrics"]], ignore_index=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out_dir / "sweep_runs.csv", index=False)
    cells.to_csv(args.out_dir / "sweep_cells.csv", index=False)
    paired.to_csv(args.out_dir / "sweep_paired.csv", index=False)
    _print_summary(runs, cells, paired, rule)
    complete = (runs["status"] == "ok").all() and not cells["incomplete"].any() and not paired["incomplete"].any()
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
