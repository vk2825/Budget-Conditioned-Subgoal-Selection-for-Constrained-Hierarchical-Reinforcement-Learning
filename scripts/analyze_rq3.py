"""RQ3 auswerten: Abstand der Subziele zu den Hazards in Abhängigkeit vom Restbudget (Regel: configs/rq3_rule.yaml).

Liest `eval_summary.json` und `eval_decisions.csv` aller Läufe der Matrix aus `--runs-dir`. Nur Läufe mit Status `ok`
(nach `chrl.analysis.sweep_tables.load_sweep` und `--sweep-rule`) werden ausgewertet; jeder andere Lauf wird auf stdout mit
Status und Grund aufgelistet und macht das Ergebnis unvollständig. Geschrieben wird nach `--out-dir`:

- `rq3_bins.csv`: je System und Zelle die Behältertabelle von `bin_by_budget` (Mittel und Bootstrap-Intervall je Behälter),
- `rq3_trends.csv`: je Lauf, Metrik und Bereich der Trend von `within_run_trend` mit Datenbasis und, bei NaN, dem Grund,
- `rq3_comparison.json`: je Metrik, Bereich und Zelle die seed-gepaarte Differenz CHRL minus Baseline (`compare_systems`,
  Bootstrap- und t-Intervall; am Ende jedes Eintrags `n_expected_pairs`, die Paare laut Matrix, und `complete`, ob alle
  davon in den Vergleich eingehen), dazu das primäre Urteil (`primary.verdict`: "unvollständig", "kein Effekt", "Effekt in
  erwarteter Richtung" oder "Effekt entgegen der Erwartung", nach dem Intervall `effect_interval` der Regel), die
  Warnungen, die unvollständigen Läufe und die angewandte Regel,
- `rq3_density.csv`: die 2D-Verteilung der Subziele (Langformat, 20 Felder je Achse),
- `rq3_clearance_<Zelle>.png` und `rq3_density_<Zelle>.png` je Zelle.

Exit-Code 0: vollständig (alle Läufe gültig und das primäre Urteil vorhanden und vollständig; mit `--allow-incomplete`
auch sonst).
Exit-Code 1: unvollständig oder teilweise fehlgeschlagen (Läufe nicht gültig, primäres Urteil fehlt oder beruht auf weniger
gepaarten Seeds als `min_seeds`).
Exit-Code 2: Abbruch (Datei unlesbar, `main_cell` steht nicht in der Matrix, kein gültiger Lauf, Läufe einer Zelle mit
verschiedenem `goal_scale`, Entscheidungstabelle besteht die Prüfungen der Bibliothek nicht), Traceback auf stderr; es
bleibt keine Ausgabedatei zurück. Alte Ausgaben werden zuerst gelöscht.
"""
import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # keine Anzeige nötig
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from chrl.analysis.curves import SYSTEMS  # noqa: E402
from chrl.analysis.rq3 import (INCOMPLETE, bin_by_budget, compare_systems, goal_density, trend_support,  # noqa: E402
                               within_run_trend)
from chrl.analysis.rq3_plots import plot_clearance, plot_density  # noqa: E402
from chrl.analysis.sweep_tables import BASELINE, CHRL, SUMMARY_FILE, load_sweep  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DECISIONS_FILE = "eval_decisions.csv"
OUTPUT_FILES = ("rq3_bins.csv", "rq3_trends.csv", "rq3_comparison.json", "rq3_density.csv")
FIGURE_PATTERNS = ("rq3_clearance_*.png", "rq3_density_*.png")
DENSITY_BINS = 20
TREND_COLUMNS = ["run_id", "system", "seed", "cell", "metric", "range", "trend", "n_decisions_used", "n_strata_used",
                 "n_informative", "share_at_one", "nan_reason"]
NO_STRATUM = "keine brauchbare Schicht"
FEW_INFORMATIVE = "zu wenige informative Entscheidungen"
NOT_COMPUTABLE = "Trend nicht berechenbar"
NOT_CONFIRMED = ("Die Erwartung (kleineres Restbudget, größerer Abstand zu den Hazards, der Trend ist für CHRL negativer als für "
                 "die Baseline) ist von der Autorin noch nicht gegen das Exposé bestätigt; meets_expected_direction ist "
                 "deshalb keine Bestätigung der Hypothese.")
COST_FREQUENCY_NOTE = ("Hinweis: Die gepaarte Differenz kann zum Teil verschiedene Kostenhäufigkeit der Systeme abbilden "
                       "(Episoden ohne Kosten bleiben bei b_frac = 1); der Bereich informative ist die vorab festgelegte "
                       "Sensitivitätsprüfung dazu.")


# ---------- Hilfen ----------

def cell_label(budget: float, episode_len: int) -> str:
    return f"B{budget:g}_T{episode_len}"


def _remove_outputs(out_dir: Path) -> None:
    if not out_dir.is_dir():
        return
    for name in OUTPUT_FILES:
        (out_dir / name).unlink(missing_ok=True)
    for pattern in FIGURE_PATTERNS:
        for path in out_dir.glob(pattern):
            path.unlink()


def _json_safe(value):
    """NaN (nicht vorhandene Kennzahl) als null, ±inf (Kanten der Regel) als Text, numpy-Zahlen als Python-Zahlen."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


def _num(value) -> str:
    return "nicht berechenbar" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:+.3f}"


def _share(value) -> str:
    return "nicht berechenbar" if value is None or math.isnan(value) else f"{value:.3f}"


def _interval(low, high, name: str = "") -> str:
    if low is None or math.isnan(low) or math.isnan(high):
        return ""
    return f" {name + ' ' if name else ''}[{low:+.3f}, {high:+.3f}]"


def _load_decisions(runs_dir: Path, run: pd.Series, cell: str) -> pd.DataFrame:
    table = pd.read_csv(runs_dir / run["run_id"] / DECISIONS_FILE)
    return table.assign(run_id=run["run_id"], system=run["system"], cell=cell)


def _goal_scale(runs_dir: Path, runs: pd.DataFrame, cell: str) -> float:
    """`goal_scale` der Läufe einer Zelle; verschiedene Werte wären kein gemeinsames Quadrat für die Verteilung."""
    scales = {}
    for run_id in runs["run_id"]:
        scale = json.loads((runs_dir / run_id / SUMMARY_FILE).read_text(encoding="utf-8"))["goal_scale"]
        scales.setdefault(float(scale), []).append(run_id)
    if len(scales) != 1:
        detail = "; ".join(f"{scale:g}: {', '.join(ids)}" for scale, ids in sorted(scales.items()))
        raise ValueError(f"Zelle {cell}: die Läufe haben verschiedene goal_scale ({detail})")
    return next(iter(scales))


def _add_expected_pairs(comparison: dict, runs: pd.DataFrame) -> None:
    """Hängt an jeden Eintrag von `compare_systems` `n_expected_pairs` (Seeds der Matrix, die in der Zelle für beide Systeme
    vorgesehen sind, gleich welcher Status) und `complete` (`n_pairs` gleich dieser Zahl) an. `incomplete` misst nur gegen
    `min_seeds`; `complete` False heißt, dass gegenüber der Matrix Paare fehlen (ungültige Läufe oder Läufe ohne Trend)."""
    seeds = {(system, cell): set(group["seed"]) for (system, cell), group in runs.groupby(["system", "cell"], sort=False)}
    for ranges in comparison.values():
        for cells in ranges.values():
            for cell, entry in cells.items():
                expected = len(seeds.get((BASELINE, cell), set()) & seeds.get((CHRL, cell), set()))
                entry["n_expected_pairs"] = expected
                entry["complete"] = bool(expected > 0 and entry["n_pairs"] == expected)


def _trend_rows(run: pd.Series, cell: str, table: pd.DataFrame, rule: dict) -> list[dict]:
    rows = []
    for metric in rule["metrics"]:
        for range_name, bounds in rule["trend_ranges"].items():
            selection = {"time_bins": rule["time_bins"], "metric": metric, "min_b_frac": bounds["min_b_frac"],
                         "max_b_frac": bounds["max_b_frac"]}
            trend = within_run_trend(table, min_informative=rule["min_informative"], **selection)
            support = trend_support(table, **selection)
            reason = ""
            if math.isnan(trend):
                if support["n_strata_used"] == 0:
                    reason = NO_STRATUM
                elif support["n_informative"] < rule["min_informative"]:
                    reason = FEW_INFORMATIVE
                else:
                    reason = NOT_COMPUTABLE
            rows.append({"run_id": run["run_id"], "system": run["system"], "seed": run["seed"], "cell": cell, "metric": metric,
                         "range": range_name, "trend": trend, **support, "nan_reason": reason})
    return rows


# ---------- Ausgabe auf stdout ----------

def _print_summary(runs: pd.DataFrame, incomplete: pd.DataFrame, trends: pd.DataFrame, result: dict, rule: dict) -> None:
    print(f"Läufe: {len(runs) - len(incomplete)} von {len(runs)} gültig")
    for _, run in incomplete.iterrows():
        print(f"  {run['run_id']}: {run['status']} ({run['reason']})")
    dropped = trends[trends["nan_reason"] != ""]
    if len(dropped):
        print("Läufe ohne Trend (NaN), Zahl je Metrik, Bereich und Grund:")
        for (metric, range_name, reason), group in dropped.groupby(["metric", "range", "nan_reason"], sort=False):
            print(f"  {metric} / {range_name}: {reason}: {len(group)}")
    primary = result["primary"]
    metric, range_name, cell = primary["metric"], primary["range"], primary["cell"]
    print(f"RQ3 primär: Metrik {metric}, Bereich {range_name}, Zelle {cell}")
    print("  (Trend = Rangkorrelation des Abstands mit b_frac innerhalb fester Entscheidungsindizes; negativ heißt: weniger "
          "Restbudget, größerer Abstand)")
    verdict = primary["result"]
    if verdict is None:
        print("  keine Auswertung: die Zelle hat keine gültigen Läufe")
    else:
        print(f"  CHRL {_num(verdict['chrl_mean'])}{_interval(verdict['chrl_ci_t_low'], verdict['chrl_ci_t_high'], 't')} "
              f"(n={verdict['n_chrl']}), Baseline {_num(verdict['baseline_mean'])}"
              f"{_interval(verdict['baseline_ci_t_low'], verdict['baseline_ci_t_high'], 't')} (n={verdict['n_baseline']})")
        print(f"  gepaarte Differenz CHRL minus Baseline {_num(verdict['mean_diff'])}"
              f"{_interval(verdict['ci_t_low'], verdict['ci_t_high'], 't')}"
              f"{_interval(verdict['ci_low'], verdict['ci_high'], 'Bootstrap')}, n_pairs={verdict['n_pairs']} "
              f"(gepaarte Mittel CHRL {_num(verdict['mean_paired_chrl'])}, Baseline {_num(verdict['mean_paired_baseline'])}), "
              f"incomplete={verdict['incomplete']}, effect={verdict['effect']}, "
              f"meets_expected_direction={verdict['meets_expected_direction']}")
    print(f"  Urteil ({rule['effect_interval']}-Intervall): {primary['verdict']}")
    basis = result["share_at_one_basis"]
    print(f"  share_at_one ({basis['metric']}, {basis['range']}; Anteil der Entscheidungen mit b_frac = 1): "
          + ", ".join(f"{name} {_share(result['share_at_one'].get(system, {}).get(cell))}" for system, (name, _) in SYSTEMS.items()))
    if "informative" in rule["trend_ranges"] and range_name != "informative":
        check = result["comparison"][metric]["informative"].get(cell)
        if check is not None:
            print(f"  Sensitivität (Bereich informative): gepaarte Differenz {_num(check['mean_diff'])}"
                  f"{_interval(check['ci_t_low'], check['ci_t_high'], 't')}"
                  f"{_interval(check['ci_low'], check['ci_high'], 'Bootstrap')}, n_pairs={check['n_pairs']}, "
                  f"effect={check['effect']}, meets_expected_direction={check['meets_expected_direction']}, "
                  f"Urteil: {check['verdict']}")
    print(COST_FREQUENCY_NOTE)
    for warning in result["warnings"]:
        print(f"Warnung: {warning}")


# ---------- Ablauf ----------

def analyze(args: argparse.Namespace) -> int:
    _remove_outputs(args.out_dir)  # schlägt das fehl (z. B. Datei geöffnet), ist das ein Abbruch mit Exit-Code 2
    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    sweep_rule = yaml.safe_load(args.sweep_rule.read_text(encoding="utf-8"))
    matrix = yaml.safe_load(args.matrix.read_text(encoding="utf-8"))
    if rule["primary_metric"] not in rule["metrics"]:
        raise ValueError(f"primary_metric {rule['primary_metric']!r} steht nicht in metrics {rule['metrics']}")
    if rule["primary_range"] not in rule["trend_ranges"]:
        raise ValueError(f"primary_range {rule['primary_range']!r} steht nicht in trend_ranges {list(rule['trend_ranges'])}")
    main = rule["main_cell"]
    if (float(main["budget"]), int(main["episode_len"])) not in {(float(c["budget"]), int(c["episode_len"]))
                                                                  for c in matrix["cells"]}:
        raise ValueError(f"main_cell B={main['budget']} T={main['episode_len']} der Regel steht nicht in der Matrix "
                         f"{args.matrix}: ohne diese Zelle gibt es kein primäres Urteil")
    if not args.runs_dir.is_dir():
        raise FileNotFoundError(f"{args.runs_dir} ist kein Ordner")
    runs = load_sweep(args.runs_dir, matrix, sweep_rule)
    runs["cell"] = [cell_label(b, t) for b, t in zip(runs["budget"], runs["episode_len"])]
    valid = runs[runs["status"] == "ok"]
    incomplete = runs[runs["status"] != "ok"]
    if valid.empty:
        for _, run in incomplete.iterrows():  # vor dem Abbruch zeigen, warum kein Lauf gültig ist
            print(f"  {run['run_id']}: {run['status']} ({run['reason']})")
        raise FileNotFoundError(f"{args.runs_dir} enthält keinen gültigen Lauf der Matrix {args.matrix}")

    decisions, trend_rows = {}, []
    for _, run in valid.iterrows():
        table = _load_decisions(args.runs_dir, run, run["cell"])
        decisions[run["run_id"]] = table
        trend_rows += _trend_rows(run, run["cell"], table.drop(columns=["system", "cell"]), rule)
    trends = pd.DataFrame(trend_rows, columns=TREND_COLUMNS)

    comparison = {}
    for metric in rule["metrics"]:
        comparison[metric] = {}
        for range_name in rule["trend_ranges"]:
            part = trends[(trends["metric"] == metric) & (trends["range"] == range_name)]
            comparison[metric][range_name] = compare_systems(part[["system", "seed", "cell", "trend"]], rule)
    _add_expected_pairs(comparison, runs)

    main_cell = cell_label(main["budget"], main["episode_len"])
    primary_trends = trends[(trends["metric"] == rule["primary_metric"]) & (trends["range"] == rule["primary_range"])]
    share = {system: {cell: _mean_or_nan(group["share_at_one"]) for cell, group in part.groupby("cell", sort=False)}
             for system, part in primary_trends.groupby("system", sort=False)}
    warnings = []
    if not rule["hypothesis_confirmed"]:
        warnings.append(NOT_CONFIRMED)
    if len(incomplete):
        warnings.append(f"Das Ergebnis ist unvollständig: {len(incomplete)} von {len(runs)} Läufen sind nicht gültig "
                        f"({', '.join(incomplete['run_id'])}).")
    dropped = primary_trends[primary_trends["nan_reason"] != ""]
    if len(dropped):
        warnings.append(f"{len(dropped)} Läufe ohne gültigen Trend ({rule['primary_metric']}, {rule['primary_range']}) fallen "
                        f"aus der Auswertung: {', '.join(dropped['run_id'])}.")
    primary_result = comparison[rule["primary_metric"]][rule["primary_range"]].get(main_cell)
    if primary_result is None:
        warnings.append(f"Die Zelle {main_cell} der Regel (main_cell) hat keine gültigen Läufe, das primäre Urteil fehlt.")
    elif primary_result["incomplete"]:
        warnings.append(f"Das primäre Urteil in {main_cell} beruht auf {primary_result['n_pairs']} gepaarten Seeds, die Regel "
                        f"verlangt {rule['min_seeds']}.")
    result = {
        "comparison": comparison,
        "primary": {"metric": rule["primary_metric"], "range": rule["primary_range"], "cell": main_cell,
                    "verdict": INCOMPLETE if primary_result is None else primary_result["verdict"],
                    "effect_interval": rule["effect_interval"], "result": primary_result},
        "hypothesis_confirmed": bool(rule["hypothesis_confirmed"]),
        "share_at_one": share,
        "share_at_one_basis": {"metric": rule["primary_metric"], "range": rule["primary_range"]},
        "incomplete_runs": [{"run_id": r["run_id"], "status": r["status"], "reason": r["reason"]}
                            for _, r in incomplete.iterrows()],
        "warnings": warnings,
        "rule": rule,
    }

    bin_tables, density_tables, figures = [], [], []
    for cell in pd.unique(valid["cell"]):
        cell_runs = valid[valid["cell"] == cell]
        extent = _goal_scale(args.runs_dir, cell_runs, cell)
        per_system, counts = {}, {}
        for system in SYSTEMS:
            ids = cell_runs.loc[cell_runs["system"] == system, "run_id"]
            if ids.empty:
                continue
            table = pd.concat([decisions[run_id] for run_id in ids], ignore_index=True)
            bins = bin_by_budget(table, rule["edges"], rule["min_count"], rule["min_runs"], rule["n_boot"], rule["alpha"],
                                 rule["bootstrap_seed"])
            per_system[system] = bins.assign(system=system, cell=cell)[["system", "cell", *bins.columns]]
            counts[system] = goal_density(table, DENSITY_BINS, rule["edges"], extent)
            b, ix, iy = (axis.ravel() for axis in np.indices(counts[system].shape))
            density_tables.append(pd.DataFrame({"system": system, "cell": cell, "bin": bins["bin"].to_numpy()[b], "ix": ix,
                                                "iy": iy, "count": counts[system][b, ix, iy]}))
        cell_bins = pd.concat(per_system.values(), ignore_index=True)
        bin_tables.append(cell_bins)
        present = list(per_system)
        figures.append((f"rq3_clearance_{cell}.png", plot_clearance(cell_bins, cell)))
        # Gültigkeit und Läufe je Feld aus der Behältertabelle derselben Zelle (NaN im Mittel = unter min_count oder min_runs)
        bin_valid = np.stack([per_system[s]["clear_goal_mean"].notna().to_numpy() for s in present])
        n_runs = np.stack([per_system[s]["n_runs"].to_numpy(dtype=int) for s in present])
        figures.append((f"rq3_density_{cell}.png",
                        plot_density(np.stack([counts[s] for s in present]), rule["edges"], extent,
                                     [SYSTEMS[s][0] for s in present], list(per_system[present[0]]["bin"]), cell,
                                     valid=bin_valid, n_runs=n_runs)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(bin_tables, ignore_index=True).to_csv(args.out_dir / "rq3_bins.csv", index=False)
    trends.to_csv(args.out_dir / "rq3_trends.csv", index=False)
    pd.concat(density_tables, ignore_index=True).to_csv(args.out_dir / "rq3_density.csv", index=False)
    (args.out_dir / "rq3_comparison.json").write_text(json.dumps(_json_safe(result), indent=2, allow_nan=False, ensure_ascii=False),
                                                      encoding="utf-8")
    for name, figure in figures:
        figure.savefig(args.out_dir / name, dpi=150)
    _print_summary(runs, incomplete, trends, result, rule)
    complete = incomplete.empty and primary_result is not None and not primary_result["incomplete"]
    return 0 if complete or args.allow_incomplete else 1


def _mean_or_nan(values: pd.Series) -> float:
    finite = values.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if len(finite) else math.nan


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, required=True,
                   help="enthält einen Ordner je Lauf (run_id) mit eval_summary.json und eval_decisions.csv")
    p.add_argument("--matrix", type=Path, default=REPO / "configs" / "sweep.yaml")
    p.add_argument("--sweep-rule", type=Path, default=REPO / "configs" / "sweep_analysis.yaml",
                   help="Regel, nach der load_sweep entscheidet, welche Läufe gültig sind")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "rq3_rule.yaml")
    p.add_argument("--out-dir", type=Path, default=REPO / "results")
    p.add_argument("--allow-incomplete", action="store_true", help="auch mit nicht gültigen Läufen Exit-Code 0")
    args = p.parse_args()
    try:
        code = analyze(args)
    except Exception:
        traceback.print_exc()
        try:  # nach einem Abbruch darf keine Ausgabe gültig aussehen, auch keine halb geschriebene Menge
            _remove_outputs(args.out_dir)
        except OSError:
            print("Hinweis: die Ausgabedateien konnten nicht entfernt werden und sind nicht gültig.", file=sys.stderr)
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
