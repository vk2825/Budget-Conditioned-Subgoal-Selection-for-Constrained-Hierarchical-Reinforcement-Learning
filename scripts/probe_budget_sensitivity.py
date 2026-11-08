"""Eingriffsanalyse der Budget-Eingabe: Wie verschiebt sich das Subziel von CHRL, wenn nur `b_t/B` verändert wird?

Je Lauf (nur mit Budget-Eingabe, die Baseline nur mit `--include-baseline` als Kontrolle) werden die deterministischen
Trajektorien der Bewertung gefahren und an jeder High-Level-Entscheidung zusätzlich die Subziele bei den Fraktionen der
Regel (`configs/budget_sensitivity_rule.yaml`) abgefragt (siehe `chrl.eval.budget_probe`). In die Laufordner wird nichts
geschrieben: je Lauf entsteht `<out-dir>/<run_id>.json`, ein vorhandenes passendes Ergebnis (gleiche Regelwerte, gleiches
Modell) wird übersprungen, `--force` rechnet neu. Am Ende entstehen aus den Ergebnissen genau der Läufe dieses Aufrufs
(run_id und SHA-256 des jetzigen `model.pt`) `budget_probe_runs.csv` (eine Zeile je Lauf) und `budget_probe_cells.csv` (je
System und Zelle Mittel über die Seeds mit t-Intervall) sowie eine Übersicht auf stdout, die Hauptzelle zuerst. Andere
JSON-Dateien im `--out-dir` (frühere Aufrufe, Läufe gleichen Namens aus einem anderen Sweep, Läufe, die jetzt fehlschlagen)
zählen nicht und werden auf stderr genannt. Die Tabellen werden atomar ersetzt (Temp-Datei, dann `os.replace`); schlägt
ein Lauf fehl oder bricht das Schreiben ab, entstehen keine neuen Tabellen und vorhandene bleiben unverändert.

Mit dem optionalen Regelschlüssel `critic: true` (`configs/critic_probe_rule.yaml`) wird zusätzlich der Kosten-Critic des
High-Levels für die tatsächlich gewählte Aktion bei jeder Budget-Eingabe abgefragt; Ergebnis-JSON und beide Tabellen tragen dann
die Spalten `qc_shift` und `qc_shift_rel`. Ohne den Schlüssel bleibt die Ausgabe wie bisher. Ein vorhandenes Ergebnis zählt nur
als passend, wenn Regelwerte und Critic-Schalter übereinstimmen.

Mit dem optionalen Regelschlüssel `implied: {grid_points: <ganze Zahl >= 2>}` (`configs/interaction_probe_rule.yaml`) wird an
denselben Entscheidungen die Aktion bestimmt, die die Critics bei jeder Budget-Eingabe bevorzugen (Maximum von
`min(Qr) - lambda * Qc` über ein Raster `grid_points` x `grid_points`). Das `lambda` jedes Laufs steht in dessen `summary.json`
unter `multiplier_mean_last_fifth` (endlich und >= 0, sonst gilt der Lauf als fehlgeschlagen). Ergebnis-JSON und beide Tabellen
tragen dann `implied_shift_m`, `implied_delta_clear`, `policy_gap_m` und `responsiveness` sowie `implied_lambda` und
`implied_grid_points`. `responsiveness` ist `shift_m / implied_shift_m`; ist `implied_shift_m` genau 0 (zum Beispiel bei der
Baseline), ist sie bewusst NaN: im JSON `null`, in der CSV ein leeres Feld. Bei den Zellen werden NaN-Läufe ausgelassen (hat eine
Zelle keinen endlichen Wert, ist sie NaN). Ein vorhandenes Ergebnis zählt nur als passend, wenn auch `implied` und `lambda`
übereinstimmen. Ohne den Schlüssel bleibt die Ausgabe wie bisher.

Mit dem optionalen Regelschlüssel `gradient: true` (nur ein Wahrheitswert) wird an denselben Entscheidungen der lokale Gradient von
`J(a) = min(Qr1, Qr2)(s, a) - lambda * Qc(s, a)` nach der High-Level-Aktion bestimmt, bei jeder Fraktion an derselben Aktion: der
Aktion der Policy bei `reference_fraction`. Das `lambda` jedes Laufs kommt wie bei `implied` aus `multiplier_mean_last_fifth` der
`summary.json`. Ergebnis-JSON und beide Tabellen tragen dann `grad_ref_norm`, `grad_change`, `grad_change_rel`, `grad_angle_deg`,
`grad_zero_decisions`, `gradient_lambda` und `grad_angle_deg_at_<Fraktion>` (Winkel je Fraktion zur Referenz; in der JSON-Datei
als Zuordnung `grad_angle_deg_by_fraction`). Ist der Winkel nicht definiert (jede Entscheidung hat bei der Referenz oder beim Gegenwert
den Nullvektor), ist er NaN: im JSON `null`, in der CSV ein leeres Feld, bei den Zellen werden solche Läufe ausgelassen. Ein vorhandenes
Ergebnis zählt nur als passend, wenn auch `gradient` und `lambda` übereinstimmen. `critic`, `implied` und `gradient` lassen sich
in einer Regel kombinieren. Ohne den Schlüssel bleibt die Ausgabe wie bisher.

Exit-Code 0: vollständig. Exit-Code 1: mindestens ein Lauf fehlgeschlagen (die übrigen werden trotzdem berechnet und ihre
Ergebnis-JSONs geschrieben, Tabellen aber nicht). Exit-Code 2: Abbruch (Regel oder Argumente unlesbar, ein Ergebnis eines Laufs
dieses Aufrufs fehlt, Schreiben der Tabellen gescheitert), es werden keine Tabellen geschrieben.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from chrl.analysis.hierarchy_checks import open_env
from chrl.analysis.sweep_tables import t_interval
from chrl.envs.sim_access import get_hazards
from chrl.eval.budget_probe import (
    PROBE_VERSION, _check_fractions, check_implied, load_run_agent, probe_budget_input, read_run, summarize_probe)

DEFAULT_RULE = Path(__file__).resolve().parents[1] / "configs" / "budget_sensitivity_rule.yaml"
RUNS_TABLE = "budget_probe_runs.csv"
CELLS_TABLE = "budget_probe_cells.csv"
METRICS = ("shift_m", "shift_rel", "delta_clear", "frac_positive")
CRITIC_METRICS = ("qc_shift", "qc_shift_rel")  # nur bei `critic: true` in der Regel
IMPLIED_METRICS = ("implied_shift_m", "implied_delta_clear", "policy_gap_m", "responsiveness")  # nur bei `implied` in der Regel
GRADIENT_METRICS = ("grad_ref_norm", "grad_change", "grad_change_rel", "grad_angle_deg")  # nur bei `gradient: true` in der Regel
IMPLIED_DEFAULT_GRID = 21  # nur als Platzhalter für `probe_budget_input`, wenn `implied` fehlt (dann ist `implied_lambda` None)
# Diese Werte müssen zwischen Regel und gespeichertem Ergebnis übereinstimmen, sonst wird es nicht wiederverwendet.
_RULE_KEYS = ("fractions", "reference_fraction", "low_fraction", "n_episodes", "seed_base")


def load_rule(path: Path) -> dict:
    """Regel lesen und prüfen; jeder Fehler ist ein `ValueError`, `OSError` oder `yaml.YAMLError` (Abbruch mit Exit-Code 2)."""
    rule = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rule, dict):
        raise ValueError(f"{path} enthält keine Zuordnung")
    for key in (*_RULE_KEYS, "alpha"):
        if key not in rule:
            raise ValueError(f"{path} nennt {key} nicht")
    fractions = _check_fractions(rule["fractions"])
    for key in ("reference_fraction", "low_fraction"):
        if not any(math.isclose(float(rule[key]), f) for f in fractions):
            raise ValueError(f"{key} {rule[key]!r} steht nicht in fractions {fractions}")
    for key in ("n_episodes", "seed_base"):
        if isinstance(rule[key], bool) or not isinstance(rule[key], int):
            raise ValueError(f"{key} muss eine ganze Zahl sein, ist {rule[key]!r}")
    if rule["n_episodes"] < 1:
        raise ValueError(f"n_episodes muss mindestens 1 sein, ist {rule['n_episodes']}")
    if not (isinstance(rule["alpha"], (int, float)) and 0 < rule["alpha"] < 1):
        raise ValueError(f"alpha muss zwischen 0 und 1 liegen, ist {rule['alpha']!r}")
    critic = rule.get("critic", False)
    if not isinstance(critic, bool):
        raise ValueError(f"critic muss true oder false sein, ist {critic!r}")
    implied = None
    if "implied" in rule:
        implied = rule["implied"]
        if not isinstance(implied, dict) or set(implied) != {"grid_points"}:
            raise ValueError(f"implied muss die Form {{grid_points: <ganze Zahl >= 2>}} haben, ist {implied!r}")
        check_implied(0.0, implied["grid_points"])  # nur das Raster prüfen (lambda 0 ist gültig)
        implied = {"grid_points": int(implied["grid_points"])}
    gradient = rule.get("gradient", False)
    if not isinstance(gradient, bool):
        raise ValueError(f"gradient muss true oder false sein, ist {gradient!r}")
    return {**rule, "fractions": fractions, "reference_fraction": float(rule["reference_fraction"]),
            "low_fraction": float(rule["low_fraction"]), "critic": critic, "implied": implied, "gradient": gradient}


def _metrics(rule: dict) -> tuple[str, ...]:
    return (*METRICS, *(CRITIC_METRICS if rule["critic"] else ()), *(IMPLIED_METRICS if rule["implied"] else ()),
            *(GRADIENT_METRICS if rule["gradient"] else ()))


def _implied_lambda(run_dir: Path) -> float:
    """`multiplier_mean_last_fifth` aus der `summary.json` des Laufs; fehlt es oder ist es nicht endlich und >= 0: `ValueError`."""
    path = Path(run_dir) / "summary.json"
    value = json.loads(path.read_text(encoding="utf-8")).get("multiplier_mean_last_fifth")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{path} nennt multiplier_mean_last_fifth nicht als endliche Zahl >= 0 (ist {value!r}); "
                         "die Messung der bevorzugten Aktion und die des Gradienten brauchen lambda")
    return float(value)


def _rule_values(rule: dict) -> dict:
    return {key: rule[key] for key in _RULE_KEYS}


def _result_path(out_dir: Path, run_dir: Path) -> Path:
    return out_dir / f"{Path(run_dir).name}.json"


def _read_result(path: Path) -> dict | None:
    """Gespeichertes Ergebnis, `None` wenn es fehlt oder nicht lesbar ist (dann wird neu gerechnet)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _stored_matches(stored: dict | None, rule: dict, run: dict, implied_lambda: float | None,
                    gradient_lambda: float | None = None) -> bool:
    if stored is None or stored.get("probe_version") != PROBE_VERSION or bool(stored.get("critic", False)) != rule["critic"]:
        return False
    if stored.get("implied") != rule["implied"] or stored.get("implied_lambda") != implied_lambda:
        return False
    if bool(stored.get("gradient", False)) != rule["gradient"] or stored.get("gradient_lambda") != gradient_lambda:
        return False
    expected = {**_rule_values(rule), "model_sha256": run["model_sha256"], "use_budget": run["use_budget"],
                "budget_floor": run["hiro_cfg"].budget_floor}
    return all(stored.get(key) == value for key, value in expected.items())


def probe_run(run_dir: Path, rule: dict, out_dir: Path, force: bool, include_baseline: bool, env, hazards_fn) -> tuple[str, str]:
    """Einen Lauf behandeln, Rückgabe: (`baseline`, `reused` oder `computed`; SHA-256 des jetzigen `model.pt`). Eine
    übergebene Umgebung gehört dem Aufrufer."""
    run = read_run(run_dir)
    if not run["use_budget"] and not include_baseline:
        return "baseline", run["model_sha256"]
    multiplier = _implied_lambda(run_dir) if rule["implied"] or rule["gradient"] else None
    implied_lambda = multiplier if rule["implied"] else None
    gradient_lambda = multiplier if rule["gradient"] else None
    path = _result_path(out_dir, run_dir)
    if not force and _stored_matches(_read_result(path), rule, run, implied_lambda, gradient_lambda):
        return "reused", run["model_sha256"]
    env_cfg, hiro_cfg = run["env_cfg"], run["hiro_cfg"]
    owns_env = env is None
    if owns_env:
        env = open_env(env_cfg)
    try:
        agent = load_run_agent(run_dir, run, env.observation_space.shape[0])
        _, counterfactual = probe_budget_input(
            agent, env, hiro_cfg.k, env_cfg["budget"], env_cfg["episode_len"], rule["n_episodes"], rule["seed_base"],
            rule["fractions"], hazards_fn, with_critic=rule["critic"], implied_lambda=implied_lambda,
            implied_grid=rule["implied"]["grid_points"] if rule["implied"] else IMPLIED_DEFAULT_GRID,
            gradient_lambda=gradient_lambda, reference_fraction=rule["reference_fraction"])
    finally:
        if owns_env:
            env.close()
    result = summarize_probe(counterfactual, hiro_cfg.goal_scale, rule)
    result["delta_clear_by_fraction"] = {f"{f:g}": v for f, v in result["delta_clear_by_fraction"].items()}
    if math.isnan(result.get("responsiveness", 0.0)):
        result["responsiveness"] = None  # NaN (implied_shift_m = 0) steht im JSON als null; die JSON-Datei erlaubt kein NaN
    if math.isnan(result.get("grad_angle_deg", 0.0)):
        result["grad_angle_deg"] = None  # NaN (kein Winkel definiert): ebenfalls null
    if "grad_angle_deg_by_fraction" in result:
        result["grad_angle_deg_by_fraction"] = {f"{f:g}": (None if math.isnan(v) else v)
                                                for f, v in result["grad_angle_deg_by_fraction"].items()}
    record = {
        "probe_version": PROBE_VERSION, "run_id": Path(run_dir).name, "system": "chrl" if run["use_budget"] else "hiro_baseline",
        "use_budget": run["use_budget"], "budget": env_cfg["budget"], "episode_len": env_cfg["episode_len"],
        "seed": run["seed"], "k": hiro_cfg.k, "goal_scale": hiro_cfg.goal_scale, "budget_floor": hiro_cfg.budget_floor,
        **_rule_values(rule), **({"critic": True} if rule["critic"] else {}),
        **({"implied": rule["implied"], "implied_lambda": implied_lambda} if rule["implied"] else {}),
        **({"gradient": True, "gradient_lambda": gradient_lambda} if rule["gradient"] else {}),
        "model_sha256": run["model_sha256"], **result,
    }
    text = json.dumps(record, indent=2, allow_nan=False)  # vor dem Schreiben: nicht endliche Werte brechen ab
    out_dir.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)
    return "computed", run["model_sha256"]


def _collect(out_dir: Path, rule: dict, included: dict[str, str]) -> pd.DataFrame:
    """Die Ergebnisse genau der Läufe dieses Aufrufs: `included` ordnet jeder run_id den SHA-256 ihres jetzigen `model.pt` zu.

    Gezählt wird `<run_id>.json` nur, wenn es zur Regel passt und `run_id` und `model_sha256` mit `included` übereinstimmen.
    Alle anderen JSON-Dateien im `out_dir` (frühere Aufrufe, andere Läufe gleichen Namens, Läufe, die jetzt fehlschlagen)
    zählen nicht und werden auf stderr genannt. Fehlt für einen Lauf aus `included` ein passendes Ergebnis, ist das ein
    `ValueError` (der Lauf wurde eben berechnet oder als passend erkannt, eine Lücke wäre ein Fehler im Skript).
    """
    rows, ignored, found = [], [], set()
    for path in sorted(out_dir.glob("*.json")):
        data = _read_result(path)
        if data is None or data.get("probe_version") != PROBE_VERSION or "run_id" not in data:
            ignored.append(path.name)
        elif path.stem not in included or data["run_id"] != path.stem or data.get("model_sha256") != included[path.stem]:
            ignored.append(path.name)
        elif any(data.get(key) != value for key, value in _rule_values(rule).items()) \
                or bool(data.get("critic", False)) != rule["critic"] or data.get("implied") != rule["implied"] \
                or bool(data.get("gradient", False)) != rule["gradient"]:
            ignored.append(path.name)
        else:
            found.add(path.stem)
            flat = {k: v for k, v in data.items() if k not in ("delta_clear_by_fraction", "implied", "grad_angle_deg_by_fraction")}
            flat.update({f"delta_clear_at_{f}": v for f, v in data["delta_clear_by_fraction"].items()})
            if rule["gradient"]:
                flat.update({f"grad_angle_deg_at_{f}": v for f, v in data["grad_angle_deg_by_fraction"].items()})
            if rule["implied"]:
                flat["implied_grid_points"] = data["implied"]["grid_points"]
            rows.append(flat)
    if ignored:
        print("Nicht in den Tabellen (nicht aus diesem Aufruf, anderes Modell, andere Regelwerte, Version oder kein Ergebnis): "
              + ", ".join(ignored), file=sys.stderr)
    if missing := sorted(set(included) - found):
        raise ValueError(f"Kein passendes Ergebnis für Läufe dieses Aufrufs: {', '.join(missing)}")
    return pd.DataFrame(rows)


def _cell_table(runs: pd.DataFrame, alpha: float, metrics=METRICS) -> pd.DataFrame:
    rows = []
    for (system, budget, episode_len), group in runs.groupby(["system", "budget", "episode_len"], sort=True):
        row = {"system": system, "budget": budget, "episode_len": episode_len, "n_runs": len(group)}
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]  # nur `responsiveness` kann NaN sein (implied_shift_m = 0): ausgelassen
            if len(finite) == len(values):
                low, high = t_interval(values, alpha)
                row.update({metric: float(group[metric].mean()), f"{metric}_ci_t_low": low, f"{metric}_ci_t_high": high})
                continue
            print(f"{system} B{budget:g} T{int(episode_len)}: {metric} ist in {len(values) - len(finite)} von {len(values)} "
                  "Läufen NaN und fehlt in der Zelle", file=sys.stderr)
            low, high = t_interval(finite, alpha) if len(finite) else (math.nan, math.nan)
            row.update({metric: float(finite.mean()) if len(finite) else math.nan,
                        f"{metric}_ci_t_low": low, f"{metric}_ci_t_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def _overview(cells: pd.DataFrame, main_cell: dict | None, metrics=METRICS) -> str:
    def is_main(row) -> bool:
        return bool(main_cell) and math.isclose(row["budget"], float(main_cell["budget"])) \
            and int(row["episode_len"]) == int(main_cell["episode_len"])

    order = sorted(range(len(cells)), key=lambda i: (not is_main(cells.iloc[i]), cells.iloc[i]["system"], cells.iloc[i]["budget"],
                                                     cells.iloc[i]["episode_len"]))
    lines = []
    for i in order:
        row = cells.iloc[i]
        lines.append(f"{'Hauptzelle ' if is_main(row) else ''}{row['system']} B{row['budget']:g} T{int(row['episode_len'])} "
                     f"({int(row['n_runs'])} Läufe)")
        for metric in metrics:
            lines.append(f"    {metric:<14} {row[metric]:9.4f}   [{row[f'{metric}_ci_t_low']:.4f}, {row[f'{metric}_ci_t_high']:.4f}]")
    return "\n".join(lines)


def main(argv=None, env=None, hazards_fn=get_hazards) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, action="append", required=True, help="Laufordner mit model.pt und summary.json (mehrfach möglich)")
    p.add_argument("--rule", type=Path, default=DEFAULT_RULE, help="Regel der Eingriffsanalyse")
    p.add_argument("--out-dir", type=Path, required=True, help="Ordner für Ergebnisse und Tabellen (nichts geht in die Laufordner)")
    p.add_argument("--include-baseline", action="store_true", help="auch Läufe ohne Budget-Eingabe rechnen (Kontrolle, Wirkung 0)")
    p.add_argument("--force", action="store_true", help="auch dann neu rechnen, wenn ein passendes Ergebnis vorhanden ist")
    args = p.parse_args(argv)  # unlesbare Argumente: argparse beendet mit Exit-Code 2
    try:
        rule = load_rule(args.rule)
        names = [run_dir.name for run_dir in args.run_dir]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"Mehrere Läufe würden dasselbe Ergebnis {duplicates} überschreiben")
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Abbruch: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    failed, included = [], {}
    for run_dir in args.run_dir:
        start = time.perf_counter()
        try:
            status, model_sha256 = probe_run(run_dir, rule, args.out_dir, args.force, args.include_baseline, env, hazards_fn)
        except Exception:
            print(f"FEHLER bei {run_dir}:", file=sys.stderr)
            traceback.print_exc()
            failed.append(run_dir)
            continue
        if status != "baseline":
            included[run_dir.name] = model_sha256
        state = {"baseline": "übersprungen (Baseline, use_budget=False; --include-baseline rechnet sie als Kontrolle)",
                 "reused": "übersprungen (passendes Ergebnis vorhanden)",
                 "computed": f"berechnet in {time.perf_counter() - start:.1f} s"}[status]
        print(f"{run_dir.name}: {state}")
    if failed:
        # Eine Tabelle mit weniger Läufen als übergeben sähe vollständig aus: keine Tabellen, vorhandene bleiben unverändert
        print("Tabellen nicht geschrieben (vorhandene stammen aus einem früheren Aufruf), nicht berechnet: "
              + ", ".join(str(run_dir) for run_dir in failed), file=sys.stderr)
        return 1
    try:
        runs = _collect(args.out_dir, rule, included) if args.out_dir.exists() else pd.DataFrame()
        if runs.empty:
            print("Keine Ergebnisse für die Tabellen vorhanden; vorhandene Tabellen stammen aus einem früheren Aufruf.")
            return 0
        runs = runs.sort_values(["system", "budget", "episode_len", "seed"]).reset_index(drop=True)
        cells = _cell_table(runs, float(rule["alpha"]), _metrics(rule))
        _write_tables(args.out_dir, {RUNS_TABLE: runs, CELLS_TABLE: cells})
    except Exception as error:  # alte Tabellen bleiben, es entsteht keine halbe Menge
        print(f"Abbruch, Tabellen nicht geschrieben: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(_overview(cells, rule.get("main_cell"), _metrics(rule)))
    return 0


def _write_tables(out_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Alle Tabellen erst in Temp-Dateien schreiben, dann je mit `os.replace` einsetzen. Scheitert das Schreiben, bleiben die
    alten Tabellen unverändert und die Temp-Dateien werden entfernt."""
    temps = {name: out_dir / f"{name}.tmp" for name in tables}
    try:
        for name, table in tables.items():
            table.to_csv(temps[name], index=False)
        for name in tables:
            os.replace(temps[name], out_dir / name)
    finally:
        for temp in temps.values():
            temp.unlink(missing_ok=True)


def cli() -> None:
    torch.set_num_threads(1)  # wie die Trainingsprozesse: mehrere Prozesse parallel, je ein Thread
    sys.exit(main())


if __name__ == "__main__":
    cli()
