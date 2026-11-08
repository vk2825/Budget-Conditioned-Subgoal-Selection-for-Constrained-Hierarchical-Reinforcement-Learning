"""Pilot der Überschreitungsgrenze auswerten: wählt f nach der vorab festgelegten Regel (configs/overshoot_pilot_rule.yaml).

Exit-Code 0: endgültige Wahl. 1: kein f zulässig (keine Ausweichwahl, die Entscheidung liegt bei der Autorin).
2: Läufe fehlen oder sind unbrauchbar (keine Wahl; `chosen` ist null, das kleinste bisher zulässige f steht nur in
`provisional_chosen`) oder die Auswertung bricht ab.
Alle Parameter des Pilots (Kandidaten, Seeds, Schritte, Schwellen) stehen in der Regel, nicht auf der Kommandozeile.
Je Kandidat f liegen die Läufe in `<runs-root>/<runs_prefix><Prozent>/` (siehe `chrl.analysis.overshoot_pilot`).

Das Kriterium kommt nach der Regel nur aus `summary.json` und `hiro_config.json` (Trainingsfenster). Ist ein Lauf zusätzlich
deterministisch bewertet (`eval_summary.json` und `eval_episodes.csv` von `chrl.eval.run`, passend zu `model.pt`, Schrittzahl,
Budget und Tabelle), stehen `eval_return` und `eval_overshoot` (mittleres max(0, Kosten - Budget) je Episode, wie in der
Gültigkeitsbedingung des Hauptlaufs) als beschreibende Spalten im Ergebnis; fehlt die Bewertung oder passt sie nicht, sind sie
null und `eval_notes` nennt bei einer unpassenden Bewertung den Grund. Wie in der echten Auswertung muss die Bewertung
`n_episodes`, `seed_base` und `eval_version` der Analyse-Regel (`--eval-rule`, Standard configs/overshoot_analysis.yaml) sowie
`episode_len` und `use_budget` des Pilots haben; das Kriterium der Pilot-Regel hängt davon nicht ab. Läufe mit mehr Trainingsschritten als `steps` zählen
(die Regel sagt "mindestens"), stehen aber in `steps_not_exact` und auf der Konsole.
"""
import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.overshoot import episode_overshoot
from chrl.analysis.overshoot_pilot import (EVAL_COLUMNS, choose_limit_fraction, expected_summary, run_id, run_problem,
                                           runs_dir_name, steps_not_exact, validate_rule)
from chrl.analysis.sweep_tables import csv_fingerprint

REPO = Path(__file__).resolve().parents[1]
EVAL_SUMMARY, EVAL_EPISODES = "eval_summary.json", "eval_episodes.csv"  # wie in chrl.eval.run (dort nicht importiert: lädt torch)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_evaluation(run_dir: Path, summary: dict, budget: float, wanted: dict) -> tuple[dict | None, str | None]:
    """(Werte, Grund) der deterministischen Bewertung eines gültigen Laufs.

    `wanted` sind die Angaben, die eine Bewertung haben muss, damit sie wie in der echten Auswertung zählt (`evaluation_spec`:
    `n_episodes`, `seed_base`, `eval_version` der Analyse-Regel, `episode_len` und `use_budget` des Pilots). Keine Bewertung
    (`eval_summary.json` fehlt): `(None, None)`. Eine Bewertung, die nicht dazu oder nicht zum Lauf gehört (anderer SHA-256 von
    `model.pt`, andere Schrittzahl, anderes Budget, Tabelle mit anderer Zeilenzahl oder anderem SHA-256) oder nicht lesbar ist:
    `(None, Grund)`. Sonst `({"eval_return": ..., "eval_overshoot": ...}, None)`.
    """
    path = run_dir / EVAL_SUMMARY
    if not path.is_file():
        return None, None
    content = _read_json(path)
    if not isinstance(content, dict):
        return None, f"{EVAL_SUMMARY} nicht lesbar"
    keys = ("mean_return", "model_sha256", "model_total_steps", "budget", "episodes_rows", "episodes_sha256", *wanted)
    if missing := [key for key in keys if key not in content]:
        return None, f"{EVAL_SUMMARY} nennt {', '.join(missing)} nicht"
    for key, value in wanted.items():
        if content[key] != value or type(content[key]) is not type(value):
            return None, f"{key} {content[key]!r} statt {value!r} (nicht die Bewertung der Analyse-Regel)"
    try:
        model_sha = hashlib.sha256((run_dir / "model.pt").read_bytes()).hexdigest()
        rows, sha = csv_fingerprint((run_dir / EVAL_EPISODES).read_bytes())
    except OSError as error:
        return None, f"model.pt oder {EVAL_EPISODES} nicht lesbar: {type(error).__name__}"
    if content["model_sha256"] != model_sha:
        return None, "die Bewertung gehört zu einem anderen model.pt"
    if content["model_total_steps"] != summary["total_steps"]:
        return None, f"model_total_steps {content['model_total_steps']!r} statt {summary['total_steps']!r}"
    if not _is_number(content["budget"]) or not math.isclose(content["budget"], budget):
        return None, f"budget {content['budget']!r} statt {budget!r}"
    if (rows, sha) != (content["episodes_rows"], content["episodes_sha256"]):
        return None, f"{EVAL_EPISODES} passt nicht zu {EVAL_SUMMARY} (Zeilenzahl oder SHA-256)"
    if not _is_number(content["mean_return"]):
        return None, f"mean_return ist keine endliche Zahl ({content['mean_return']!r})"
    try:
        overshoot = episode_overshoot(run_dir / EVAL_EPISODES, budget)
    except (OSError, ValueError) as error:
        return None, f"Überschreitung nicht berechenbar: {error}"
    return {"eval_return": float(content["mean_return"]), "eval_overshoot": overshoot}, None


def evaluation_spec(rule: dict, eval_rule: dict) -> dict:
    """Angaben einer passenden deterministischen Bewertung: `n_episodes`, `seed_base` und `eval_version` aus der Analyse-Regel
    des Hauptlaufs (configs/overshoot_analysis.yaml), `episode_len` und `use_budget` aus der Pilot-Regel."""
    missing = [key for key in ("n_episodes", "seed_base", "eval_version") if key not in eval_rule]
    if missing:
        raise ValueError(f"Die Analyse-Regel nennt {', '.join(missing)} nicht")
    return {"n_episodes": eval_rule["n_episodes"], "seed_base": eval_rule["seed_base"], "eval_version": eval_rule["eval_version"],
            "episode_len": rule["episode_len"], "use_budget": expected_summary(rule)["use_budget"]}


def load_runs(runs_root: Path, rule: dict, wanted: dict) -> tuple[pd.DataFrame, list[dict], list[dict], list[dict]]:
    """Gültige Läufe als Tabelle, alle Probleme (fehlend, unbrauchbar, passt nicht zum Kandidaten), die gültigen Läufe mit mehr
    Schritten als `steps` und die unpassenden deterministischen Bewertungen, je als Liste. `wanted` siehe `read_evaluation`."""
    rows, problems, not_exact, eval_notes = [], [], [], []
    for frac in rule["fractions"]:
        runs_dir = runs_root / runs_dir_name(frac, rule)
        for seed in rule["seeds"]:
            run_dir = runs_dir / run_id(seed, rule)
            summary = _read_json(run_dir / "summary.json")
            if summary is None:
                reason = "summary.json fehlt oder ist nicht lesbar"
            else:
                reason = run_problem(summary, _read_json(run_dir / "hiro_config.json"), frac, seed, rule)
            if reason is not None:
                problems.append({"frac": frac, "seed": seed, "run": str(run_dir), "reason": reason})
                continue
            if steps_not_exact(summary, rule):
                not_exact.append({"frac": frac, "seed": seed, "run": str(run_dir), "total_steps": summary["total_steps"]})
            evaluation, note = read_evaluation(run_dir, summary, rule["budget"], wanted)
            if note is not None:
                eval_notes.append({"frac": frac, "seed": seed, "run": str(run_dir), "reason": note})
            rows.append({"frac": frac, "seed": seed, "final_return": float(summary["final_return"]),
                         "final_overshoot": float(summary["final_overshoot"]),
                         **(evaluation or {column: math.nan for column in EVAL_COLUMNS})})
    columns = ["frac", "seed", "final_return", "final_overshoot", *EVAL_COLUMNS]
    return pd.DataFrame(rows, columns=columns), problems, not_exact, eval_notes


def _json_safe(value):
    """NaN (nicht vorhandene Kennzahl) als null schreiben, JSON-Schlüssel sind Text, `allow_nan=False` bleibt als Schutz."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def evaluate(args: argparse.Namespace) -> int:
    rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
    validate_rule(rule)
    wanted = evaluation_spec(rule, yaml.safe_load(args.eval_rule.read_text(encoding="utf-8")))
    runs, problems, not_exact, eval_notes = load_runs(args.runs_root, rule, wanted)
    result = choose_limit_fraction(runs, rule)
    result.update(rule=rule, runs=runs.to_dict("records"), problems=problems, steps_not_exact=not_exact,
                  eval_notes=eval_notes, runs_root=str(args.runs_root))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_json_safe(result), indent=2, allow_nan=False), encoding="utf-8")
    for frac, info in result["per_frac"].items():
        status = "zulässig" if info["admissible"] else f"nicht zulässig ({info['reason']})"
        print(f"f={frac:g} (Grenze {info['limit']:g}): Return {info['mean_return']:.2f}, Überschreitung "
              f"{info['mean_overshoot']:.2f}, Seeds in der Grenze {info['n_ok']}/{info['n_runs']}, {status}")
        if info["eval_n"]:
            print(f"    deterministisch bewertet ({info['eval_n']} Läufe, nur beschreibend): Return "
                  f"{info['eval_mean_return']:.2f}, Überschreitung {info['eval_mean_overshoot']:.2f}, "
                  f"in der Grenze {info['eval_n_ok']}/{info['eval_n']}")
    for problem in problems:
        print(f"Lauf f={problem['frac']:g} Seed {problem['seed']} zählt nicht: {problem['reason']}")
    for note in not_exact:
        print(f"Hinweis: Lauf f={note['frac']:g} Seed {note['seed']} hat total_steps {note['total_steps']} statt genau "
              f"{rule['steps']} (zählt, die Regel verlangt mindestens {rule['steps']})")
    for note in eval_notes:
        print(f"Hinweis: deterministische Bewertung von f={note['frac']:g} Seed {note['seed']} nicht verwendet: {note['reason']}")
    if not result["final"]:
        print(f"VORLÄUFIG: unvollständige f {result['incomplete']}, keine Wahl "
              f"(kleinstes bisher zulässiges f: {result['provisional_chosen']}).")
        return 2
    if result["chosen"] is None:
        print("Kein f zulässig. Keine Ausweichwahl, Entscheidung bei Vanessa.")
    print("Gewählt:", result["chosen"])
    return 0 if result["chosen"] is not None else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", type=Path, default=REPO / "runs", help="enthält je Kandidat f den Ordner <runs_prefix><Prozent>/")
    p.add_argument("--rule", type=Path, default=REPO / "configs" / "overshoot_pilot_rule.yaml")
    p.add_argument("--out", type=Path, default=REPO / "results" / "overshoot_pilot.json")
    p.add_argument("--eval-rule", type=Path, default=REPO / "configs" / "overshoot_analysis.yaml",
                   help="Analyse-Regel, deren n_episodes, seed_base und eval_version eine beschreibende Bewertung haben muss")
    args = p.parse_args()
    args.out.unlink(missing_ok=True)  # ein altes Ergebnis darf nach einem Abbruch nicht gültig aussehen
    try:
        code = evaluate(args)
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
