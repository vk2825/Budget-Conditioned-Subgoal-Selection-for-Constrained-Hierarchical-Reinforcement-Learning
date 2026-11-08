"""Wahl der Grenze f für das Überschreitungssignal nach einer vorab festgelegten Regel (configs/overshoot_pilot_rule.yaml).

Das Überschreitungssignal (`cost_signal=overshoot`) lässt nur Kosten über dem Budget zählen; die Grenze des Multiplikators ist
`f * B`. Der Pilot läuft nur mit der Baseline, je Kandidat f ein Ordner `<runs_prefix><Prozent>` unterhalb von `--runs-root`
(Prozent = f * 100 als ganze Zahl, ohne Gleitkomma-Rauschen im Ordnernamen).

Ein f ist zulässig, wenn alle Läufe gültig sind, mindestens `min_seeds_ok` Seeds `final_overshoot <= tolerance * f * B` haben
(Gleichheit zählt als eingehalten) und der mittlere `final_return` über alle gültigen Läufe dieses f mindestens `min_return`
beträgt. Gewählt wird das kleinste zulässige f; ohne zulässiges f gibt es keine Wahl. Die Wahl (`chosen`) gibt es nur, wenn
alle Kandidaten vollständig sind; solange Läufe fehlen, steht das kleinste bisher zulässige f nur in `provisional_chosen`.

Das Kriterium der Regel ist das Trainingsfenster (`final_overshoot` und `final_return` aus `summary.json`). Liegt für einen Lauf
eine passende deterministische Bewertung vor (`eval_return`, `eval_overshoot`, siehe `scripts/evaluate_overshoot_pilot.py`),
steht sie je f zusätzlich in `eval_*`, nur beschreibend: die Gültigkeitsbedingung des Hauptlaufs (configs/overshoot_analysis.yaml)
misst die deterministische Bewertung, nicht das Trainingsfenster.
"""
import math

import pandas as pd

_COLUMNS = ("frac", "seed", "final_return", "final_overshoot")
EVAL_COLUMNS = ("eval_return", "eval_overshoot")  # optional, NaN = keine passende Bewertung


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_rule(rule: dict) -> None:
    """Widersprüchliche Regeln früh ablehnen (ValueError), statt später still etwas Falsches auszuwerten."""
    fractions = rule["fractions"]
    if not fractions or not all(_is_number(f) and math.isfinite(f) and f > 0 for f in fractions):
        raise ValueError(f"fractions muss eine nichtleere Liste endlicher Zahlen > 0 sein, ist aber {fractions!r}")
    if len(set(fractions)) != len(fractions):
        raise ValueError(f"fractions enthält doppelte Werte: {fractions}")
    names = [runs_dir_name(f, rule) for f in fractions]  # prüft nebenbei, dass f * 100 ganzzahlig ist
    if len(set(names)) != len(names):
        raise ValueError(f"fractions ergibt doppelte Ordnernamen: {names}")
    if not (isinstance(rule["k"], int) and not isinstance(rule["k"], bool) and rule["k"] > 0):
        raise ValueError(f"k muss eine ganze Zahl > 0 sein, ist aber {rule['k']!r}")
    for key in ("goal_scale", "budget_floor"):
        if not (_is_number(rule[key]) and math.isfinite(rule[key])):
            raise ValueError(f"{key} muss eine endliche Zahl sein, ist aber {rule[key]!r}")
    seeds = rule["seeds"]
    if not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds muss eine nichtleere Liste verschiedener ganzer Zahlen sein, ist aber {seeds!r}")
    if not 1 <= rule["min_seeds_ok"] <= len(seeds):
        raise ValueError(f"min_seeds_ok={rule['min_seeds_ok']} passt nicht zu {len(seeds)} Seeds")
    for key in ("tolerance", "budget"):
        if not (_is_number(rule[key]) and math.isfinite(rule[key]) and rule[key] > 0):
            raise ValueError(f"{key} muss eine endliche Zahl > 0 sein, ist aber {rule[key]!r}")
    if not (_is_number(rule["min_return"]) and math.isfinite(rule["min_return"])):
        raise ValueError(f"min_return muss eine endliche Zahl sein, ist aber {rule['min_return']!r}")


def runs_dir_name(frac: float, rule: dict) -> str:
    """Ordnername der Läufe eines Kandidaten f unterhalb von `--runs-root`, z. B. `overshoot_pilot_f20` für f = 0,2."""
    percent = round(frac * 100)
    if percent < 1 or not math.isclose(frac * 100, percent, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"f={frac!r} ist kein ganzzahliges Vielfaches von 0,01; der Ordnername ist nicht eindeutig")
    return f"{rule['runs_prefix']}{percent}"


def run_id(seed: int, rule: dict) -> str:
    return f"{rule['system']}_B{rule['budget']:g}_T{rule['episode_len']}_s{seed}"


def expected_summary(rule: dict) -> dict:
    """Werte, die die `summary.json` jedes Laufs haben muss (System, Budget-Eingabe, Episodenlänge, Umgebung, k).

    `goal_scale` (Gleitkommazahl) und `budget_floor` (steht in `hiro_config.json`) prüft `run_problem` mit `isclose`.
    """
    return {"algo": rule["system"], "use_budget": False, "episode_len": rule["episode_len"], "env_id": rule["env_id"],
            "k": rule["k"]}


def _matches(found, wanted) -> bool:
    return found == wanted and type(found) is type(wanted)


def run_problem(summary, hiro_config, frac: float, seed: int, rule: dict) -> str | None:
    """Grund, warum ein Lauf nicht zu Kandidat `frac` und `seed` gehört oder unbrauchbar ist (None = gültig).

    Der Ordnername allein sagt nichts darüber, mit welcher Konfiguration gelaufen wurde: `summary.json` muss zu System,
    Budget, Episodenlänge, Umgebung, k, goal_scale, Seed und Schrittzahl passen, `hiro_config.json` zu `cost_signal=overshoot`
    mit diesem f und zur Untergrenze `budget_floor` (dieselbe Hierarchie-Konfiguration wie im Hauptsweep).
    """
    if not isinstance(summary, dict):
        return "summary.json ist kein Objekt"
    for key, wanted in {**expected_summary(rule), "seed": seed}.items():
        if key not in summary or not _matches(summary[key], wanted):
            return f"{key} ist {summary.get(key)!r}, erwartet {wanted!r}"
    if not _is_number(summary.get("budget")) or not math.isclose(summary["budget"], rule["budget"]):
        return f"budget ist {summary.get('budget')!r}, erwartet {rule['budget']!r}"
    # Die Regel verlangt "mindestens"; mehr Schritte als `steps` meldet `steps_not_exact`, ohne den Lauf auszuschließen.
    if not _is_number(summary.get("total_steps")) or summary["total_steps"] < rule["steps"]:
        return f"total_steps ist {summary.get('total_steps')!r}, erwartet mindestens {rule['steps']}"
    if not _is_number(summary.get("goal_scale")) or not math.isclose(summary["goal_scale"], rule["goal_scale"], rel_tol=1e-9):
        return f"goal_scale ist {summary.get('goal_scale')!r}, erwartet {rule['goal_scale']!r}"
    for key in ("final_return", "final_overshoot"):
        if not _is_number(summary.get(key)) or not math.isfinite(summary[key]):
            return f"{key} ist nicht endlich oder fehlt ({summary.get(key)!r})"
    if not isinstance(hiro_config, dict) or hiro_config.get("cost_signal") != "overshoot":
        return "hiro_config.json nennt nicht cost_signal=overshoot"
    found = hiro_config.get("overshoot_limit_frac")
    if not _is_number(found) or not math.isclose(found, frac, rel_tol=1e-9):
        return f"overshoot_limit_frac ist {found!r}, erwartet {frac!r}"
    floor = hiro_config.get("budget_floor")
    if not _is_number(floor) or not math.isclose(floor, rule["budget_floor"], rel_tol=1e-9):
        return f"budget_floor ist {floor!r}, erwartet {rule['budget_floor']!r}"
    return None


def steps_not_exact(summary: dict, rule: dict) -> bool:
    """Der (gültige) Lauf hat mehr Trainingsschritte als `steps` der Regel. Er zählt nach der Regel ("mindestens"), die Läufe
    der Kandidaten wären dann aber nicht gleich lang; das Skript meldet ihn deshalb."""
    return summary["total_steps"] != rule["steps"]


def _within(overshoot: float, limit: float) -> bool:
    return overshoot <= limit or math.isclose(overshoot, limit, rel_tol=1e-9)


def _check_runs(runs: pd.DataFrame, rule: dict) -> pd.DataFrame:
    missing = [column for column in _COLUMNS if column not in runs.columns]
    if missing:
        raise ValueError(f"runs fehlen Spalten: {missing}")
    for column in ("final_return", "final_overshoot"):
        values = pd.to_numeric(runs[column], errors="coerce")
        if not values.map(math.isfinite).all():
            raise ValueError(f"{column} ist nicht endlich in den Zeilen {runs.index[~values.map(math.isfinite)].tolist()}")
    for column in EVAL_COLUMNS:  # optional; NaN heißt keine passende Bewertung, ein Text wäre ein Fehler des Aufrufers
        if column in runs.columns:
            values = pd.to_numeric(runs[column], errors="coerce")
            if (values.isna() & runs[column].notna()).any():
                raise ValueError(f"{column} enthält Werte, die keine Zahl sind")
            runs = runs.assign(**{column: values.astype(float)})
    candidates = rule["fractions"]
    snapped = []
    for frac in runs["frac"]:
        matches = [c for c in candidates if math.isclose(c, frac, rel_tol=1e-9)]
        if not matches:
            raise ValueError(f"frac={frac!r} gehört nicht zu den Kandidaten {candidates}")
        snapped.append(matches[0])
    runs = runs.assign(frac=snapped)
    unknown = sorted(set(runs["seed"]) - set(rule["seeds"]))
    if unknown:
        raise ValueError(f"Seeds {unknown} gehören nicht zur Regel ({rule['seeds']})")
    if runs.duplicated(subset=["frac", "seed"]).any():
        raise ValueError("runs enthält denselben Lauf (frac, seed) mehrfach")
    return runs


def _describe_eval(part: pd.DataFrame, limit: float) -> dict:
    """Beschreibende Werte der deterministischen Bewertung je f (nur Läufe mit passender Bewertung, `eval_n` zählt sie):
    Mittel von Return und Überschreitung und wie viele Läufe deterministisch in der Grenze liegen. Kein Teil des Kriteriums."""
    info = {"eval_n": 0, "eval_n_ok": 0, "eval_mean_return": math.nan, "eval_mean_overshoot": math.nan}
    if not set(EVAL_COLUMNS) <= set(part.columns):
        return info
    rated = part[part["eval_overshoot"].map(math.isfinite) & part["eval_return"].map(math.isfinite)]
    if len(rated):
        info.update(eval_n=len(rated), eval_n_ok=int(sum(_within(float(o), limit) for o in rated["eval_overshoot"])),
                    eval_mean_return=float(rated["eval_return"].mean()),
                    eval_mean_overshoot=float(rated["eval_overshoot"].mean()))
    return info


def _describe(frac: float, part: pd.DataFrame, rule: dict) -> dict:
    n_seeds = len(rule["seeds"])
    limit = rule["tolerance"] * frac * rule["budget"]
    info = {"n_runs": len(part), "n_ok": 0, "mean_return": math.nan, "mean_overshoot": math.nan, "limit": limit,
            "admissible": False, "reason": "", **_describe_eval(part, limit)}
    if len(part) < n_seeds:
        info["reason"] = f"unvollständig: {len(part)} von {n_seeds} Läufen gültig"
        if len(part) == 0:
            return info
    info.update(n_ok=int(sum(_within(float(o), limit) for o in part["final_overshoot"])),
                mean_return=float(part["final_return"].mean()), mean_overshoot=float(part["final_overshoot"].mean()))
    if info["reason"]:
        return info
    if info["n_ok"] < rule["min_seeds_ok"]:
        info["reason"] = (f"Grenze verletzt: {info['n_ok']} von {len(part)} Seeds mit Überschreitung <= {limit:g} "
                          f"(verlangt: {rule['min_seeds_ok']})")
    elif info["mean_return"] < rule["min_return"]:
        info["reason"] = f"Return unter der Lernschwelle: {info['mean_return']:.2f} < {rule['min_return']:g}"
    else:
        info["admissible"] = True
    return info


def choose_limit_fraction(runs: pd.DataFrame, rule: dict) -> dict:
    """Kleinstes zulässiges f nach der Regel wählen.

    `runs` hat eine Zeile je gültigem Lauf mit den Spalten `frac, seed, final_return, final_overshoot` (nur gültige Läufe;
    fehlende oder unbrauchbare Läufe fehlen einfach), optional `eval_return` und `eval_overshoot` (NaN: keine passende
    Bewertung; nur beschreibend). Ein f mit weniger Läufen als Seeds ist unvollständig und nicht zulässig, das Ergebnis dann
    nur vorläufig (`final` False, `incomplete` nennt die f): `chosen` ist dann None, denn ein kleineres, noch unvollständiges
    f könnte zulässig werden, und das kleinste bisher zulässige f steht nur in `provisional_chosen`. Mit `final` ist
    `provisional_chosen` None und `chosen` die Wahl (None, wenn kein f zulässig ist).
    """
    validate_rule(rule)
    runs = _check_runs(runs, rule)
    per_frac = {frac: _describe(frac, runs[runs["frac"] == frac], rule) for frac in rule["fractions"]}
    incomplete = [frac for frac, info in per_frac.items() if info["n_runs"] < len(rule["seeds"])]
    admissible = [frac for frac, info in per_frac.items() if info["admissible"]]
    smallest = min(admissible) if admissible else None
    final = not incomplete
    return {"chosen": smallest if final else None, "provisional_chosen": None if final else smallest, "per_frac": per_frac,
            "incomplete": incomplete, "final": final}
