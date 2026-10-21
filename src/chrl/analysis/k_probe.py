"""Auswertung des k-Vergleichs nach einer vorab festgelegten Regel (configs/k_probe_rule.yaml, configs/goal2_probe_rule.yaml).

Die Regel hat vier optionale Schlüssel, damit dasselbe Verfahren für eine andere Umgebung gilt. Fehlen sie, verhält sich
alles wie im ersten k-Vergleich: `seed_ids` (Seeds der Läufe, Standard `0` bis `seeds - 1`), `runs_prefix` (Ordner je k ist
`<runs-root>/<runs_prefix><k>`, Standard `hiro_probe_k`), `env_id` (Umgebung, die die `summary.json` jedes Laufs nennen
muss, Standard: nicht geprüft) und `min_return` (Lernschwelle für den mittleren Return eines k, Standard: kein Tor).
"""
import json
import math
from pathlib import Path

import pandas as pd

_TIE_BREAKS = {"larger_k": max, "smaller_k": min}
DEFAULT_RUNS_PREFIX = "hiro_probe_k"


def rule_seed_ids(rule: dict) -> list[int]:
    """Seeds der Läufe: `seed_ids` der Regel, sonst `0` bis `seeds - 1`. `seed_ids` muss zu `seeds` passen, ohne Duplikate."""
    seed_ids = rule.get("seed_ids")
    if seed_ids is None:
        return list(range(rule["seeds"]))
    if not isinstance(seed_ids, list) or not all(isinstance(s, int) and not isinstance(s, bool) for s in seed_ids):
        raise ValueError(f"seed_ids muss eine Liste ganzer Zahlen sein, ist aber {seed_ids!r}")
    if len(seed_ids) != rule["seeds"]:
        raise ValueError(f"seed_ids nennt {len(seed_ids)} Seeds, seeds ist aber {rule['seeds']}")
    if len(set(seed_ids)) != len(seed_ids):
        raise ValueError(f"seed_ids enthält doppelte Seeds: {seed_ids}")
    return list(seed_ids)


def runs_dir_name(k: int, rule: dict) -> str:
    """Ordnername der Läufe eines k unterhalb von `--runs-root`."""
    return f"{rule.get('runs_prefix', DEFAULT_RUNS_PREFIX)}{k}"


def expected_summary(k: int, rule: dict) -> dict:
    """Werte, die die `summary.json` jedes Laufs dieses k haben muss (`env_id` nur, wenn die Regel eine Umgebung nennt)."""
    expected = {"k": k, "algo": rule["system"], "use_budget": False, "episode_len": rule["episode_len"],
                "goal_scale": rule["goal_scale_per_step"] * k}
    if "env_id" in rule:
        expected["env_id"] = rule["env_id"]
    return expected


def _describe(k: int, runs: pd.DataFrame, rule: dict) -> dict:
    """Kennzahlen eines k und ob es zulässig ist: alle Läufe fertig, genug Seeds unter der Kostengrenze und, falls die
    Regel `min_return` nennt, der mittlere Return (über alle gültigen Läufe) mindestens so hoch (zuerst das Constraint)."""
    ok = runs[runs["status"] == "ok"].dropna(subset=["final_return", "final_cost"])
    info = {"n_runs": len(runs), "n_ok": len(ok), "feasible_seeds": 0, "mean_return": math.nan,
            "std_return": math.nan, "mean_cost": math.nan, "eligible": False, "reason": ""}
    if len(ok) < len(runs) or ok.empty:
        info["reason"] = f"unvollständig: {len(ok)} von {len(runs)} Läufen gültig"
        return info
    limit = rule["budget"] + rule["cost_tolerance"]
    info.update(
        feasible_seeds=int((ok["final_cost"] <= limit).sum()),
        mean_return=float(ok["final_return"].mean()),
        std_return=float(ok["final_return"].std(ddof=1)) if len(ok) > 1 else 0.0,
        mean_cost=float(ok["final_cost"].mean()),
    )
    if info["feasible_seeds"] < rule["min_seeds_feasible"]:
        info["reason"] = (f"Constraint verletzt: {info['feasible_seeds']} von {len(ok)} Seeds mit Kosten <= {limit:g} "
                          f"(verlangt: {rule['min_seeds_feasible']})")
        return info
    min_return = rule.get("min_return")
    if min_return is not None and info["mean_return"] < min_return:
        info["reason"] = f"Return unter der Lernschwelle: {info['mean_return']:.2f} < {min_return:g}"
        return info
    info["eligible"] = True
    return info


def choose_k(tables: dict[int, pd.DataFrame], rule: dict) -> dict:
    """Zulässige k (alle Läufe gültig, genug Seeds unter der Kostengrenze, optional Return über `min_return`) nach mittlerem
    Return ordnen.

    Gleichstand: zulässige k, deren mittlerer Return höchstens `tie_margin_std` Seed-Streuungen (des besten k) unter dem
    besten liegt. Dort entscheidet `tie_break` (`larger_k` oder `smaller_k`). Ohne zulässiges k wird nichts gewählt.
    """
    if rule["tie_break"] not in _TIE_BREAKS:
        raise ValueError(f"Unbekannter tie_break {rule['tie_break']!r}, erlaubt: {sorted(_TIE_BREAKS)}")
    per_k = {k: _describe(k, runs, rule) for k, runs in tables.items()}
    incomplete = sorted(k for k, info in per_k.items() if info["n_ok"] < info["n_runs"] or info["n_ok"] == 0)
    result = {"chosen_k": None, "tied": [], "per_k": per_k, "rule": rule, "incomplete": incomplete,
              "final": not incomplete}  # mit fehlenden Läufen ist jede Wahl vorläufig
    eligible = {k: info for k, info in per_k.items() if info["eligible"]}
    if not eligible:
        return result
    best = max(eligible, key=lambda k: eligible[k]["mean_return"])
    threshold = eligible[best]["mean_return"] - rule["tie_margin_std"] * eligible[best]["std_return"]
    result["tied"] = sorted(k for k, info in eligible.items() if info["mean_return"] >= threshold - 1e-12 or k == best)
    result["chosen_k"] = _TIE_BREAKS[rule["tie_break"]](result["tied"])
    return result


def _matches(found, wanted) -> bool:
    if isinstance(wanted, float):
        return isinstance(found, (int, float)) and not isinstance(found, bool) and math.isclose(found, wanted, rel_tol=1e-9)
    return found == wanted and type(found) is type(wanted)


def verify_runs(runs: pd.DataFrame, runs_dir: Path, expected: dict) -> pd.DataFrame:
    """Läufe, deren `summary.json` nicht zu `expected` passt (k, goal_scale, Algorithmus, use_budget, Episodenlänge, ggf. env_id),
    zählen nicht (Status `mismatch`). Der Ordnername allein sagt nichts darüber, mit welcher Konfiguration gelaufen wurde.
    """
    runs = runs.copy()
    for index, row in runs[runs["status"] == "ok"].iterrows():
        try:
            summary = json.loads((Path(runs_dir) / row["run_id"] / "summary.json").read_text(encoding="utf-8"))
            good = isinstance(summary, dict) and all(
                key in summary and _matches(summary[key], wanted) for key, wanted in expected.items())
        except (OSError, ValueError):
            good = False
        if not good:
            runs.loc[index, "status"] = "mismatch"
            runs.loc[index, ["final_return", "final_cost"]] = math.nan
    return runs
