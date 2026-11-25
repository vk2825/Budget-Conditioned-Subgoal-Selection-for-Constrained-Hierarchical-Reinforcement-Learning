"""Laufschleife des Steuerbarkeitstests (Plan 7): trainierte Low-Levels der Baseline mit handgeschriebenem High-Level fahren.

Je Lauf (Namen `<system>_B<budget>_T<episode_len>_s<seed>`) fährt jeder Arm der Regel (`configs/controllability_rule.yaml`) dieselben
Episoden wie die gespeicherte Bewertung (`evaluate_policy` unverändert, Reset-Seed `seed_base + i`). Der Arm `trained` ist keine
neue Fahrt, sondern die ersten Zeilen der gespeicherten `eval_episodes.csv`; er ist die Vergleichslinie des trainierten High-Levels.
Die Laufordner werden nur gelesen. Das Ergebnis je Lauf ist eine CSV-Datei, die atomar (Temp-Datei, dann ersetzen) geschrieben
wird: ein Neustart überspringt fertige Läufe, und ein abgebrochener Lauf hinterlässt keine halbe Datei.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import hashlib
import json
import math
import os
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from chrl.analysis.hierarchy_checks import env_cfg_for_run, load_run_configs, open_env
from chrl.eval.rollout import evaluate_policy
from chrl.eval.run import EPISODES_FILE, EVAL_VERSION, SUMMARY_FILE
from chrl.eval.scripted_high import ARM_KINDS, ScriptedHigh
from chrl.hiro.agent import HiroAgent

TRAINED_ARM = "trained"
MANIFEST_FILE = "probe_manifest.json"
RESULT_COLUMNS = ["run", "system", "budget", "episode_len", "seed", "arm", "episode", "reset_seed", "ret", "cost", "length", "satisfied"]
_STORED_COLUMNS = ["episode", "reset_seed", "ret", "cost", "length", "satisfied"]
_RUN_NAME = re.compile(r"^(?P<system>.+)_B(?P<budget>\d+(?:\.\d+)?)_T(?P<episode_len>\d+)_s(?P<seed>\d+)$")
_REQUIRED = ("systems", "cells", "seed_ids", "n_episodes", "seed_base", "repulsion", "arms")


def _positive_finite(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{what} muss eine positive Zahl sein, ist {value!r}")
    return float(value)


def _non_negative_finite(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{what} muss eine Zahl ab 0 sein, ist {value!r}")
    return float(value)


def validate_rule(rule: dict) -> dict:
    """Prüft nur, was die Laufschleife braucht (die Urteile prüft die Auswertung, Task 3). Gibt die Regel zurück."""
    if not isinstance(rule, dict):
        raise ValueError(f"Die Regel muss ein Mapping sein, ist {type(rule).__name__}")
    for key in _REQUIRED:
        if key not in rule:
            raise ValueError(f"Die Regel nennt {key} nicht")
    for key in ("systems", "seed_ids", "cells", "arms"):
        if not isinstance(rule[key], list) or not rule[key]:
            raise ValueError(f"{key} der Regel muss eine nicht leere Liste sein, ist {rule[key]!r}")
    for cell in rule["cells"]:
        if not isinstance(cell, dict) or "budget" not in cell or "episode_len" not in cell:
            raise ValueError(f"Jede Zelle der Regel braucht budget und episode_len, ist {cell!r}")
        _positive_finite(cell["budget"], "budget einer Zelle")
        _positive_finite(cell["episode_len"], "episode_len einer Zelle")
    if isinstance(rule["n_episodes"], bool) or not isinstance(rule["n_episodes"], int) or rule["n_episodes"] < 1:
        raise ValueError(f"n_episodes der Regel muss eine ganze Zahl ab 1 sein, ist {rule['n_episodes']!r}")
    if isinstance(rule["seed_base"], bool) or not isinstance(rule["seed_base"], int):
        raise ValueError(f"seed_base der Regel muss eine ganze Zahl sein, ist {rule['seed_base']!r}")
    if not isinstance(rule["repulsion"], dict) or "margin" not in rule["repulsion"]:
        raise ValueError("repulsion der Regel muss margin nennen")
    _positive_finite(rule["repulsion"]["margin"], "margin der Abstoßung")
    if "env_id" in rule and (not isinstance(rule["env_id"], str) or not rule["env_id"]):
        raise ValueError(f"env_id der Regel muss ein nicht leerer Text sein, ist {rule['env_id']!r}")
    seen = set()
    for arm in rule["arms"]:
        if not isinstance(arm, dict) or not isinstance(arm.get("name"), str) or not arm["name"]:
            raise ValueError(f"Jeder Arm braucht einen Namen (name), ist {arm!r}")
        name = arm["name"]
        if name == TRAINED_ARM:
            raise ValueError(f"Der Name {TRAINED_ARM} ist für die gespeicherte Bewertung reserviert")
        if name in seen:
            raise ValueError(f"Der Arm {name} steht doppelt in der Regel")
        seen.add(name)
        if arm.get("kind") not in ARM_KINDS:
            raise ValueError(f"Arm {name}: kind {arm.get('kind')!r} unbekannt, erlaubt sind {ARM_KINDS}")
        if arm["kind"] == "repel":
            _non_negative_finite(arm.get("weight"), f"weight von {name}")
        if arm["kind"] == "repel_budget":
            _non_negative_finite(arm.get("weight_max"), f"weight_max von {name}")
        if arm["kind"] == "repel_threshold":
            threshold = arm.get("threshold")
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold < 1:  # fängt auch NaN
                raise ValueError(f"threshold von {name} muss eine Zahl zwischen 0 und 1 sein, ist {threshold!r}")
            _non_negative_finite(arm.get("weight_above"), f"weight_above von {name}")
            _non_negative_finite(arm.get("weight_below"), f"weight_below von {name}")
    return rule


def load_rule(path: Path) -> dict:
    return validate_rule(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _budget_text(budget) -> str:
    budget = float(budget)
    return str(int(budget)) if budget.is_integer() else str(budget)


def run_name(system: str, budget, episode_len, seed) -> str:
    return f"{system}_B{_budget_text(budget)}_T{int(episode_len)}_s{int(seed)}"


def parse_run_name(name: str) -> dict:
    """`<system>_B<budget>_T<episode_len>_s<seed>` -> `{system, budget, episode_len, seed}`; sonst `ValueError`."""
    match = _RUN_NAME.match(name)
    if match is None:
        raise ValueError(f"Der Laufname {name!r} hat nicht die Form <system>_B<budget>_T<episode_len>_s<seed>")
    return {"system": match["system"], "budget": float(match["budget"]), "episode_len": int(match["episode_len"]),
            "seed": int(match["seed"])}


def rule_fingerprint(rule: dict) -> str:
    """Hash der Regelteile, die das Verhalten der Arme bestimmen (Arme, Abstoßung, Episodenzahl, seed_base, dazu `env_id`, wenn
    die Regel eine Umgebung nennt; ohne `env_id` bleibt der Hash wie bei den Goal1-Regeln).

    Seeds und Zellen gehören nicht dazu: Anteile (`--shard`) und spätere Erweiterungen sollen im selben Ordner möglich bleiben."""
    rule = validate_rule(rule)
    relevant = {key: rule[key] for key in ("arms", "repulsion", "n_episodes", "seed_base")}
    if "env_id" in rule:
        relevant["env_id"] = rule["env_id"]
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode("utf-8")).hexdigest()


def write_manifest(out_dir: Path, rule: dict) -> None:
    """Legt `probe_manifest.json` mit dem Regel-Fingerabdruck an (atomar)."""
    path = Path(out_dir) / MANIFEST_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"rule_fingerprint": rule_fingerprint(rule)}, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def check_manifest(out_dir: Path, rule: dict) -> None:
    """Der Ordner muss zur Regel gehören: Manifest vorhanden und gleich dem Fingerabdruck, sonst `ValueError`."""
    path = Path(out_dir) / MANIFEST_FILE
    if not path.exists():
        raise ValueError(f"{path} fehlt: es ist unbekannt, mit welcher Regel die Läufe in {out_dir} entstanden sind")
    stored = json.loads(path.read_text(encoding="utf-8")).get("rule_fingerprint")
    if stored != rule_fingerprint(rule):
        raise ValueError(f"Die Regel passt nicht zu {path}: die Läufe in {out_dir} entstanden mit anderen Armen, Abstoßung, "
                         "Episodenzahl oder seed_base. Neuen Ausgabeordner verwenden")


def run_names(rule: dict) -> list[str]:
    """Namen der Läufe der Regel in der Reihenfolge System, Zelle, Seed."""
    rule = validate_rule(rule)
    return [run_name(system, cell["budget"], cell["episode_len"], seed)
            for system in rule["systems"] for cell in rule["cells"] for seed in rule["seed_ids"]]


def select_runs(runs_root: Path, rule: dict) -> list[Path]:
    """Laufordner der Regel unter `runs_root`; fehlt einer, nennt der Fehler alle fehlenden."""
    runs_root = Path(runs_root)
    names = run_names(rule)
    missing = [name for name in names if not (runs_root / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} von {len(names)} Läufen fehlen in {runs_root}: {', '.join(missing)}")
    return [runs_root / name for name in names]


def load_trained_agent(run_dir: Path, env) -> HiroAgent:
    """Das trainierte `HiroAgent` eines Laufs, streng geladen (wie in `evaluate_run_dir`)."""
    run_dir = Path(run_dir)
    for name in ("summary.json", "model.pt"):
        if not (run_dir / name).exists():
            raise FileNotFoundError(f"{run_dir / name} fehlt: der Lauf ist nicht fertig oder fehlgeschlagen")
    use_budget = json.loads((run_dir / "summary.json").read_text(encoding="utf-8")).get("use_budget")
    if not isinstance(use_budget, bool):
        raise ValueError(f"use_budget in {run_dir / 'summary.json'} muss true oder false sein, ist {use_budget!r}")
    agent_cfg, hiro_cfg = load_run_configs(run_dir)
    agent = HiroAgent(agent_cfg, hiro_cfg, env.observation_space.shape[0], use_budget=use_budget, seed=0)
    agent.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False))
    return agent


def _stored_trained_block(run_dir: Path, rule: dict) -> pd.DataFrame:
    """Die ersten `n_episodes` Zeilen der gespeicherten Bewertung, geprüft gegen `seed_base` und Version der Regel."""
    summary_path, episodes_path = run_dir / SUMMARY_FILE, run_dir / EPISODES_FILE
    for path in (summary_path, episodes_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} fehlt: der Lauf ist noch nicht bewertet (scripts/evaluate_pending.py)")
    stored = json.loads(summary_path.read_text(encoding="utf-8"))
    if stored.get("seed_base") != rule["seed_base"]:
        raise ValueError(f"seed_base {stored.get('seed_base')!r} in {summary_path} passt nicht zur Regel ({rule['seed_base']}): "
                         "die Arme sähen andere Layouts als die gespeicherte Bewertung")
    if stored.get("eval_version") != EVAL_VERSION:
        raise ValueError(f"eval_version {stored.get('eval_version')!r} in {summary_path} ist nicht {EVAL_VERSION}")
    n = rule["n_episodes"]
    episodes = pd.read_csv(episodes_path)
    if len(episodes) < n:
        raise ValueError(f"{episodes_path} hat nur {len(episodes)} Episoden, die Regel verlangt {n}")
    head = episodes.head(n).reset_index(drop=True)
    expected_seeds = [rule["seed_base"] + i for i in range(n)]
    if list(head["episode"]) != list(range(n)) or list(head["reset_seed"]) != expected_seeds:
        raise ValueError(f"reset_seed in {episodes_path} folgt nicht seed_base + episode: die Layouts passen nicht zusammen")
    return head[_STORED_COLUMNS]


def probe_run(run_dir: Path, rule: dict, env=None) -> pd.DataFrame:
    """Alle Arme der Regel auf einem Lauf, dazu der Arm `trained` aus der gespeicherten Bewertung (Spalten `RESULT_COLUMNS`).

    Eine übergebene Umgebung gehört dem Aufrufer, eine selbst geöffnete wird geschlossen. Der Laufordner wird nur gelesen.
    """
    rule = validate_rule(rule)
    run_dir = Path(run_dir)
    match = _RUN_NAME.match(run_dir.name)
    if match is None:
        raise ValueError(f"Der Laufname {run_dir.name!r} hat nicht die Form <system>_B<budget>_T<episode_len>_s<seed>")
    system, seed = match["system"], int(match["seed"])
    env_cfg = env_cfg_for_run(run_dir)
    if "env_id" in rule and env_cfg["env_id"] != rule["env_id"]:
        raise ValueError(f"{run_dir.name} stammt aus {env_cfg['env_id']}, die Regel gilt für {rule['env_id']}")
    if not math.isclose(float(match["budget"]), env_cfg["budget"]) or int(match["episode_len"]) != env_cfg["episode_len"]:
        raise ValueError(f"Der Name {run_dir.name} widerspricht der summary.json (budget {env_cfg['budget']:g}, "
                         f"episode_len {env_cfg['episode_len']})")
    if not any(math.isclose(float(c["budget"]), env_cfg["budget"]) and int(c["episode_len"]) == env_cfg["episode_len"]
               for c in rule["cells"]):
        raise ValueError(f"{run_dir.name} gehört zu keiner Zelle der Regel")
    trained = _stored_trained_block(run_dir, rule)  # vor dem Öffnen der Umgebung: ein Konflikt bricht früh ab
    _, hiro_cfg = load_run_configs(run_dir)
    n, seed_base = rule["n_episodes"], rule["seed_base"]
    owns_env = env is None
    if owns_env:
        env = open_env(env_cfg)
    try:
        agent = load_trained_agent(run_dir, env)
        blocks = []
        for arm in rule["arms"]:
            high = ScriptedHigh(agent.low, env, hiro_cfg.goal_scale, arm, float(rule["repulsion"]["margin"]))
            episodes, _ = evaluate_policy(high, env, hiro_cfg.k, env_cfg["budget"], env_cfg["episode_len"], n, seed_base)
            blocks.append(episodes.assign(arm=arm["name"]))
    finally:
        if owns_env:
            env.close()
    blocks.append(trained.assign(arm=TRAINED_ARM))
    frame = pd.concat(blocks, ignore_index=True)
    frame = frame.assign(run=run_dir.name, system=system, budget=env_cfg["budget"], episode_len=env_cfg["episode_len"], seed=seed)
    return frame[RESULT_COLUMNS]


def parse_shard(text: str) -> tuple[int, int]:
    """`i/n` mit 0 <= i < n."""
    match = re.fullmatch(r"(\d+)/(\d+)", text.strip())
    if match is None or int(match[2]) < 1 or int(match[1]) >= int(match[2]):
        raise ValueError(f"--shard muss die Form i/n mit 0 <= i < n haben, ist {text!r}")
    return int(match[1]), int(match[2])


def shard_runs(runs: list, index: int, count: int) -> list:
    """Jeden `count`-ten Lauf ab `index`; die Teile überlappen nicht und ergeben zusammen alle Läufe."""
    return runs[index::count]


def _log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def run_probe(runs_root: Path, rule: dict, out_dir: Path, shard: tuple[int, int] = (0, 1), probe=probe_run, log=_log) -> list[str]:
    """Schleife über die Läufe des Anteils `shard`; je Lauf eine Datei `controllability_<Lauf>.csv` in `out_dir`.

    Vorhandene Dateien werden übersprungen (Neustart). Eine Datei entsteht als Temp-Datei und wird erst nach dem
    vollständigen Schreiben ersetzt; scheitert ein Lauf, bleibt nichts davon stehen, der Traceback geht auf stderr und die Schleife
    macht mit dem nächsten weiter. Fehlt ein Lauf der Regel, bricht sie vor jeder Arbeit ab. Rückgabe: Namen der gescheiterten Läufe.
    """
    rule = validate_rule(rule)
    runs = shard_runs(select_runs(runs_root, rule), *shard)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / MANIFEST_FILE).exists():
        check_manifest(out_dir, rule)  # Ordner einer anderen Regel: Abbruch vor jeder Arbeit statt Mischung alter und neuer Läufe
    elif any(out_dir.glob("controllability_*.csv")):
        raise ValueError(f"{out_dir} enthält Lauf-Dateien ohne {MANIFEST_FILE}: Herkunft unbekannt, neuen Ausgabeordner verwenden")
    else:
        write_manifest(out_dir, rule)
    failed = []
    log(f"Start: {len(runs)} Läufe (Anteil {shard[0]}/{shard[1]}), {len(rule['arms'])} Arme, {rule['n_episodes']} Episoden je Arm")
    for run_dir in runs:
        target = out_dir / f"controllability_{run_dir.name}.csv"
        if target.exists():
            log(f"übersprungen {run_dir.name}: Datei vorhanden")
            continue
        tmp = target.with_name(target.name + ".tmp")
        start = time.perf_counter()
        try:
            frame = probe(run_dir, rule)
            frame.to_csv(tmp, index=False)
            os.replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            print(f"FEHLER bei {run_dir.name}:", flush=True)
            traceback.print_exc()
            failed.append(run_dir.name)
            continue
        seconds = time.perf_counter() - start
        steps = int(frame.loc[frame["arm"] != TRAINED_ARM, "length"].sum())
        log(f"fertig {run_dir.name} in {seconds:.0f} s ({steps / max(seconds, 1e-9):.0f} Schritte/s)")
    return failed
