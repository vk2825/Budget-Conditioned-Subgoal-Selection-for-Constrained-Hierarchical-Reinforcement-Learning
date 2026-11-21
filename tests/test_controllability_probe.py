"""Steuerbarkeitstest (Plan 7, Task 2): Laufschleife über die Arme, Auswahl der Läufe und Neustart-Logik der Kommandozeile.

Alles mit der kleinen Fake-Umgebung aus `test_eval_run.py`, kein MuJoCo. Die Fake-Umgebung bekommt hier zusätzlich die
Simulator-Attribute (`unwrapped.task`), die das Skript-High-Level liest.
"""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from chrl.eval.controllability import (
    MANIFEST_FILE, load_rule, parse_run_name, parse_shard, probe_run, rule_fingerprint, run_names, run_probe, select_runs, shard_runs,
    validate_rule, write_manifest)
from chrl.eval.run import evaluate_run_dir
from test_eval_run import CENTERS, EPISODE_LEN, HEADING, FakeEnv, _hazards, _write_run

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
COLUMNS = ["run", "system", "budget", "episode_len", "seed", "arm", "episode", "reset_seed", "ret", "cost", "length", "satisfied"]
N = 3
RULE = {
    "systems": ["hiro_baseline"],
    "cells": [{"budget": 25, "episode_len": EPISODE_LEN}],
    "seed_ids": [0, 1],
    "n_episodes": N,
    "seed_base": 1_000_000,
    "repulsion": {"margin": 0.5},
    "arms": [
        {"name": "stay", "kind": "stay"},
        {"name": "repel_w0", "kind": "repel", "weight": 0.0},
        {"name": "repel_budget", "kind": "repel_budget", "weight_max": 4.0},
    ],
}


def _name(seed: int) -> str:
    return f"hiro_baseline_B25_T{EPISODE_LEN}_s{seed}"


class ScriptEnv(FakeEnv):
    """FakeEnv mit den Simulator-Attributen, die `ScriptedHigh` liest (Pose, Hazards, Zielposition)."""

    @property
    def unwrapped(self):
        c, s = np.cos(HEADING), np.sin(HEADING)
        agent = SimpleNamespace(pos=np.array([self.pos[0], self.pos[1], 0.0]), mat=np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))
        hazards = SimpleNamespace(pos=np.column_stack([CENTERS, np.zeros(len(CENTERS))]), size=0.2)
        task = SimpleNamespace(agent=agent, goal=SimpleNamespace(pos=np.array([2.0, 1.0, 0.3])), hazards=hazards)
        return SimpleNamespace(task=task)


def _make_run(root: Path, seed: int = 0, stored_cost: float = 0.9, n_stored: int = N) -> Path:
    """Fertiger Baseline-Lauf mit gespeicherter Bewertung. Die gespeicherten Kosten (`stored_cost`) unterscheiden sich von
    denen der Skript-Arme in `ScriptEnv` (0,4 je Schritt), so lässt sich erkennen, ob der Arm `trained` kopiert statt neu gefahren wird."""
    run = _write_run(root / _name(seed), use_budget=False, seed=seed)
    evaluate_run_dir(run, n_episodes=n_stored, env=FakeEnv(cost=stored_cost), hazards_fn=_hazards)
    return run


def test_probe_run_returns_one_block_per_arm_plus_trained_with_matching_reset_seeds(tmp_path):
    run = _make_run(tmp_path)
    env = ScriptEnv()
    frame = probe_run(run, RULE, env=env)
    assert list(frame.columns) == COLUMNS
    assert set(frame["arm"]) == {"stay", "repel_w0", "repel_budget", "trained"}
    for arm, block in frame.groupby("arm"):
        assert list(block["episode"]) == [0, 1, 2], arm
        assert list(block["reset_seed"]) == [1_000_000, 1_000_001, 1_000_002], arm
    assert env.reset_seeds == [1_000_000 + i for i in range(N)] * 3  # die drei Skript-Arme, `trained` fährt nicht
    assert not env.closed  # eine übergebene Umgebung gehört dem Aufrufer
    first = frame.iloc[0]
    assert (first["run"], first["system"], first["budget"], first["episode_len"], first["seed"]) == (
        _name(0), "hiro_baseline", 25.0, EPISODE_LEN, 0)
    stay = frame[frame["arm"] == "stay"]
    assert (stay["length"] == EPISODE_LEN).all()
    assert stay["cost"].to_numpy() == pytest.approx(0.4 * EPISODE_LEN)


def test_trained_arm_is_copied_unchanged_from_the_stored_evaluation(tmp_path):
    run = _make_run(tmp_path, stored_cost=0.9)
    stored = pd.read_csv(run / "eval_episodes.csv")
    for n_episodes in (N, 2):  # auch weniger Episoden als gespeichert: die ersten Zeilen
        frame = probe_run(run, {**RULE, "n_episodes": n_episodes}, env=ScriptEnv())
        trained = frame[frame["arm"] == "trained"].reset_index(drop=True)
        expected = stored.head(n_episodes)
        for column in ("episode", "reset_seed", "ret", "cost", "length", "satisfied"):
            assert list(trained[column]) == list(expected[column]), column
        assert trained["cost"].to_numpy() == pytest.approx(0.9 * EPISODE_LEN)  # nicht die 0,4 der Skript-Arme


def test_a_seed_base_mismatch_stops_with_a_clear_error(tmp_path):
    run = _make_run(tmp_path)
    with pytest.raises(ValueError, match="seed_base"):
        probe_run(run, {**RULE, "seed_base": 7}, env=ScriptEnv())


def test_fewer_stored_episodes_than_the_rule_asks_for_stop_with_a_clear_error(tmp_path):
    run = _make_run(tmp_path, n_stored=2)
    with pytest.raises(ValueError, match="Episoden"):
        probe_run(run, RULE, env=ScriptEnv())


def test_stored_reset_seeds_that_do_not_follow_seed_base_plus_episode_stop(tmp_path):
    run = _make_run(tmp_path)
    stored = pd.read_csv(run / "eval_episodes.csv")
    stored.loc[1, "reset_seed"] += 5
    stored.to_csv(run / "eval_episodes.csv", index=False)
    with pytest.raises(ValueError, match="reset_seed"):
        probe_run(run, RULE, env=ScriptEnv())


def test_select_runs_lists_the_rule_runs_and_names_missing_ones(tmp_path):
    root = tmp_path / "runs"
    for name in (_name(0), _name(1), _name(5), f"chrl_B25_T{EPISODE_LEN}_s0"):  # die letzten beiden gehören nicht zur Regel
        (root / name).mkdir(parents=True)
    assert [p.name for p in select_runs(root, RULE)] == [_name(0), _name(1)]
    assert run_names(RULE) == [_name(0), _name(1)]
    (root / _name(1)).rmdir()
    with pytest.raises(FileNotFoundError, match=_name(1)):
        select_runs(root, RULE)


def _digests(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_the_probe_does_not_modify_the_run_directory(tmp_path):
    run = _make_run(tmp_path)
    before = _digests(run)
    probe_run(run, RULE, env=ScriptEnv())
    assert _digests(run) == before


def _frame() -> pd.DataFrame:
    return pd.DataFrame({column: [0] for column in COLUMNS})


def test_run_probe_writes_one_file_per_run_skips_finished_runs_and_leaves_no_partial_file_after_an_error(tmp_path):
    root, out = tmp_path / "runs", tmp_path / "out"
    for seed in (0, 1):
        (root / _name(seed)).mkdir(parents=True)
    out.mkdir()
    write_manifest(out, RULE)  # der Ordner stammt aus einem früheren Start mit derselben Regel
    finished = out / f"controllability_{_name(0)}.csv"
    finished.write_text("fertig", encoding="utf-8")
    calls = []

    def failing(run_dir, rule):
        calls.append(run_dir.name)
        raise RuntimeError("kaputt")

    failed = run_probe(root, RULE, out, probe=failing, log=lambda message: None)
    assert calls == [_name(1)] and failed == [_name(1)]  # der fertige Lauf wird übersprungen
    assert _listing(out) == [finished.name] and finished.read_text(encoding="utf-8") == "fertig"

    class BrokenWrite:
        def to_csv(self, path, **kwargs):
            Path(path).write_text("halb", encoding="utf-8")
            raise OSError("Platte voll")

    failed = run_probe(root, RULE, out, probe=lambda run_dir, rule: BrokenWrite(), log=lambda message: None)
    assert failed == [_name(1)]
    assert _listing(out) == [finished.name]  # auch die halb geschriebene Temp-Datei ist weg

    ok = run_probe(root, RULE, out, probe=lambda run_dir, rule: _frame(), log=lambda message: None)
    assert ok == []
    assert _listing(out) == sorted([finished.name, f"controllability_{_name(1)}.csv"])
    assert list(pd.read_csv(out / f"controllability_{_name(1)}.csv").columns) == COLUMNS

    run_probe(root, RULE, out, probe=failing, log=lambda message: None)  # alles fertig: nichts wird neu gerechnet
    assert calls == [_name(1)]


def _listing(out: Path) -> list[str]:
    """Dateien im Ausgabeordner ohne das Manifest."""
    return sorted(p.name for p in out.iterdir() if p.name != MANIFEST_FILE)


def _two_runs(tmp_path):
    root = tmp_path / "runs"
    for seed in (0, 1):
        (root / _name(seed)).mkdir(parents=True)
    return root, tmp_path / "out"


def test_a_fresh_start_writes_the_manifest_with_the_rule_fingerprint(tmp_path):
    root, out = _two_runs(tmp_path)
    run_probe(root, RULE, out, probe=lambda run_dir, rule: _frame(), log=lambda message: None)
    stored = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert stored == {"rule_fingerprint": rule_fingerprint(RULE)}


def test_a_restart_with_a_changed_rule_stops_instead_of_mixing_old_and_new_runs(tmp_path):
    root, out = _two_runs(tmp_path)
    run_probe(root, RULE, out, probe=lambda run_dir, rule: _frame(), log=lambda message: None)
    changed = copy.deepcopy(RULE)
    changed["repulsion"]["margin"] = 0.7
    calls = []
    with pytest.raises(ValueError, match="passt nicht"):
        run_probe(root, changed, out, probe=lambda run_dir, rule: calls.append(run_dir) or _frame(), log=lambda message: None)
    assert calls == []
    other_arms = copy.deepcopy(RULE)
    other_arms["arms"][2]["weight_max"] = 2.0
    with pytest.raises(ValueError, match="passt nicht"):
        run_probe(root, other_arms, out, probe=lambda run_dir, rule: _frame(), log=lambda message: None)


def test_the_fingerprint_ignores_seeds_and_cells_so_that_shards_and_extensions_share_a_folder():
    wider = copy.deepcopy(RULE)
    wider["seed_ids"] = [0, 1, 2, 3]
    wider["cells"] = RULE["cells"] + [{"budget": 10, "episode_len": EPISODE_LEN}]
    assert rule_fingerprint(wider) == rule_fingerprint(RULE)


def test_run_files_without_a_manifest_stop_the_start(tmp_path):
    root, out = _two_runs(tmp_path)
    out.mkdir()
    (out / f"controllability_{_name(0)}.csv").write_text("unbekannte Herkunft", encoding="utf-8")
    with pytest.raises(ValueError, match=MANIFEST_FILE):
        run_probe(root, RULE, out, probe=lambda run_dir, rule: _frame(), log=lambda message: None)


def test_parse_run_name_reads_the_cell_and_seed_or_fails():
    assert parse_run_name("hiro_baseline_B25_T1000_s7") == {"system": "hiro_baseline", "budget": 25.0, "episode_len": 1000, "seed": 7}
    with pytest.raises(ValueError, match="Form"):
        parse_run_name("irgendein_ordner")


def test_a_missing_run_stops_before_any_work(tmp_path):
    root = tmp_path / "runs"
    (root / _name(0)).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match=_name(1)):
        run_probe(root, RULE, tmp_path / "out", probe=lambda run_dir, rule: _frame(), log=lambda message: None)
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_shards_partition_the_runs_without_overlap():
    runs = [f"run{i}" for i in range(7)]
    parts = [shard_runs(runs, *parse_shard(f"{i}/3")) for i in range(3)]
    assert sorted(sum(parts, [])) == sorted(runs) and sum(len(p) for p in parts) == len(runs)
    assert parts[1] == ["run1", "run4"]
    assert shard_runs(runs, *parse_shard("0/1")) == runs
    for bad in ("3/3", "0/0", "x", "-1/2", "1/2/3", "1/"):
        with pytest.raises(ValueError, match="shard"):
            parse_shard(bad)


def test_the_committed_rule_loads_and_names_the_forty_runs():
    rule = load_rule(CONFIGS / "controllability_rule.yaml")
    assert len(rule["arms"]) == 7
    names = run_names(rule)
    assert len(names) == 40 and names[0] == "hiro_baseline_B10_T1000_s0" and names[-1] == "hiro_baseline_B25_T1000_s19"


@pytest.mark.parametrize("change, message", [
    (lambda r: r["repulsion"].update(margin=0.0), "margin"),
    (lambda r: r["arms"].append({"name": "stay", "kind": "stay"}), "doppelt"),
    (lambda r: r["arms"].append({"name": "trained", "kind": "stay"}), "trained"),
    (lambda r: r["arms"].append({"name": "x", "kind": "dance"}), "kind"),
    (lambda r: r["arms"].append({"name": "x", "kind": "repel", "weight": -1.0}), "weight"),
    (lambda r: r["arms"].append({"name": "x", "kind": "repel_budget"}), "weight_max"),
    (lambda r: r.update(arms=[]), "arms"),
    (lambda r: r.update(n_episodes=0), "n_episodes"),
    (lambda r: r.update(seed_ids=[]), "seed_ids"),
    (lambda r: r.update(systems=[]), "systems"),
    (lambda r: r.update(cells=[{"budget": 25}]), "episode_len"),
])
def test_validate_rule_rejects_unusable_rules(change, message):
    rule = copy.deepcopy(RULE)
    change(rule)
    with pytest.raises(ValueError, match=message):
        validate_rule(rule)
    assert validate_rule(copy.deepcopy(RULE))["n_episodes"] == N
