import json

import pytest

from chrl.train.common import clean_previous_attempt, write_summary

VALID = {"final_return": 1.0, "final_cost": 2.0, "cost_std_last_fifth": 0.5, "multiplier_mean_last_fifth": 0.1,
         "multiplier_std_last_fifth": 0.01, "steps_per_s": 50.0, "wall_s": 20.0, "total_steps": 1000, "budget": 25.0}


def test_clean_previous_attempt_removes_results_but_keeps_launcher_files(tmp_path):
    for name in ("progress.csv", "summary.json", "summary.invalid.json", "run_info.json", "agent_config.json",
                 "hiro_config.json", "model.pt", "status.json", "stdout.log"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    clean_previous_attempt(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["status.json", "stdout.log"]


def test_clean_previous_attempt_removes_the_evaluation_of_the_old_attempt(tmp_path):
    # Eine Bewertung des alten Versuchs darf nach dem Neustart nicht neben dem neuen Modell stehen bleiben.
    for name in ("eval_episodes.csv", "eval_decisions.csv", "eval_summary.json", "status.json", "stdout.log"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    clean_previous_attempt(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["status.json", "stdout.log"]


def test_valid_summary_is_written_without_nan(tmp_path):
    write_summary(tmp_path, dict(VALID), expected_steps=1000)
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8")) == VALID
    assert not (tmp_path / "summary.invalid.json").exists()


def test_invalid_summary_exits_and_leaves_only_the_invalid_file(tmp_path):
    bad = {**VALID, "final_cost": float("nan")}
    with pytest.raises(SystemExit, match="final_cost"):
        write_summary(tmp_path, bad, expected_steps=1000)
    assert (tmp_path / "summary.invalid.json").exists() and not (tmp_path / "summary.json").exists()
