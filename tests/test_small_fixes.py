import json
import os
import time

import pytest

from chrl.launch.benchmark import aggregate_throughput
from chrl.launch.matrix import expand_matrix
from chrl.launch.status import summarize
from chrl.runinfo import collect_run_info


def test_duplicate_run_ids_are_rejected():
    cfg = {
        "systems": ["x"],
        "cells": [{"budget": 25.0, "episode_len": 1000}, {"budget": 25.0000001, "episode_len": 1000}],
        "seeds": [0],
    }
    with pytest.raises(ValueError):
        expand_matrix(cfg)


def test_git_failure_gives_none_not_false(tmp_path):
    assert collect_run_info(tmp_path)["git_dirty"] is None


def test_non_finite_throughput_is_rejected():
    with pytest.raises(ValueError):
        aggregate_throughput([{"steps_per_s": 100}, {"steps_per_s": float("nan")}])


def test_stale_running_run_is_reported(tmp_path):
    run = tmp_path / "a"
    run.mkdir()
    status = {"state": "running", "started_at": 0.0, "finished_at": None, "exit_code": None}
    (run / "status.json").write_text(json.dumps(status), encoding="utf-8")
    log = run / "stdout.log"
    log.write_text("x", encoding="utf-8")
    old = time.time() - 7200
    os.utime(log, (old, old))
    assert summarize(tmp_path, total=1)["stale"] == ["a"]
    os.utime(log, None)  # frisch beschrieben
    assert summarize(tmp_path, total=1)["stale"] == []
