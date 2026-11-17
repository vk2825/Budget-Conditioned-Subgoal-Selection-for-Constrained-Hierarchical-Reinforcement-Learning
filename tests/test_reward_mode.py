import csv
import dataclasses
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from chrl.config import config_hash
from chrl.hiro.config import HiroConfig, load_hiro_config
from chrl.hiro.segment import Segment
from test_train_hiro import HIRO, K, FakeHiroEnv, _run

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# Fingerabdrücke eines kurzen Standardlaufs (reward_mode fehlt), ermittelt am Stand 7dc2743 vor dem Einbau von reward_mode.
PLAIN_PROGRESS_SHA = "79bfa361ae51d412c0d185dbb426d157f2b061b182192790c89b72036164c015"
PLAIN_MODEL_SHA = "3cd08e43c01d9006d8f84e721f2adf3372670a3c086e69f93d9cacd7e437fb11"
PLAIN_BUFFERS_SHA = "ad8cac9443896968ca2085784c5619e40c08536b9abc7b4557740d0edd7c29e5"


def _gated(**extra):
    return load_hiro_config(CONFIGS / "hiro.yaml", {"k": K, "relabel_candidates": 2, "reward_mode": "gated", **extra})


def test_default_to_dict_has_no_reward_mode():
    assert HIRO.reward_mode == "plain" and "reward_mode" not in HIRO.to_dict()
    gated = dataclasses.replace(HIRO, reward_mode="gated")
    assert gated.to_dict()["reward_mode"] == "gated"
    assert HiroConfig(**gated.to_dict()) == gated  # hiro_config.json eines gated-Laufs lässt sich wieder einlesen
    assert HiroConfig(**HIRO.to_dict()) == HIRO


def test_reward_mode_validation():
    with pytest.raises(ValueError, match="reward_mode"):
        load_hiro_config(CONFIGS / "hiro.yaml", {"reward_mode": "foo"})
    with pytest.raises(ValueError, match="reward_mode"):
        dataclasses.replace(HIRO, reward_mode="Gated")


def test_load_hiro_config_reads_reward_mode_and_defaults_to_plain():
    assert load_hiro_config(CONFIGS / "hiro_k25.yaml").reward_mode == "plain"
    assert load_hiro_config(CONFIGS / "hiro_k25.yaml", {"reward_mode": "gated"}).reward_mode == "gated"
    assert load_hiro_config(CONFIGS / "hiro_k25.yaml", {"reward_mode": "plain"}).to_dict() == \
        load_hiro_config(CONFIGS / "hiro_k25.yaml").to_dict()


def test_sweep_hiro_config_hash_is_unchanged():
    # Wie scripts/train_hiro.py: config_hash(hiro_cfg.to_dict()) für --hiro-config configs/hiro_k25.yaml --hiro-set budget_floor=-1
    cfg = load_hiro_config(CONFIGS / "hiro_k25.yaml", {"budget_floor": -1})
    assert config_hash(cfg.to_dict()) == "726134dcb7bc"
    gated = load_hiro_config(CONFIGS / "hiro_k25.yaml", {"budget_floor": -1, "reward_mode": "gated"})
    assert config_hash(gated.to_dict()) != "726134dcb7bc"


def _segment(rewards, costs, budget_before, valid_len=None, terminated=False):
    k = len(rewards)
    valid = k if valid_len is None else valid_len
    rewards, costs = np.asarray(rewards, dtype=float), np.asarray(costs, dtype=float)
    rewards[valid:], costs[valid:] = 0.0, 0.0  # wie run_segment: Einträge ab valid_len sind Nullen
    return Segment(obs=np.zeros((k + 1, 3)), acts=np.zeros((k, 2)), poses=np.zeros((k + 1, 3)), goals=np.zeros((k + 1, 2)),
                   rewards=rewards, costs=costs, budget_before=float(budget_before),
                   budget_after=float(budget_before) - float(costs[:valid].sum()), valid_len=valid, terminated=terminated)


def test_gated_reward_sum_stops_at_budget_exhaustion():
    # Restbudget nach den Schritten: 1, -1, -1, -1 -> nur Schritt 1 zählt
    assert _segment([1, 1, 1, 1], [0, 2, 0, 0], 1.0).gated_reward_sum == pytest.approx(1.0)
    assert _segment([1, 1, 1, 1], [0, 2, 0, 0], -0.5).gated_reward_sum == 0.0  # schon vor dem Segment überschritten
    assert _segment([1, 1, 1, 1], [0, 0, 0, 0], 10.0).gated_reward_sum == pytest.approx(4.0)
    # Kosten, die das Budget genau auf 0 bringen, zählen noch (Restbudget >= 0)
    assert _segment([1, 2, 4, 8], [0.5, 0.5, 0, 1], 1.0).gated_reward_sum == pytest.approx(7.0)
    assert _segment([1, 1, 1, 1], [0, 0, 0, 0], 0.0).gated_reward_sum == pytest.approx(4.0)
    # valid_len < k (vorzeitiges Ende): nur die gültigen Schritte
    short = _segment([1, 2, 4, 8], [0, 0, 0, 0], 5.0, valid_len=2, terminated=True)
    assert short.gated_reward_sum == pytest.approx(3.0) and short.reward_sum == pytest.approx(3.0)
    short_over = _segment([1, 2, 4, 8], [0, 9, 0, 0], 5.0, valid_len=2, terminated=True)
    assert short_over.gated_reward_sum == pytest.approx(1.0)
    # negative Belohnungen werden ebenso abgeschnitten (kein Vorteil durch Überschreiten)
    assert _segment([-1, -1, -1, -1], [0, 2, 0, 0], 1.0).gated_reward_sum == pytest.approx(-1.0)
    # ohne Kosten im Budget ist gated gleich plain
    seg = _segment([0.3, -0.2, 0.7, 0.1], [0.1, 0.2, 0.0, 0.3], 5.0)
    assert seg.gated_reward_sum == pytest.approx(seg.reward_sum)


def test_train_hiro_gated_writes_gated_reward_and_column(tmp_path):
    # B = 1, Kosten 1 je Schritt, k = 5, Episode 10: Segment 1 Restbudget 0, -1, ... -> Belohnung 1; Segment 2 schon über -> 0.
    _, rows, _, high = _run(tmp_path, FakeHiroEnv(cost=1.0, reward=1.0), steps=100, budget=1.0, hiro=_gated())
    assert "Metrics/EpRetGated" in rows.columns
    assert rows["Metrics/EpRetGated"].iloc[-1] == pytest.approx(1.0)
    assert rows["Metrics/EpRet"].iloc[-1] == pytest.approx(10.0)  # ungeteilter Return bleibt wie bisher
    finite = rows[["Metrics/EpRetGated", "Metrics/EpRet"]].dropna()
    assert (finite["Metrics/EpRetGated"] <= finite["Metrics/EpRet"] + 1e-9).all()
    assert set(high.sample(500)["reward"].tolist()) == {1.0, 0.0}


def test_train_hiro_gated_uses_the_true_budget_not_the_floored_input(tmp_path):
    # budget_floor = 0 schneidet die Netzeingabe bei 0 ab; das Gate muss trotzdem das echte (negative) Restbudget sehen.
    _, rows, _, high = _run(tmp_path, FakeHiroEnv(cost=1.0, reward=1.0), steps=100, budget=1.0,
                            hiro=_gated(budget_floor=0.0))
    assert set(high.sample(500)["reward"].tolist()) == {1.0, 0.0}
    assert rows["Metrics/EpRetGated"].iloc[-1] == pytest.approx(1.0)


def test_train_hiro_gated_with_terminated_segments(tmp_path):
    # Ende nach 7 Schritten (valid_len 2 im zweiten Segment). Restbudget nach den Schritten: 0.75, 0.5, 0.25, 0 (zählt noch),
    # -0.25 | -0.5, -0.75 -> Segment 1 bringt 4, Segment 2 bringt 0.
    _, rows, _, high = _run(tmp_path, FakeHiroEnv(cost=0.25, reward=1.0, terminate_at=7), steps=100, budget=1.0,
                            hiro=_gated(), allow_unconstrained=True)
    assert set(high.sample(500)["reward"].tolist()) == {4.0, 0.0}
    assert set(high.sample(500)["done"].tolist()) == {0.0, 1.0}
    assert rows["Metrics/EpRetGated"].iloc[-1] == pytest.approx(4.0)
    assert rows["Metrics/EpRet"].iloc[-1] == pytest.approx(7.0)


def test_plain_progress_has_no_gated_column(tmp_path):
    _, rows, _, high = _run(tmp_path, FakeHiroEnv(cost=1.0, reward=1.0), steps=100, budget=1.0)
    assert "Metrics/EpRetGated" not in rows.columns
    assert set(high.sample(500)["reward"].tolist()) == {5.0}


# --- Bitgleichheit des Standardlaufs ------------------------------------------------------------------------------------

def _progress_fingerprint(path: Path) -> str:
    """sha256 der progress.csv ohne die Wanduhr-Spalte Time/Total (Spaltennamen, Reihenfolge und Werte als Text)."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    drop = rows[0].index("Time/Total")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    for row in rows:
        writer.writerow(row[:drop] + row[drop + 1:])
    return hashlib.sha256(out.getvalue().encode("utf-8")).hexdigest()


def _update_state(digest, value) -> None:
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            digest.update(f"<{key!s}>".encode())
            _update_state(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(f"[{len(value)}".encode())
        for item in value:
            _update_state(digest, item)
    elif isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{tensor.dtype}{tuple(tensor.shape)}".encode())
        digest.update(tensor.numpy().tobytes())
    else:
        digest.update(repr(value).encode())


def _model_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    _update_state(digest, torch.load(path, map_location="cpu", weights_only=False))
    return digest.hexdigest()


def _buffers_fingerprint(*buffers) -> str:
    digest = hashlib.sha256()
    for buffer in buffers:
        digest.update(f"{len(buffer)}".encode())
        for name in sorted(buffer._data):
            digest.update(name.encode())
            digest.update(buffer._data[name][: len(buffer)].tobytes())
    return digest.hexdigest()


def plain_fingerprints(run_dir: Path) -> tuple[str, str, str]:
    """Kurzer Standardlauf (CHRL und Baseline, Kosten über dem Budget, aktionsabhängige Belohnung)."""
    hashes = []
    for use_budget in (True, False):
        sub = run_dir / str(use_budget)
        _, _, low, high = _run(sub, FakeHiroEnv(cost=0.15, action_reward=True), steps=100, budget=1.0,
                               use_budget=use_budget, seed=3)
        hashes.append((_progress_fingerprint(sub / "progress.csv"), _model_fingerprint(sub / "model.pt"),
                       _buffers_fingerprint(low, high)))
    return tuple(hashlib.sha256("".join(parts).encode()).hexdigest() for parts in zip(*hashes))


def test_train_hiro_plain_is_bitwise_unchanged(tmp_path):
    progress, model, buffers = plain_fingerprints(tmp_path)
    assert progress == PLAIN_PROGRESS_SHA
    assert model == PLAIN_MODEL_SHA
    assert buffers == PLAIN_BUFFERS_SHA
    columns = pd.read_csv(tmp_path / "True" / "progress.csv").columns
    assert "Metrics/EpRetGated" not in columns and "Metrics/EpOvershoot" not in columns
