from pathlib import Path

import pytest

from chrl.agents.config import load_agent_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_defaults_match_omnisafe_safetypointgoal1():
    c = load_agent_config(CONFIGS / "agent_sac_lag.yaml")
    assert (c.alpha, c.actor_lr, c.critic_lr, c.policy_delay) == (1e-5, 5e-6, 1e-3, 2)
    assert (c.lambda_lr, c.lambda_init, c.warmup_steps, c.cost_window) == (2e-6, 0.0, 200_000, 50)
    assert c.hidden_sizes == (256, 256) and c.start_learning_steps == 10_000


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError):
        load_agent_config(CONFIGS / "agent_sac_lag.yaml", {"alpah": 1.0})


def test_scientific_notation_strings_are_coerced_to_numbers():
    # PyYAML liest "2e-6" ohne Punkt als Text; von der Kommandozeile kommt so der G1-Wert an.
    c = load_agent_config(CONFIGS / "agent_sac_lag.yaml", {"lambda_lr": "2e-6", "start_learning_steps": "10000"})
    assert c.lambda_lr == 2e-6 and isinstance(c.lambda_lr, float)
    assert c.start_learning_steps == 10_000 and isinstance(c.start_learning_steps, int)


@pytest.mark.parametrize("override", [{"start_learning_steps": 1.5}, {"lambda_lr": "abc"}, {"cost_window": 0},
                                      {"steps_per_epoch": 0}, {"batch_size": 0}, {"policy_delay": 0}])
def test_bad_types_and_ranges_are_rejected(override):
    with pytest.raises(ValueError):
        load_agent_config(CONFIGS / "agent_sac_lag.yaml", override)
