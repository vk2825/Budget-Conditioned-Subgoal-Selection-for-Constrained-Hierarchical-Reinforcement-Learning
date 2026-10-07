"""Aus einer Konfiguration die Liste der Läufe (Matrix) erzeugen."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    system: str
    budget: float
    episode_len: int
    seed: int


def expand_matrix(cfg: dict) -> list[RunSpec]:
    """Kartesisch aus systems x cells x seeds. `cells` ist eine Liste von {budget, episode_len}."""
    runs = []
    for system in cfg["systems"]:
        for cell in cfg["cells"]:
            for seed in cfg["seeds"]:
                budget, episode_len = cell["budget"], int(cell["episode_len"])
                run_id = f"{system}_B{budget:g}_T{episode_len}_s{seed}"
                runs.append(RunSpec(run_id, system, float(budget), episode_len, int(seed)))
    return runs
