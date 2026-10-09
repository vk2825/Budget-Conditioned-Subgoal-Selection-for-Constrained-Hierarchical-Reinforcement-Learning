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
    ids = [run.run_id for run in runs]
    if len(set(ids)) != len(ids):
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"Doppelte run_id in der Matrix, die Läufe würden sich überschreiben: {duplicates}")
    return runs


def steps_for(cfg: dict, system: str, default: int) -> int:
    """Trainingsschritte für ein System: optionales `steps: {system: n}` in der Konfiguration, sonst `default`."""
    steps = cfg.get("steps", {})
    unknown = sorted(set(steps) - set(cfg["systems"]))
    if unknown:
        raise ValueError(f"`steps` nennt Systeme, die nicht in `systems` stehen: {unknown}")
    return int(steps.get(system, default))
