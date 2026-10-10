"""Befehle und Fingerabdrücke für Läufe der eigenen Systeme (flacher Lerner, Baseline, CHRL)."""
import dataclasses
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from chrl.agents.config import AgentConfig
from chrl.config import config_hash
from chrl.launch.matrix import RunSpec

_SCRIPTS = {"sac_flat": "train_flat.py", "hiro_baseline": "train_hiro.py", "chrl": "train_hiro.py"}
_HIERARCHICAL = {"hiro_baseline", "chrl"}


def command_for_system(
    spec: RunSpec, run_dir: Path, steps: int, repo: Path, extra_args: Sequence[str] = ()
) -> list[str]:
    """Kommandozeile für einen Lauf. Nur CHRL bekommt `--use-budget`, der Rest ist für beide Systeme gleich."""
    script = _SCRIPTS.get(spec.system)
    if script is None:
        raise ValueError(f"System {spec.system!r} ist unbekannt, erlaubt sind {sorted(_SCRIPTS)}")
    command = [
        sys.executable, str(Path(repo) / "scripts" / script),
        "--seed", str(spec.seed), "--steps", str(steps), "--budget", str(spec.budget),
        "--episode-len", str(spec.episode_len), "--run-dir", str(run_dir),
    ]
    if spec.system == "chrl":
        command.append("--use-budget")
    return command + list(extra_args)


def code_version(repo: Path) -> str:
    """Stand des Codes (Verzeichnisse `src` und `scripts` im letzten Commit), mit `+dirty` bei nicht committeten Änderungen.

    Dokumentation und Konfigurationen außerhalb davon ändern die Version nicht. Ohne Git: `unbekannt`.
    """
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8")

    try:
        trees = git("rev-parse", "HEAD:src", "HEAD:scripts")
        if trees.returncode != 0:
            return "unbekannt"
        changed = git("status", "--porcelain", "--", "src", "scripts").stdout.strip()
    except OSError:
        return "unbekannt"
    version = "+".join(line[:8] for line in trees.stdout.split())
    return version + ("+dirty" if changed else "")


def sweep_fingerprint(
    spec: RunSpec, steps: int, agent_cfg: AgentConfig, hiro_cfg: dict | None = None,
    env_id: str = "", code_version: str = "",
) -> str:
    """Parameter, an denen der Launcher erkennt, ob ein fertiger Lauf noch gilt.

    Enthält den Hash der Hyperparameter, die Umgebung und den Code-Stand: Ein Lauf mit anderen `--set`-Werten, einer
    anderen Umgebung oder geändertem Code wird nach einem Neustart nicht als fertig übersprungen. Die
    Hierarchie-Konfiguration zählt nur für die hierarchischen Systeme.
    """
    parts = [
        f"steps={steps}", f"budget={spec.budget:g}", f"T={spec.episode_len}", f"env={env_id}", f"code={code_version}",
        f"agent={config_hash(dataclasses.asdict(agent_cfg))}",
    ]
    if spec.system in _HIERARCHICAL:
        parts.append(f"hiro={config_hash(hiro_cfg or {})}")
    return ";".join(parts)
