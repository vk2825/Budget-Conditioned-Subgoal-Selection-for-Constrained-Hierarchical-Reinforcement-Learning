"""Fertige Läufe eines laufenden Sweeps automatisch bewerten (ohne Aufsicht, Schleife über den Laufordner).

Geht je Durchgang die Läufe der Matrix (`--config`) in ihrer Reihenfolge durch. Ein Lauf ist fertig, wenn sein
`status.json` den Zustand `done` nennt und `summary.json` existiert (fehlt sie bei `done`, ist das endgültig: Meldung
und aufgegeben). Steht dort `failed`, ist er im Training endgültig fehlgeschlagen und wird nicht erwartet, aber erst
`--failed-grace` Sekunden nach `finished_at`: Der Launcher startet nach einem Neustart des Rechners als `failed`
markierte Läufe neu, bis dahin wird weiter auf sie gewartet. Für einen fertigen Lauf ohne gültige gespeicherte Bewertung
(`find_stored_evaluation`) rechnet `evaluate_run_dir` die Bewertung; eine gültige wird nie neu gerechnet. Scheitert eine
Bewertung, steht der Traceback auf stderr und der Versuch wird gezählt; nach `--max-attempts` Fehlversuchen gibt dieser
Prozess den Lauf auf (Meldung am Ende). Ein Fehler stoppt nie die Schleife.

Ohne `--once` wiederholt das Skript alle `--interval` Sekunden, bis jeder erwartete Lauf bewertet, aufgegeben oder im
Training fehlgeschlagen ist. Pro Ereignis eine Zeile mit Zeitstempel, torch rechnet mit einem Thread.

Exit-Code 0: vollständig (alle erwarteten Läufe bewertet).
Exit-Code 1: unvollständig oder teilweise fehlgeschlagen (aufgegebene oder im Training fehlgeschlagene Läufe, oder
`--once` mit noch offenen Läufen).
Exit-Code 2: Abbruch (Argumente oder Matrix unlesbar), Traceback bzw. Meldung auf stderr.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import dataclasses
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import yaml

from chrl.eval.run import evaluate_run_dir, find_stored_evaluation
from chrl.launch.launcher import _read_status
from chrl.launch.matrix import RunSpec, expand_matrix
from chrl.launch.status import failed_is_terminal

REPO = Path(__file__).resolve().parents[1]
DEFAULT_FAILED_GRACE_S = 10_800.0  # 3 h


@dataclasses.dataclass
class PassResult:
    evaluated: int = 0          # Läufe mit gültiger Bewertung (neu gerechnet oder schon vorhanden)
    waiting: int = 0            # noch nicht fertig oder Versuche übrig
    abandoned: list = dataclasses.field(default_factory=list)
    training_failed: list = dataclasses.field(default_factory=list)


def _log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def run_pass(runs: list[RunSpec], runs_dir: Path, n_episodes: int, seed_base: int, attempts: dict[str, int],
             max_attempts: int, failed_grace: float = DEFAULT_FAILED_GRACE_S) -> PassResult:
    """Ein Durchgang über alle Läufe. `attempts` (run_id -> Fehlversuche) bleibt über die Durchgänge erhalten.

    Ein `failed`-Lauf zählt erst nach `failed_grace` Sekunden als endgültig fehlgeschlagen, vorher als wartend."""
    result = PassResult()
    for spec in runs:
        run_dir = Path(runs_dir) / spec.run_id
        if attempts.get(spec.run_id, 0) >= max_attempts:
            result.abandoned.append(spec.run_id)
            continue
        status = _read_status(run_dir)
        if status.get("state") == "failed":
            if failed_is_terminal(run_dir, status, failed_grace):
                result.training_failed.append(spec.run_id)
            else:
                result.waiting += 1
            continue
        if status.get("state") != "done":
            result.waiting += 1
            continue
        if not (run_dir / "summary.json").exists():  # `done` ist final: ohne summary.json wird es nie fertig
            attempts[spec.run_id] = max_attempts
            result.abandoned.append(spec.run_id)
            _log(f"aufgegeben {spec.run_id}: Status done, aber summary.json fehlt")
            continue
        try:
            if find_stored_evaluation(run_dir, n_episodes, seed_base) is None:
                start = time.perf_counter()
                evaluate_run_dir(run_dir, n_episodes, seed_base)
                _log(f"bewertet {spec.run_id} in {time.perf_counter() - start:.1f} s")
            result.evaluated += 1
        except Exception:
            attempts[spec.run_id] = attempts.get(spec.run_id, 0) + 1
            print(f"FEHLER bei {spec.run_id} (Versuch {attempts[spec.run_id]} von {max_attempts}):", file=sys.stderr, flush=True)
            traceback.print_exc()
            if attempts[spec.run_id] >= max_attempts:
                result.abandoned.append(spec.run_id)
                _log(f"aufgegeben {spec.run_id} nach {max_attempts} Fehlversuchen")
            else:
                result.waiting += 1
    return result


def evaluate_pending(runs: list[RunSpec], runs_dir: Path, n_episodes: int, seed_base: int, interval: float, once: bool,
                     max_attempts: int, failed_grace: float = DEFAULT_FAILED_GRACE_S) -> int:
    """Bewertet fertige Läufe, bis alles bewertet, aufgegeben oder fehlgeschlagen ist (oder nach einem Durchgang mit
    `once`). Gibt den Exit-Code zurück."""
    if not Path(runs_dir).is_dir():
        print(f"WARNUNG: {runs_dir} existiert noch nicht, es wird gewartet.", file=sys.stderr, flush=True)
    attempts: dict[str, int] = {}
    while True:
        result = run_pass(runs, runs_dir, n_episodes, seed_base, attempts, max_attempts, failed_grace)
        _log(f"Durchgang: bewertet {result.evaluated} von {len(runs)}, warten {result.waiting}, "
             f"aufgegeben {len(result.abandoned)}, Training fehlgeschlagen {len(result.training_failed)}")
        if once or result.waiting == 0:
            break
        time.sleep(interval)
    for label, run_ids in (("Aufgegeben (Bewertung scheitert)", result.abandoned),
                           ("Im Training fehlgeschlagen", result.training_failed)):
        if run_ids:
            print(f"{label}: " + ", ".join(run_ids), file=sys.stderr, flush=True)
    return 0 if result.evaluated == len(runs) else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, required=True, help="Ordner mit einem Laufordner je run_id")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "sweep.yaml", help="Matrix der Läufe")
    p.add_argument("--n-episodes", type=int, default=100)
    p.add_argument("--seed-base", type=int, default=1_000_000, help="Episode i startet mit dem Reset-Seed seed_base + i")
    p.add_argument("--interval", type=float, default=900.0, help="Sekunden zwischen zwei Durchgängen")
    p.add_argument("--once", action="store_true", help="nur einen Durchgang, dann beenden")
    p.add_argument("--max-attempts", type=int, default=6, help="Fehlversuche je Lauf, danach wird er aufgegeben")
    p.add_argument("--failed-grace", type=float, default=DEFAULT_FAILED_GRACE_S,
                   help="Sekunden nach dem Ende eines fehlgeschlagenen Trainings, bis er als endgültig gilt (der Launcher "
                        "kann ihn vorher neu starten)")
    args = p.parse_args()  # unlesbare Argumente: argparse beendet mit Exit-Code 2
    if args.max_attempts < 1 or args.interval < 0 or args.n_episodes < 1 or args.failed_grace < 0:
        p.error("--max-attempts und --n-episodes müssen mindestens 1 sein, --interval und --failed-grace nicht negativ")
    torch.set_num_threads(1)
    try:
        runs = expand_matrix(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    try:
        code = evaluate_pending(runs, args.runs_dir, args.n_episodes, args.seed_base, args.interval, args.once,
                                args.max_attempts, args.failed_grace)
    except Exception:  # alles andere ist ein Abbruch (2), nicht "unvollständig" (1)
        traceback.print_exc()
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
