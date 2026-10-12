"""Fertige und bewertete Läufe eines Sweeps in einen Zielordner kopieren (später der Übergabeordner in der Cloud).

Für jeden erwarteten Lauf der Matrix (`--config`), dessen Training `done` ist (`status.json`) und dessen gespeicherte
Bewertung gilt (`find_stored_evaluation` mit `--n-episodes` und `--seed-base`), landen diese Dateien in
`<out-dir>/<run_id>/`: `summary.json`, `progress.csv`, `run_info.json`, `agent_config.json`, `hiro_config.json`,
`eval_episodes.csv`, `eval_decisions.csv`, `eval_summary.json`, mit `--with-model` auch `model.pt` (rund 9 MB je Lauf;
die Prüfung auf veraltete Läufe in `load_sweep` braucht es). Fehlt eine Datei der Liste, ist das ein Fehler für diesen Lauf
(Meldung auf stderr), die anderen werden trotzdem kopiert.

Kopiert wird nur, was sich unterscheidet (Größe oder SHA-256). Jede Datei entsteht unter einem Zwischennamen
`<name>.part` im selben Ordner und wird erst nach der Prüfung per `os.replace` an ihren Platz gesetzt: Der Sync-Client kann
`<name>.part` während des Schreibens sehen, aber nie eine halbe Datei unter dem endgültigen Namen. Ein ganzer Lauf wird
nicht atomar kopiert; `eval_summary.json` kommt als letzte Datei, ihr Vorhandensein zeigt einen vollständig kopierten Lauf
(bei einem neu gestarteten Lauf stehen bis zum Ende des Kopierens alte und neue Dateien nebeneinander). Im Zielordner wird nie etwas gelöscht (nur der eigene Zwischenname nach einem Fehler).

Ohne `--once` wiederholt das Skript alle `--interval` Sekunden, bis jeder erwartete Lauf im Ziel liegt, im Training
endgültig fehlgeschlagen ist oder nach `--max-attempts` Durchgängen mit Fehler aufgegeben wurde. Ein `failed`-Lauf gilt
erst `--failed-grace` Sekunden nach `finished_at` als endgültig (der Launcher startet ihn nach einem Neustart des Rechners
vielleicht neu); bis dahin wird auf ihn gewartet. Jeder Durchgang nennt die Läufe, auf die noch gewartet wird.

Exit-Code 0: vollständig (alle erwarteten Läufe liegen aktuell im Zielordner).
Exit-Code 1: unvollständig (Läufe fehlen, noch nicht bewertet, fehlgeschlagen oder Dateien fehlen).
Exit-Code 2: Abbruch (Argumente oder Matrix unlesbar, Zielordner nicht anlegbar), Traceback bzw. Meldung auf stderr.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import hashlib
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import yaml

from chrl.eval.run import find_stored_evaluation
from chrl.launch.launcher import _read_status
from chrl.launch.matrix import RunSpec, expand_matrix
from chrl.launch.status import failed_is_terminal

REPO = Path(__file__).resolve().parents[1]
FILES = ("summary.json", "progress.csv", "run_info.json", "agent_config.json", "hiro_config.json",
         "eval_episodes.csv", "eval_decisions.csv")
MODEL_FILE = "model.pt"
LAST_FILE = "eval_summary.json"  # zuletzt kopiert: sein Vorhandensein zeigt einen vollständigen Lauf
TEMP_SUFFIX = ".part"
REPLACE_TRIES = 5
DEFAULT_FAILED_GRACE_S = 10_800.0  # 3 h
MAX_LISTED = 10  # so viele wartende Läufe nennt ein Durchgang beim Namen


def _log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _same(source: Path, target: Path) -> bool:
    try:
        return target.stat().st_size == source.stat().st_size and _sha256(target) == _sha256(source)
    except OSError:
        return False


def copy_atomic(source: Path, target: Path) -> bool:
    """Kopiert `source` nach `target`, wenn sie sich unterscheiden (Größe oder SHA-256). Gibt zurück, ob kopiert wurde.

    Geschrieben wird unter `<target>.part` im selben Ordner, geprüft (SHA-256 wie die Quelle) und dann per `os.replace`
    ersetzt; bei jedem Fehler wird nur der Zwischenname entfernt."""
    if _same(source, target):
        return False
    wanted = _sha256(source)
    temp = target.with_name(target.name + TEMP_SUFFIX)
    try:
        shutil.copyfile(source, temp)
        if _sha256(temp) != wanted:
            raise OSError(f"{source} änderte sich während des Kopierens")
        for attempt in range(REPLACE_TRIES):  # Windows: das Ziel kann kurz von der Cloud-Synchronisation gehalten werden
            try:
                os.replace(temp, target)
                break
            except PermissionError:
                if attempt == REPLACE_TRIES - 1:
                    raise
                time.sleep(0.2)
    except BaseException:
        try:
            temp.unlink(missing_ok=True)
        except OSError:  # der Sync-Client hält die Datei: die ursprüngliche Ausnahme nicht ersetzen
            pass
        raise
    return True


def copy_run(run_dir: Path, target_dir: Path, with_model: bool) -> bool:
    """Alle Dateien eines Laufs kopieren. Gibt zurück, ob etwas kopiert wurde. Fehlt eine Datei, `FileNotFoundError`
    (vor dem ersten Kopieren geprüft: kein halb kopierter Lauf wegen einer fehlenden Datei)."""
    names = [*FILES, *([MODEL_FILE] if with_model else []), LAST_FILE]
    missing = [name for name in names if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{run_dir.name}: {', '.join(missing)} fehlt")
    target_dir.mkdir(parents=True, exist_ok=True)
    copied = False
    for name in names:
        copied |= copy_atomic(run_dir / name, target_dir / name)
    return copied


def collect_pass(runs: list[RunSpec], runs_dir: Path, out_dir: Path, n_episodes: int, seed_base: int, with_model: bool,
                 attempts: dict[str, int], max_attempts: int, failed_grace: float = DEFAULT_FAILED_GRACE_S) -> dict:
    """Ein Durchgang. Ergebnis: Zähler `copied`, `up_to_date`, `missing`, `open` (Läufe, auf die noch zu warten ist) und
    `waiting` (deren run_ids)."""
    result = {"copied": 0, "up_to_date": 0, "missing": 0, "open": 0, "waiting": []}
    for spec in runs:
        run_dir = Path(runs_dir) / spec.run_id
        if attempts.get(spec.run_id, 0) >= max_attempts:
            result["missing"] += 1
            continue
        status = _read_status(run_dir)
        state = status.get("state")
        if state == "failed" and failed_is_terminal(run_dir, status, failed_grace):
            result["missing"] += 1
            continue
        try:
            if state != "done" or find_stored_evaluation(run_dir, n_episodes, seed_base) is None:
                result["missing"] += 1
                result["open"] += 1
                result["waiting"].append(spec.run_id)
                continue
            changed = copy_run(run_dir, Path(out_dir) / spec.run_id, with_model)
        except Exception as error:
            attempts[spec.run_id] = attempts.get(spec.run_id, 0) + 1
            print(f"FEHLER bei {spec.run_id} (Versuch {attempts[spec.run_id]} von {max_attempts}): {error!r}",
                  file=sys.stderr, flush=True)
            result["missing"] += 1
            if attempts[spec.run_id] < max_attempts:
                result["open"] += 1
            continue
        if changed:
            result["copied"] += 1
            _log(f"kopiert {spec.run_id}")
        else:
            result["up_to_date"] += 1
    return result


def collect_sweep(runs: list[RunSpec], runs_dir: Path, out_dir: Path, n_episodes: int, seed_base: int, with_model: bool,
                  interval: float, once: bool, max_attempts: int, failed_grace: float = DEFAULT_FAILED_GRACE_S) -> int:
    """Kopiert fertige, bewertete Läufe, bis alle im Ziel liegen oder nichts mehr zu erwarten ist. Exit-Code."""
    runs_dir, out_dir = Path(runs_dir), Path(out_dir)
    if out_dir.resolve() == runs_dir.resolve() or runs_dir.resolve() in out_dir.resolve().parents:
        raise ValueError(f"Der Zielordner {out_dir} darf nicht der Laufordner {runs_dir} oder darin liegen")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not runs_dir.is_dir():
        print(f"WARNUNG: {runs_dir} existiert noch nicht, es wird gewartet.", file=sys.stderr, flush=True)
    attempts: dict[str, int] = {}
    while True:
        result = collect_pass(runs, runs_dir, out_dir, n_episodes, seed_base, with_model, attempts, max_attempts,
                              failed_grace)
        _log(f"Durchgang: kopiert {result['copied']}, aktuell {result['up_to_date']}, fehlend {result['missing']}")
        waiting = result["waiting"]
        if waiting:
            more = f" und {len(waiting) - MAX_LISTED} weitere" if len(waiting) > MAX_LISTED else ""
            _log(f"warte auf {len(waiting)} {'Lauf' if len(waiting) == 1 else 'Läufe'}: "
                 f"{', '.join(waiting[:MAX_LISTED])}{more}")
        if once or result["open"] == 0:
            break
        time.sleep(interval)
    return 0 if result["missing"] == 0 else 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, required=True, help="Ordner mit einem Laufordner je run_id")
    p.add_argument("--out-dir", type=Path, required=True, help="Zielordner (je Lauf ein Unterordner)")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "sweep.yaml", help="Matrix der Läufe")
    p.add_argument("--n-episodes", type=int, default=100)
    p.add_argument("--seed-base", type=int, default=1_000_000)
    p.add_argument("--with-model", action="store_true", help="auch model.pt kopieren (rund 9 MB je Lauf)")
    p.add_argument("--interval", type=float, default=900.0, help="Sekunden zwischen zwei Durchgängen")
    p.add_argument("--once", action="store_true", help="nur einen Durchgang, dann beenden")
    p.add_argument("--failed-grace", type=float, default=DEFAULT_FAILED_GRACE_S,
                   help="Sekunden nach dem Ende eines fehlgeschlagenen Trainings, bis er als endgültig gilt (der Launcher "
                        "kann ihn vorher neu starten)")
    p.add_argument("--max-attempts", type=int, default=5, help="Durchgänge mit Fehler je Lauf, danach wird er aufgegeben")
    args = p.parse_args()  # unlesbare Argumente: argparse beendet mit Exit-Code 2
    if args.max_attempts < 1 or args.interval < 0 or args.n_episodes < 1 or args.failed_grace < 0:
        p.error("--max-attempts und --n-episodes müssen mindestens 1 sein, --interval und --failed-grace nicht negativ")
    try:
        runs = expand_matrix(yaml.safe_load(args.config.read_text(encoding="utf-8")))
        code = collect_sweep(runs, args.runs_dir, args.out_dir, args.n_episodes, args.seed_base, args.with_model,
                             args.interval, args.once, args.max_attempts, args.failed_grace)
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
