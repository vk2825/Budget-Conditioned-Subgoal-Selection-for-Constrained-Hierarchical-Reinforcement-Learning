"""Steuerbarkeitstest (Plan 7): trainierte Low-Levels der Baseline mit handgeschriebenem High-Level fahren.

Liest die Laufordner unter `--runs-root` nur (nie beschreiben) und schreibt je Lauf `controllability_<Lauf>.csv` nach `--out-dir`.
Vorhandene Dateien werden übersprungen, ein Neustart macht also dort weiter, wo er aufgehört hat. Mit `--shard i/n` bearbeitet ein
Prozess jeden n-ten Lauf ab Index i, so lassen sich mehrere Prozesse parallel starten (auf dem Laptop höchstens 3).

Exit-Code 0: alle Läufe des Anteils haben eine Datei.
Exit-Code 1: mindestens ein Lauf ist gescheitert (Traceback auf stderr, Namen am Ende).
Exit-Code 2: Abbruch vor der Arbeit (Argumente, Regel unlesbar oder ungültig, Läufe fehlen).
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path

from chrl.eval.controllability import load_rule, parse_shard, run_probe


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", type=Path, required=True, help="Ordner mit den Laufordnern (wird nur gelesen)")
    p.add_argument("--rule", type=Path, required=True, help="Regel (configs/controllability_rule.yaml)")
    p.add_argument("--out-dir", type=Path, required=True, help="Ausgabeordner, nicht innerhalb von --runs-root")
    p.add_argument("--shard", default="0/1", help="i/n: jeden n-ten Lauf ab Index i (Standard 0/1 = alle)")
    args = p.parse_args()  # unlesbare Argumente: argparse beendet mit Exit-Code 2
    try:
        shard = parse_shard(args.shard)
    except ValueError as error:
        p.error(str(error))
    out_dir, runs_root = args.out_dir.resolve(), args.runs_root.resolve()
    if out_dir == runs_root or runs_root in out_dir.parents:
        p.error("--out-dir darf nicht in --runs-root liegen: die Laufordner werden nie beschrieben")
    torch.set_num_threads(1)
    print(f"Start {datetime.now():%Y-%m-%d %H:%M:%S}, Läufe in {runs_root}, Ausgabe in {out_dir}", flush=True)
    try:
        failed = run_probe(runs_root, load_rule(args.rule), out_dir, shard)
    except Exception:  # Regel unlesbar, Läufe fehlen: Abbruch vor der Arbeit
        traceback.print_exc()
        sys.exit(2)
    if failed:
        print("Gescheitert: " + ", ".join(failed), file=sys.stderr, flush=True)
        sys.exit(1)
    print(f"Ende {datetime.now():%Y-%m-%d %H:%M:%S}", flush=True)


if __name__ == "__main__":
    main()
