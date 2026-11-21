"""Auswertung des Steuerbarkeitstests (Plan 7): Urteile V0 bis V2 je Zelle aus den Dateien von `probe_controllability.py`.

Liest `controllability_<Lauf>.csv` aus `--out-dir` (nur lesen), schreibt dort `analysis_cell_arm_table.csv` und die Urteile als JSON
(`--report-out`, Standard `analysis_verdicts.json`) und druckt beides. Fehlt ein Lauf der Regel, bricht das Skript ab; nur mit
`--allow-missing` rechnet es über die vorhandenen und nennt die fehlenden (für einen Zwischenstand, nicht für das Ergebnis).

Exit-Code 0: Bericht geschrieben. Exit-Code 2: Abbruch (Regel unlesbar oder ungültig, Läufe fehlen oder unbrauchbar).
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import sys
import traceback
from pathlib import Path

import yaml

from chrl.analysis.controllability import write_report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True, help="Ordner mit den controllability_<Lauf>.csv")
    p.add_argument("--rule", type=Path, required=True, help="Regel (configs/controllability_rule.yaml)")
    p.add_argument("--report-out", type=Path, default=None, help="JSON-Datei der Urteile (Standard: analysis_verdicts.json in --out-dir)")
    p.add_argument("--allow-missing", action="store_true", help="auch mit fehlenden Läufen rechnen (nur Zwischenstand)")
    args = p.parse_args()
    try:
        rule = yaml.safe_load(args.rule.read_text(encoding="utf-8"))
        print(write_report(args.out_dir, rule, args.report_out, allow_missing=args.allow_missing))
    except Exception:
        traceback.print_exc()
        sys.exit(2)


if __name__ == "__main__":
    main()
