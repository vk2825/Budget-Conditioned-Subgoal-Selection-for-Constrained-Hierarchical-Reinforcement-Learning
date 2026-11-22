"""Führt zwei Ergebnisordner des Steuerbarkeitstests zusammen (Basis: schon gerechnete Arme, Zusatz: neue Arme).

Je Lauf entsteht in `--out-dir` eine Datei mit allen Armen der gemeinsamen Regel (`--rule`), dazu das Manifest dieser Regel. Arme, die
in beiden Ordnern gerechnet wurden, müssen dort gleiche Zeilen haben (Prüfarm); Abstoßung, Episodenzahl und `seed_base` müssen in allen
drei Regeln gleich sein. Die Quellordner werden nur gelesen. Danach: `scripts/analyze_controllability.py --out-dir <Ausgabe> --rule <Regel>`.

Exit-Code 0: zusammengeführt. Exit-Code 2: Abbruch, in `--out-dir` entsteht nichts Halbes.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import argparse
import sys
import traceback
from pathlib import Path

import yaml

from chrl.eval.controllability_merge import merge_probe_dirs


def _load(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, required=True, help="Ordner mit den schon gerechneten Armen")
    p.add_argument("--base-rule", type=Path, required=True, help="Regel, mit der der Basisordner entstand")
    p.add_argument("--extra-dir", type=Path, required=True, help="Ordner mit den neuen Armen")
    p.add_argument("--extra-rule", type=Path, required=True, help="Regel, mit der der Zusatzordner entstand")
    p.add_argument("--rule", type=Path, required=True, help="gemeinsame Regel mit allen Armen")
    p.add_argument("--out-dir", type=Path, required=True, help="neuer Ordner für das Ergebnis")
    args = p.parse_args()
    try:
        names = merge_probe_dirs(args.base_dir, _load(args.base_rule), args.extra_dir, _load(args.extra_rule), _load(args.rule),
                                 args.out_dir)
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    print(f"{len(names)} Läufe zusammengeführt nach {args.out_dir}")


if __name__ == "__main__":
    main()
