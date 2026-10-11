"""Lernkurven je Zelle des Sweeps zeichnen (Mittel über die Seeds mit Bootstrap-95-%-Band, beide Systeme je Abbildung).

Liest `progress.csv` aller Läufe der Matrix aus `--runs-dir` (Ordner je `run_id`) und schreibt nach `--out-dir` je Zelle
`curves_B<Budget>_T<Länge>.png` (Return, Kosten mit Linie bei B, Lagrange-Multiplikator) und `curves_bands.csv` mit den
Bandwerten aller Zellen. Fehlende Läufe sind kein Fehler: es zählen die vorhandenen, eine Warnung nennt die fehlenden, die
Zahl der Läufe steht in der Legende und in der CSV (`n_runs`). Eine Zelle ohne Läufe wird übersprungen.

Exit-Code 0: fertig (auch mit Warnungen). 2: Abbruch (Matrix oder Ordner unlesbar, kein einziger Lauf, unbrauchbare
`progress.csv`), Traceback auf stderr; es bleibt keine Ausgabedatei zurück.
"""
import argparse
import sys
import traceback
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # keine Anzeige nötig
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from chrl.analysis.curves import BAND_COLUMNS, cell_bands, plot_cell  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BANDS_FILE = "curves_bands.csv"
PNG_PATTERN = "curves_B*_T*.png"


def _remove_outputs(out_dir: Path) -> None:
    if not out_dir.is_dir():
        return
    (out_dir / BANDS_FILE).unlink(missing_ok=True)
    for path in out_dir.glob(PNG_PATTERN):
        path.unlink()


def plot_all(args: argparse.Namespace) -> int:
    _remove_outputs(args.out_dir)  # schlägt das fehl (z. B. Datei geöffnet), ist das ein Abbruch mit Exit-Code 2
    matrix = yaml.safe_load(args.matrix.read_text(encoding="utf-8"))
    if not args.runs_dir.is_dir():
        raise FileNotFoundError(f"{args.runs_dir} ist kein Ordner")
    tables = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for cell in matrix["cells"]:
            budget, episode_len = float(cell["budget"]), int(cell["episode_len"])
            bands = cell_bands(args.runs_dir, matrix, budget, episode_len, n_boot=args.n_boot, seed=args.seed)
            if not bands.empty:
                tables.append((budget, episode_len, bands))
    for warning in caught:
        print(f"Warnung: {warning.message}", file=sys.stderr)
    if not tables:
        raise FileNotFoundError(f"{args.runs_dir} enthält keinen einzigen Lauf der Matrix {args.matrix}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for budget, episode_len, bands in tables:
        fig = plot_cell(bands, budget, episode_len)
        fig.savefig(args.out_dir / f"curves_B{budget:g}_T{episode_len}.png", dpi=150)
        print(f"B = {budget:g}, T = {episode_len}: {bands.groupby('system')['n_runs'].first().to_dict()}")
    long = pd.concat([bands.assign(budget=budget, episode_len=episode_len) for budget, episode_len, bands in tables],
                     ignore_index=True)
    long[["budget", "episode_len", *BAND_COLUMNS]].to_csv(args.out_dir / BANDS_FILE, index=False)
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, required=True, help="enthält einen Ordner je Lauf (run_id) mit progress.csv")
    p.add_argument("--matrix", type=Path, default=REPO / "configs" / "sweep.yaml")
    p.add_argument("--out-dir", type=Path, default=REPO / "results")
    p.add_argument("--n-boot", type=int, default=10_000, help="Zahl der Bootstrap-Ziehungen je Band")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    try:
        code = plot_all(args)
    except Exception:
        traceback.print_exc()
        try:  # nach einem Abbruch darf keine Ausgabe gültig aussehen, auch keine halb geschriebene Menge
            _remove_outputs(args.out_dir)
        except OSError:
            print("Hinweis: die Ausgabedateien konnten nicht entfernt werden und sind nicht gültig.", file=sys.stderr)
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
