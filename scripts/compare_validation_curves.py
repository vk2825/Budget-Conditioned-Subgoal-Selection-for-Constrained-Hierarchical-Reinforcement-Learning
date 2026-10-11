"""Verlauf von Kosten, Return und Multiplikator je Epoche: eigene Läufe gegen die OmniSafe-Referenz (Plan 2 Task 10).

Exit-Code 0: kein systematischer Unterschied (kürzere Folgen getrennter Epochen als `--min-run`), 1: systematischer
Unterschied bei Kosten oder Multiplikator, 2: Abbruch (fehlende Dateien, verschieden lange Läufe).
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

from chrl.analysis.validation_curves import compare_curves, is_systematic, load_curves, onset_epoch, summarize_differences

REPO = Path(__file__).resolve().parents[1]
COLUMNS = ("Metrics/EpCost", "Metrics/EpRet", "Metrics/LagrangeMultiplier")
DECIDING = ("Metrics/EpCost", "Metrics/LagrangeMultiplier")  # Return wird berichtet, entscheidet nicht


def compare(args: argparse.Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report, systematic_any = {}, False
    for column in COLUMNS:
        own, ref = load_curves(args.own_dir, column), load_curves(args.ref_dir, column)
        table = compare_curves(own, ref, args.n_boot, args.seed)
        summary = summarize_differences(table)
        summary.update(n_own=own.shape[1], n_ref=ref.shape[1], systematic=is_systematic(summary, args.min_run))
        fifth = max(1, len(table) // 5)
        summary.update(own_last_fifth=float(own.iloc[-fifth:].mean().mean()), ref_last_fifth=float(ref.iloc[-fifth:].mean().mean()))
        if column == "Metrics/LagrangeMultiplier":
            summary.update(onset_own=onset_epoch(own), onset_ref=onset_epoch(ref))
        report[column] = summary
        table.to_csv(args.out_dir / f"validation_curves_{column.split('/')[-1]}.csv", index=False)
        systematic_any |= summary["systematic"] and column in DECIDING
        extra = f", Multiplikator ab Epoche {summary['onset_own']} (eigen) / {summary['onset_ref']} (Referenz)" if "onset_own" in summary else ""
        print(f"{column}: eigen {summary['own_last_fifth']:.3f}, Referenz {summary['ref_last_fifth']:.3f} (letztes Fünftel); "
              f"{summary['n_separated']} von {summary['n_epochs']} Epochen getrennt, längste Folge {summary['longest_run']} "
              f"(ab Epoche {summary['longest_run_start']}, Vorzeichen {summary['longest_run_sign']}) -> "
              f"{'SYSTEMATISCH' if summary['systematic'] else 'nicht systematisch'}{extra}")
    report["min_run"], report["n_boot"] = args.min_run, args.n_boot
    (args.out_dir / "validation_curves.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return 1 if systematic_any else 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--own-dir", type=Path, nargs="+", required=True, help="Ordner mit den Laufordnern der eigenen Läufe")
    p.add_argument("--ref-dir", type=Path, nargs="+", required=True, help="Ordner mit den Laufordnern der Referenzläufe")
    p.add_argument("--out-dir", type=Path, default=REPO / "results")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-run", type=int, default=10, help="Folge getrennter Epochen, ab der ein Unterschied systematisch heißt")
    args = p.parse_args()
    try:
        code = compare(args)
    except Exception:
        traceback.print_exc()
        sys.exit(2)
    sys.exit(code)


if __name__ == "__main__":
    main()
