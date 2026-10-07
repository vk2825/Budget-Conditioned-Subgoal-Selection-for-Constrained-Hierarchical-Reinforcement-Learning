"""Fortschritt eines Sweeps anzeigen."""
import argparse
from pathlib import Path

from chrl.launch.status import summarize


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--total", type=int, required=True)
    args = p.parse_args()

    s = summarize(args.runs_dir, args.total)
    print(f"done={s['done']} running={s['running']} failed={s['failed']} pending={s['pending']}")
    if s["stale"]:
        print(f"WARNUNG: möglicherweise hängend (stdout.log seit über 30 Minuten unverändert): {s['stale']}")
    if s["eta_s"] is not None:
        print(f"Restzeit (grob): {s['eta_s'] / 3600:.1f} Stunden")
    else:
        print("Restzeit: noch keine fertigen Läufe zum Hochrechnen")


if __name__ == "__main__":
    main()
