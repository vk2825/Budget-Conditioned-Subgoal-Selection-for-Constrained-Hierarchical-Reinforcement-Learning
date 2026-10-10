"""Schreibt die Epochenzeilen einer Trainingsschleife als `progress.csv`, optional zusätzlich nach W&B."""
import csv
from pathlib import Path


class ProgressWriter:
    """Jede Zeile wird sofort geschrieben und geflusht, damit `status.py` und ein Absturz den Stand sehen.

    Die CSV-Datei bleibt die Quelle der Wahrheit, W&B ist nur eine Spiegelung. W&B wird vor der Datei gestartet:
    Scheitert der Start, bleibt weder ein offenes Handle noch eine leere Datei zurück.
    """

    def __init__(self, path: Path, wandb_cfg: dict | None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._wandb = None
        if wandb_cfg and wandb_cfg.get("enabled"):
            import wandb  # erst hier, damit Tests und Läufe ohne W&B es nicht brauchen

            self._wandb = wandb.init(
                project=wandb_cfg["project"],
                entity=wandb_cfg["entity"],
                name=wandb_cfg.get("name"),
                config=wandb_cfg.get("config"),
                dir=str(path.parent),
                reinit=True,
            )
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer: csv.DictWriter | None = None

    def write_epoch(self, row: dict[str, float]) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row), lineterminator="\n")
            self._writer.writeheader()
        self._writer.writerow(row)
        self._file.flush()
        if self._wandb is not None:
            self._wandb.log(row, step=int(row["Train/Epoch"]) if "Train/Epoch" in row else None)

    def close(self, failed: bool = False) -> None:
        """Datei schließen und W&B beenden, auch wenn das Schließen der Datei scheitert."""
        try:
            self._file.close()
        finally:
            if self._wandb is not None:
                self._wandb.finish(exit_code=1 if failed else 0)
                self._wandb = None

    def __enter__(self) -> "ProgressWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close(failed=exc_type is not None)
