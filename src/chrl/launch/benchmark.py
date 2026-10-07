"""Durchsatz paralleler Läufe auswerten."""
import math


def aggregate_throughput(summaries: list[dict]) -> dict:
    """Schritte pro Sekunde: Mittelwert je Prozess und Summe über alle gleichzeitigen Prozesse."""
    if not summaries:
        raise ValueError("Keine Zusammenfassungen übergeben.")
    rates = [float(s["steps_per_s"]) for s in summaries]
    if not all(math.isfinite(rate) for rate in rates):
        raise ValueError(f"Nicht endliche Schritte pro Sekunde: {rates}")
    return {
        "procs": len(rates),
        "per_proc_mean": sum(rates) / len(rates),
        "aggregate": sum(rates),
    }
