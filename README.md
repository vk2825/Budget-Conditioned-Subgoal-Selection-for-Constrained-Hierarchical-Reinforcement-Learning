# Bachelorarbeit: Budget-Conditioned Subgoal Selection for Constrained Hierarchical Reinforcement Learning

Bachelorarbeit von Vanessa Kratzke an der Helmut-Schmidt-Universität / Universität der Bundeswehr Hamburg, Professur für Informatik im Maschinenbau.

## Worum es geht

Ein hierarchischer Reinforcement-Learning-Agent (nach dem Vorbild von HIRO) wählt Subziele für einen untergeordneten Agenten. Hier bekommt der übergeordnete Agent zusätzlich das verbleibende Sicherheitsbudget als Eingabe. Die Arbeit untersucht, ob er damit bei knappem Budget vorsichtigere Subziele wählt und ob sich Kosten und Return gegenüber einer Variante ohne Budget-Eingabe verbessern. Getestet wird in Safety-Gymnasium (`SafetyPointGoal1-v0`).

## Aufbau des Repositories

| Ordner | Inhalt |
|---|---|
| `src/` | Implementierung des Agenten |
| `tests/` | Tests |
| `configs/` | eine Konfigurationsdatei pro Experiment |
| `scripts/` | Start der Läufe, Auswertung |
| `results/` | zusammengefasste Ergebnisse (CSV/JSON) |
| `thesis/` | LaTeX-Quellen der Arbeit |

Das Repository befindet sich im Aufbau.
