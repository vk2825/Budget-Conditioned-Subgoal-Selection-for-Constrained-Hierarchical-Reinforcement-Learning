# Budget-Conditioned Subgoal Selection for Constrained Hierarchical Reinforcement Learning

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Plattform](https://img.shields.io/badge/Plattform-Windows%2C%20CPU-555555)
![Status](https://img.shields.io/badge/Status-abgeschlossen-2E8B57)

Code zur Bachelorarbeit von Vanessa Kratzke an der Helmut-Schmidt-Universität / Universität der Bundeswehr Hamburg, Professur für Informatik im Maschinenbau (Betreuer: Johannes Roland Schmidt, Erstprüfer: Prof. Dr. Oliver Niggemann).

Ein hierarchischer Agent im Stil von HIRO wählt Subziele für einen untergeordneten Agenten. In der Variante **CHRL** bekommt die übergeordnete Ebene zusätzlich das Restbudget `b_t / B` des Sicherheitsbudgets als Eingabe, die **Baseline** ist derselbe Agent ohne diese Eingabe. Getestet wird in Safety-Gymnasium (`SafetyPointGoal1-v0`, nachträglich auch `SafetyPointGoal2-v0`).

**Kurz gesagt:** Alle vier vorab festgelegten Urteile lauten "kein nachweisbarer Unterschied". Die Arbeit versteht das als Nullergebnis und nicht als Nachweis, dass die Budget-Eingabe wirkungslos wäre, und sucht in einer Zusatzuntersuchung nach möglichen Gründen.

## Inhalt

- [Idee](#idee)
- [Ergebnisse](#ergebnisse)
- [Warum zeigt sich kein Effekt?](#warum-zeigt-sich-kein-effekt)
- [Experimente](#experimente)
- [Aufbau des Repositories](#aufbau-des-repositories)
- [Einrichtung und Nutzung](#einrichtung-und-nutzung)
- [Konfigurationen und Entscheidungsregeln](#konfigurationen-und-entscheidungsregeln)
- [Branches und Tags](#branches-und-tags)

## Idee

Sicheres Reinforcement Learning verlangt, dass ein Agent eine Kostenschranke einhält, etwa eine Obergrenze für Verstöße je Episode. Hierarchische Verfahren zerlegen eine Aufgabe in Subziele, wählen diese aber ohne Kenntnis davon, wie viel Budget in der laufenden Episode noch übrig ist. Die Arbeit prüft, ob die High-Level-Policy mit dem Restbudget als zusätzlicher Eingabe bessere oder sicherere Subziele wählt.

```mermaid
flowchart LR
    ENV["Umgebung<br/>SafetyPointGoal1-v0"]
    HL["High-Level (SAC-Lagrangian)<br/>wählt alle k Schritte ein Subziel (dx, dy)"]
    LL["Low-Level (SAC)<br/>erreicht das Subziel, kennt keine Kosten"]
    B["Restbudget b_t / B<br/>nur CHRL"]
    ENV -- "Zustand s_t" --> HL
    B -. "zusätzliche Eingabe" .-> HL
    HL -- "Subziel g_t" --> LL
    ENV -- "Zustand s_t" --> LL
    LL -- "Aktion a_t" --> ENV
    ENV -- "Kosten c_t" --> B
    ENV -- "Kosten und Return" --> HL
```

Die drei Forschungsfragen:

1. **RQ1, Leistung:** Verbessert die Budget-Eingabe Return und Kosten gegenüber der Baseline?
2. **RQ2, Skalierung:** Wie ändert sich der Unterschied mit dem Budget `B` und mit der Episodenlänge `T`?
3. **RQ3, Interpretierbarkeit:** Wählt der Agent bei knapperem Restbudget Subziele mit größerem Abstand zu den Hazards?

### Ansatz

- **Zwei Ebenen, beide SAC.** Das Low-Level kennt keine Kosten und erreicht Subziele im Koordinatensystem des Agenten. Das High-Level wählt alle `k` Schritte ein Subziel (Offset `dx, dy` in einem Quadrat der Größe `goal_scale`) und lernt SAC mit Kosten-Critic und Lagrange-Multiplikator. Die Off-Policy-Correction folgt HIRO.
- **Gleicher Code für beide Systeme.** `use_budget` verbreitert nur die High-Level-Beobachtung um `b_t / B`, optional mit Untergrenze (`budget_floor`). Beide Systeme starten bei gleichem Seed mit gleichem Low-Level.
- **Eigener Lerner mit Referenz.** Der SAC-Lagrangian-Lerner ist selbst geschrieben und gegen OmniSafe 0.5.0 (`SACLag`) verglichen (20 gegen 20 Seeds, Äquivalenztest auf den Endkosten); OmniSafe dient nur als Referenz und für den Pilot.
- **Auswertung nach Regeln, die vor den Läufen festgelegt wurden.** Alle Entscheidungsregeln liegen als Konfiguration im Repository (siehe unten), nicht in den Skripten.

## Ergebnisse

Hauptversuch: 200 Läufe (zwei Systeme, fünf Zellen, 20 Seeds je Zelle und System, 2,5 Mio Schritte). Die Läufe sind seed-weise gepaart, die Intervalle sind 95-%-$t$-Intervalle der gepaarten Differenz. Es gibt vier vorab festgelegte Urteile:

| Urteil | Differenz (CHRL minus Baseline) | Intervall | Ergebnis |
|---|---|---|---|
| RQ1 Return, `B = 25`, `T = 1000` | −0.50 | [−2.90; +1.91] | kein nachweisbarer Unterschied |
| RQ2 Budget-Skalierung, Return (Differenz bei `B = 50` abzüglich der bei `B = 10`) | +2.85 | [−0.19; +5.88] | kein nachweisbarer Unterschied |
| RQ2 Längen-Skalierung, Return (Differenz bei `T = 2000` abzüglich der bei `T = 500`) | +3.46 | [−1.79; +8.71] | kein nachweisbarer Unterschied |
| RQ3 Abstand Subziel minus Abstand Agent zum Hazard (`clear_Δ`), Trend gegen `b_t / B` | +0.011 | [−0.004; +0.026] | kein nachweisbarer Unterschied, Erwartung nicht bestätigt |

Das ist **kein Nachweis der Gleichheit**: In der Hauptzelle wären erst Unterschiede ab etwa 3,4 Return (63 % des Baseline-Mittels) mit 80 % Teststärke aufgefallen. Kosten und Erfüllungsrate sind Begleitgrößen ohne eigenes Urteil. Beschreibend fällt nur das enge Budget `B = 10` auf, wo CHRL in der Bewertung weniger Return bei niedrigeren Kosten und höherer Erfüllungsrate erreicht. Das war nicht vorab festgelegt und zeigt sich am Endmodell, im Mittel der letzten 500 000 Trainingsschritte ist es nicht nachweisbar. In `SafetyPointGoal2-v0` (10 Seeds) lauten die beiden primären Urteile, Return in `B = 25` und Skalierung mit dem Budget, ebenfalls kein nachweisbarer Unterschied.

### Lernkurven in der Hauptzelle

Return, Kosten und Lagrange-Multiplikator über das Training (Mittel über 20 Seeds mit Band). Beide Systeme halten die Kostengrenze im Mittel ein.

![Lernkurven in der Hauptzelle](docs/figures/learning_curves_B25_T1000.png)

### RQ3: Abstand zu den Hazards über dem Restbudget

Abstand des Subziels (oben) und des Agenten (unten) zum Rand eines Hazards, gruppiert nach dem verbleibenden Budget. Beide Systeme verhalten sich ähnlich, der Abstand des Subziels hängt vor allem am Abstand des Agenten.

![RQ3: Abstand zu den Hazards](docs/figures/rq3_clearance_B25_T1000.png)

## Warum zeigt sich kein Effekt?

Nach dem Hauptergebnis folgte eine Zusatzuntersuchung. Ihre Befunde sind Erklärungsansätze, keine bewiesenen Ursachen:

- **Eingabe:** Eine Positivkontrolle (Aufgabe, in der die Belohnung eine Abhängigkeit vom Restbudget verlangt) spricht dagegen, dass Aufbereitung der Eingabe, Netz oder Lernen sie grundsätzlich verhindern. Ob der Kostenpfad eine vom Lernziel verlangte Abhängigkeit zuverlässig lernt, bleibt offen.
- **Steuerbarkeitstest:** Ein handgeschriebenes High-Level auf den trainierten Low-Levels der Baseline zeigt, dass sich die Kosten über die Subziele stark steuern lassen. Budgetabhängige Regeln bringen bei gleichen mittleren Kosten aber keinen nachweisbaren Vorteil gegenüber fester Vorsicht (Mischung fester Gewichte, gestrichelte Hülle). Fehlender Spielraum der Aufgabe ist damit eine mögliche Erklärung, geprüft nur für diese Regeln und auf diesem Kostenniveau.
- **Weitere Vermutungen:** Das Lernziel beschränkt nur die erwarteten Kosten und gibt dem Restbudget wenig Anreiz, und das High-Level lernt vermutlich langsam. Ein Lernsignal, das nur Überschreitungen zählt (`cost_signal=overshoot`), ergab ebenfalls keinen nachweisbaren Unterschied.

![Steuerbarkeitstest](docs/figures/controllability_test.png)

## Experimente

Zwei Systeme (Baseline, CHRL), jeweils 2,5 Mio Schritte, 20 Seeds, Subziel-Intervall `k = 25`:

| Zelle | Budget `B` | Episodenlänge `T` | Zweck |
|---|---|---|---|
| 1 bis 3 | 10, 25, 50 | 1000 | Skalierung mit dem Budget |
| 4, 5 | 25 | 500, 2000 | Skalierung mit der Episodenlänge |

Das sind 200 Läufe. Der eingefrorene Stand der Hauptläufe ist der Tag `sweep-v1`. Vorher liefen ein Pilot (PPOLag gegen SACLag, Wahl des Lerners), die Validierung des eigenen Lerners gegen OmniSafe, ein Vergleich der Subziel-Intervalle und ein Test der Untergrenze für `b_t / B`.

Nachträglich wurde derselbe Vergleich in `SafetyPointGoal2-v0` gerechnet (`B` = 10, 25, 50 bei `T = 1000`, 10 Seeds, 2,5 Mio Schritte, Code ab Tag `goal2-v1`). Subziel-Intervall, Subziel-Bereich und Lernrate des Multiplikators wurden dafür nur an der Baseline neu abgestimmt (`configs/base_goal2.yaml`, `configs/goal2_*_rule.yaml`).

Die ergänzenden Untersuchungen entstanden nach dem Hauptergebnis und ändern seine Urteile nicht:

- **Steuerbarkeitstest** (`scripts/probe_controllability.py`, `scripts/analyze_controllability.py`, `configs/controllability_*.yaml`): feste und budgetabhängige Regeln für ein handgeschriebenes High-Level, auch in Goal2 (Tag `goal2-controllability-v1`).
- **Überschreitungssignal** (`cost_signal=overshoot`, Tags `overshoot-v1` und `overshoot-v2`, `configs/overshoot_*.yaml`): das Lernsignal zählt nur Kosten über dem Budget.
- **Eingriffsanalysen** der Budget-Eingabe am trainierten High-Level (`scripts/probe_budget_sensitivity.py`, Regeln `configs/budget_sensitivity_rule.yaml`, `critic_probe_rule.yaml`, `gradient_probe_rule.yaml` und `interaction_probe_rule.yaml`).

Die Rohdaten der Läufe (`runs/`, Modelle) liegen nicht im Repository. Hier stehen nur die zusammengefassten Ergebnisse des Piloten und der Validierung (`results/`) und die oben gezeigten Abbildungen (`docs/figures/`).

## Aufbau des Repositories

| Ordner | Inhalt |
|---|---|
| `src/chrl/agents/` | SAC, Lagrange-Multiplikator, Netze, Replay-Puffer |
| `src/chrl/hiro/` | hierarchischer Agent, Subziele, Off-Policy-Correction, Segmente |
| `src/chrl/envs/` | Umgebung mit Pose und Restbudget, Zugriff auf den Simulator |
| `src/chrl/train/` | Trainingsschleifen (flach und hierarchisch) |
| `src/chrl/eval/` | Bewertung trainierter Läufe, Analyse der Budget-Eingabe |
| `src/chrl/analysis/` | Tabellen, Statistik, RQ3-Analyse, Entscheidungsregeln |
| `src/chrl/launch/` | Launcher für viele parallele Läufe |
| `src/chrl/omni/` | Anbindung der OmniSafe-Referenz |
| `scripts/` | Kommandozeilenwerkzeuge für Läufe, Bewertung und Auswertung |
| `configs/` | Konfigurationen und Entscheidungsregeln (Übersicht unten) |
| `tests/` | über 1200 Tests |
| `results/` | zusammengefasste Ergebnisse des Piloten und der Validierung (CSV/JSON) |
| `docs/figures/` | Abbildungen aus der Arbeit für diese Seite |

## Einrichtung und Nutzung

Voraussetzung: Windows, Python 3.10, [uv](https://docs.astral.sh/uv/). Die Abhängigkeiten sind in `pyproject.toml` und `uv.lock` fest gepinnt. Der Code läuft nur auf der CPU.

```bash
uv sync                     # mit --extra reference zusätzlich OmniSafe für die Referenz
uv run pytest -q            # Tests, rund 11 Minuten
```

Einen einzelnen Lauf starten (CHRL, ohne `--use-budget` die Baseline):

```bash
uv run python scripts/train_hiro.py --seed 0 --steps 2500000 --budget 25 --episode-len 1000 \
    --use-budget --hiro-config configs/hiro_k25.yaml --hiro-set budget_floor=-1 --run-dir runs/chrl_B25_T1000_s0
```

Viele Läufe parallel (`--dry-run` zeigt die Befehle, ohne zu starten), danach bewerten und auswerten:

```bash
uv run python scripts/run_sweep.py --config configs/sweep.yaml --runs-dir runs/sweep --steps 2500000 \
    --hiro-config configs/hiro_k25.yaml --hiro-set budget_floor=-1 --max-parallel 10
uv run python scripts/evaluate_run.py --run-dir runs/sweep/<lauf> --n-episodes 100
uv run python scripts/summarize_sweep.py --runs-dir runs/sweep      # RQ1 und RQ2
uv run python scripts/analyze_rq3.py --runs-dir runs/sweep          # RQ3
uv run python scripts/plot_curves.py --runs-dir runs/sweep          # Lernkurven
```

Unter Windows muss `torch` vor `pandas` importiert werden (sonst Fehler 1114); die Skripte tun das bereits.

## Konfigurationen und Entscheidungsregeln

| Datei | Zweck |
|---|---|
| `base.yaml`, `agent_sac_lag.yaml`, `hiro*.yaml` | Umgebung, Agent, Hierarchie (`hiro_k10/25/50.yaml` für den k-Vergleich) |
| `sweep.yaml`, `sweep_analysis.yaml` | Matrix der Hauptläufe und Auswertungsregel für RQ1 und RQ2 |
| `rq3_rule.yaml` | Regel der RQ3-Analyse (Trend des Subziel-Abstands gegen das Restbudget) |
| `k_probe_rule.yaml`, `budget_floor_rule.yaml`, `hierarchy_rule.yaml` | Wahl von `k`, Test der Untergrenze für `b_t / B`, Prüfung des Low-Levels |
| `validation_*.yaml`, `equivalence_rule.yaml` | Vergleich des eigenen Lerners mit OmniSafe |
| `pilot*.yaml` | Pilot: PPOLag gegen SACLag, Wahl des Lerners |
| `budget_sensitivity_rule.yaml`, `critic_probe_rule.yaml`, `gradient_probe_rule.yaml`, `interaction_probe_rule.yaml` | ergänzende Analysen der Wirkung der Budget-Eingabe |
| `controllability_*.yaml` | Steuerbarkeitstest mit handgeschriebenem High-Level |
| `overshoot_*.yaml`, `sweep_overshoot*.yaml` | Pilot und Auswertung des Überschreitungssignals |
| `base_goal2.yaml`, `goal2_*.yaml`, `sweep_goal2.yaml` | Erweiterung auf `SafetyPointGoal2-v0` |

## Branches und Tags

- `main`: Stand der abgegebenen Arbeit, mit dem eigenen Lerner, der Hierarchie und der Auswertung.
- `own-learner`: Arbeitsbranch, in dem dieser Stand entstanden ist, zeigt auf denselben Commit.
- Tag `sweep-v1`: Code der 200 Hauptläufe.
- Tags `goal2-v1` und `goal2-controllability-v1`: Code der Goal2-Läufe und Festlegung der Regel des Steuerbarkeitstests vor der Auswertung.
- Tags `overshoot-v1` und `overshoot-v2`: Code des Überschreitungssignals.
