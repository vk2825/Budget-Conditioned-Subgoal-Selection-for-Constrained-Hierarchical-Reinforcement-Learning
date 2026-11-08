"""Eingriffsanalyse der Budget-Eingabe der High-Level-Policy (ergänzend, explorativ).

Auf den echten deterministischen Trajektorien eines trainierten Laufs (dieselben Reset-Seeds, dasselbe echte Restbudget wie
`evaluate_policy`) wird an jeder High-Level-Entscheidung zusätzlich abgefragt, welches Subziel die Policy bei anderer
Budget-Eingabe `b_t/B` wählen würde: gleicher Zustand, gleiche Position, nur die letzte Eingabe wird ersetzt. Die
Abfragen sind reine Netzabfragen und kosten keinen Umgebungsschritt. Die Eingabe läuft über `agent.high_obs`, die
Untergrenze `budget_floor` des Agenten greift also wie im Betrieb.

`evaluate_policy` bleibt unverändert (gespeicherte Bewertungen bleiben gültig), die Schleife ist deshalb hier nachgebaut.

Optional (`with_critic`) wird zusätzlich der Kosten-Critic des High-Levels für die tatsächlich gewählte Aktion bei jeder
Budget-Eingabe abgefragt: Er zeigt das Lernsignal, dem der Actor folgt, unabhängig vom Rauschen der Policy.

Optional (`implied_lambda`) wird außerdem die Aktion bestimmt, die die Critics bei jeder Budget-Eingabe bevorzugen: das Maximum
von `J(a) = min(Qr1, Qr2)(s, a) - lambda * Qc(s, a)` über ein Raster im High-Level-Aktionsraum. `J` ist das Actor-Ziel von
`SACAgent._actor_loss` bis auf den Entropieterm und die Normierung `1 / (1 + lambda)`, die das Maximum nicht ändern. Der
Vergleich mit dem, was die Policy tut, trennt "das Ziel liefert keinen Anreiz" von "der Actor setzt den Anreiz nicht um".

Optional (`gradient_lambda`) wird schließlich der lokale Gradient von `J` nach den beiden Aktionskomponenten bestimmt, und zwar
an einer einzigen Aktion für alle Fraktionen: der Aktion, die die Policy bei der Referenzfraktion wählt. So entstehen Unterschiede
zwischen den Fraktionen nur durch die Abhängigkeit der Critics von `b_t/B`. Anders als das Raster bleibt diese Messung dort, wo
die Critics Daten gesehen haben.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)

import math
from pathlib import Path

import numpy as np
import pandas as pd

from chrl.analysis.clearance import hazard_clearance, subgoal_world
from chrl.analysis.hierarchy_checks import DeterministicPolicy, env_cfg_for_run, load_run_configs
from chrl.envs.sim_access import get_hazards
from chrl.eval.run import _require, _sha256, _training_summary
from chrl.guards import require_finite
from chrl.hiro.agent import HiroAgent
from chrl.hiro.goals import scale_goal
from chrl.hiro.segment import run_segment, validate_horizon

# Version der Auswertung: bei Änderung ihrer Bedeutung erhöhen, ein Ergebnis anderer Version wird neu gerechnet.
PROBE_VERSION = 1
_ACTUAL_COLUMNS = ["episode", "decision", "b_frac", "goal_dx", "goal_dy", "clear_goal"]
_COUNTERFACTUAL_COLUMNS = ["episode", "decision", "fraction", "goal_dx", "goal_dy", "clear_goal"]
_CRITIC_COLUMN = "qc"
_IMPLIED_COLUMNS = ["implied_dx", "implied_dy", "implied_clear"]
_GRADIENT_COLUMNS = ["gx", "gy"]
_INDEX = ["episode", "decision"]


def _check_fractions(fractions) -> list[float]:
    values = [float(f) for f in fractions]
    if not values:
        raise ValueError("fractions darf nicht leer sein")
    if not all(math.isfinite(f) for f in values):
        raise ValueError(f"fractions muss endlich sein: {values}")
    if len(set(values)) != len(values):
        raise ValueError(f"fractions enthält Doppelte: {values}")
    return values


def check_implied(implied_lambda, implied_grid) -> tuple[float, int]:
    """`implied_lambda` (endlich, nicht negativ) und `implied_grid` (ganze Zahl, mindestens 2) prüfen, sonst `ValueError`."""
    if (isinstance(implied_lambda, bool) or not isinstance(implied_lambda, (int, float, np.integer, np.floating))
            or not math.isfinite(implied_lambda) or implied_lambda < 0):
        raise ValueError(f"implied_lambda muss eine endliche Zahl >= 0 sein, ist {implied_lambda!r}")
    if isinstance(implied_grid, bool) or not isinstance(implied_grid, (int, np.integer)) or implied_grid < 2:
        raise ValueError(f"implied_grid muss eine ganze Zahl >= 2 sein, ist {implied_grid!r}")
    return float(implied_lambda), int(implied_grid)


def check_gradient_lambda(gradient_lambda) -> float:
    """`gradient_lambda` (endliche Zahl >= 0, kein Wahrheitswert) prüfen, sonst `ValueError`."""
    if (isinstance(gradient_lambda, bool) or not isinstance(gradient_lambda, (int, float, np.integer, np.floating))
            or not math.isfinite(gradient_lambda) or gradient_lambda < 0):
        raise ValueError(f"gradient_lambda muss eine endliche Zahl >= 0 sein, ist {gradient_lambda!r}")
    return float(gradient_lambda)


def _action_gradient(high, high_obs: np.ndarray, action: np.ndarray, gradient_lambda: float) -> np.ndarray:
    """Gradient von `min(Qr1, Qr2)(s, a) - lambda * Qc(s, a)` nach der Aktion `a` an der Stelle `action` für die Beobachtung `high_obs`.

    Nur die Aktion ist ein Blatt mit `requires_grad`; `torch.autograd.grad(..., inputs=aktion)` lässt die Parameter der Critics
    unberührt (kein `backward`, keine gesammelten `.grad`). Das Minimum über die Reward-Critics ist wie im Actor elementweise.
    """
    obs = torch.as_tensor(high_obs, dtype=torch.float32).unsqueeze(0)
    act = torch.as_tensor(action, dtype=torch.float32).unsqueeze(0).clone().requires_grad_(True)
    with torch.enable_grad():
        q_reward = torch.min(*(critic(obs, act) for critic in high.reward_critics))
        objective = q_reward - gradient_lambda * high.cost_critic(obs, act)
        if objective.requires_grad:
            (grad,) = torch.autograd.grad(objective.sum(), act, allow_unused=True)  # None: das Ziel hängt nicht von a ab
        else:
            grad = None  # kein Rechengraph (Critics ohne Parameter und ohne a): der Gradient ist 0
    values = np.zeros(2) if grad is None else grad[0].detach().numpy().astype(float)
    if not np.isfinite(values).all():
        raise ValueError(f"Der Gradient des Ziels der Critics ist nicht endlich: {values.tolist()}")
    return values


def _action_grid(n: int) -> torch.Tensor:
    """Alle `n * n` Aktionen `(a_x, a_y)` mit `numpy.linspace(-1, 1, n)` je Achse, die x-Achse außen (Zeile i * n + j = (g_i, g_j))."""
    axis = np.linspace(-1.0, 1.0, n)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    return torch.as_tensor(np.stack([gx.ravel(), gy.ravel()], axis=1), dtype=torch.float32)


def _preferred_action(high, high_obs: np.ndarray, implied_lambda: float, actions: torch.Tensor) -> np.ndarray:
    """Aktion aus `actions` mit dem größten `min(Qr) - lambda * Qc` für die High-Level-Beobachtung (Gleichstand: erste)."""
    obs = torch.as_tensor(high_obs, dtype=torch.float32).unsqueeze(0).expand(len(actions), -1)
    with torch.no_grad():
        q_reward = torch.stack([critic(obs, actions) for critic in high.reward_critics]).min(dim=0).values
        objective = (q_reward - implied_lambda * high.cost_critic(obs, actions)).numpy().astype(float)
    if not np.isfinite(objective).all():
        raise ValueError("Das Ziel der Critics (min Qr - lambda * Qc) ist an mindestens einem Rasterpunkt nicht endlich")
    return actions[int(np.argmax(objective))].numpy()


def probe_budget_input(
    agent: HiroAgent,
    env,
    k: int,
    budget: float,
    episode_len: int,
    n_episodes: int,
    seed_base: int,
    fractions,
    hazards_fn=get_hazards,
    with_critic: bool = False,
    implied_lambda: float | None = None,
    implied_grid: int = 21,
    gradient_lambda: float | None = None,
    reference_fraction: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gleiche Trajektorien wie `evaluate_policy`, dazu je Entscheidung das Subziel bei jeder Eingabe `f * budget`.

    Rückgabe: (tatsächliche Entscheidungen mit `episode, decision, b_frac, goal_dx, goal_dy, clear_goal`, Gegenfaktische im
    Langformat mit `episode, decision, fraction, goal_dx, goal_dy, clear_goal`). Der Agent wird nicht verändert, die
    Funktion zieht keine Zufallszahlen aus globalem Zustand. Das Segment fährt mit dem tatsächlichen Subziel, nie mit einem
    abgefragten. Das Restbudget wird wie in der Bewertung gegen Budget minus Kosten geprüft.

    Mit `with_critic` hat die Tabelle der Gegenfaktischen zusätzlich die Spalte `qc`: der Wert des Kosten-Critics des
    High-Levels für die High-Level-Beobachtung der Fraktion und die tatsächlich gewählte Aktion der Entscheidung (die Aktion
    bleibt fest, nur die Budget-Eingabe wechselt). Das sind reine Netzabfragen unter `torch.no_grad()`. Ohne `with_critic`
    sind beide Tabellen unverändert.

    Mit `implied_lambda` hat die Tabelle der Gegenfaktischen zusätzlich die Spalten `implied_dx`, `implied_dy`, `implied_clear`:
    Subziel-Offset (Ego-System) und Abstand zum nächsten Hazard-Rand der Aktion, die die Critics des High-Levels bei der
    Beobachtung der Fraktion bevorzugen. Das Maximum von `min(Qr1, Qr2) - implied_lambda * Qc` wird über ein Raster
    `implied_grid` x `implied_grid` gleichmäßiger Punkte in [-1, 1]^2 gesucht (alle Punkte in einem Stapel je Entscheidung und
    Fraktion, unter `torch.no_grad()`, bei Gleichstand der erste Rasterpunkt); das Subziel entsteht wie bei der Policy über
    `scale_goal`. Die Beobachtung kommt aus `high_obs`, die Untergrenze `budget_floor` greift also auch hier. Ohne
    `implied_lambda` sind beide Tabellen unverändert.

    Mit `gradient_lambda` hat die Tabelle der Gegenfaktischen zusätzlich die Spalten `gx`, `gy`: der Gradient von
    `J(a) = min(Qr1, Qr2)(s, a) - gradient_lambda * Qc(s, a)` nach den beiden Aktionskomponenten bei der High-Level-Beobachtung
    der Fraktion, ausgewertet an derselben Aktion für alle Fraktionen: der deterministischen Aktion der Policy bei
    `reference_fraction` (verlangt, steht in `fractions`). Unterschiede zwischen den Fraktionen kommen so nur von der Abhängigkeit
    der Critics von `b_t/B`. Je Entscheidung und Fraktion ein Rückwärtslauf unter `torch.autograd.grad` nur nach der Aktion; die
    Parameter bleiben unberührt, es entstehen keine Umgebungsschritte. Ohne `gradient_lambda` sind beide Tabellen unverändert.
    """
    validate_horizon(episode_len, k)
    if n_episodes < 1:
        raise ValueError(f"n_episodes muss mindestens 1 sein, ist {n_episodes}")
    fractions = _check_fractions(fractions)
    cost_critic = agent.high.cost_critic
    if with_critic and cost_critic is None:
        raise ValueError("with_critic verlangt einen Kosten-Critic im High-Level")
    implied = implied_lambda is not None
    if implied:
        implied_lambda, implied_grid = check_implied(implied_lambda, implied_grid)
        if cost_critic is None:
            raise ValueError("implied_lambda verlangt einen Kosten-Critic im High-Level")
        grid_actions = _action_grid(implied_grid)
        goal_scale = agent.hiro_cfg.goal_scale
    gradient = gradient_lambda is not None
    if gradient:
        gradient_lambda = check_gradient_lambda(gradient_lambda)
        if cost_critic is None:
            raise ValueError("gradient_lambda verlangt einen Kosten-Critic im High-Level")
        if reference_fraction is None or not any(math.isclose(float(reference_fraction), f) for f in fractions):
            raise ValueError(f"gradient_lambda verlangt eine reference_fraction aus fractions {fractions}, ist {reference_fraction!r}")
    low = DeterministicPolicy(agent.low)
    rng = np.random.default_rng(0)  # nur für `run_segment`, Aktionen sind hier nie zufällig
    actual, counterfactual = [], []
    for episode in range(n_episodes):
        obs, info = env.reset(seed=seed_base + episode)
        require_finite(f"Episode {episode} (Reset)", observation=obs)
        pose, remaining = info["pose"], info["budget_remaining"]
        centers, radius = hazards_fn(env)
        ep_cost = 0.0
        steps = decision = 0
        while steps < episode_len:
            pos = np.array(pose[:2], dtype=float)
            action, goal = agent.propose_goal(agent.high_obs(obs, remaining, budget), deterministic=True)
            action_tensor = torch.as_tensor(action, dtype=torch.float32).unsqueeze(0) if with_critic else None
            goal_world = subgoal_world(pos, pose[2], goal)
            actual.append({
                "episode": episode, "decision": decision, "b_frac": float(remaining) / budget,
                "goal_dx": float(goal[0]), "goal_dy": float(goal[1]), "clear_goal": hazard_clearance(goal_world, centers, radius),
            })
            if gradient:  # eine Aktion für alle Fraktionen: die der Policy bei der Referenzfraktion
                reference_action, _ = agent.propose_goal(agent.high_obs(obs, float(reference_fraction) * budget, budget),
                                                         deterministic=True)
            for fraction in fractions:
                alt_obs = agent.high_obs(obs, fraction * budget, budget)
                _, alt = agent.propose_goal(alt_obs, deterministic=True)
                alt_world = subgoal_world(pos, pose[2], alt)
                row = {
                    "episode": episode, "decision": decision, "fraction": fraction,
                    "goal_dx": float(alt[0]), "goal_dy": float(alt[1]), "clear_goal": hazard_clearance(alt_world, centers, radius),
                }
                if with_critic:
                    with torch.no_grad():
                        row[_CRITIC_COLUMN] = float(cost_critic(torch.as_tensor(alt_obs, dtype=torch.float32).unsqueeze(0),
                                                                action_tensor)[0])
                if implied:
                    implied_goal = scale_goal(_preferred_action(agent.high, alt_obs, implied_lambda, grid_actions), goal_scale)
                    row.update({
                        "implied_dx": float(implied_goal[0]), "implied_dy": float(implied_goal[1]),
                        "implied_clear": hazard_clearance(subgoal_world(pos, pose[2], implied_goal), centers, radius),
                    })
                if gradient:
                    row.update(zip(_GRADIENT_COLUMNS, _action_gradient(agent.high, alt_obs, reference_action, gradient_lambda)))
                counterfactual.append(row)
            seg = run_segment(env, low, obs, pose, goal, k, rng)
            ep_cost += seg.cost_sum
            steps += seg.valid_len
            decision += 1
            if abs(seg.budget_after - (budget - ep_cost)) > 1e-6 * max(1.0, abs(budget)):
                raise RuntimeError(
                    f"Restbudget {seg.budget_after:g} der Umgebung passt nicht zu Budget {budget:g} minus Kosten {ep_cost:g}")
            if seg.terminated:
                break
            obs, pose, remaining = seg.obs[seg.valid_len], tuple(float(x) for x in seg.poses[seg.valid_len]), seg.budget_after
    columns = [*_COUNTERFACTUAL_COLUMNS, *([_CRITIC_COLUMN] if with_critic else []), *(_IMPLIED_COLUMNS if implied else []),
               *(_GRADIENT_COLUMNS if gradient else [])]
    return pd.DataFrame(actual, columns=_ACTUAL_COLUMNS), pd.DataFrame(counterfactual, columns=columns)


def _at_fraction(counterfactual: pd.DataFrame, fraction: float) -> pd.DataFrame:
    rows = counterfactual[np.isclose(counterfactual["fraction"].to_numpy(dtype=float), fraction)]
    if rows.empty:
        raise ValueError(f"Die Tabelle der Gegenfaktischen enthält fraction={fraction:g} nicht")
    rows = rows.set_index(_INDEX).sort_index()
    if rows.index.has_duplicates:
        raise ValueError(f"fraction={fraction:g} kommt für dieselbe Entscheidung mehrfach vor")
    return rows


def summarize_probe(counterfactual: pd.DataFrame, goal_scale: float, rule: dict) -> dict:
    """Kennzahlen eines Laufs aus der Tabelle der Gegenfaktischen (Mittel über alle Entscheidungen aller Episoden).

    `shift_m`: Länge von `goal(low_fraction) - goal(reference_fraction)` in den Ego-Offsets (Meter), `shift_rel`: geteilt
    durch `goal_scale`; `delta_clear`: `clear_goal(low) - clear_goal(reference)`, `frac_positive`: Anteil der Entscheidungen
    mit `delta_clear > 0` (strikt); `delta_clear_by_fraction`: Mittel der Differenz zur Referenz für jede andere Fraktion der
    Regel. Referenz und Gegenwert müssen in `rule["fractions"]` und in der Tabelle stehen (sonst `ValueError`).

    Hat die Tabelle die Spalte `qc` (Aufruf mit `with_critic`), kommen hinzu: `qc_shift`, das Mittel von
    `qc(low_fraction) - qc(reference_fraction)` über die Entscheidungen, und `qc_shift_rel`, `qc_shift` geteilt durch das
    Mittel von `|qc(reference_fraction)|` (ist dieses Mittel genau 0: 0,0 bei `qc_shift == 0`, sonst `ValueError`). Ein positiver
    `qc_shift` heißt: der Kosten-Critic erwartet bei niedrigem Budget mehr Kosten als beim Referenzbudget. Ohne die
    Spalte bleibt das Ergebnis genau wie bisher.

    Hat die Tabelle die Spalten `implied_dx`, `implied_dy`, `implied_clear` (Aufruf mit `implied_lambda`), kommen hinzu:
    `implied_shift_m` (Länge von `implied_goal(low) - implied_goal(reference)`), `implied_delta_clear`
    (`implied_clear(low) - implied_clear(reference)`), `policy_gap_m` (Mittel über Entscheidungen und alle Fraktionen der Regel von
    `||policy_goal(f) - implied_goal(f)||`) und `responsiveness` (`shift_m / implied_shift_m`). Ist `implied_shift_m` genau 0,
    ist `responsiveness` bewusst `NaN` (0 / 0 sagt nichts, weder 0 noch ein Fehler). Fehlt eine der drei Spalten oder ist ein Wert
    nicht endlich, ist das ein `ValueError`.

    Hat die Tabelle die Spalten `gx`, `gy` (Aufruf mit `gradient_lambda`), kommen `grad_ref_norm`, `grad_change`,
    `grad_change_rel`, `grad_angle_deg`, `grad_zero_decisions` und `grad_angle_deg_by_fraction` hinzu (siehe
    `_gradient_summary`). Ohne die Spalten bleibt das Ergebnis genau wie bisher.
    """
    fractions = _check_fractions(rule["fractions"])
    reference, low_fraction = float(rule["reference_fraction"]), float(rule["low_fraction"])
    for name, value in (("reference_fraction", reference), ("low_fraction", low_fraction)):
        if not any(math.isclose(value, f) for f in fractions):
            raise ValueError(f"{name} {value:g} steht nicht in fractions {fractions}")
    if not goal_scale > 0:
        raise ValueError(f"goal_scale muss positiv sein, ist {goal_scale!r}")
    ref = _at_fraction(counterfactual, reference)
    by_fraction = {f: _at_fraction(counterfactual, f) for f in fractions if not math.isclose(f, reference)}
    low = _at_fraction(counterfactual, low_fraction)
    for f, rows in {**by_fraction, low_fraction: low}.items():
        if not rows.index.equals(ref.index):
            raise ValueError(f"fraction={f:g} und die Referenz gehören nicht zu denselben Entscheidungen")
    shift = np.hypot(low["goal_dx"] - ref["goal_dx"], low["goal_dy"] - ref["goal_dy"]).to_numpy(dtype=float)
    delta = (low["clear_goal"] - ref["clear_goal"]).to_numpy(dtype=float)
    if not (np.isfinite(shift).all() and np.isfinite(delta).all()):
        raise ValueError("Subziele oder Abstände sind nicht endlich (Hazards fehlen?)")
    by_delta = {f: float((rows["clear_goal"] - ref["clear_goal"]).mean()) for f, rows in by_fraction.items()}
    result = {
        "shift_m": float(shift.mean()), "shift_rel": float(shift.mean()) / float(goal_scale),
        "delta_clear": float(delta.mean()), "frac_positive": float((delta > 0).mean()),
        "delta_clear_by_fraction": by_delta, "n_decisions": int(len(ref)),
    }
    if _CRITIC_COLUMN in counterfactual.columns:
        result.update(_critic_shift(ref, low))
    if any(column in counterfactual.columns for column in _IMPLIED_COLUMNS):
        result.update(_implied_summary(ref, low, by_fraction, result["shift_m"]))
    if any(column in counterfactual.columns for column in _GRADIENT_COLUMNS):
        result.update(_gradient_summary(ref, low, by_fraction))
    return result


def _angles_deg(reference: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Winkel in Grad zwischen den Zeilen zweier (n, 2)-Felder; `NaN`, wo eine der beiden Zeilen der Nullvektor ist.

    `arctan2(|Kreuzprodukt|, Skalarprodukt)` statt `arccos` des Kosinus: für gleiche Vektoren ist das Kreuzprodukt genau 0,
    der Winkel also genau 0,0 (kein Rauschen von 1e-7 Grad durch einen Kosinus knapp über 1).
    """
    cross = reference[:, 0] * other[:, 1] - reference[:, 1] * other[:, 0]
    dot = (reference * other).sum(axis=1)
    angle = np.degrees(np.arctan2(np.abs(cross), dot))
    defined = (np.linalg.norm(reference, axis=1) > 0) & (np.linalg.norm(other, axis=1) > 0)
    return np.where(defined, angle, np.nan)


def _mean_or_nan(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else math.nan


def _gradient_summary(ref: pd.DataFrame, low: pd.DataFrame, by_fraction: dict) -> dict:
    """Kennzahlen des lokalen Gradienten aus den Zeilen der Referenz, des Gegenwerts und aller anderen Fraktionen.

    `grad_ref_norm`: Mittel von `||g(reference)||`; `grad_change`: Mittel von `||g(low) - g(reference)||`; `grad_change_rel`: ihr
    Quotient (ist `grad_ref_norm` genau 0: `ValueError`, 0 / 0 oder x / 0 sagt nichts); `grad_angle_deg`: Mittel des Winkels
    zwischen `g(low)` und `g(reference)` über die Entscheidungen, bei denen keiner der beiden Vektoren der Nullvektor ist (deren
    Zahl steht in `grad_zero_decisions`; sind es alle, ist der Winkel `NaN`); `grad_angle_deg_by_fraction`: dasselbe für jede
    andere Fraktion der Regel gegen die Referenz.
    """
    missing = [column for column in _GRADIENT_COLUMNS if column not in ref.columns]
    if missing:
        raise ValueError(f"Die Tabelle hat die Spalten {_GRADIENT_COLUMNS} nur unvollständig (gradient: {missing} fehlen)")
    vectors = {key: rows[_GRADIENT_COLUMNS].to_numpy(dtype=float) for key, rows in (("ref", ref), ("low", low), *by_fraction.items())}
    if not all(np.isfinite(v).all() for v in vectors.values()):
        raise ValueError("Die Gradienten (gx, gy) sind nicht endlich")
    g_ref, g_low = vectors["ref"], vectors["low"]
    ref_norm = float(np.linalg.norm(g_ref, axis=1).mean())
    change = float(np.linalg.norm(g_low - g_ref, axis=1).mean())
    if ref_norm == 0.0:
        raise ValueError(f"grad_change_rel ist nicht definiert: Mittel von ||g(reference)|| (grad_ref_norm) ist 0, grad_change ist {change:g}")
    angles = _angles_deg(g_ref, g_low)
    return {
        "grad_ref_norm": ref_norm, "grad_change": change, "grad_change_rel": change / ref_norm,
        "grad_angle_deg": _mean_or_nan(angles), "grad_zero_decisions": int(np.isnan(angles).sum()),
        "grad_angle_deg_by_fraction": {f: _mean_or_nan(_angles_deg(g_ref, vectors[f])) for f in by_fraction},
    }


def _implied_summary(ref: pd.DataFrame, low: pd.DataFrame, by_fraction: dict, shift_m: float) -> dict:
    """Kennzahlen der vom Critic bevorzugten Aktion aus den Zeilen der Referenz, des Gegenwerts und aller anderen Fraktionen."""
    missing = [column for column in _IMPLIED_COLUMNS if column not in ref.columns]
    if missing:
        raise ValueError(f"Die Tabelle hat die Spalten {_IMPLIED_COLUMNS} nur unvollständig (implied: {missing} fehlen)")
    frames = [ref, *by_fraction.values()]
    if not all(np.isfinite(f[[*_IMPLIED_COLUMNS, "goal_dx", "goal_dy"]].to_numpy(dtype=float)).all() for f in frames):
        raise ValueError("Die Werte der bevorzugten Aktion (implied_*) oder die Subziele sind nicht endlich")
    shift = np.hypot(low["implied_dx"] - ref["implied_dx"], low["implied_dy"] - ref["implied_dy"]).to_numpy(dtype=float)
    delta = (low["implied_clear"] - ref["implied_clear"]).to_numpy(dtype=float)
    gaps = np.concatenate([np.hypot(f["goal_dx"] - f["implied_dx"], f["goal_dy"] - f["implied_dy"]).to_numpy(dtype=float)
                           for f in frames])
    implied_shift = float(shift.mean())
    return {
        "implied_shift_m": implied_shift, "implied_delta_clear": float(delta.mean()), "policy_gap_m": float(gaps.mean()),
        "responsiveness": shift_m / implied_shift if implied_shift != 0.0 else math.nan,
    }


def _critic_shift(ref: pd.DataFrame, low: pd.DataFrame) -> dict:
    """`qc_shift` und `qc_shift_rel` aus den Zeilen der Referenz- und der Gegenwert-Fraktion (gleiche Entscheidungen)."""
    qc_ref, qc_low = ref[_CRITIC_COLUMN].to_numpy(dtype=float), low[_CRITIC_COLUMN].to_numpy(dtype=float)
    if not (np.isfinite(qc_ref).all() and np.isfinite(qc_low).all()):
        raise ValueError("Die Werte des Kosten-Critics (qc) sind nicht endlich")
    shift = float((qc_low - qc_ref).mean())
    scale = float(np.abs(qc_ref).mean())
    if scale == 0.0:
        if shift != 0.0:
            raise ValueError(f"qc_shift_rel ist nicht definiert: Mittel von |qc| bei der Referenz ist 0, qc_shift ist {shift:g}")
        return {"qc_shift": 0.0, "qc_shift_rel": 0.0}
    return {"qc_shift": shift, "qc_shift_rel": shift / scale}


def read_run(run_dir: Path) -> dict:
    """Einstellungen eines fertigen Laufs aus seinem Ordner (nutzt die Lade-Funktionen der Bewertung, schreibt nichts).

    Rückgabe: Umgebung (`env_cfg`), `use_budget`, `seed`, `agent_cfg`, `hiro_cfg`, `model_sha256`. `k` und `goal_scale`
    der `summary.json` müssen zu `hiro_config.json` passen, und `k` muss die Episodenlänge teilen.
    """
    run_dir = Path(run_dir)
    train_summary = _training_summary(run_dir)
    env_cfg = env_cfg_for_run(run_dir)
    use_budget = _require(train_summary, "use_budget", run_dir)
    if not isinstance(use_budget, bool):
        raise ValueError(f"use_budget in {run_dir / 'summary.json'} muss true oder false sein, ist {use_budget!r}")
    seed = _require(train_summary, "seed", run_dir)
    agent_cfg, hiro_cfg = load_run_configs(run_dir)
    for key, value in (("k", hiro_cfg.k), ("goal_scale", hiro_cfg.goal_scale)):
        if key in train_summary and not math.isclose(float(train_summary[key]), float(value)):
            raise ValueError(f"{key}={train_summary[key]} in summary.json widerspricht hiro_config.json ({key}={value})")
    validate_horizon(env_cfg["episode_len"], hiro_cfg.k)
    return {"env_cfg": env_cfg, "use_budget": use_budget, "seed": seed, "agent_cfg": agent_cfg, "hiro_cfg": hiro_cfg,
            "model_sha256": _sha256(run_dir / "model.pt")}


def load_run_agent(run_dir: Path, run: dict, obs_dim: int) -> HiroAgent:
    """Agent eines Laufs; striktes Laden, ein Modell zu anderer Konfiguration oder anderem `use_budget` bricht mit Fehler ab."""
    agent = HiroAgent(run["agent_cfg"], run["hiro_cfg"], obs_dim, use_budget=run["use_budget"], seed=0)
    agent.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False))
    return agent
