"""Szenario: zwei Gruppen mit Weibull-Ereigniszeiten, Zensierung gleichverteilt und unabhängig vom Ereignis.

Eine Welt ist durch die Formen k_A und k_B der beiden Weibull-Verteilungen festgelegt (Hazard h(t) = (k/λ)(t/λ)^(k−1), S(t) = exp(−(t/λ)^k)).
Gruppe A hat die Skala λ_A = 6. Die Skala von B wird auf eine von zwei Arten gewählt:

  * „median“: B hat denselben Median wie A (nur die Form unterscheidet sich; bei verschiedenen Formen kreuzen sich die Hazards);
  * „ratio“: das Hazard-Verhältnis B gegen A beträgt bei Tag 5 genau 1,8 (bei gleicher Form ist es dann für alle Zeiten 1,8: Proportionalität).

Zufall nur über SplitMix64 (nie numpy-Verteilungen). Die Reihenfolge der Ziehungen ist festgelegt: erst die Zeiten von A, dann die von B, dann die Zensierzeiten.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import prp_constants as C
from prp_core import SplitMix64


def weibull_hazard(t, k: float, lam: float):
    """Hazard der Weibull-Verteilung: (k/λ)(t/λ)^(k−1)."""
    t = np.asarray(t, dtype=float)
    return (k / lam) * (t / lam) ** (k - 1.0)


def weibull_median(k: float, lam: float) -> float:
    return lam * math.log(2.0) ** (1.0 / k)


def scale_for_equal_median(k_a: float, lam_a: float, k_b: float) -> float:
    """Skala von B, bei der B denselben Median hat wie A."""
    return weibull_median(k_a, lam_a) / math.log(2.0) ** (1.0 / k_b)


def scale_for_ratio(k_a: float, lam_a: float, k_b: float, t_ref: float, ratio: float) -> float:
    """Skala von B, bei der h_B(t_ref) / h_A(t_ref) = ratio gilt (geschlossene Lösung von (k_b/λ^k_b) t^(k_b−1) = ratio · h_A(t))."""
    h_a = float(weibull_hazard(t_ref, k_a, lam_a))
    return (k_b * t_ref ** (k_b - 1.0) / (ratio * h_a)) ** (1.0 / k_b)


@dataclass(frozen=True)
class World:
    k_a: float
    lam_a: float
    k_b: float
    lam_b: float

    def hazard_ratio(self, t):
        """Hazard-Verhältnis B gegen A zur Zeit t (Wahrheit der Simulation)."""
        return weibull_hazard(t, self.k_b, self.lam_b) / weibull_hazard(t, self.k_a, self.lam_a)

    def survival(self, t, group: int):
        k, lam = (self.k_a, self.lam_a) if group == 0 else (self.k_b, self.lam_b)
        return np.exp(-((np.asarray(t, dtype=float) / lam) ** k))


def make_world(k_a: float, k_b: float, match: int = C.MATCH_MEDIAN) -> World:
    """match = C.MATCH_MEDIAN: gleicher Median; match = C.MATCH_RATIO: Hazard-Verhältnis RATIO_VALUE bei Tag RATIO_DAY."""
    if k_a <= 0 or k_b <= 0:
        raise ValueError("Die Formen müssen größer als 0 sein.")
    if match == C.MATCH_MEDIAN:
        lam_b = scale_for_equal_median(k_a, C.LAMBDA_A, k_b)
    elif match == C.MATCH_RATIO:
        lam_b = scale_for_ratio(k_a, C.LAMBDA_A, k_b, C.RATIO_DAY, C.RATIO_VALUE)
    else:
        raise ValueError("match muss C.MATCH_MEDIAN oder C.MATCH_RATIO sein.")
    return World(float(k_a), C.LAMBDA_A, float(k_b), lam_b)


@dataclass(frozen=True)
class Sample:
    time: np.ndarray    # beobachtete Zeit = min(Ereigniszeit, Zensierzeit), alle > 0
    event: np.ndarray   # True: Ereignis beobachtet, False: zensiert
    group: np.ndarray   # 0 = A, 1 = B


def simulate(world: World, n_per_group: int, seed: int, censor_max: float = C.CENSOR_MAX) -> Sample:
    """Eine Stichprobe: n_per_group je Gruppe, Zensierzeit U(0, censor_max) unabhängig vom Ereignis. Alle Zeiten sind > 0."""
    if n_per_group < 1:
        raise ValueError("Es braucht mindestens eine Beobachtung je Gruppe.")
    rng = SplitMix64(seed)
    t_a = rng.weibull(n_per_group, world.k_a, world.lam_a)
    t_b = rng.weibull(n_per_group, world.k_b, world.lam_b)
    cens = rng.uniform(2 * n_per_group) * censor_max + C.TIME_FLOOR
    true_t = np.maximum(np.concatenate([t_a, t_b]), C.TIME_FLOOR)
    return Sample(
        time=np.minimum(true_t, cens),
        event=true_t <= cens,
        group=np.concatenate([np.zeros(n_per_group), np.ones(n_per_group)]),
    )
