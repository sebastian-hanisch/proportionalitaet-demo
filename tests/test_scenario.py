"""Welten: Hazard-Formeln, Abgleich der Skala von B, Simulation (feste Seeds, Bänder statt exakter Zufallswerte)."""

import math

import numpy as np
import pytest

import prp_constants as C
import prp_scenario as S
from prp_core import SplitMix64


def test_weibull_hazard_und_median_von_hand():
    # k = 2, λ = 6: h(6) = (2/6)(6/6) = 1/3; Median = 6·√ln 2
    assert float(S.weibull_hazard(6.0, 2.0, 6.0)) == pytest.approx(1 / 3, abs=1e-15)
    assert S.weibull_median(2.0, 6.0) == pytest.approx(6 * math.sqrt(math.log(2)), abs=1e-14)


def test_gleiche_form_gibt_konstantes_verhaeltnis_lambda_a_durch_lambda_b_hoch_k():
    w = S.make_world(1.5, 1.5, C.MATCH_RATIO)
    for t in (0.5, 2.0, 5.0, 10.0, 17.0):
        assert float(w.hazard_ratio(t)) == pytest.approx(1.8, abs=1e-12)
    assert (w.lam_a / w.lam_b) ** 1.5 == pytest.approx(1.8, abs=1e-12)


def test_abgleich_hazard_verhaeltnis_bei_tag_5_ist_1_8_auch_bei_verschiedener_form():
    for kb in (0.6, 0.9, 1.2, 2.5):
        w = S.make_world(1.5, kb, C.MATCH_RATIO)
        assert float(w.hazard_ratio(5.0)) == pytest.approx(1.8, abs=1e-12)


def test_hazard_verhaeltnisse_der_welten_nach_planungstabelle():
    # Tag 2 / 5 / 10: leicht 2,37 / 1,8 / 1,46; mittel 3,12 / 1,8 / 1,19 (Planung, V16)
    leicht = S.make_world(1.5, 1.2, C.MATCH_RATIO)
    mittel = S.make_world(1.5, 0.9, C.MATCH_RATIO)
    assert [round(float(leicht.hazard_ratio(d)), 2) for d in (2, 5, 10)] == [2.37, 1.8, 1.46]
    assert [round(float(mittel.hazard_ratio(d)), 2) for d in (2, 5, 10)] == [3.12, 1.8, 1.19]


def test_gleicher_median_und_kreuzung():
    w = S.make_world(2.0, 0.6, C.MATCH_MEDIAN)
    assert S.weibull_median(w.k_b, w.lam_b) == pytest.approx(S.weibull_median(w.k_a, w.lam_a), abs=1e-12)
    assert w.lam_b == pytest.approx(9.2, abs=0.01)
    assert float(w.hazard_ratio(1.0)) > 1.0 > float(w.hazard_ratio(5.0))  # B anfangs höher, später niedriger: die Hazards kreuzen sich
    assert w.survival(S.weibull_median(2.0, 6.0), 0) == pytest.approx(0.5, abs=1e-12)


def test_ungueltige_welt():
    with pytest.raises(ValueError):
        S.make_world(0.0, 1.0)
    with pytest.raises(ValueError):
        S.make_world(1.0, 1.0, match=5)
    with pytest.raises(ValueError):
        S.simulate(S.make_world(1.0, 1.0), 0, 1)


def test_simulation_ist_deterministisch_und_hat_nur_positive_zeiten():
    w = S.make_world(2.0, 0.6)
    a, b = S.simulate(w, 150, 42), S.simulate(w, 150, 42)
    assert np.array_equal(a.time, b.time) and np.array_equal(a.event, b.event)
    assert a.time.shape == (300,) and a.group.sum() == 150 and np.all(a.time > 0) and np.all(a.time <= C.CENSOR_MAX + C.TIME_FLOOR)
    assert not np.array_equal(a.time, S.simulate(w, 150, 43).time)


def test_simulation_trifft_median_und_ereignisanteil_im_band():
    w = S.make_world(2.0, 0.6)
    rng = SplitMix64(1)
    t_a = rng.weibull(40000, w.k_a, w.lam_a)
    assert float(np.median(t_a)) == pytest.approx(S.weibull_median(w.k_a, w.lam_a), abs=0.05)
    s = S.simulate(w, 5000, 3)
    # Anteil beobachteter Ereignisse je Gruppe: P(T ≤ C) mit C ~ U(0, 20), numerisch integriert (Mittelwert über ein feines Gitter)
    grid = (np.arange(4000) + 0.5) / 4000 * C.CENSOR_MAX
    for g in (0, 1):
        want = float(np.mean(1.0 - w.survival(grid, g)))
        assert float(s.event[s.group == g].mean()) == pytest.approx(want, abs=0.02)
