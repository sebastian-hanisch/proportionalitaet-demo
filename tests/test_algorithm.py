"""Einheiten der Proportionalitätsprobe an Mini-Instanzen von Hand (DEMO-PLAYBOOK §1b)."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import prp_algorithm as A
import prp_evaluation as E
from prp_core import SurvivalError
from prp_scenario import Sample


def test_risk_set_table_handbeispiel_bei_beta_null_mit_bruechen(hand):
    t = A.risk_set_table(hand["time"], hand["event"], hand["x"], 0.0)
    assert t["t"].tolist() == [1, 2, 3, 4] and t["d"].tolist() == [1, 1, 1, 1]
    assert t["sum_x"].tolist() == [1, 0, 1, 0]
    for got, want in zip(t["mean"], [F(1, 2), F(1, 3), F(1, 2), F(0)]):
        assert got == pytest.approx(float(want), abs=1e-15)
    for got, want in zip(t["r"], [F(1, 2), F(-1, 3), F(1, 2), F(0)]):
        assert got == pytest.approx(float(want), abs=1e-15)
    assert float(t["r"].sum()) == pytest.approx(2 / 3, abs=1e-15)


def test_risk_set_table_bei_beta_dach_summiert_sich_zu_null(hand):
    from prp_core import cox_fit

    beta = float(cox_fit(hand["time"], hand["event"], hand["x"])["beta"][0])
    t = A.risk_set_table(hand["time"], hand["event"], hand["x"], beta)
    assert beta == pytest.approx(0.9406, abs=5e-4)
    assert float(t["r"].sum()) == pytest.approx(0.0, abs=1e-8)


def test_risk_set_table_mit_gleichstand():
    # zwei Ereignisse zur Zeit 2: d = 2, Σx = 1, Risikomenge {x = 1, 0, 1, 0}: Mittel 1/2 bei β = 0, Residuum 1 − 2·(1/2) = 0
    t = A.risk_set_table([2, 2, 3, 5], [1, 1, 0, 0], [1, 0, 1, 0], 0.0)
    assert t["d"].tolist() == [2.0] and t["sum_x"].tolist() == [1.0] and t["mean"][0] == pytest.approx(0.5) and t["r"][0] == pytest.approx(0.0)


def test_score_curve_hat_nullstelle_bei_beta_dach_und_faellt(hand):
    betas = np.linspace(-1.0, 3.0, 9)
    u = A.score_curve(hand["time"], hand["event"], hand["x"], betas)
    assert np.all(np.diff(u) < 0)  # U'(β) = −I < 0
    assert A.score_curve(hand["time"], hand["event"], hand["x"], [0.0])[0] == pytest.approx(2 / 3, abs=1e-15)
    assert u[3] > 0 > u[4]  # Vorzeichenwechsel zwischen β = 0,5 und β = 1: β̂ = 0,9406 liegt dazwischen


def test_window_data_gesamt_frueh_spaet(mini_sample):
    t, e, en, g = A.window_data(mini_sample, 0.0, math.inf)
    assert t.tolist() == mini_sample.time.tolist() and en.tolist() == [0.0] * 8
    t, e, en, g = A.window_data(mini_sample, 0.0, 4.0)  # früh: bei 4 gekappt; das Ereignis bei 5, 6, 7 gilt als zensiert
    assert t.tolist() == [1, 2, 3, 4, 4, 4, 4, 4] and e.tolist() == [True, True, True, False, False, False, False, False]
    t, e, en, g = A.window_data(mini_sample, 4.0, math.inf)  # spät: nur Zeit > 4, Eintritt 4
    assert t.tolist() == [5, 6, 7, 8] and en.tolist() == [4.0] * 4 and e.tolist() == [True, True, True, False] and g.tolist() == [0, 1, 0, 1]


def test_window_data_ereignis_genau_an_der_grenze_zaehlt_als_frueh():
    s = Sample(np.array([4.0, 6.0]), np.array([True, True]), np.array([0.0, 1.0]))
    _, e, _, _ = A.window_data(s, 0.0, 4.0)
    assert e.tolist() == [True, False]
    t, _, _, _ = A.window_data(s, 4.0, math.inf)
    assert t.tolist() == [6.0]


def test_window_data_ungueltiges_fenster():
    s = Sample(np.array([1.0]), np.array([True]), np.array([0.0]))
    with pytest.raises(SurvivalError):
        A.window_data(s, 3.0, 2.0)


def test_phase_estimates_stimmen_mit_cox_auf_den_einzelnen_fenstern(mini_sample):
    from prp_core import cox_fit

    res = A.phase_estimates(mini_sample, 4.0)
    assert res["gesamt"].status == "ok"
    want = cox_fit(mini_sample.time, mini_sample.event, mini_sample.group)["beta"][0]
    assert res["gesamt"].beta == pytest.approx(want, abs=1e-12)


def test_smooth_by_rank_konstante_bleibt_konstant_und_mittelwert_liegt_dazwischen():
    assert A.smooth_by_rank([2.0] * 30, 3.0).tolist() == pytest.approx([2.0] * 30)
    v = np.r_[np.zeros(20), np.ones(20)]
    s = A.smooth_by_rank(v, 3.0)
    assert np.all(np.diff(s) >= -1e-12) and s[0] < 0.05 and s[-1] > 0.95 and 0.4 < s[19] < 0.5 and 0.5 < s[20] < 0.6
    with pytest.raises(ValueError):
        A.smooth_by_rank([1.0, 2.0], 0.0)
    assert A.smooth_by_rank([], 1.0).size == 0


def test_smoother_sd_regel():
    assert A.smoother_sd(10) == 2.0 and A.smoother_sd(400) == pytest.approx(40.0)


def test_scaled_schoenfeld_handbeispiel_von_hand(mini_sample):
    # skaliertes Residuum s_k = β̂ + D·(r_k/d_k)/I mit D = Zahl der Ereignisse: Mittel der Punkte bei β̂ ist β̂ + D·Σr/(D·I) = β̂ (Σr = 0)
    res = A.scaled_schoenfeld(mini_sample)
    assert float(np.mean(res["scaled"])) == pytest.approx(res["beta"], abs=1e-9)


def test_wilson_interval_bekannte_werte():
    lo, hi = A.wilson_interval(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-4)
    assert A.wilson_interval(0, 200)[0] == 0.0 and A.wilson_interval(200, 200)[1] == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        A.wilson_interval(1, 0)


def test_parse_table_formate_und_fehler():
    t, e, x = A.parse_table("# Kopf\n1 1 1\n2,5; 0; 0,5\n\n3\t1\t-2.5")
    assert t.tolist() == [1.0, 2.5, 3.0] and e.tolist() == [1, 0, 1] and x.tolist() == [1.0, 0.5, -2.5]
    t2, _, _ = A.parse_table("1, 1, 1\n2, 1, 0")  # Kommas als Trenner mit Leerzeichen funktionieren ebenfalls
    assert t2.tolist() == [1.0, 2.0]
    for bad, fragment in (("", "leer"), ("1 1", "Zeile 1"), ("1 2 1", "Ereignis"), ("a 1 1", "keine Zahl"), ("1 1 1\n2 1", "Zeile 2")):
        with pytest.raises(SurvivalError, match=fragment):
            A.parse_table(bad)
    with pytest.raises(SurvivalError, match="Höchstens"):
        A.parse_table("\n".join("1 1 1" for _ in range(5)), max_rows=4)


def test_report_rows_und_zahlenformat(mini_sample):
    assert E.de(-0.304, 2) == "−0,30" and E.de(float("nan")) == "–" and E.de(0.5, 1, sign=True) == "+0,5"
    assert E.frac_or_decimal(0.5) == "1/2" and E.frac_or_decimal(-1 / 3) == "−1/3" and E.frac_or_decimal(0.9406136) == "0,9406"
