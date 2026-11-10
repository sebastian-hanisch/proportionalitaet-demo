"""Tests des kopierten Kerns prp_core (Kopie aus ueberlebenszeit-planung/kern/uz_core.py, Stand 2026-11-10): Handbeispiele mit Brüchen, Eingabeprüfung, Randfälle."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import prp_core as U

SIX_T = [2, 3, 4, 5, 5, 8]
SIX_E = [1, 0, 1, 1, 0, 1]


def test_km_handbeispiel_sechs_container():
    km = U.kaplan_meier(SIX_T, SIX_E)
    assert km["t"].tolist() == [2, 4, 5, 8]
    assert km["n"].tolist() == [6, 4, 3, 1]
    for got, want in zip(km["s"], [F(5, 6), F(5, 8), F(5, 12), F(0)]):
        assert got == pytest.approx(float(want), abs=1e-15)
    assert U.restricted_mean(km, 8.0) == pytest.approx(133 / 24, abs=1e-12)
    assert km["s"][2] ** 2 * km["gw"][2] == pytest.approx(85 / 1728, abs=1e-12)  # Greenwood-Varianz bei t = 5


def test_eingabepruefung():
    for t, e, en in (([3, 3, 5], [1, 1, 1], [3, 3, 0]), ([0, 1], [1, 1], None), ([1, 2], [1, 2], None), ([1, 2], [1], None), ([], [], None)):
        with pytest.raises(U.SurvivalError):
            U.kaplan_meier(t, e, en)


def test_rmst_status_varianz_null_ohne_schutzterm():
    r = U.rmst_difference_test([2, 5], [1, 1], [0, 1], 4.0)
    assert r["status"] == "varianz_null" and math.isnan(r["z"]) and r["diff"] == pytest.approx(2.0, abs=1e-12) and r["se"] == 0.0
    r2 = U.rmst_difference_test([1, 2, 3, 4, 5, 6, 7, 8], [1] * 8, [0, 1, 0, 1, 0, 1, 0, 1], 5.0)
    assert r2["status"] == "ok" and r2["se"] > 0 and r2["warnung"] == ""
    r3 = U.rmst_difference_test([1, 2, 3, 4, 5, 6, 7, 8], [1, 1, 1, 0, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1, 0, 1], 20.0)
    assert r3["warnung"] == "tau_ueber_beobachtung"


def test_cox_handbeispiel_vier_container():
    x = [1, 0, 1, 0]
    r = U.cox_fit([1, 2, 3, 4], [1, 1, 1, 1], x)
    assert r["ok"] and r["beta"][0] == pytest.approx(0.9406, abs=5e-4)

    def score(beta):  # unabhängige Schleife über die Risikomengen
        s = 0.0
        for i in range(4):
            w = [math.exp(beta * v) for v in x[i:]]
            s += x[i] - sum(wi * v for wi, v in zip(w, x[i:])) / sum(w)
        return s

    assert abs(score(r["beta"][0])) < 1e-8
    assert score(0.0) == pytest.approx(2 / 3, abs=1e-12)


def test_cox_eintritt_gleich_verschobene_stichprobe():
    rng = U.SplitMix64(3)
    n = 300
    x = rng.uniform(n) < 0.5
    t = 8 * (rng.exponential(n) / np.exp(0.7 * x)) ** (1 / 1.5)
    c = rng.uniform(n) * 12
    obs, ev = np.minimum(t, c), t <= c
    m = obs > 3.0
    a = U.cox_fit(obs[m], ev[m], x[m].astype(float), entry=np.full(m.sum(), 3.0))
    b = U.cox_fit(obs[m] - 3.0, ev[m], x[m].astype(float))
    assert a["ok"] and a["beta"][0] == pytest.approx(b["beta"][0], abs=1e-9)


def test_cox_trennung_singularitaet_und_ohne_ereignis_melden_status():
    sep = U.cox_fit([1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0])  # alle x = 1 sterben zuerst
    assert sep["ok"] is False and "Trennung" in sep["message"]
    const = U.cox_fit([1, 2, 3, 4], [1, 1, 1, 1], [1, 1, 1, 1])
    assert const["ok"] is False and "singulär" in const["message"]
    assert U.cox_fit([1, 2], [0, 0], [0, 1])["ok"] is False
    one = U.cox_fit([1, 2, 3], [1, 0, 0], [1, 0, 0])  # ein einziges Ereignis: β̂ wäre unendlich
    assert one["ok"] is False and "Trennung" in one["message"]


def test_cox_vorzeichen_und_skalierung():
    x = np.array([1, 0, 1, 0, 1, 0, 0, 1], float)
    t = np.array([1, 2, 3, 4, 5, 6, 7, 8], float)
    e = np.ones(8, bool)
    a = U.cox_fit(t, e, x)["beta"][0]
    b = U.cox_fit(t, e, 1 - x)["beta"][0]
    c = U.cox_fit(t, e, 2 * x)["beta"][0]
    assert a == pytest.approx(-b, abs=1e-8) and a == pytest.approx(2 * c, abs=1e-8)


def test_schoenfeld_residuen_handbeispiel():
    s = U.schoenfeld([1, 2, 3, 4], [1, 1, 1, 1], [1, 0, 1, 0])
    assert float(np.sum(s["r"])) == pytest.approx(0.0, abs=1e-8)
    assert s["t"].tolist() == [1, 2, 3, 4]
    # bei β = 0 (neue Einheit schoenfeld_at): 1/2, −1/3, 1/2, 0
    z = U.schoenfeld_at([1, 2, 3, 4], [1, 1, 1, 1], [1, 0, 1, 0], 0.0)
    assert z["r"].tolist() == pytest.approx([1 / 2, -1 / 3, 1 / 2, 0.0], abs=1e-15)
    assert U.score_at([1, 2, 3, 4], [1, 1, 1, 1], [1, 0, 1, 0], 0.0) == pytest.approx(2 / 3, abs=1e-15)


def test_schoenfeld_at_beta_hat_ist_schoenfeld():
    t, e, x = [1, 2, 3, 4], [1, 1, 1, 1], [1, 0, 1, 0]
    s = U.schoenfeld(t, e, x)
    z = U.schoenfeld_at(t, e, x, float(s["fit"]["beta"][0]))
    assert np.array_equal(s["r"], z["r"]) and np.array_equal(s["v"], z["v"])


def test_ph_test_niveau_und_kreuzung():
    def stichprobe(seed, kb, lb):
        rng = U.SplitMix64(seed)
        n = 300
        ta = rng.weibull(n, 1.5, 6.0)
        tb = rng.weibull(n, kb, lb)
        c = rng.uniform(2 * n) * 20 + 1e-9
        t = np.concatenate([ta, tb])
        return np.minimum(t, c), t <= c, np.r_[np.zeros(n), np.ones(n)]

    rej_gleich = sum(U.ph_test(*stichprobe(s, 1.5, 6.0 / 1.8 ** (1 / 1.5)))["p"] < 0.05 for s in range(40))
    assert rej_gleich <= 8
    kreuz = U.ph_test(*stichprobe(100, 0.6, 9.2))
    assert kreuz["status"] == "ok" and kreuz["p"] < 1e-3


def test_ph_test_ein_ereigniszeitpunkt_ist_nicht_berechenbar():
    r = U.ph_test([2, 2, 2, 2], [1, 1, 0, 0], [1, 0, 1, 0])
    assert r["status"] == "nicht_berechenbar" and math.isnan(r["chi2"])


def test_ereigniszeit_null_ist_ein_fehler_und_nicht_still_null():
    with pytest.raises(U.SurvivalError, match="größer als 0"):
        U.ph_test([0, 1, 2, 3], [1, 1, 1, 1], [1, 0, 1, 0])
    with pytest.raises(U.SurvivalError):
        U.schoenfeld_at([0, 1, 2], [1, 1, 1], [1, 0, 1], 0.0)


def test_splitmix_referenzwert_und_determinismus():
    assert int(U.SplitMix64(0).u64(1)[0]) == 0xE220A8397B1DCDAF  # Referenz: Vigna, splitmix64.c
    a, b = U.SplitMix64(5), U.SplitMix64(5)
    assert np.array_equal(a.uniform(10), b.uniform(10))
    u = U.SplitMix64(9).uniform(50000)
    assert 0.0 <= u.min() and u.max() < 1.0 and abs(u.mean() - 0.5) < 0.01
    assert abs(U.SplitMix64(9).exponential(50000).mean() - 1.0) < 0.03
