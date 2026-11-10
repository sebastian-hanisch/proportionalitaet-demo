"""Orakel-Tests proportionalitaet-demo: Residuen, β̂, Phasenschätzung und Score-Test gegen einen UNABHÄNGIGEN Rechenweg.

Das Orakel ist reines Python (Schleifen über Risikomengen, Brüche, Bisektion auf dem Score, Differenzenquotienten der Log-Likelihood) und benutzt nichts aus
prp_core: kein Newton-Verfahren, keine Suffixsummen, kein Eintritt. Es wurde vor dem Vergleich an dem Handbeispiel (Residuen 1/2, −1/3, 1/2, 0) geprüft.
Gesamtlauf der Planung (Orakel A2): Score-Test gegen den Differenzen-Weg bis 2e-7 gleich; hier die kleine, schnelle Fassung."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import prp_algorithm as A
from prp_core import SplitMix64
from prp_scenario import Sample

# ------------------------------------------------------------------------------------------------ Orakel (reines Python)


def oracle_residuals(times, events, xs, beta):
    """Je unterschiedlicher Ereigniszeit: (t, d, Σx der Ereignisse, Mittel m, Residuum Σx − d·m, Varianz v). Risikomenge: alle j mit t_j ≥ t."""
    out = []
    for t in sorted({tt for tt, e in zip(times, events) if e}):
        risk = [j for j in range(len(times)) if times[j] >= t]
        d = sum(1 for j in range(len(times)) if times[j] == t and events[j])
        sx = sum(xs[j] for j in range(len(times)) if times[j] == t and events[j])
        w = [math.exp(beta * xs[j]) for j in risk]
        m = sum(wi * xs[j] for wi, j in zip(w, risk)) / sum(w)
        m2 = sum(wi * xs[j] ** 2 for wi, j in zip(w, risk)) / sum(w)
        out.append((t, d, sx, m, sx - d * m, d * (m2 - m * m)))
    return out


def oracle_beta(times, events, xs):
    """Nullstelle des Scores durch Bisektion (der Score fällt streng, solange beide Gruppen im Risiko sind)."""
    lo, hi = -30.0, 30.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if sum(r[4] for r in oracle_residuals(times, events, xs, mid)) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def oracle_loglik(times, events, xs, beta, theta):
    """Partielle Log-Likelihood mit zeitabhängigem Koeffizienten β + θ(g_k − ḡ), g_k = Rang der Ereigniszeit (Breslow)."""
    ts = sorted({tt for tt, e in zip(times, events) if e})
    gbar = (len(ts) - 1) / 2
    ll = 0.0
    for g, t in enumerate(ts):
        b = beta + theta * (g - gbar)
        risk = [j for j in range(len(times)) if times[j] >= t]
        sx = sum(xs[j] for j in range(len(times)) if times[j] == t and events[j])
        d = sum(1 for j in range(len(times)) if times[j] == t and events[j])
        ll += b * sx - d * math.log(sum(math.exp(b * xs[j]) for j in risk))
    return ll


def oracle_score_test(times, events, xs):
    """Score-Test auf θ = 0 mit β = β̂: Gradient und Hessematrix der Log-Likelihood in (β, θ) per Differenzenquotient."""
    b0 = oracle_beta(times, events, xs)
    f = lambda b, th: oracle_loglik(times, events, xs, b, th)  # noqa: E731
    h = 1e-3
    u_t = (f(b0, h) - f(b0, -h)) / (2 * h)
    i_bb = -(f(b0 + h, 0) - 2 * f(b0, 0) + f(b0 - h, 0)) / h**2
    i_tt = -(f(b0, h) - 2 * f(b0, 0) + f(b0, -h)) / h**2
    i_bt = -(f(b0 + h, h) - f(b0 + h, -h) - f(b0 - h, h) + f(b0 - h, -h)) / (4 * h * h)
    return u_t**2 / (i_tt - i_bt**2 / i_bb)


def _random_sample(seed, n=40, ties=True):
    rng = SplitMix64(seed)
    x = (rng.uniform(n) < 0.5).astype(float)
    t = 8.0 * (rng.exponential(n) / np.exp(0.5 * x)) ** (1 / 1.3)
    c = rng.uniform(n) * 14 + 1e-6
    obs = np.minimum(t, c)
    if ties:
        obs = np.maximum(np.round(obs, 1), 0.1)
    ev = (t <= c) & (obs > 0)
    return obs, ev, x


# ------------------------------------------------------------------------------------------------ Das Orakel selbst am Handbeispiel


def test_orakel_am_handbeispiel_mit_bruechen():
    rows = oracle_residuals([1, 2, 3, 4], [1, 1, 1, 1], [1, 0, 1, 0], 0.0)
    assert [F(r[4]).limit_denominator(100) for r in rows] == [F(1, 2), F(-1, 3), F(1, 2), F(0)]
    assert oracle_beta([1, 2, 3, 4], [1, 1, 1, 1], [1, 0, 1, 0]) == pytest.approx(0.9406, abs=5e-4)


# ------------------------------------------------------------------------------------------------ Vergleich


@pytest.mark.parametrize("beta", [0.0, 0.7, -1.3])
def test_residuen_gegen_orakel_auch_mit_gleichstaenden(beta):
    for seed in range(15):
        t, e, x = _random_sample(seed)
        got = A.risk_set_table(t, e, x, beta)
        want = oracle_residuals(t.tolist(), e.tolist(), x.tolist(), beta)
        assert got["t"].tolist() == [r[0] for r in want]
        assert got["d"].tolist() == [r[1] for r in want]
        assert got["sum_x"].tolist() == pytest.approx([r[2] for r in want], abs=1e-12)
        assert got["mean"].tolist() == pytest.approx([r[3] for r in want], abs=1e-10)
        assert got["r"].tolist() == pytest.approx([r[4] for r in want], abs=1e-10)


def test_beta_dach_gegen_bisektion():
    for seed in range(15):
        t, e, x = _random_sample(seed)
        res = A.cox_window(Sample(t, e.astype(bool), x), 0.0, math.inf)
        assert res.status == "ok"
        assert res.beta == pytest.approx(oracle_beta(t.tolist(), e.tolist(), x.tolist()), abs=1e-8)
        info = sum(r[5] for r in oracle_residuals(t.tolist(), e.tolist(), x.tolist(), res.beta))
        assert res.se == pytest.approx(1 / math.sqrt(info), rel=1e-8)


def test_phasenschaetzung_gegen_cox_auf_abgeschnittener_und_verschobener_stichprobe():
    """So wurde in der Vormessung gerechnet: früh = bei c gekappte Zeiten, spät = nur Zeit > c, um c verschoben und ohne Eintritt."""
    c = 4.0
    for seed in range(12):
        t, e, x = _random_sample(seed + 100, n=60, ties=False)
        s = Sample(t, e.astype(bool), x)
        got = A.phase_estimates(s, c)
        # früh (Orakel von Hand gekappt)
        t_early = [min(v, c) for v in t]
        e_early = [bool(ev) and v <= c for v, ev in zip(t, e)]
        if any(e_early) and 0 < sum(x) < len(x):
            assert got["früh"].status in ("ok", "nicht_konvergiert")
            if got["früh"].status == "ok":
                assert got["früh"].beta == pytest.approx(oracle_beta(t_early, e_early, x.tolist()), abs=1e-7)
        # spät (Orakel von Hand verschoben)
        keep = [i for i in range(len(t)) if t[i] > c]
        t_late = [t[i] - c for i in keep]
        e_late = [bool(e[i]) for i in keep]
        x_late = [x[i] for i in keep]
        if any(e_late) and 0 < sum(x_late) < len(x_late) and got["spät"].status == "ok":
            assert got["spät"].beta == pytest.approx(oracle_beta(t_late, e_late, x_late), abs=1e-7)
            assert got["spät"].n_rows == len(keep)


def test_score_test_gegen_differenzenquotienten_der_log_likelihood():
    from prp_core import ph_test

    for seed in range(10):
        t, e, x = _random_sample(seed + 200, n=50)
        got = ph_test(t, e, x)
        assert got["status"] == "ok"
        assert got["chi2"] == pytest.approx(oracle_score_test(t.tolist(), e.tolist(), x.tolist()), rel=1e-4, abs=1e-6)


def test_score_test_ist_invariant_gegen_zeitskala_und_zeilenreihenfolge():
    from prp_core import ph_test

    t, e, x = _random_sample(7, n=60)
    base = ph_test(t, e, x)["chi2"]
    assert ph_test(3.7 * t, e, x)["chi2"] == pytest.approx(base, rel=1e-9)
    perm = np.random.default_rng(0).permutation(t.size)  # nur die Reihenfolge der Zeilen, kein Zufall in der Rechnung
    assert ph_test(t[perm], e[perm], x[perm])["chi2"] == pytest.approx(base, rel=1e-9)
    assert ph_test(t, e, 1 - x)["chi2"] == pytest.approx(base, rel=1e-6)  # Gruppen vertauschen: derselbe Test
