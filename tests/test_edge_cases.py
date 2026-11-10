"""Randfälle der Proportionalitätsprobe: Status mit Meldung statt stiller Zahlen (DEMO-PLAYBOOK §12, Orakel A2)."""

import math

import numpy as np
import pytest

import prp_algorithm as A
import prp_evaluation as E
from prp_core import SurvivalError, ph_test
from prp_scenario import Sample, make_world, simulate


def _sample(times, events, groups):
    return Sample(np.array(times, float), np.array(events, bool), np.array(groups, float))


def test_zeit_null_ist_ein_fehler_mit_meldung_nicht_still_null():
    with pytest.raises(SurvivalError, match="größer als 0"):
        ph_test([0.0, 1.0, 2.0, 3.0], [1, 1, 1, 1], [1, 0, 1, 0])
    with pytest.raises(SurvivalError, match="größer als 0"):
        A.cox_window(_sample([0.0, 1.0, 2.0], [1, 1, 1], [0, 1, 0]), 0.0, math.inf)  # lo = 0 verwirft die Zeit 0 nicht still
    time, event, x = A.parse_table("0 1 1\n1 1 0")
    with pytest.raises(SurvivalError, match="größer als 0"):
        A.risk_set_table(time, event, x, 0.0)


def test_nur_ein_ereigniszeitpunkt_der_test_ist_nicht_berechenbar():
    r = ph_test([2, 2, 2, 2], [1, 1, 0, 0], [1, 0, 1, 0])
    assert r["status"] == "nicht_berechenbar"
    kind, text = E.verdict_test(r, 100, 1, {"rate": 0.3, "k": 60, "runs": 200, "lo": 0.24, "hi": 0.37})
    assert kind == "warning" and "keine Zahl" in text


def test_ein_einziges_ereignis_meldet_trennung_statt_beta():
    s = _sample([1, 2, 3, 4], [1, 0, 0, 0], [1, 0, 0, 1])
    r = A.cox_window(s, 0.0, math.inf)
    assert r.status == "nicht_konvergiert" and "Trennung" in r.message and math.isnan(r.beta)


def test_phase_ohne_ereignisse():
    s = _sample([1, 2, 3, 4], [1, 1, 0, 0], [0, 1, 0, 1])
    late = A.cox_window(s, 3.5, math.inf, "spät")
    assert late.status == "keine_ereignisse" and "kein Ereignis" in late.message and late.n_events == 0
    assert A.cox_window(_sample([1, 2], [0, 0], [0, 1]), 0.0, math.inf).status == "keine_ereignisse"


def test_eine_gruppe_in_der_spaeten_phase_leer():
    # Gruppe 1 ist vor der Grenze 4 ausgeschieden; in der späten Phase bleibt nur Gruppe 0
    s = _sample([1, 2, 3, 5, 6, 7], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0])
    late = A.cox_window(s, 4.0, math.inf, "spät")
    assert late.status == "eine_gruppe_leer" and "leer" in late.message
    kind, text = E.verdict_phases(A.phase_estimates(s, 4.0))
    assert kind == "warning" and "spät" in text and "Nicht alle drei" in text


def test_perfekte_trennung_in_einer_phase():
    s = _sample([1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0])
    r = A.cox_window(s, 0.0, math.inf)
    assert r.status == "nicht_konvergiert" and "Trennung" in r.message


def test_kleinste_stichprobe_je_gruppe_stuerzt_nicht_ab():
    w = make_world(2.0, 0.6)
    for n in (1, 2, 3):
        for seed in range(20):
            res = A.phase_estimates(simulate(w, n, seed), 4.0)
            assert set(res) == set(A.PHASES) and all(r.status in ("ok", "keine_ereignisse", "eine_gruppe_leer", "nicht_konvergiert") for r in res.values())
            kind, text = E.verdict_phases(res)
            assert kind in ("info", "warning") and text


def test_scaled_schoenfeld_ohne_konvergenz_wirft_survival_error():
    with pytest.raises(SurvivalError, match="nicht konvergiert"):
        A.scaled_schoenfeld(_sample([1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]))


def test_ph_rejects_gibt_none_wenn_nicht_berechenbar():
    assert A.ph_rejects(_sample([2, 2, 2, 2], [1, 1, 0, 0], [1, 0, 1, 0])) is None


def test_experiment_3_normale_stichprobe_hat_residuen_und_test():
    res = E.analyse_residuals(E.Settings())
    assert res.scaled is not None and res.test["status"] == "ok" and res.error == ""
