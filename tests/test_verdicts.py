"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle und jede Zahl im Text steht hier. Ein Verdikt ist eine reine Funktion (Art, Text)."""

import math

import prp_algorithm as A
import prp_evaluation as ev


def _phase(name, beta, se, status="ok", message=""):
    return A.PhaseResult(name, beta, se, 50, 100, status, message)


def _phases(g, e, l):
    return {"gesamt": _phase("gesamt", *g), "früh": _phase("früh", *e), "spät": _phase("spät", *l)}


CELL = {"rate": 0.3, "k": 60, "runs": 200, "lo": 0.2417, "hi": 0.3652}


def test_phasen_verdikt_widerspruch_mit_vorzeichenwechsel_und_gesamtwert_ausserhalb():
    kind, text = ev.verdict_phases(_phases((-0.30, 0.10), (0.55, 0.10), (-1.62, 0.15)))
    assert kind == "warning"
    assert "Früh β̂ = 0,55" in text and "spät β̂ = −1,62" in text and "Gesamt-β̂ = −0,30" in text
    assert "mit verschiedenem Vorzeichen" in text and "überlappen nicht" in text and "außerhalb beider" in text


def test_phasen_verdikt_widerspruch_ohne_vorzeichenwechsel_und_gesamt_in_einem_intervall():
    # früh 1,0 ± 0,1 (0,80 bis 1,20), spät 0,4 ± 0,1 (0,20 bis 0,60), gesamt 0,75 ± 0,1 (liegt in keinem Intervall: 0,80 ist die Untergrenze) -> außerhalb
    kind, text = ev.verdict_phases(_phases((0.75, 0.1), (1.0, 0.1), (0.4, 0.1)))
    assert kind == "warning" and "Vorzeichen" not in text and "außerhalb beider" in text
    kind, text = ev.verdict_phases(_phases((0.85, 0.1), (1.0, 0.1), (0.4, 0.1)))  # 0,85 liegt im Intervall der frühen Phase
    assert kind == "warning" and "mindestens einer Phase" in text and "außerhalb" not in text


def test_phasen_verdikt_schwelle_ueberlappung_der_intervalle():
    # früh 1,0 ± 0,098 (0,902 bis 1,098); spät 0,8 ± 0,098 endet bei 0,898: Lücke 0,004 -> Widerspruch; spät 0,805 endet bei 0,903 -> überlappt
    se = 0.05
    assert ev.verdict_phases(_phases((0.9, se), (1.0, se), (0.8, se)))[0] == "warning"
    kind, text = ev.verdict_phases(_phases((0.9, se), (1.0, se), (0.805, se)))
    assert kind == "info" and "überlappen." in text and "beweist keine Proportionalität" in text


def test_phasen_verdikt_meldet_fehlende_schaetzer():
    p = _phases((0.5, 0.1), (0.5, 0.1), (math.nan, math.nan))
    p["spät"] = _phase("spät", math.nan, math.nan, "keine_ereignisse", "In diesem Zeitfenster gibt es kein Ereignis.")
    kind, text = ev.verdict_phases(p)
    assert kind == "warning" and "spät: In diesem Zeitfenster gibt es kein Ereignis." in text


def test_testverdikt_verwirft_in_verletzter_welt():
    kind, text = ev.verdict_test({"chi2": 12.3, "p": 0.0005, "status": "ok"}, 100, 1, CELL)
    assert kind == "warning" and "χ² = 12,30, p = 0,0005" in text and "Richtig erkannt" in text
    assert "60 von 200 Läufen (30,0 %, Wilson-Intervall 24,2 bis 36,5 %)" in text


def test_testverdikt_fehlalarm_in_proportionaler_welt():
    kind, text = ev.verdict_test({"chi2": 4.5, "p": 0.034, "status": "ok"}, 100, 0, {"rate": 0.045, "k": 9, "runs": 200, "lo": 0.024, "hi": 0.083})
    assert kind == "warning" and "Fehlalarm" in text and "9 von 200 Läufen (4,5 %" in text


def test_testverdikt_nicht_signifikant_in_proportionaler_welt_ist_erfolg():
    kind, text = ev.verdict_test({"chi2": 0.5, "p": 0.48, "status": "ok"}, 300, 0, {"rate": 0.06, "k": 12, "runs": 200, "lo": 0.03, "hi": 0.1})
    assert kind == "success" and "gilt Proportionalität" in text and "fälschlich in 12 von 200" in text


def test_testverdikt_nicht_signifikant_in_verletzter_welt_ist_kein_beweis_und_nur_unter_50_prozent():
    kind, text = ev.verdict_test({"chi2": 1.2, "p": 0.27, "status": "ok"}, 100, 1, CELL)
    assert kind == "warning" and "nicht „proportional“" in text and "erkennt der Test diese Verletzung nur in 60 von 200" in text
    kind, text = ev.verdict_test({"chi2": 1.2, "p": 0.27, "status": "ok"}, 300, 1, {"rate": 0.5, "k": 100, "runs": 200, "lo": 0.43, "hi": 0.57})
    assert "Verletzung in 100 von 200" in text and "nur in" not in text  # genau 50 %: kein „nur“ (Schwelle < 50 %)


def test_testverdikt_schwelle_p_gleich_alpha_verwirft_nicht():
    kind, text = ev.verdict_test({"chi2": 3.84, "p": 0.05, "status": "ok"}, 100, 1, CELL)
    assert "verwirft nicht" in text


def test_dauerhafter_hinweis_nennt_die_gemessene_rate():
    text = ev.note_not_significant(CELL, 100)
    assert "Nicht signifikant heißt nicht proportional" in text and "100 je Gruppe" in text and "60 von 200 Läufen (30,0 %)" in text


def test_p_wert_format_nie_null_komma_null_null_null_null():
    assert ev.de_p(0.0005) == "= 0,0005" and ev.de_p(0.00004) == "< 0,0001" and ev.de_p(0.0001) == "= 0,0001"
    kind, text = ev.verdict_test({"chi2": 41.7, "p": 3e-10, "status": "ok"}, 100, 3, {"rate": 1.0, "k": 200, "runs": 200, "lo": 0.98, "hi": 1.0})
    assert "p < 0,0001" in text and "0,0000" not in text


def test_dauerhafter_hinweis_ohne_uebrige_laeufe_bei_100_prozent():
    text = ev.note_not_significant({"rate": 1.0, "k": 200, "runs": 200, "lo": 0.98, "hi": 1.0}, 300)
    assert text.endswith("(100,0 %).") and "übrigen" not in text
