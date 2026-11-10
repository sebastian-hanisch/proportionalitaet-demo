"""Eckfall-Matrix über die Regler (DEMO-PLAYBOOK §1d) und Eingaberänder des Handbeispiels: nie ein Traceback, immer Zahl oder verständliche Meldung."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import prp_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
ARTEN = ("slider", "radio", "select_slider", "number_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _widget(at, key):
    for block in (at.sidebar, at.main):
        for art in ARTEN:
            try:
                return getattr(block, art)(key=key)
            except KeyError:
                continue
    raise AssertionError(key)


def _randwert(state_key, edge):
    spec = P.SETTING_SPECS[state_key]
    return spec.lo if edge == "lo" else spec.hi


@pytest.mark.parametrize("edge", ["lo", "hi"])
@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jeder_regler_einzeln_am_rand(state_key, edge):
    at = _app()
    _widget(at, state_key).set_value(_randwert(state_key, edge)).run()
    assert not at.exception, (state_key, edge, [str(e) for e in at.exception])
    assert not at.error, (state_key, edge, [e.value for e in at.error])


@pytest.mark.parametrize("edge", ["lo", "hi"])
def test_alle_regler_zugleich_am_minimum_bzw_maximum(edge):
    at = _app()
    for state_key in P.SETTING_SPECS:
        _widget(at, state_key).set_value(_randwert(state_key, edge))
    at.run()
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("0 1 1\n1 1 0", "größer als 0"),          # Zeit 0
        ("1 1\n2 1 0", "Zeile 1"),                 # zu wenige Werte
        ("1 2 1", "Ereignis"),                     # Ereignis 2
        ("", "leer"),                              # leere Tabelle
        ("1 1 abc", "keine Zahl"),
    ],
)
def test_ungueltige_tabelle_gibt_meldung_statt_traceback(text, fragment):
    at = _app()
    at.text_area(key="hand_text").input(text).run()
    assert not at.exception
    assert any(fragment in e.value for e in at.error), [e.value for e in at.error]


def test_ein_ereigniszeitpunkt_und_ein_einziges_ereignis_und_trennung():
    at = _app()
    at.text_area(key="hand_text").input("2 1 1\n2 1 0\n2 0 1\n2 0 0").run()  # ein Ereigniszeitpunkt: β̂ = 0 ist schätzbar, die Probe auf Trend nicht
    assert not at.exception and not at.error
    assert any("nicht berechenbar" in c.value for c in at.caption)
    at.text_area(key="hand_text").input("1 1 1\n2 0 0\n3 0 0\n4 0 1").run()  # ein einziges Ereignis: kein endlicher Schätzer
    assert not at.exception and not at.error
    assert any("nicht schätzbar" in w.value for w in at.warning)
    at.text_area(key="hand_text").input("1 0 1\n2 0 0").run()  # kein Ereignis
    assert not at.exception and any("Kein beobachtetes Ereignis" in w.value for w in at.warning)


def test_handbeispiel_zeigt_die_brueche_und_den_score():
    at = _app()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Summe der Residuen bei β = 0 (Score)"] == "2/3"
    assert metrics["β̂ (Maximum der partiellen Likelihood)"] == "0,9406"
