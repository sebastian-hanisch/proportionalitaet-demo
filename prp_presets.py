"""Permalink (Begrenzen), Schnellstart-Szenarien und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler, die ein Szenario festlegen (Seitenleiste und Hauptbereich), stehen in SETTING_SPECS: Änderung eines davon hebt die Hervorhebung des aktiven
Schnellstart-Szenarios auf."""

import random
from dataclasses import dataclass

import streamlit as st

import prp_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None


SETTING_SPECS = {
    "ka_slider": SettingSpec("ka", float, C.DEFAULT_KA, C.K_MIN, C.K_MAX),
    "kb_slider": SettingSpec("kb", float, C.DEFAULT_KB, C.K_MIN, C.K_MAX),
    "match_radio": SettingSpec("match", int, C.MATCH_MEDIAN, C.MATCH_MEDIAN, C.MATCH_RATIO),
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "cut_slider": SettingSpec("cut", float, C.DEFAULT_CUT, C.CUT_MIN, C.CUT_MAX),
    "viol_slider": SettingSpec("viol", int, 3, 0, len(C.VIOLATIONS) - 1),
    "n3_radio": SettingSpec("n3", int, 0, 0, len(C.N3_OPTIONS) - 1),
    "tau_slider": SettingSpec("tau", int, C.DEFAULT_TAU, C.TAU_MIN, C.TAU_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"ka": "ka_slider", "kb": "kb_slider", "match": "match_radio", "n": "n_slider", "cut": "cut_slider", "viol": "viol_slider", "n3": "n3_radio",
               "tau": "tau_slider", "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[state_key] = spec.caster(value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Schnellstart-Szenarios, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Szenario ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Szenario ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden (setzt alle Regler der Seite):")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
