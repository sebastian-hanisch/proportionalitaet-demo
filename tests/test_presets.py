"""Schnellstart-Szenarien: Vollständigkeit, gültige Werte, erstes Szenario = Standardeinstellungen; Welten stimmen mit der Beschriftung überein."""

import prp_constants as C
import prp_evaluation as ev
import prp_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.lo <= preset[key] <= spec.hi, (name, key)
            assert isinstance(preset[key], spec.caster), (name, key)


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS.values()))
    assert ev.Settings(**first) == ev.Settings()
    for state_key, spec in P.SETTING_SPECS.items():
        key = next(k for k, v in P.PRESET_KEYS.items() if v == state_key)
        assert first[key] == spec.default


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_preset_experiment_3_welt_passt_zu_experiment_2_der_gleichen_voreinstellung():
    for name, p in C.PRESETS.items():
        _, ka, kb, match = C.VIOLATIONS[p["viol"]]
        assert (p["ka"], p["kb"], p["match"]) == (ka, kb, match), name


def test_preset_namen_nennen_die_richtigen_formen():
    k = C.PRESETS["Kreuzung (Formen 2 und 0,6)"]
    assert (k["ka"], k["kb"], k["match"]) == (2.0, 0.6, C.MATCH_MEDIAN)
    assert C.PRESETS["Leichte Verletzung (Form 1,2)"]["kb"] == 1.2 and C.PRESETS["Mittlere Verletzung (Form 0,9)"]["kb"] == 0.9
    p = C.PRESETS["Proportional (Form 1,5, Verhältnis 1,8)"]
    assert p["ka"] == p["kb"] == 1.5 and p["match"] == C.MATCH_RATIO
