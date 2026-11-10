"""Zahl → Test: Aussagen der README über die eingefrorene Messung data/messung_prp.json (tools/measure_prp.py).

Die Messung ist 200 Läufe je Zelle mit festen Seeds; die Tests prüfen (1) dass die Datei zum heutigen Code gehört (zwei Zellen werden exakt neu gerechnet), (2) dass jede Aussage
der README über diese Zahlen in der Datei steht, und zwar mit der Zählung (k von m) oder dem Band, nicht als Urteilswort. Die übrigen Zellen rechnet nur das Messskript nach
(Laufzeit rund drei Minuten): sie sind „Messung dieser README, nicht im Test“."""

import json
import math
from pathlib import Path

import pytest

import prp_algorithm as A
import prp_constants as C
import prp_evaluation as E
from prp_scenario import make_world, simulate

ROOT = Path(__file__).resolve().parent.parent
M = json.loads((ROOT / "data" / "messung_prp.json").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")
LN18 = math.log(1.8)


def _z_two_proportions(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2)
    return (k1 / n1 - k2 / n2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))


# ------------------------------------------------------------------------------------------------ Datei gehört zum Code


def test_v9_wird_exakt_reproduziert():
    w = E.violation_world(3)
    vals = {p: [] for p in A.PHASES}
    for r in range(M["meta"]["runs"]):
        res = A.phase_estimates(simulate(w, M["v9"]["n"], M["v9"]["seed0"] + r), C.DEFAULT_CUT)
        for p in A.PHASES:
            vals[p].append(res[p].beta)
    for p in A.PHASES:
        assert sum(vals[p]) / len(vals[p]) == pytest.approx(M["v9"][p]["mean"], abs=1e-9), p


def test_eine_verwerfenszelle_wird_exakt_reproduziert():
    cell = M["v16"]["100"]["1"]  # leichte Verletzung, 100 je Gruppe
    w = E.violation_world(1)
    k = sum(bool(A.ph_rejects(simulate(w, 100, cell["seed0"] + r))) for r in range(cell["runs"]))
    assert k == cell["rejects"]


def test_messdatei_ist_vollstaendig_und_die_laeufe_sind_zaehlbar():
    assert M["meta"]["runs"] == 200 and M["meta"]["zufall"] == "SplitMix64" and M["meta"]["phasengrenze"] == C.DEFAULT_CUT
    for n in ("100", "300"):
        assert set(M["v16"][n]) == {"0", "1", "2", "3"}
        for cell in M["v16"][n].values():
            assert cell["runs"] == 200 and cell["undefined"] == 0 and 0 <= cell["rejects"] <= 200
    for p in A.PHASES:
        assert M["v9"][p]["n_ok"] == M["v9"][p]["runs"] == 200


# ------------------------------------------------------------------------------------------------ Aussagen


def test_kreuzung_gesamt_hat_in_der_fruehen_phase_das_falsche_vorzeichen():
    v = M["v9"]
    assert v["früh"]["mean"] > 0 > v["gesamt"]["mean"] and v["spät"]["mean"] < 0
    assert v["gesamt"]["mean"] - v["spät"]["mean"] > 1.0  # das Gesamt-β̂ liegt weit von der späten Phase


def test_phasenordnung_in_den_verletzten_welten_und_abstand_waechst_mit_der_verletzung():
    gaps = []
    for i in ("1", "2", "3"):
        w = M["welten_phasen"][i]
        assert w["früh"]["mean"] > w["gesamt"]["mean"] > w["spät"]["mean"], i
        gaps.append(w["früh"]["mean"] - w["spät"]["mean"])
    assert gaps == sorted(gaps)


def test_in_leichter_und_mittlerer_verletzung_bleiben_alle_drei_schaetzungen_positiv():
    for i in ("1", "2"):
        assert all(M["welten_phasen"][i][p]["mean"] > 0 for p in A.PHASES), i


def test_bei_proportionalitaet_stimmen_die_drei_schaetzungen_mit_dem_wahren_log_verhaeltnis_ueberein():
    w = M["welten_phasen"]["0"]
    for p in A.PHASES:
        assert abs(w[p]["mean"] - LN18) < 3 * w[p]["se"], p  # innerhalb von drei Standardfehlern


def test_niveau_wird_gehalten_bei_proportionalitaet():
    for n in ("100", "300"):
        cell = M["v16"][n]["0"]
        lo, hi = A.wilson_interval(cell["rejects"], cell["runs"])
        assert lo <= C.ALPHA <= hi, n


def test_verwerfensrate_waechst_mit_der_verletzung_und_mit_n():
    for n in ("100", "300"):
        rates = [M["v16"][n][str(i)]["rejects"] for i in range(4)]
        assert rates[0] < rates[1] < rates[2] <= rates[3], n
    for i in ("1", "2"):
        assert M["v16"]["300"][i]["rejects"] > M["v16"]["100"][i]["rejects"]


def test_leichte_verletzung_bei_100_je_gruppe_bleibt_unter_der_haelfte_der_laeufe():
    c = M["v16"]["100"]["1"]
    assert c["rejects"] / c["runs"] < 0.5
    assert M["v16"]["300"]["1"]["rejects"] / 200 > 0.5  # bei 300 je Gruppe in mehr als der Hälfte


def test_starke_verletzung_und_kreuzung_werden_bei_300_je_gruppe_in_allen_laeufen_erkannt():
    assert M["v16"]["300"]["2"]["rejects"] == 200 and M["v16"]["300"]["3"]["rejects"] == 200 and M["v16"]["100"]["3"]["rejects"] == 200


def test_gegenprobe_mit_mehr_laeufen_und_anderen_seeds_bestaetigt_die_phasenzahlen():
    gp = M["gegenprobe"]
    assert gp["runs"] == 600
    for p in A.PHASES:
        a, b = M["v9"][p], gp["v9"][p]
        assert abs(a["mean"] - b["mean"]) < 3 * math.hypot(a["se"], b["se"]), p


def test_gegenprobe_verwerfensraten_stimmen_innerhalb_von_drei_standardfehlern():
    for key, c in M["gegenprobe"]["v16"].items():
        n, i = key.split("_")
        a = M["v16"][n][i]
        assert abs(_z_two_proportions(a["rejects"], a["runs"], c["rejects"], c["runs"])) < 3, key


def test_glaettung_folgt_der_wahrheit_innen_und_liegt_bei_tag_10_zur_mitte_hin_daneben():
    for i in ("0", "1", "2", "3"):
        tage = M["glaettung"][i]["tage"]
        assert abs(tage["tag5"]["mean"] - tage["tag5"]["wahr"]) < 0.07, i
        assert abs(tage["tag2"]["mean"] - tage["tag2"]["wahr"]) < 0.16, i
    assert abs(M["glaettung"]["0"]["tage"]["tag10"]["mean"] - M["glaettung"]["0"]["tage"]["tag10"]["wahr"]) < 0.03
    for i in ("1", "2", "3"):
        t10 = M["glaettung"][i]["tage"]["tag10"]
        assert t10["mean"] - t10["wahr"] > 0.15, i  # das wahre log-Verhältnis fällt über die Zeit; die Glättung bleibt am rechten Rand darüber


def test_hazard_verhaeltnisse_der_messdatei_sind_die_der_formel_und_der_vorhilfen():
    leicht, mittel = M["welten_phasen"]["1"]["hr"], M["welten_phasen"]["2"]["hr"]
    assert [round(leicht[k], 1) for k in ("tag2", "tag10")] == [2.4, 1.5] and [round(mittel[k], 1) for k in ("tag2", "tag10")] == [3.1, 1.2]
    assert "etwa 2,4 (Tag 2) auf etwa 1,5 (Tag 10)" in C.PRESET_HELP["Leichte Verletzung (Form 1,2)"]
    assert "etwa 3,1 (Tag 2) auf etwa 1,2 (Tag 10)" in C.PRESET_HELP["Mittlere Verletzung (Form 0,9)"]
    for i in range(4):
        w = E.violation_world(i)
        assert M["welten_phasen"][str(i)]["hr"]["tag5"] == pytest.approx(float(w.hazard_ratio(5.0)), abs=1e-12)


def test_kreuzungswelt_hat_gleichen_median_und_kreuzt():
    w = make_world(2.0, 0.6)
    assert float(w.hazard_ratio(2.0)) > 1.0 > float(w.hazard_ratio(5.0))
    assert M["welten_phasen"]["3"]["hr"]["tag2"] > 1.0 > M["welten_phasen"]["3"]["hr"]["tag5"]


# ------------------------------------------------------------------------------------------------ README gegen die Datei


def _cell_text(n, i):
    c = M["v16"][n][i]
    return f"{c['rejects']} von {c['runs']} ({E.de(100 * c['rejects'] / c['runs'], 1)} %)"


def test_readme_nennt_jede_zahl_der_messung_so_wie_sie_in_der_datei_steht():
    missing = []
    for p in A.PHASES:
        v = M["v9"][p]
        for s in (E.de(v["mean"], 3), E.de(v["se"], 3)):
            if s not in README:
                missing.append(f"v9 {p}: {s}")
    for i in "0123":
        for n in ("100", "300"):
            if _cell_text(n, i) not in README:
                missing.append(f"v16 n={n} welt {i}: {_cell_text(n, i)}")
        w = M["welten_phasen"][i]
        for p in A.PHASES:
            s = E.de(w[p]["mean"], 3)
            if s not in README:
                missing.append(f"welten_phasen {i} {p}: {s}")
        for k, v in M["glaettung"][i]["tage"].items():
            for s in (E.de(v["wahr"], 2), E.de(v["mean"], 2)):
                if s not in README:
                    missing.append(f"glaettung {i} {k}: {s}")
    for key, c in M["gegenprobe"]["v16"].items():
        s = f"{c['rejects']} von {c['runs']}"
        if s not in README:
            missing.append(f"gegenprobe {key}: {s}")
    for p in A.PHASES:
        s = E.de(M["gegenprobe"]["v9"][p]["mean"], 3)
        if s not in README:
            missing.append(f"gegenprobe v9 {p}: {s}")
    assert not missing, missing


def test_readme_sagt_nicht_signifikant_ist_nicht_proportional_und_kennt_die_voraussetzungen():
    assert "Nicht signifikant heißt nicht proportional" in README
    assert "unabhängig vom Ereignis" in README and "SplitMix64" in README and "200 Läufe" in README
    assert "Zufalls-Seed" in README and "Saatwert" not in README and "Schwanz" not in README
