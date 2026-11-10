"""Kennzahlen, Verdikte (reine Funktionen: (Art, Text)) und Zugriff auf die eingefrorene Messung data/messung_prp.json."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

import prp_algorithm as A
import prp_constants as C
from prp_core import SurvivalError, kaplan_meier, ph_test, rmst_difference_test
from prp_scenario import Sample, World, make_world, simulate

DATA_FILE = Path(__file__).resolve().parent / "data" / "messung_prp.json"


# ------------------------------------------------------------------------------------------------ Zahlenformat


def de(x: float, digits: int = 2, sign: bool = False) -> str:
    """Zahl mit Dezimalkomma und Minuszeichen „−“; nan als „–“."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return s.replace(".", ",").replace("-", "−")


def de_p(p: float) -> str:
    """p-Wert mit Dezimalkomma; unter 0,0001 als „< 0,0001“ (nie „0,0000“)."""
    return "< 0,0001" if p < 1e-4 else f"= {de(p, 4)}"


def frac_or_decimal(x: float, digits: int = 4, max_den: int = 1000) -> str:
    """Bruch, wenn x mit sehr kleinem Fehler ein Bruch mit Nenner ≤ max_den ist (Handrechnung bei β = 0), sonst Dezimalzahl."""
    f = Fraction(x).limit_denominator(max_den)
    if abs(float(f) - x) < 1e-12:
        return str(f).replace("-", "−")
    return de(x, digits)


# ------------------------------------------------------------------------------------------------ Einstellungen und Analysen


@dataclass(frozen=True)
class Settings:
    ka: float = C.DEFAULT_KA
    kb: float = C.DEFAULT_KB
    match: int = C.MATCH_MEDIAN
    n: int = C.DEFAULT_N
    cut: float = C.DEFAULT_CUT
    viol: int = 3
    n3: int = 0
    tau: int = C.DEFAULT_TAU
    seed: int = C.DEFAULT_SEED


def world_of(s: Settings) -> World:
    return make_world(s.ka, s.kb, s.match)


def violation_world(index: int) -> World:
    _, ka, kb, match = C.VIOLATIONS[index]
    return make_world(ka, kb, match)


@dataclass(frozen=True)
class Analysis:
    """Experimente 2 und 4: eine Stichprobe der Welt aus Form A, Form B und Abgleich mit ihren drei Phasenschätzungen."""
    settings: Settings
    world: World
    sample: Sample
    phases: dict


def analyse(s: Settings) -> Analysis:
    world = world_of(s)
    sample = simulate(world, s.n, s.seed)
    return Analysis(s, world, sample, A.phase_estimates(sample, s.cut))


def band_of(s: Settings) -> dict:
    """Band der drei Schätzungen über BAND_RUNS feste Seeds (hängt nur von Welt, n und Phasengrenze ab, nicht vom Seed der Stichprobe)."""
    return A.phase_band(world_of(s), s.n, s.cut, range(C.BAND_SEED0, C.BAND_SEED0 + C.BAND_RUNS))


@dataclass(frozen=True)
class Residuals:
    """Experiment 3: Stichprobe einer der vier festen Welten, skalierte Schoenfeld-Residuen und der Proportionalitätstest."""
    settings: Settings
    world: World
    n_group: int
    sample: Sample
    scaled: dict | None      # None, wenn das Cox-Modell nicht konvergiert (dann steht der Grund in error)
    error: str
    test: dict


def analyse_residuals(s: Settings) -> Residuals:
    world = violation_world(s.viol)
    n_group = C.N3_OPTIONS[s.n3]
    sample = simulate(world, n_group, s.seed)
    try:
        scaled = A.scaled_schoenfeld(sample)
        error = ""
    except SurvivalError as exc:
        scaled, error = None, str(exc)
    try:
        test = ph_test(sample.time, sample.event, sample.group)
    except SurvivalError as exc:
        test = {"chi2": math.nan, "p": math.nan, "status": "nicht_konvergiert", "message": str(exc)}
    return Residuals(s, world, n_group, sample, scaled, error, test)


def km_curves(sample: Sample) -> dict:
    """Kaplan–Meier je Gruppe als Treppe: {0: (t, s), 1: (t, s)} mit Startpunkt (0, 1)."""
    out = {}
    for g in (0, 1):
        m = sample.group == g
        km = kaplan_meier(sample.time[m], sample.event[m])
        out[g] = (np.concatenate([[0.0], km["t"]]), np.concatenate([[1.0], km["s"]]))
    return out


def hazard_ratios(world: World, days=(2.0, 5.0, 10.0)) -> list[float]:
    return [float(world.hazard_ratio(d)) for d in days]


def report_rows(a: Analysis) -> list[dict]:
    """Experiment 4: was sich ohne Annahme gleicher Verhältnisse berichten lässt. Jede Zeile: Angabe, Wert (Text), Anmerkung."""
    rows = []
    for name in A.PHASES:
        r = a.phases[name]
        if r.status == "ok":
            lo, hi = r.beta - 1.96 * r.se, r.beta + 1.96 * r.se
            text = f"β̂ = {de(r.beta)}, Hazard-Verhältnis {de(math.exp(r.beta))} (95 %-Intervall {de(math.exp(lo))} bis {de(math.exp(hi))})"
        else:
            text = f"nicht schätzbar: {r.message}"
        label = {"gesamt": "Ein Verhältnis für alles", "früh": f"Frühe Phase (Zeit ≤ {de(a.settings.cut, 1)})", "spät": f"Späte Phase (Zeit > {de(a.settings.cut, 1)})"}[name]
        rows.append({"Angabe": label, "Wert": text})
    try:
        t = rmst_difference_test(a.sample.time, a.sample.event, a.sample.group, float(a.settings.tau))
        text = (f"A {de(t['area0'])}, B {de(t['area1'])}, Differenz B − A {de(t['diff'], 2, sign=True)} Tage "
                f"(95 %-Intervall {de(t['diff'] - 1.96 * t['se'], 2, sign=True)} bis {de(t['diff'] + 1.96 * t['se'], 2, sign=True)})")
        if t["warnung"]:
            text += "; τ liegt hinter der größten Beobachtungszeit einer Gruppe, dort ist die Kurve fortgeschrieben"
    except SurvivalError as exc:
        text = f"nicht berechenbar: {exc}"
    rows.append({"Angabe": f"Mittlere Lebenszeit bis Tag {a.settings.tau} (Fläche unter der Kaplan–Meier-Kurve)", "Wert": text})
    return rows


# ------------------------------------------------------------------------------------------------ eingefrorene Messung


@lru_cache(maxsize=1)
def measurement() -> dict:
    """data/messung_prp.json (tools/measure_prp.py). Fehlt die Datei, gibt es keine Zahlen: SurvivalError mit verständlicher Meldung statt stiller Werte."""
    try:
        return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SurvivalError(f"Die Messdatei {DATA_FILE.name} fehlt oder ist nicht lesbar: {exc}") from exc


def rejection_cell(viol: int, n3: int) -> dict:
    """Verwerfensrate des Proportionalitätstests in Welt viol bei n3 (Index in N3_OPTIONS): rate (Anteil), k, runs, lo, hi (Wilson 95 %), n_undefined."""
    cell = measurement()["v16"][str(C.N3_OPTIONS[n3])][str(viol)]
    k, runs = int(cell["rejects"]), int(cell["runs"])
    lo, hi = A.wilson_interval(k, runs)
    return {"rate": k / runs, "k": k, "runs": runs, "lo": lo, "hi": hi, "n_undefined": int(cell.get("undefined", 0))}


# ------------------------------------------------------------------------------------------------ Verdikte (reine Funktionen)


def verdict_phases(phases: dict) -> tuple[str, str]:
    """Experiment 2: Vergleich der drei Schätzungen derselben Stichprobe (95 %-Intervalle β̂ ± 1,96·SE).
    „Widerspruch“: die Intervalle der frühen und der späten Phase überlappen nicht. Zusätzlich wird gemeldet, ob das Gesamt-β̂ außerhalb beider Intervalle liegt
    und ob die Vorzeichen der beiden Phasen verschieden sind."""
    bad = [p for p in A.PHASES if phases[p].status != "ok"]
    if bad:
        reasons = "; ".join(f"{p}: {phases[p].message}" for p in bad)
        return "warning", f"Nicht alle drei Schätzungen sind möglich ({reasons}). Für die Probe braucht es in beiden Phasen Ereignisse in beiden Gruppen."
    iv = {p: (phases[p].beta - 1.96 * phases[p].se, phases[p].beta + 1.96 * phases[p].se) for p in A.PHASES}
    e, l, g = phases["früh"], phases["spät"], phases["gesamt"]
    overlap = iv["früh"][0] <= iv["spät"][1] and iv["spät"][0] <= iv["früh"][1]
    if overlap:
        return "info", (
            f"Früh β̂ = {de(e.beta)}, spät β̂ = {de(l.beta)}, gesamt β̂ = {de(g.beta)}: die 95 %-Intervalle der beiden Phasen überlappen. "
            "In dieser Stichprobe zeigt die Phasen-Probe keinen Widerspruch. Das beweist keine Proportionalität: Dass sich zwei Schätzungen nicht widersprechen, kann auch an ihrer Streuung liegen."
        )
    outside = not (iv["früh"][0] <= g.beta <= iv["früh"][1]) and not (iv["spät"][0] <= g.beta <= iv["spät"][1])
    sign = "mit verschiedenem Vorzeichen " if e.beta * l.beta < 0 else ""
    text = (
        f"Früh β̂ = {de(e.beta)}, spät β̂ = {de(l.beta)} {sign}(die 95 %-Intervalle überlappen nicht): die Phasen widersprechen sich. "
        f"Das Gesamt-β̂ = {de(g.beta)} "
    )
    text += "liegt außerhalb beider Phasen-Intervalle: es beschreibt keine der beiden Phasen." if outside else "liegt im Intervall mindestens einer Phase, mittelt aber zwei verschiedene Werte."
    return "warning", text


def verdict_test(test: dict, n_group: int, viol: int, cell: dict) -> tuple[str, str]:
    """Experiment 3: Ergebnis des Proportionalitätstests an dieser Stichprobe, eingeordnet mit der vorab gemessenen Verwerfensrate der Welt (cell aus rejection_cell)."""
    if test.get("status") != "ok":
        msg = test.get("message", "Der Test ist bei dieser Stichprobe nicht berechenbar (zu wenige verschiedene Ereigniszeiten).")
        return "warning", f"Der Test liefert keine Zahl: {msg} Ohne Test gibt es keinen Befund, auch nicht „proportional“."
    rate = f"{de(100 * cell['rate'], 1)} %"
    band = f"{de(100 * cell['lo'], 1)} bis {de(100 * cell['hi'], 1)} %"
    stat = f"χ² = {de(test['chi2'])}, p {de_p(test['p'])}"
    measured = f"{cell['k']} von {cell['runs']} Läufen ({rate}, Wilson-Intervall {band})"
    if test["p"] < C.ALPHA:
        if viol == 0:
            return "warning", (f"Der Test verwirft Proportionalität ({stat}). Hier gilt sie aber (gleiche Form, Verhältnis 1,8 zu jeder Zeit): ein Fehlalarm. "
                               f"Bei Niveau 5 % verwirft der Test in dieser Welt bei {n_group} je Gruppe in {measured}.")
        return "warning", f"Der Test verwirft Proportionalität ({stat}). Richtig erkannt: in dieser Welt gelingt das bei {n_group} je Gruppe in {measured}."
    if viol == 0:
        return "success", (f"Der Test verwirft nicht ({stat}). In dieser Welt gilt Proportionalität; der Test verwirft hier bei {n_group} je Gruppe fälschlich in {measured}.")
    only = "nur " if cell["rate"] < 0.5 else ""
    return "warning", (f"Der Test verwirft nicht ({stat}). Das heißt nicht „proportional“: hier ist Proportionalität verletzt. Bei {n_group} je Gruppe erkennt der Test "
                       f"diese Verletzung {only}in {measured}; in allen übrigen Läufen verwirft er nicht, wie in diesem.")


def note_not_significant(cell: dict, n_group: int) -> str:
    """Dauerhafter Hinweis unter Experiment 3 mit der gemessenen Verwerfensrate der leichten Verletzung (Welt Index 1) bei n_group je Gruppe."""
    text = (
        f"**Nicht signifikant heißt nicht proportional.** Ein Test, der nicht verwirft, hat keine Proportionalität bewiesen: Er hat bei dieser Datenmenge nichts gefunden. "
        f"Bei {n_group} je Gruppe und leichter Verletzung (Form von B 1,2) verwirft er in {cell['k']} von {cell['runs']} Läufen ({de(100 * cell['rate'], 1)} %)"
    )
    return text + ("." if cell["k"] == cell["runs"] else "; in den übrigen Läufen bleibt die Verletzung unentdeckt.")
