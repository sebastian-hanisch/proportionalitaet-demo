"""Einheiten der Proportionalitätsprobe (DEMO-PLAYBOOK §1b): jede Funktion ist eine Regel mit expliziten Ein- und Ausgaben, ohne versteckten Zustand.

  * Residuen bei vorgegebenem β als Tabelle (Handbeispiel) und der Score als Kurve über β;
  * Cox-Schätzung je Zeitfenster (gesamt, früh, spät): früh = nach der Grenze zensiert, spät = nur wer die Grenze erlebt, mit Eintritt an der Grenze;
  * skalierte Schoenfeld-Residuen und ein Glätter über den Rang der Ereigniszeit;
  * Band der Phasenschätzungen über feste Seeds;
  * Verwerfen des Proportionalitätstests je Stichprobe, Wilson-Intervall;
  * Einlesen einer eigenen Tabelle (Experiment 1) mit verständlichen Fehlermeldungen.

Der Kern (Cox, Schoenfeld, Score-Test) steht in prp_core.py.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

import prp_constants as C
from prp_core import SurvivalError, check_data, cox_fit, ph_test, schoenfeld, schoenfeld_at, score_at
from prp_scenario import Sample, World, simulate

PHASES = ("gesamt", "früh", "spät")


# ------------------------------------------------------------------------------------------------ Residuen bei vorgegebenem β


def risk_set_table(time, event, x, beta: float) -> dict:
    """Je Ereigniszeit: d Ereignisse, Σx der Ereignisse, gewichtetes Mittel m des Merkmals in der Risikomenge bei β, Residuum r = Σx − d·m.
    Gibt Arrays t, d, sum_x, mean, r. Das Mittel wird aus Σx und r zurückgerechnet (m = (Σx − r)/d); die Residuen selbst kommen aus prp_core.schoenfeld_at."""
    t, e, _ = check_data(time, event)
    xs = np.asarray(x, dtype=float)
    sch = schoenfeld_at(t, e, xs, beta)
    ts, inv = np.unique(t[e], return_inverse=True)
    sum_x = np.bincount(inv, weights=xs[e], minlength=ts.size)
    mean = (sum_x - sch["r"]) / sch["d"]
    return {"t": sch["t"], "d": sch["d"], "sum_x": sum_x, "mean": mean, "r": sch["r"]}


def score_curve(time, event, x, betas) -> np.ndarray:
    """Score U(β) = Σ r(β) an den Stellen betas; die Nullstelle ist β̂."""
    return np.array([score_at(time, event, x, float(b)) for b in betas])


# ------------------------------------------------------------------------------------------------ Cox je Zeitfenster


@dataclass(frozen=True)
class PhaseResult:
    phase: str
    beta: float          # nan, wenn status != "ok"
    se: float
    n_events: int
    n_rows: int          # Beobachtungen, die im Fenster beginnen oder es erreichen
    status: str          # "ok", "keine_ereignisse", "eine_gruppe_leer", "nicht_konvergiert"
    message: str


def window_data(sample: Sample, lo: float, hi: float):
    """Zeitfenster (lo, hi]: nur Beobachtungen, die lo überleben (Zeit > lo), Eintritt lo (verzögerter Eintritt), Zeit bei hi gekappt,
    Ereignisse hinter hi gelten als zensiert. lo = 0 und hi = inf ergibt die ganze Stichprobe."""
    if not hi > lo >= 0:
        raise SurvivalError("Das Zeitfenster braucht 0 ≤ von < bis.")
    keep = sample.time > lo if lo > 0 else np.ones(sample.time.shape, dtype=bool)  # bei lo = 0 nichts verwerfen: Zeiten ≤ 0 meldet check_data, statt sie still zu übergehen
    t, e, g = sample.time[keep], sample.event[keep], sample.group[keep]
    t_w = np.minimum(t, hi)
    e_w = e & (t <= hi)
    return t_w, e_w, np.full(t_w.size, float(lo)), g


def cox_window(sample: Sample, lo: float, hi: float, phase: str = "") -> PhaseResult:
    """Cox-β̂ für Gruppe B gegen A im Zeitfenster (lo, hi]. Statt einer stillen Zahl kommt ein Status mit Meldung, wenn es keinen Schätzer gibt."""
    t, e, en, g = window_data(sample, lo, hi)
    n_events = int(e.sum())
    if n_events == 0:
        return PhaseResult(phase, math.nan, math.nan, 0, int(t.size), "keine_ereignisse", "In diesem Zeitfenster gibt es kein Ereignis.")
    if np.unique(g).size < 2:
        return PhaseResult(phase, math.nan, math.nan, n_events, int(t.size), "eine_gruppe_leer", "In diesem Zeitfenster ist eine der beiden Gruppen leer.")
    fit = cox_fit(t, e, g, en)
    if not fit["ok"]:
        return PhaseResult(phase, math.nan, math.nan, n_events, int(t.size), "nicht_konvergiert", fit["message"])
    return PhaseResult(phase, float(fit["beta"][0]), float(fit["se"][0]), n_events, int(t.size), "ok", "")


def phase_estimates(sample: Sample, cut: float) -> dict[str, PhaseResult]:
    """Die drei Schätzungen: gesamt (0, ∞), früh (0, cut], spät (cut, ∞)."""
    return {
        "gesamt": cox_window(sample, 0.0, math.inf, "gesamt"),
        "früh": cox_window(sample, 0.0, float(cut), "früh"),
        "spät": cox_window(sample, float(cut), math.inf, "spät"),
    }


def phase_band(world: World, n_per_group: int, cut: float, seeds) -> dict:
    """Phasenschätzungen über feste Seeds. Gibt je Phase: Array beta (nan, wo nicht schätzbar), n_ok, mean, se_mean (Standardfehler des Mittels), q10, q90."""
    betas = {p: [] for p in PHASES}
    for s in seeds:
        res = phase_estimates(simulate(world, n_per_group, int(s)), cut)
        for p in PHASES:
            betas[p].append(res[p].beta)
    out = {}
    for p in PHASES:
        arr = np.array(betas[p], dtype=float)
        ok = arr[~np.isnan(arr)]
        out[p] = {
            "beta": arr,
            "n_ok": int(ok.size),
            "mean": float(ok.mean()) if ok.size else math.nan,
            "se_mean": float(ok.std(ddof=1) / math.sqrt(ok.size)) if ok.size > 1 else math.nan,
            "q10": float(np.quantile(ok, 0.10)) if ok.size else math.nan,
            "q90": float(np.quantile(ok, 0.90)) if ok.size else math.nan,
        }
    return out


# ------------------------------------------------------------------------------------------------ Residuen über die Zeit


def smooth_by_rank(values, sd_events: float) -> np.ndarray:
    """Gauß-Kern-Glätter über den Rang: Wert i = gewichtetes Mittel aller Werte, Gewicht exp(−½((i − j)/sd)²), normiert (am Rand also zur Mitte gezogen)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return v
    if not sd_events > 0:
        raise ValueError("Die Standardabweichung des Kerns muss größer als 0 sein.")
    idx = np.arange(v.size, dtype=float)
    w = np.exp(-0.5 * ((idx[:, None] - idx[None, :]) / sd_events) ** 2)
    return (w @ v) / w.sum(axis=1)


def smoother_sd(n_event_times: int) -> float:
    return max(C.SMOOTH_MIN_SD, C.SMOOTH_FRACTION * n_event_times)


def scaled_schoenfeld(sample: Sample) -> dict:
    """Skalierte Schoenfeld-Residuen s_k = β̂ + D·(r_k/d_k)/I je Ereigniszeit samt Glättung (D = Zahl aller Ereignisse, I = Summe der Varianzen v = Information bei β̂,
    r_k/d_k = Residuum je Ereignis). Herleitung in erster Näherung: E[r_k] ≈ v_k·(β(t_k) − β̂), und v_k ist im Mittel I/D; daher liegen die Punkte um β(t_k).
    Gibt t, scaled, smooth, beta, se. Bei Proportionalität streuen die Punkte um β̂, bei Verletzung zeigt die Glättung einen Verlauf.
    Löst SurvivalError aus, wenn das Cox-Modell nicht konvergiert."""
    sch = schoenfeld(sample.time, sample.event, sample.group)
    beta = float(sch["fit"]["beta"][0])
    info = float(np.sum(sch["v"]))
    scaled = beta + float(np.sum(sch["d"])) * (sch["r"] / sch["d"]) / info
    return {"t": sch["t"], "scaled": scaled, "smooth": smooth_by_rank(scaled, smoother_sd(sch["t"].size)), "beta": beta, "se": float(sch["fit"]["se"][0])}


def ph_rejects(sample: Sample, alpha: float = C.ALPHA):
    """True, wenn der Score-Test Proportionalität verwirft (p < alpha); False, wenn nicht; None, wenn der Test nicht berechenbar ist."""
    r = ph_test(sample.time, sample.event, sample.group)
    if r["status"] != "ok":
        return None
    return bool(r["p"] < alpha)


def wilson_interval(k: int, n: int, z: float = 1.959964):
    """Wilson-Intervall für einen Anteil k/n."""
    if n <= 0:
        raise ValueError("n muss positiv sein.")
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


# ------------------------------------------------------------------------------------------------ Eigene Tabelle (Experiment 1)


def parse_table(text: str, max_rows: int = C.MAX_ROWS):
    """Zeilen „Zeit Ereignis Merkmal“ (getrennt durch Leerzeichen, Tabulator oder Semikolon; Dezimalpunkt oder -komma; Ereignis 1 oder 0).
    Leere Zeilen und Zeilen mit # am Anfang werden übersprungen. Gibt (time, event, x) als Arrays; SurvivalError mit Zeilennummer bei Fehlern."""
    times, events, xs = [], [], []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in re.split(r"[;\t ]+", line) if p]
        if len(parts) != 3:
            raise SurvivalError(f"Zeile {number}: erwartet werden drei Werte (Zeit, Ereignis 1 oder 0, Merkmal), gefunden {len(parts)}.")
        try:
            t, ev, x = (float(p.rstrip(",").replace(",", ".")) for p in parts)
        except ValueError:
            raise SurvivalError(f"Zeile {number}: „{line}“ enthält einen Wert, der keine Zahl ist.") from None
        if ev not in (0.0, 1.0):
            raise SurvivalError(f"Zeile {number}: das Ereignis muss 1 (beobachtet) oder 0 (zensiert) sein, nicht {parts[1]}.")
        times.append(t)
        events.append(int(ev))
        xs.append(x)
        if len(times) > max_rows:
            raise SurvivalError(f"Höchstens {max_rows} Zeilen.")
    if not times:
        raise SurvivalError("Die Tabelle ist leer: mindestens eine Zeile „Zeit Ereignis Merkmal“ nötig.")
    return np.array(times), np.array(events), np.array(xs)
