"""Plotly-Abbildungen (alle Achsen gesperrt: fixedrange, damit Touch-Scrollen auf der Seite nicht am Diagramm hängen bleibt)."""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go

import prp_algorithm as A
import prp_constants as C

_LAYOUT = dict(margin=dict(l=55, r=15, t=35, b=50), legend=dict(orientation="h", y=-0.22), height=360)


def _fixed(fig, xtitle: str, ytitle: str, xrange=None, yrange=None):
    fig.update_xaxes(title=xtitle, fixedrange=True, range=xrange)
    fig.update_yaxes(title=ytitle, fixedrange=True, range=yrange)
    fig.update_layout(**_LAYOUT)
    return fig


def build_score_curve(betas, scores, beta_hat: float | None, score_zero: float):
    """Experiment 1: Score U(β) = Summe der Residuen; Nullstelle bei β̂, Wert bei β = 0 markiert."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=betas, y=scores, mode="lines", name="Summe der Residuen U(β)", line=dict(color=C.COLOR_A, width=2.5)))
    fig.add_hline(y=0, line=dict(color="rgba(120,120,120,0.8)", dash="dot", width=1))
    fig.add_trace(go.Scatter(x=[0.0], y=[score_zero], mode="markers+text", text=["β = 0"], textposition="top right", name="Start bei β = 0",
                             marker=dict(size=10, color=C.COLOR_GREY.replace("0.55", "1"))))
    if beta_hat is not None and not math.isnan(beta_hat):
        fig.add_trace(go.Scatter(x=[beta_hat], y=[0.0], mode="markers+text", text=["β̂"], textposition="bottom right", name="Nullstelle β̂",
                                 marker=dict(size=11, color=C.COLOR_B, symbol="diamond")))
    return _fixed(fig, "β", "Summe der Schoenfeld-Residuen")


def build_km(curves: dict, world, cut: float, tmax: float = 20.0):
    """Experiment 2: Kaplan–Meier-Kurven beider Gruppen (Treppen) und die wahren Überlebenskurven der Welt (dünn), Phasengrenze als senkrechte Linie."""
    fig = go.Figure()
    grid = np.linspace(0.0, tmax, 201)
    for g, color, name in ((0, C.COLOR_A, "A"), (1, C.COLOR_B, "B")):
        t, s = curves[g]
        t = np.append(t, tmax)
        s = np.append(s, s[-1])
        fig.add_trace(go.Scatter(x=np.round(t, 4), y=np.round(s, 5), mode="lines", line=dict(color=color, width=2.5, shape="hv"), name=f"Gruppe {name} (Kaplan–Meier)"))
        fig.add_trace(go.Scatter(x=grid, y=np.round(world.survival(grid, g), 5), mode="lines", line=dict(color=color, width=1, dash="dot"), name=f"Gruppe {name} (Wahrheit)"))
    fig.add_vline(x=cut, line=dict(color="rgba(120,120,120,0.9)", dash="dash", width=1), annotation_text="Phasengrenze", annotation_position="top")
    return _fixed(fig, "Zeit (Tage)", "Anteil ohne Ereignis", xrange=[0, tmax], yrange=[0, 1.02])


def build_phase_band(phases: dict, band: dict):
    """Experiment 2: je Phase das β̂ dieser Stichprobe (Punkt, Fehlerbalken ±1,96·SE) und das Band über die festen Seeds (10 % bis 90 %, Mittel als Raute)."""
    fig = go.Figure()
    names = list(A.PHASES)
    for i, p in enumerate(names):
        b = band[p]
        if b["n_ok"]:
            fig.add_trace(go.Scatter(x=[p, p], y=[b["q10"], b["q90"]], mode="lines", line=dict(color=C.COLOR_GREY, width=14), showlegend=(i == 0),
                                     name=f"Band: 10 % bis 90 % der {C.BAND_RUNS} Läufe", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[p], y=[b["mean"]], mode="markers", marker=dict(symbol="diamond", size=10, color="rgba(60,60,60,1)"), showlegend=(i == 0),
                                     name="Mittel der Läufe"))
        r = phases[p]
        if r.status == "ok":
            fig.add_trace(go.Scatter(x=[p], y=[r.beta], mode="markers", marker=dict(size=11, color=C.COLOR_B), showlegend=(i == 0), name="diese Stichprobe (±1,96·SE)",
                                     error_y=dict(type="constant", value=1.96 * r.se, color=C.COLOR_B, thickness=2)))
    fig.add_hline(y=0, line=dict(color="rgba(120,120,120,0.8)", dash="dot", width=1))
    fig.update_xaxes(categoryorder="array", categoryarray=names)
    return _fixed(fig, "Phase", "Cox-β̂ (B gegen A, log Hazard-Verhältnis)")


def build_residuals(res: dict, world, tmax: float = 20.0):
    """Experiment 3: skalierte Schoenfeld-Residuen über die Zeit, Glättung, β̂ (waagerecht) und das wahre log Hazard-Verhältnis der Welt (gestrichelt)."""
    fig = go.Figure()
    t = res["t"]
    fig.add_trace(go.Scatter(x=np.round(t, 4), y=np.round(res["scaled"], 4), mode="markers", marker=dict(size=5, color="rgba(100,100,100,0.45)"), name="skalierte Residuen"))
    fig.add_trace(go.Scatter(x=np.round(t, 4), y=np.round(res["smooth"], 4), mode="lines", line=dict(color=C.COLOR_B, width=3), name="Glättung (Gauß-Kern über den Rang)"))
    fig.add_hline(y=res["beta"], line=dict(color=C.COLOR_A, width=2), annotation_text="β̂ (ein Wert für alle Zeiten)", annotation_position="bottom right")
    grid = np.linspace(max(float(t.min()), 0.05), min(float(t.max()), tmax), 120)
    fig.add_trace(go.Scatter(x=grid, y=np.round(np.log(world.hazard_ratio(grid)), 4), mode="lines", line=dict(color="rgba(40,40,40,0.9)", width=1.5, dash="dash"),
                             name="Wahrheit: log Hazard-Verhältnis(t)"))
    lo, hi = float(np.quantile(res["scaled"], 0.02)), float(np.quantile(res["scaled"], 0.98))
    return _fixed(fig, "Ereigniszeit (Tage)", "skaliertes Schoenfeld-Residuum", xrange=[0, min(float(t.max()), tmax) * 1.02], yrange=[min(lo, -0.5) - 0.3, max(hi, 0.5) + 0.3])


def build_rejection(cells: list[dict], names: list[str], selected: int, n_group: int):
    """Experiment 3: vorab gemessene Verwerfensrate je Welt (Balken, Wilson-Intervall 95 %), die gewählte Welt farbig; gestrichelt das Niveau 5 %."""
    fig = go.Figure()
    colors = [C.COLOR_B if i == selected else C.COLOR_GREY for i in range(len(cells))]
    fig.add_trace(go.Bar(x=names, y=[100 * c["rate"] for c in cells], marker_color=colors, name="Verwerfensrate",
                         error_y=dict(type="data", symmetric=False, array=[100 * (c["hi"] - c["rate"]) for c in cells], arrayminus=[100 * (c["rate"] - c["lo"]) for c in cells])))
    fig.add_hline(y=100 * C.ALPHA, line=dict(color="rgba(40,40,40,0.9)", dash="dash", width=1), annotation_text="Niveau 5 %", annotation_position="top left")
    fig.update_layout(showlegend=False)
    return _fixed(fig, f"Welt (je Gruppe {n_group})", "Test verwirft in … % der Läufe", yrange=[0, 105])
