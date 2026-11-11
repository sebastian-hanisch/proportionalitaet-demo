"""Proportionalität prüfen - interaktive Konzept-Demo (Linie „Überlebenszeit“)
Sebastian Hanisch - Operations Research und Machine Learning

Aufbau nach DEMO-PLAYBOOK §2: fester Kopf, Schnellstart und allgemeine Einstellungen in der Seitenleiste, experimentbezogene Regler im Hauptbereich.
Lauffähig mit: streamlit run app.py
"""

import math

import numpy as np
import streamlit as st

import prp_algorithm as A
import prp_constants as C
import prp_evaluation as E
from prp_core import SurvivalError, ph_test, cox_fit
from prp_evaluation import Settings, de
from prp_layout import dunkles_design, kopf_css
from prp_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from prp_visualization import build_km, build_phase_band, build_rejection, build_residuals, build_score_curve

st.set_page_config(page_title="Proportionalität prüfen – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _analysis(ka, kb, match, n, cut, tau, seed):
    return E.analyse(Settings(ka=ka, kb=kb, match=match, n=n, cut=cut, tau=tau, seed=seed))


@st.cache_data(show_spinner=False)
def _band(ka, kb, match, n, cut):
    return E.band_of(Settings(ka=ka, kb=kb, match=match, n=n, cut=cut))


@st.cache_data(show_spinner=False)
def _residuals(viol, n3, seed):
    return E.analyse_residuals(Settings(viol=viol, n3=n3, seed=seed))


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in prp_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("📉 Proportionalität prüfen")
st.markdown(
    """
**Cox nimmt an, dass das Verhältnis der Abholraten zweier Containergruppen über die Zeit gleich bleibt.** Gilt das nicht, schätzt es einen Mittelwert, der
in beiden Phasen falsch sein kann. Bei der hier gezeigten Kreuzung (Weibull-Formen 2 und 0,6, gleicher Median) hat das Gesamt-β̂ sogar
ein anderes Vorzeichen als die Schätzung der frühen Phase. Die Probe: den Koeffizienten **je Zeitphase getrennt** schätzen oder die **Schoenfeld-Residuen** über die Zeit ansehen.

Weiter unten: vier Experimente (**🔬**), **🚧 Wo die Annahmen enden**, **⚠️ Annahmen, Grenzen und bekannte Probleme** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert die Proportionalitätsprobe", expanded=True):
    st.markdown(
        """
1. **Cox schätzt einen Koeffizienten β** für den Unterschied der Gruppen: das Hazard-Verhältnis zwischen B und A ist $e^{\\beta}$, für alle Zeiten gleich (Proportionalität).
2. **Probe a, je Phase schätzen:** dieselbe Rechnung nur für die frühen und nur für die späten Ereignisse. Stimmen die drei β̂ überein, spricht nichts gegen die Annahme; widersprechen sie sich, mittelt das Gesamt-β̂ zwei verschiedene Dinge.
3. **Probe b, Residuen über die Zeit:** zu jedem Ereignis gehört ein Schoenfeld-Residuum, das Merkmal des Falls minus das Mittel der Fälle, die gerade im Risiko sind. Bei Proportionalität sollten die Residuen keinen Trend über die Zeit haben; ein Score-Test fragt, ob ein Trend mehr ist als Zufall.
4. **Warum beides nötig ist:** die Phasen-Probe zeigt, *wie* sich der Koeffizient ändert, der Test sagt, *ob* die Daten dafür reichen. Der Test kann bei kleinen Stichproben eine Verletzung übersehen (Experiment 3).
        """
    )

st.info(
    "**Gemeinsame Annahmen aller Welten hier:** zwei Gruppen (A und B), Ereigniszeiten Weibull-verteilt, Zensierung gleichverteilt auf (0, 20) Tage und **unabhängig vom Ereignis**. "
    "Ob diese Zensierung unabhängig ist, prüft diese Demo nicht."
)

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Szenario ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Stichprobe (Experimente 2 und 4)**")
    n = st.slider("Beobachtungen je Gruppe", *bounds("n_slider"), key="n_slider", step=C.N_STEP, help="So viele Container hat jede der beiden Gruppen.")
    seed = st.number_input("Zufalls-Seed der Stichprobe", *bounds("seed_input"), key="seed_input", step=1, help="Bestimmt die gezeigte Stichprobe in den Experimenten 2 bis 4.")
    st.button("🎲 Neue Stichprobe ziehen", width="stretch", on_click=randomize_seed)

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Residuen von Hand")
st.markdown(
    "Zu jedem beobachteten Ereignis gehört ein **Schoenfeld-Residuum**: das Merkmal des Falls, bei dem das Ereignis eintritt, minus das Mittel des Merkmals über alle Fälle, "
    "die zu diesem Zeitpunkt noch im Risiko sind (bei β = 0 ein einfaches Mittel, sonst gewichtet mit $e^{\\beta x}$). Die Summe aller Residuen ist der **Score**; "
    "das Maximum der partiellen Likelihood β̂ ist genau die Stelle, an der er null wird."
)
hand_text = st.text_area(
    "Beobachtungen (eine Zeile je Fall: Zeit, Ereignis 1 oder 0, Merkmal)",
    value=C.HAND_TEXT,
    key="hand_text",
    height=130,
    help="Getrennt durch Leerzeichen, Tabulator oder Semikolon; Dezimalpunkt oder -komma; höchstens 60 Zeilen. Voreinstellung: vier Container mit Merkmal 1, 0, 1, 0, die nacheinander abgeholt werden.",
)
try:
    h_time, h_event, h_x = A.parse_table(hand_text)
    fit = cox_fit(h_time, h_event, h_x)
    table0 = A.risk_set_table(h_time, h_event, h_x, 0.0)
    if table0["t"].size == 0:
        st.warning("Kein beobachtetes Ereignis: ohne Ereignis gibt es keine Residuen und keinen Schätzer.")
    else:
        beta_hat = float(fit["beta"][0]) if fit["ok"] else math.nan
        table1 = A.risk_set_table(h_time, h_event, h_x, beta_hat) if fit["ok"] else None
        rows = []
        for i in range(table0["t"].size):
            row = {
                "Zeit": de(float(table0["t"][i]), 2),
                "Ereignisse": int(table0["d"][i]),
                "Σ Merkmal der Ereignisse": E.frac_or_decimal(float(table0["sum_x"][i])),
                "Mittel der Risikomenge (β = 0)": E.frac_or_decimal(float(table0["mean"][i])),
                "Residuum (β = 0)": E.frac_or_decimal(float(table0["r"][i])),
            }
            if table1 is not None:
                row["Mittel der Risikomenge (β̂)"] = de(float(table1["mean"][i]), 4)
                row["Residuum (β̂)"] = de(float(table1["r"][i]), 4)
            rows.append(row)
        st.dataframe(rows, hide_index=True, width="stretch")
        score0 = float(np.sum(table0["r"]))
        c1, c2, c3 = st.columns(3)
        c1.metric("Summe der Residuen bei β = 0 (Score)", E.frac_or_decimal(score0))
        if fit["ok"]:
            c2.metric("β̂ (Maximum der partiellen Likelihood)", de(beta_hat, 4), delta=f"Hazard-Verhältnis {de(math.exp(beta_hat), 3)}", delta_color="off")
            c3.metric("Summe der Residuen bei β̂", de(float(np.sum(table1["r"])), 4), delta="Nullstelle des Scores", delta_color="off")
            betas = np.linspace(beta_hat - 3.0, beta_hat + 3.0, 61)
        else:
            c2.metric("β̂", "–", delta="nicht schätzbar", delta_color="off")
            st.warning(f"β̂ ist nicht schätzbar: {fit['message']}")
            betas = np.linspace(-3.0, 3.0, 61)
        st.plotly_chart(build_score_curve(betas, A.score_curve(h_time, h_event, h_x, betas), beta_hat if fit["ok"] else None, score0), width="stretch", key="score_chart")
        if fit["ok"]:
            try:
                t0 = ph_test(h_time, h_event, h_x)
            except SurvivalError as exc:
                t0 = {"status": "nicht_berechenbar", "message": str(exc)}
            if t0["status"] == "ok":
                st.caption(
                    f"Probe auf Trend über die Zeit (Score-Test, Rang der Ereigniszeit): χ² = {de(t0['chi2'])}, p {E.de_p(t0['p'])}. "
                    f"Bei {int(table0['t'].size)} Ereigniszeitpunkten ist das nur eine Rechenübung; wie viel der Test bei größeren Stichproben findet, zeigt Experiment 3."
                )
            else:
                st.caption(
                    "Die Probe auf Trend ist hier nicht berechenbar: sie braucht mindestens zwei verschiedene Ereigniszeitpunkte und Residuen, die sich über die Zeit unterscheiden können "
                    "(sonst ist die Teststatistik 0/0)."
                )
except SurvivalError as exc:
    st.error(f"Die Eingabe ist nicht verwendbar: {exc}")

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Kreuzung – was Cox in beiden Phasen schätzt")
st.markdown(
    "Zwei Gruppen mit Weibull-Ereigniszeiten (Skala von A: 6 Tage). Die Skala von B ist so gewählt, dass **beide denselben Median** haben (Voreinstellung) oder dass das "
    "Hazard-Verhältnis bei Tag 5 genau 1,8 beträgt. Bei verschiedenen Formen ändert sich das Verhältnis mit der Zeit."
)
r1, r2, r3, r4 = st.columns([1, 1, 1.3, 1])
ka = r1.slider("Weibull-Form von A", *bounds("ka_slider"), key="ka_slider", step=C.K_STEP, help="Form k > 1: das Hazard steigt mit der Zeit; k < 1: es fällt; k = 1: konstant.")
kb = r2.slider("Weibull-Form von B", *bounds("kb_slider"), key="kb_slider", step=C.K_STEP, help="Form von Gruppe B. Gleiche Form wie A bei Abgleich auf das Verhältnis 1,8 ergibt Proportionalität.")
match = r3.radio("Skala von B", [C.MATCH_MEDIAN, C.MATCH_RATIO], key="match_radio", format_func=lambda v: C.MATCH_LABELS[v], help="Wie die Skala von B an A angeglichen wird.")
cut = r4.slider("Grenze früh/spät (Tage)", *bounds("cut_slider"), key="cut_slider", step=C.CUT_STEP, help="Die Grenze ist gewählt, nicht aus den Daten abgeleitet.")

sync_query_params({
    "ka_slider": float(ka), "kb_slider": float(kb), "match_radio": int(match), "n_slider": int(n), "cut_slider": float(cut), "viol_slider": int(st.session_state["viol_slider"]),
    "n3_radio": int(st.session_state["n3_radio"]), "tau_slider": int(st.session_state["tau_slider"]), "seed_input": int(seed),
})

analysis = _analysis(float(ka), float(kb), int(match), int(n), float(cut), int(st.session_state["tau_slider"]), int(seed))
hr2, hr5, hr10 = E.hazard_ratios(analysis.world)
st.caption(
    f"Wahres Hazard-Verhältnis B gegen A in dieser Welt: bei Tag 2 {de(hr2)}, bei Tag 5 {de(hr5)}, bei Tag 10 {de(hr10)}. "
    f"Skalen: A {de(analysis.world.lam_a)} Tage, B {de(analysis.world.lam_b)} Tage."
)
m1, m2, m3 = st.columns(3)
for col, name, label in ((m1, "gesamt", "Cox-β̂ gesamt"), (m2, "früh", f"Cox-β̂ früh (Zeit ≤ {de(cut, 1)})"), (m3, "spät", f"Cox-β̂ spät (Zeit > {de(cut, 1)})")):
    res = analysis.phases[name]
    if res.status == "ok":
        col.metric(label, de(res.beta), delta=f"± {de(1.96 * res.se)} (95 %), {res.n_events} Ereignisse", delta_color="off")
    else:
        col.metric(label, "–", delta="nicht schätzbar", delta_color="off")
with st.spinner(f"Band über {C.BAND_RUNS} Läufe mit festen Seeds …"):
    band = _band(float(ka), float(kb), int(match), int(n), float(cut))
g1, g2 = st.columns(2)
g1.plotly_chart(build_km(E.km_curves(analysis.sample), analysis.world, float(cut)), width="stretch", key="km_chart")
g2.plotly_chart(build_phase_band(analysis.phases, band), width="stretch", key="band_chart")
band_rows = []
for name in A.PHASES:
    b = band[name]
    band_rows.append({
        "Phase": name,
        "β̂ dieser Stichprobe": de(analysis.phases[name].beta),
        f"Mittel über {C.BAND_RUNS} Läufe (± Standardfehler)": f"{de(b['mean'])} ± {de(b['se_mean'], 3)}",
        "10 % bis 90 % der Läufe": f"{de(b['q10'])} bis {de(b['q90'])}",
        "Läufe ohne Schätzer": C.BAND_RUNS - b["n_ok"],
    })
st.dataframe(band_rows, hide_index=True, width="stretch")
kind, text = E.verdict_phases(analysis.phases)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Residuen über die Zeit und der Test")
st.markdown(
    "Vier feste Welten mit zunehmender Verletzung (A hat Skala 6 und in den ersten drei Welten Form 1,5, in der Kreuzung Form 2 gegen 0,6 bei B; bei den ersten drei Welten hat B bei Tag 5 das Hazard-Verhältnis 1,8, bei der Kreuzung haben beide denselben Median). "
    "Gezeigt wird eine Stichprobe mit den skalierten Schoenfeld-Residuen und dem Test; die **Verwerfensrate** des Tests je Welt ist vorab über feste Seeds gemessen (`tools/measure_prp.py`)."
)
v1, v2 = st.columns([3, 1])
viol = v1.select_slider("Verletzung der Proportionalität", options=list(range(len(C.VIOLATIONS))), key="viol_slider", format_func=lambda i: C.VIOLATIONS[i][0])
n3 = v2.radio("Beobachtungen je Gruppe", list(range(len(C.N3_OPTIONS))), key="n3_radio", format_func=lambda i: str(C.N3_OPTIONS[i]), horizontal=True)
try:
    res = _residuals(int(viol), int(n3), int(seed))
    cells = [E.rejection_cell(i, int(n3)) for i in range(len(C.VIOLATIONS))]
    h2, h5, h10 = E.hazard_ratios(res.world)
    st.caption(f"Wahres Hazard-Verhältnis B gegen A in dieser Welt: bei Tag 2 {de(h2)}, bei Tag 5 {de(h5)}, bei Tag 10 {de(h10)}.")
    if res.scaled is not None:
        e1, e2 = st.columns(2)
        e1.plotly_chart(build_residuals(res.scaled, res.world), width="stretch", key="resid_chart")
        e2.plotly_chart(build_rejection(cells, [v[0] for v in C.VIOLATIONS], int(viol), C.N3_OPTIONS[int(n3)]), width="stretch", key="reject_chart")
    else:
        st.warning(f"Die Residuen lassen sich nicht zeichnen: {res.error}")
        st.plotly_chart(build_rejection(cells, [v[0] for v in C.VIOLATIONS], int(viol), C.N3_OPTIONS[int(n3)]), width="stretch", key="reject_chart")
    kind, text = E.verdict_test(res.test, res.n_group, int(viol), cells[int(viol)])
    getattr(st, kind)(text)
    st.warning(E.note_not_significant(cells[1], res.n_group))
    st.caption(
        "Bei einer Gruppe als einzigem Merkmal liegen die Residuen in zwei Bändern (Ereignisse in B oben, in A unten); die Glättung mittelt beide. "
        "Die gestrichelte Linie ist die Wahrheit der Simulation, die man bei echten Daten nicht kennt."
    )
    st.caption(
        "Die Balken zeigen die Verwerfensrate des Tests (Niveau 5 %) in jeder der vier Welten bei der gewählten Gruppengröße, mit 95-%-Wilson-Intervall; "
        f"Zahl der Läufe je Zelle: {cells[0]['runs']}, Zensierung U(0, 20), Zufall SplitMix64."
    )
except SurvivalError as exc:
    st.error(f"Experiment 3 ist nicht verfügbar: {exc}")

st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Was tun, wenn die Annahme nicht gilt?")
st.markdown(
    "Ein Verhältnis für alle Zeiten ist dann die falsche Antwort auf die Frage „Wie unterscheiden sich die Gruppen?“. Zwei Auswege ohne Annahme gleicher Verhältnisse, "
    "hier für die Stichprobe aus Experiment 2: **die Phasen getrennt berichten** (mit der Grenze, wie sie gewählt wurde) oder **die mittlere Lebenszeit bis zu einem festen Tag τ** "
    "vergleichen, also die Fläche unter den Kaplan–Meier-Kurven."
)
tau = st.slider("τ: mittlere Lebenszeit bis Tag …", *bounds("tau_slider"), key="tau_slider", step=1, help="Wird hier fest gewählt; ein nach den Daten gewähltes τ ist nicht geprüft.")
analysis4 = _analysis(float(ka), float(kb), int(match), int(n), float(cut), int(tau), int(seed))
st.dataframe(E.report_rows(analysis4), hide_index=True, width="stretch")
st.caption(
    "Das Gesamt-β̂ steht in der ersten Zeile, damit man es neben den Phasen liest. Die mittlere Lebenszeit braucht keine Annahme über die Verhältnisse der Hazards, "
    "ist aber an das gewählte τ gebunden. Mehr dazu: `log-rank-demo` (Log-Rank-Test und Test der mittleren Lebenszeit), `cox-regression-demo` (die Annahme selbst) und "
    "`hazard-verhaeltnis-demo` (was das Hazard-Verhältnis auch ohne Kreuzung misst und was nicht). Schichten und zeitabhängige Merkmale als weiterer Ausweg sind hier nicht umgesetzt."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
try:
    meas = E.measurement()
    v9 = meas["v9"]
    c_leicht = E.rejection_cell(1, 0)
    grenzen = (
        "| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |\n"
        "|---|---|---|\n"
        f"| **Konstantes Hazard-Verhältnis** (Cox) | Bei der Kreuzung mit Formen 2 und 0,6 (n = 150 je Gruppe, {meas['meta']['runs']} Läufe): gesamt β̂ = {de(v9['gesamt']['mean'])}, früh {de(v9['früh']['mean'], 2, True)}, spät {de(v9['spät']['mean'])}. "
        "Das Gesamt-β̂ hat ein anderes Vorzeichen als die Schätzung der frühen Phase. | Experiment 4: Phasen getrennt berichten; `hazard-verhaeltnis-demo` |\n"
        f"| **Ein Test ohne Befund bedeutet Proportionalität** | Bei leichter Verletzung (Form von B 1,2) und 100 je Gruppe verwirft er in {de(100 * c_leicht['rate'], 1)} % der Läufe; nicht signifikant heißt nicht proportional. | größere Stichproben, die Phasen-Probe, die Residuen ansehen |\n"
        "| **Zensierung unabhängig vom Ereignis** | in dieser Demo vorausgesetzt und nicht geprüft; ist sie verletzt, gelten die Zahlen dieser Demo nicht. | `informatives-zensieren-demo` |\n"
        "| **Eine Grenze, zwei Gruppen, Weibull-Formen** | andere Verletzungen (stetiges Merkmal, mehrere Kreuzungen, andere Verteilungen) sind nicht gemessen. | in dieser Demo nicht umgesetzt |\n"
    )
    st.markdown(grenzen)
except SurvivalError as exc:
    st.error(f"Die Messdatei fehlt: {exc}")

st.markdown("---")

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        f"""
**Annahmen.** Zwei Gruppen, Weibull-Ereigniszeiten, Zensierung gleichverteilt auf (0, 20) Tage und unabhängig vom Ereignis; Gleichstände nach Breslow. Der Score-Test fragt nach einem Trend des Koeffizienten
über den **Rang** der Ereigniszeit, nicht über die Zeit selbst.

**Grenzen.** Die Verwerfensraten gelten für diese vier Welten (Formverletzungen der Weibull-Verteilung mit Hazard-Verhältnis 1,8 bei Tag 5, dazu die Kreuzung mit gleichem Median; Zensierung U(0, 20)) und für 100 oder 300 je Gruppe.
Die Grenze zwischen früher und später Phase ist gewählt, nicht gemessen; für eine andere Grenze ist nichts gemessen. Die Glättung der Residuen ist ein selbst gebauter Gauß-Kern-Glätter,
kein Standardverfahren aus einer Bibliothek; an den Rändern zieht sie zur Mitte (Randverzerrung). Der Test ist ein eigener Score-Test, keine Fremdimplementierung.
Die gezeigten Messwerte stammen von Zufallszahlen einer eigenen Quelle (SplitMix64); eine erste Messung mit einem anderen Zufallsgenerator (NumPy, 200 Läufe) gab zufallsbedingt etwas andere Zahlen; es gelten die Zahlen dieser Demo.

**Bekannte Probleme und Unsicherheiten.** Mit stetigem Merkmal ist die Probe nicht gemessen. Bei perfekter Trennung (alle Ereignisse einer Gruppe vor allen der anderen) gibt es keinen endlichen Schätzer;
die App meldet das, statt eine Zahl zu zeigen. Das Band in Experiment 2 besteht aus nur {C.BAND_RUNS} Läufen und ist entsprechend grob. Die Oberfläche ist mit dem Streamlit-Testwerkzeug geprüft und einmal im Browser geladen und angesehen,
nicht durchgeklickt; echte Mausklicks auf die Diagramme sind nicht getestet.
        """
    )

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind Beobachtungen $(t_i, \delta_i, x_i)$ mit Zeit $t_i > 0$, Ereignis $\delta_i \in \{0, 1\}$ (1: beobachtet, 0: zensiert) und Gruppenmerkmal $x_i \in \{0, 1\}$ (1: Gruppe B).
Gesucht ist der Koeffizient $\hat\beta$ des Cox-Modells und die Antwort auf die Frage, ob er über die Zeit konstant ist.

| Symbol | Bedeutung |
|---|---|
| $t_k$, $d_k$ | $k$-te Ereigniszeit und Zahl der Ereignisse zu dieser Zeit |
| $D_k$, $R_k$ | Fälle mit Ereignis zur Zeit $t_k$ bzw. Fälle im Risiko ($t_i \ge t_k$) |
| $\beta$, $\hat\beta$ | log Hazard-Verhältnis B gegen A, Schätzung |
| $m_k(\beta)$ | mit $e^{\beta x}$ gewichtetes Mittel des Merkmals in $R_k$ |
| $r_k$, $v_k$ | Schoenfeld-Residuum und seine Varianz zur Zeit $t_k$ |
| $U$, $I$ | Score und Information der partiellen Likelihood |
| $g_k$ | Rang der $k$-ten Ereigniszeit, $\bar g$ sein Mittel |
| $\theta$ | Trend des Koeffizienten über den Rang |

**Cox-Modell.** Das Hazard der Gruppe mit Merkmal $x$ ist ein festes Vielfaches des Basis-Hazards:

$$h(t \mid x) = h_0(t)\, e^{\beta x}$$

**Score und Residuen.** Das Residuum zur Zeit $t_k$ ist das Merkmal der Ereignisfälle minus $d_k$ mal das gewichtete Mittel der Risikomenge:

$$r_k(\beta) = \sum_{i \in D_k} x_i - d_k\, m_k(\beta), \qquad m_k(\beta) = \frac{\sum_{j \in R_k} x_j\, e^{\beta x_j}}{\sum_{j \in R_k} e^{\beta x_j}}$$

Der Score ist die Summe der Residuen, und $\hat\beta$ ist seine Nullstelle:

$$U(\beta) = \sum_k r_k(\beta), \qquad U(\hat\beta) = 0$$

**Varianz und Information.** Mit der gewichteten Varianz des Merkmals in der Risikomenge:

$$v_k(\beta) = d_k \left( \frac{\sum_{j \in R_k} x_j^2\, e^{\beta x_j}}{\sum_{j \in R_k} e^{\beta x_j}} - m_k(\beta)^2 \right), \qquad I(\beta) = \sum_k v_k(\beta)$$

**Zeitabhängiger Koeffizient und Score-Test.** Das erweiterte Modell lässt den Koeffizienten mit dem Rang der Ereigniszeit wandern:

$$\beta(t_k) = \beta + \theta\,(g_k - \bar g)$$

Getestet wird $\theta = 0$ mit dem Score-Test, wobei $\beta$ durch $\hat\beta$ ersetzt (profiliert) wird:

$$T = \frac{U_\theta^2}{I_{\theta\theta} - I_{\theta\beta}^2 / I_{\beta\beta}} \sim \chi^2_1, \qquad U_\theta = \sum_k (g_k - \bar g)\, r_k$$

mit $I_{\theta\theta} = \sum_k (g_k - \bar g)^2 v_k$, $I_{\theta\beta} = \sum_k (g_k - \bar g)\, v_k$ und $I_{\beta\beta} = \sum_k v_k$. Die Proportionalität wird bei $p < 0{,}05$ verworfen.

**Skaliertes Residuum (Anzeige).** In erster Näherung gilt $E[r_k] \approx v_k\,(\beta(t_k) - \hat\beta)$, und $v_k$ ist im Mittel $I/D$ mit $D = \sum_k d_k$ Ereignissen. Deshalb werden die Punkte so skaliert,
dass sie um $\beta(t_k)$ liegen:

$$s_k = \hat\beta + \frac{D}{I(\hat\beta)} \cdot \frac{r_k(\hat\beta)}{d_k}$$

**Phasen-Schätzung.** Frühe Phase: alle Zeiten bei der Grenze $c$ gekappt, Ereignisse hinter $c$ zählen als zensiert. Späte Phase: nur Fälle mit $t_i > c$, mit Eintritt in die Beobachtung bei $c$
(verzögerter Eintritt, die Risikomenge ist $\{i : c < t_i\ \text{und}\ t_i \ge t_k\}$). Beide Fenster werden mit derselben partiellen Likelihood geschätzt.

**Welten.** Weibull-Gruppen mit Hazard und Überleben

$$h(t) = \frac{k}{\lambda}\left(\frac{t}{\lambda}\right)^{k-1}, \qquad S(t) = e^{-(t/\lambda)^k}$$

Bei gleicher Form $k$ ist das Hazard-Verhältnis $(\lambda_A/\lambda_B)^k$ und damit konstant; bei verschiedenen Formen hängt es von $t$ ab.

**Literatur.** Für diese Demo wurden keine Originalquellen gelesen. Die Formeln sind unabhängig nachgerechnet (Orakel-Tests, siehe README, Abschnitt „Verifikation“); die Skalierung der Residuen ist als Näherung hergeleitet
und an den simulierten Welten gemessen (README, Abschnitt „Befunde“).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Überlebenszeit: zensierte Zeiten lesen](https://sebastianhanisch.net/konzepte-ueberlebenszeit.html)."
)
