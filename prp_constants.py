"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Schnellstart-Szenarien.

Rechenaufwand am Regler-Maximum (n = 300 je Gruppe, 600 Beobachtungen): ein Cox-Fit ist O(n log n) je Newton-Schritt (Summen über Risikomengen per Suffixsummen)
plus eine Schleife über die Ereigniszeiten für die Information; das Band in Experiment 2 macht BAND_RUNS Läufe mit je drei Fits, die Verwerfensrate in
Experiment 3 steht vorberechnet in data/messung_prp.json (tools/measure_prp.py), nicht live."""

# --- Welt (Weibull-Gruppen, siehe prp_scenario.py) -----------------------------------------------------------------------------------------
LAMBDA_A = 6.0           # Skala von Gruppe A
CENSOR_MAX = 20.0        # Zensierzeit gleichverteilt auf (0, CENSOR_MAX), unabhängig vom Ereignis
TIME_FLOOR = 1e-9        # alle Zeiten sind mindestens so groß (check_data verlangt Zeiten > 0)
MATCH_MEDIAN, MATCH_RATIO = 0, 1
RATIO_DAY, RATIO_VALUE = 5.0, 1.8    # Abgleich „ratio“: Hazard-Verhältnis RATIO_VALUE bei Tag RATIO_DAY
MATCH_LABELS = {MATCH_MEDIAN: "gleicher Median", MATCH_RATIO: "Hazard-Verhältnis 1,8 bei Tag 5"}

# --- Regler (Seitenleiste und Hauptbereich) --------------------------------------------------------------------------------------------------
N_MIN, N_MAX, DEFAULT_N, N_STEP = 50, 300, 150, 25          # Beobachtungen je Gruppe (Experimente 2 und 4)
SEED_MAX, DEFAULT_SEED = 999999, 35
K_MIN, K_MAX, DEFAULT_KA, DEFAULT_KB, K_STEP = 0.4, 3.0, 2.0, 0.6, 0.1   # Weibull-Formen der beiden Gruppen
CUT_MIN, CUT_MAX, DEFAULT_CUT, CUT_STEP = 2.0, 8.0, 4.0, 0.5            # Grenze zwischen früher und später Phase (Tage)
TAU_MIN, TAU_MAX, DEFAULT_TAU = 3, 20, 10                    # Experiment 4: mittlere Lebenszeit bis τ
BAND_RUNS = 50                                              # Läufe des Bandes in Experiment 2 (feste Seeds)
BAND_SEED0 = 70000                                          # Seeds des Bandes: BAND_SEED0 + 0 ... BAND_RUNS − 1
ALPHA = 0.05                                                # Niveau des Proportionalitätstests

# --- Experiment 3: vier feste Welten (Verletzung), n je Gruppe 100 oder 300 ------------------------------------------------------------------
# (Name, Form A, Form B, Abgleich); die ersten drei haben bei Tag 5 das Hazard-Verhältnis 1,8, die vierte gleichen Median (V9/V16 der Planung)
VIOLATIONS = (
    ("keine (gleiche Form 1,5)", 1.5, 1.5, MATCH_RATIO),
    ("leicht (Form von B 1,2)", 1.5, 1.2, MATCH_RATIO),
    ("mittel (Form von B 0,9)", 1.5, 0.9, MATCH_RATIO),
    ("Kreuzung (Formen 2 und 0,6)", 2.0, 0.6, MATCH_MEDIAN),
)
N3_OPTIONS = (100, 300)   # n je Gruppe in Experiment 3 (Index 0 oder 1 im Regler)

# --- Handbeispiel (Experiment 1): vier Container, Merkmal 1, 0, 1, 0, Ereigniszeiten 1 bis 4 ------------------------------------------------
HAND_TEXT = "1 1 1\n2 1 0\n3 1 1\n4 1 0"
MAX_ROWS = 60

# --- Glätter der Schoenfeld-Residuen: Gauß-Kern über den Rang der Ereigniszeit, Standardabweichung in Ereignissen ------------------------------
SMOOTH_FRACTION = 0.10
SMOOTH_MIN_SD = 2.0

COLOR_A = "#4c78a8"
COLOR_B = "#e4572e"
COLOR_LINE = "#2F6B65"
COLOR_GREY = "rgba(150,150,150,0.55)"

PRESETS = {
    "Kreuzung (Formen 2 und 0,6)": {"ka": 2.0, "kb": 0.6, "match": MATCH_MEDIAN, "n": 150, "cut": 4.0, "viol": 3, "n3": 0, "tau": DEFAULT_TAU, "seed": DEFAULT_SEED},
    "Proportional (Form 1,5, Verhältnis 1,8)": {"ka": 1.5, "kb": 1.5, "match": MATCH_RATIO, "n": 150, "cut": 4.0, "viol": 0, "n3": 0, "tau": DEFAULT_TAU, "seed": DEFAULT_SEED},
    "Leichte Verletzung (Form 1,2)": {"ka": 1.5, "kb": 1.2, "match": MATCH_RATIO, "n": 150, "cut": 4.0, "viol": 1, "n3": 0, "tau": DEFAULT_TAU, "seed": DEFAULT_SEED},
    "Mittlere Verletzung (Form 0,9)": {"ka": 1.5, "kb": 0.9, "match": MATCH_RATIO, "n": 150, "cut": 4.0, "viol": 2, "n3": 0, "tau": DEFAULT_TAU, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Kreuzung (Formen 2 und 0,6)": "Gruppe A mit Weibull-Form 2, Gruppe B mit Form 0,6, gleicher Median (rund 5 Tage): B hat anfangs die höhere Abholrate, später die niedrigere. Die Hazards kreuzen sich.",
    "Proportional (Form 1,5, Verhältnis 1,8)": "Beide Gruppen mit Form 1,5, B hat zu jeder Zeit das 1,8-fache Hazard. Die Annahme von Cox gilt: alle drei Schätzungen sollten übereinstimmen.",
    "Leichte Verletzung (Form 1,2)": "B hat Form 1,2 statt 1,5, bei Tag 5 weiter das Verhältnis 1,8: es fällt von etwa 2,4 (Tag 2) auf etwa 1,5 (Tag 10).",
    "Mittlere Verletzung (Form 0,9)": "B hat Form 0,9, bei Tag 5 weiter das Verhältnis 1,8: es fällt von etwa 3,1 (Tag 2) auf etwa 1,2 (Tag 10).",
}
