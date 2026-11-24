# Proportionalität prüfen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-proportionalitaet-demo.streamlit.app/)**

Teil der Linie **Überlebenszeit** (zensierte Zeiten bis zum Ereignis) in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Der Vorgänger [`cox-regression-demo`](https://github.com/sebastian-hanisch/cox-regression-demo) baut Merkmale ein, ohne die Grundform der Abholrate festzulegen. Diese Demo prüft die eine Annahme, auf der das beruht:
**das Verhältnis der Abholraten zweier Gruppen bleibt über die Zeit gleich** (Proportionalität). Der Nachfolger [`hazard-verhaeltnis-demo`](https://github.com/sebastian-hanisch/hazard-verhaeltnis-demo)
fragt, was dieses Verhältnis auch ohne Kreuzung misst und was nicht; die mittlere Lebenszeit bis τ, die hier als Ausweg gezeigt wird, kommt aus [`log-rank-demo`](https://github.com/sebastian-hanisch/log-rank-demo).

Vehikel ist die Containerabholung: Ereignis ist die Abholung, zensiert heißt „bis zum Ende der Beobachtung noch nicht abgeholt“. Zwei Containergruppen A und B; die Zeiten sind Weibull-verteilt
(anders als in den ersten Demos der Linie, weil die Probe die Form der Verteilung verändern muss), die Zensierung ist auf (0, 20) Tage gleichverteilt und **unabhängig vom Ereignis**.

## Warum dieses Problem

Cox schätzt **einen** Koeffizienten für den Unterschied der Gruppen. Kreuzen sich die Abholraten, steht dort ein Mittelwert, der zu keiner Phase passt. In der Kreuzungswelt (Weibull-Formen 2 und 0,6, gleicher Median,
150 Beobachtungen je Gruppe, Zensierung U(0, 20), 200 Läufe) schätzt Cox für die ganze Zeit −0,331 ± 0,011, für die frühe Phase (Zeit ≤ 4) +0,513 ± 0,014 und für die späte Phase −1,637 ± 0,020
(positiv heißt: B hat die höhere Abholrate). Das Vorzeichen wechselt, und der Gesamtwert gehört zu keiner der beiden Phasen. Das gilt für **diese** Kreuzung (Formen 2 und 0,6), nicht allgemein.

**Kernfrage:** Wie erkennt man, dass das Verhältnis nicht konstant ist, und wie viel sagt ein Test, der nichts findet? **Nicht signifikant heißt nicht proportional:** bei leichter Verletzung und 100 je Gruppe verwirft
der Test in 70 von 200 (35,0 %) der Läufe (Experiment 3).

## Befunde und Korrekturen gegenüber der ersten Messung

Die erste Messung ist ein einfaches Skript, das vor dem Bau der Demo lief (NumPy-Zufall, 200 Läufe); die Demo selbst rechnet mit SplitMix64. Ihre Zahlen stehen als Vergleichswerte in den Spalten „erste Messung“ der Tabellen unten.

- **Eigene Zahlen statt der ersten Messung.** Die erste Messung nutzte NumPy-Zufall, die Demo SplitMix64; die Zahlen weichen zufallsbedingt ab (Tabellen unten, Spalte „erste Messung“). Der Kern der Demo reproduziert die erste Messung der Kreuzungswelt mit denselben
  NumPy-Zufallszahlen auf alle Stellen (−0,304 / +0,554 / −1,624; einmaliger Lauf, nicht im Repo); die Abweichung liegt also im Zufall, nicht im Verfahren. Die Gegenprobe mit 600 Läufen und anderen Seeds ergibt −0,319 ± 0,006,
  +0,534 ± 0,008 und −1,611 ± 0,011.
- **Verwerfensraten:** die Werte der ersten Messung (6,5 / 30,0 / 89,0 / 100 % bei 100 je Gruppe, 5,0 / 74,5 / 100 / 100 % bei 300) liegen innerhalb der Streuung von 200 Läufen von den hier gemessenen; die Reihenfolge und die Aussage
  „leichte Verletzung bei 100 je Gruppe in weniger als der Hälfte der Läufe“ bleiben (70 von 200 (35,0 %), Gegenprobe 192 von 600).
- **Residuen skaliert und geglättet.** Ursprünglich vorgesehen waren Schoenfeld-Residuen mit Glättung. Hier werden die Residuen skaliert (damit sie um β̂ bzw. β(t) liegen, siehe 📐) und mit einem ohne Fremdpaket gebauten Gauß-Kern-Glätter über den Rang der
  Ereigniszeit geglättet. Der Glätter ist an den simulierten Welten gemessen (Tabelle „Glättung“): innen nah an der Wahrheit, am rechten Rand zur Mitte hin verzerrt.
- **Ergänzt gegenüber der ersten Messung:** die Phasengrenze ist ein Regler (in der ersten Messung war sie fest gewählt, ohne Messung); Experiment 1 hat ein Eingabefeld statt eines festen Beispiels, damit die Randfälle (Zeit 0, nur ein Ereigniszeitpunkt, ein einziges Ereignis)
  in der App mit Meldung sichtbar sind.
- **Kern (Kopie des gemeinsamen Kerns `uz_core.py` der Überlebenszeit-Linie, Stand 2026-11-10):** neu sind nur `schoenfeld_at` und `score_at` (Residuen bei vorgegebenem β); enthalten ist die Korrektur, dass `cox_fit` bei einem einzigen Ereignis
  (verkappte perfekte Trennung, Standardfehler > 50 oder |β̂| > 20) `ok = False` meldet statt β̂ ≈ 16.
- **Randfälle:** Zeit 0 (Fehlermeldung, nicht stilles χ² = 0), nur ein Ereigniszeitpunkt (Probe „nicht berechenbar“), Phase ohne Ereignisse, späte Phase mit leerer Gruppe, perfekte Trennung: je ein Test
  (`tests/test_edge_cases.py`, `tests/test_core.py`, `tests/test_eckfaelle.py`), in der App jeweils Meldung statt Zahl.

## Modell

Zwei Gruppen mit Weibull-Ereigniszeiten (Hazard h(t) = (k/λ)(t/λ)^(k−1)); Gruppe A hat Skala 6 Tage. Die Skala von B ist entweder so gewählt, dass beide **denselben Median** haben, oder so, dass das Hazard-Verhältnis bei Tag 5 genau 1,8 beträgt.
Bei gleicher Form ist das Verhältnis dann konstant, bei verschiedenen Formen ändert es sich mit der Zeit. Zensierung U(0, 20) Tage, **unabhängig vom Ereignis**. Formeln, Symbole und Herleitungen stehen im Expander
„📐 Mathematische Formulierung“ der App.

## Methodik

1. **Residuen von Hand (Experiment 1):** Schoenfeld-Residuum = Merkmal der Ereignisfälle minus Mittel der Risikomenge. Summe der Residuen = Score; β̂ ist die Nullstelle. Handbeispiel mit vier Containern (Merkmal 1, 0, 1, 0, Ereigniszeiten 1 bis 4):
   Residuen bei β = 0: 1/2, −1/3, 1/2, 0 (Summe 2/3); β̂ = 0,9406, dort summieren sich die Residuen zu 0.
2. **Phasen-Probe (Experiment 2):** Cox-β̂ gesamt, früh (nach der Grenze bei 4 Tagen zensiert) und spät (nur wer die Grenze erlebt, Eintritt an der Grenze), je mit Standardfehler; dazu ein Band über 50 Läufe mit festen Seeds
   (nur das Band hängt nicht vom Zufalls-Seed der Stichprobe ab).
3. **Residuen über die Zeit und Test (Experiment 3):** skalierte Schoenfeld-Residuen mit Glättung und ein Score-Test auf einen Trend des Koeffizienten über den Rang der Ereigniszeit (Niveau 5 %). Vier feste Welten (keine, leichte, mittlere Verletzung,
   Kreuzung) und 100 oder 300 je Gruppe; die Verwerfensrate je Zelle ist vorab gemessen (`tools/measure_prp.py`, 200 Läufe je Zelle).
4. **Was tun (Experiment 4):** die Phasen getrennt berichten oder die mittlere Lebenszeit bis zu einem festen τ vergleichen (Fläche unter der Kaplan–Meier-Kurve mit Greenwood-Standardfehler).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: Messskript `tools/measure_prp.py`, eingefroren in `data/messung_prp.json`, 200 Läufe je Zelle mit festen Seeds, Zufall SplitMix64, Zensierung U(0, 20) unabhängig vom Ereignis, Phasengrenze 4 Tage.
Standardfehler einer Rate aus 200 Läufen: bis 3,5 Prozentpunkte.

**1. Kreuzung (Formen 2 und 0,6, gleicher Median, 150 je Gruppe):**

| Phase | Cox-β̂ für B gegen A (Mittel ± Standardfehler über 200 Läufe) | erste Messung (einfaches Skript, NumPy-Zufall) |
|---|---|---|
| gesamt | −0,331 ± 0,011 | −0,304 ± 0,010 |
| früh (Zeit ≤ 4) | +0,513 ± 0,014 | +0,554 ± 0,013 |
| spät (Zeit > 4, neu bei 0) | −1,637 ± 0,020 | −1,624 ± 0,019 |

Gegenprobe auf Stabilität (600 Läufe, anderer Seed-Bereich):

| Phase | 600 Läufe, andere Seeds |
|---|---|
| gesamt | −0,319 ± 0,006 |
| früh | +0,534 ± 0,008 |
| spät | −1,611 ± 0,011 |

**2. Die drei Schätzungen in den vier Welten** (150 je Gruppe; in Klammern das wahre Hazard-Verhältnis bei Tag 2 / 5 / 10, Formel): bei Proportionalität stimmen die drei Schätzungen mit dem wahren log Hazard-Verhältnis ln 1,8 = 0,588 überein
(alle drei innerhalb von drei Standardfehlern); in den drei verletzten Welten gilt früh > gesamt > spät, und der Abstand zwischen früh und spät wächst mit der Verletzung.

| Welt (Hazard-Verhältnis Tag 2 / 5 / 10) | gesamt | früh | spät |
|---|---|---|---|
| keine (gleiche Form 1,5) (1,80 / 1,80 / 1,80) | +0,593 ± 0,010 | +0,585 ± 0,013 | +0,612 ± 0,015 |
| leicht (Form von B 1,2) (2,37 / 1,80 / 1,46) | +0,802 ± 0,010 | +0,938 ± 0,012 | +0,529 ± 0,019 |
| mittel (Form von B 0,9) (3,12 / 1,80 / 1,19) | +1,168 ± 0,012 | +1,394 ± 0,012 | +0,531 ± 0,025 |
| Kreuzung (Formen 2 und 0,6) (1,08 / 0,30 / 0,11) | −0,343 ± 0,010 | +0,517 ± 0,014 | −1,653 ± 0,017 |

**3. Verwerfensrate des Proportionalitätstests** (Score-Test auf Gruppe × Rang der Ereigniszeit, Niveau 5 %; A Skala 6 und Form 1,5, B Hazard-Verhältnis 1,8 bei Tag 5, Ausnahme: Kreuzung mit gleichem Median und A mit Form 2):

| Welt | je Gruppe 100 | erste Messung | je Gruppe 300 | erste Messung |
|---|---|---|---|---|
| keine (gleiche Form 1,5) | 9 von 200 (4,5 %) | 6,5 % | 12 von 200 (6,0 %) | 5,0 % |
| leicht (Form von B 1,2) | 70 von 200 (35,0 %) | 30,0 % | 159 von 200 (79,5 %) | 74,5 % |
| mittel (Form von B 0,9) | 179 von 200 (89,5 %) | 89,0 % | 200 von 200 (100,0 %) | 100 % |
| Kreuzung (Formen 2 und 0,6) | 200 von 200 (100,0 %) | 100 % | 200 von 200 (100,0 %) | 100 % |

Unter Proportionalität verwirft der Test in 9 von 200 (4,5 %) und 12 von 200 (6,0 %) Läufen; die Wilson-Intervalle beider Zellen enthalten 5 %, mit 200 Läufen ist eine Abweichung vom Niveau nicht erkennbar (Gegenprobe: 29 von 600 bzw. 19 von 600; diese Welt: Form 1,5, Verhältnis 1,8, Zensierung U(0, 20)); leichte Verletzung wird bei 100 je Gruppe in weniger als der Hälfte der Läufe erkannt, bei 300 je Gruppe in mehr als der Hälfte; mittlere Verletzung und
Kreuzung bei 300 je Gruppe in allen 200 Läufen. **Nicht signifikant heißt nicht proportional.** Gegenprobe (600 Läufe, andere Seeds) für fünf Zellen:

| Zelle | Messung (200 Läufe) | Gegenprobe (600 Läufe, andere Seeds) |
|---|---|---|
| je Gruppe 100, keine (gleiche Form 1,5) | 9 von 200 | 29 von 600 |
| je Gruppe 100, leicht (Form von B 1,2) | 70 von 200 | 192 von 600 |
| je Gruppe 100, mittel (Form von B 0,9) | 179 von 200 | 533 von 600 |
| je Gruppe 300, keine (gleiche Form 1,5) | 12 von 200 | 19 von 600 |
| je Gruppe 300, leicht (Form von B 1,2) | 159 von 200 | 449 von 600 |

**4. Glättung der skalierten Residuen gegen die Wahrheit** (n = 300 je Gruppe; wahr = log Hazard-Verhältnis zur Zeit t, Glättung = Mittel über 200 Läufe an dieser Zeit):

| Welt | Tag 2 wahr / Glättung | Tag 5 wahr / Glättung | Tag 10 wahr / Glättung |
|---|---|---|---|
| keine (gleiche Form 1,5) | 0,59 / 0,58 | 0,59 / 0,58 | 0,59 / 0,56 |
| leicht (Form von B 1,2) | 0,86 / 0,86 | 0,59 / 0,60 | 0,38 / 0,56 |
| mittel (Form von B 0,9) | 1,14 / 1,14 | 0,59 / 0,65 | 0,17 / 0,59 |
| Kreuzung (Formen 2 und 0,6) | 0,08 / 0,23 | −1,21 / −1,18 | −2,18 / −1,79 |

Innen (Tag 2 und 5) liegt die Glättung höchstens 0,16 neben der Wahrheit; bei Tag 10 liegt sie in den drei verletzten Welten über der Wahrheit (zur Mitte hin verzerrt), in der Welt ohne Verletzung stimmt sie.

**Zahl → Test.** `tests/test_claims.py` rechnet die Kreuzungswelt (Befund 1) und eine Verwerfenszelle exakt neu (die Datei gehört zum Stand des Codes), prüft jede Aussage dieses Abschnitts (Vorzeichen, Reihenfolge, Niveau, Wachstum mit Verletzung und n, Gegenprobe innerhalb von drei Standardfehlern, Glättung)
und dass jede Zahl dieser Tabellen in der README steht. Die übrigen Zellen rechnet nur das Messskript nach (Laufzeit rund drei Minuten): **Messung dieser README, nicht im Test.** Die Zahlen der Spalten „erste Messung“ sind Vergleichswerte aus dem einfachen Skript (NumPy-Zufall, 200 Läufe), hier nicht neu gerechnet.

## Ehrliche Grenzen

- **Nur Formverletzungen, zwei Gruppen:** die Verwerfensraten gelten für Weibull-Formverletzungen mit Hazard-Verhältnis 1,8 bei Tag 5 (bzw. gleichem Median bei der Kreuzung), Zensierung U(0, 20) und 100 oder 300 je Gruppe. Mit stetigem Merkmal ist nichts gemessen.
- **Das Vorzeichen des Gesamtwerts** wechselt bei dieser Kreuzung (Formen 2 und 0,6); in den Welten mit leichter und mittlerer Verletzung bleiben alle drei Schätzungen positiv.
- **Phasengrenze gewählt:** die Grenze (Voreinstellung 4 Tage) ist nicht aus den Daten abgeleitet; die Messung gilt für 4 Tage, der Regler zeigt nur eine Stichprobe und ein Band über 50 Läufe, keine Messung.
- **Der Test** ist ein eigener Score-Test mit dem Rang der Ereigniszeit als Zeitfunktion, keine Fremdimplementierung; andere Zeitfunktionen (Zeit selbst, Logarithmus der Zeit) sind nicht gemessen. Der Kern ist gegen einen unabhängigen Rechenweg im Test geprüft,
  nicht gegen ein Fremdpaket (`lifelines`, `statsmodels` sind nicht im Test-Umfeld).
- **Glättung:** ohne Fremdpaket gebauter Gauß-Kern-Glätter, am rechten Rand zur Mitte hin verzerrt (Tabelle „Glättung“); die Residuen liegen bei einer Gruppe als Merkmal in zwei Bändern.
- **Ursachen sind Deutungen:** dass die Phasen-Schätzungen in der Kreuzung auseinanderliegen, ist gemessen; warum (Mittelung eines Verhältnisses, das seine Richtung ändert) ist die Erklärung, nicht eine eigene Messung.
- **Experiment 4:** τ wird fest gewählt; ein nach den Daten gewähltes τ ist nicht geprüft. Die mittlere Lebenszeit braucht keine Annahme über die Verhältnisse, beantwortet aber eine andere Frage.
- **Quellen:** für diese Demo wurden keine Originalquellen gelesen; die Formeln sind unabhängig nachgerechnet (Orakel-Tests), die Skalierung der Residuen ist als Näherung hergeleitet und gemessen.
- **Unabhängigkeit der Zensierung** ist vorausgesetzt und wird hier nicht geprüft.
- **Browser:** die App wurde einmal im Browser geladen und angesehen (Seite und alle fünf Diagramme, keine Konsolenfehler), nicht durchgeklickt; echte Mausklicks auf die Diagramme sind nicht getestet.

## Verifikation

- **Kern:** Handbeispiel (Residuen 1/2, −1/3, 1/2, 0; β̂ = 0,9406), Eingabeprüfung, Trennung, Singularität, Eintritt = verschobene Stichprobe (`tests/test_core.py`, `tests/test_algorithm.py`).
- **Orakel** (`tests/test_oracle_proportionalitaet.py`, reines Python ohne Kernfunktionen): Residuen gegen Risikomengen-Schleife (β = 0; 0,7; −1,3; mit Gleichständen), β̂ und Standardfehler gegen Bisektion auf dem Score, Phasenschätzung gegen Cox auf der
  abgeschnittenen und der verschobenen Stichprobe, Score-Test gegen Differenzenquotienten der Log-Likelihood mit zeitabhängigem Koeffizienten, Invarianz gegen Zeitskala, Zeilenreihenfolge und Vertauschen der Gruppen.
- **Eigenschaften und Welten:** Hazard-Formeln, Abgleich der Skala von B, Simulation gegen Median und Ereignisanteil im Band (`tests/test_scenario.py`).
- **Randfälle und Eckfall-Matrix:** Zeit 0, ein Ereigniszeitpunkt, ein einziges Ereignis, Phase ohne Ereignisse, leere Gruppe, Trennung; jeder Regler einzeln und alle zusammen am Minimum und Maximum (`tests/test_edge_cases.py`, `tests/test_eckfaelle.py`).
- **Verdikte** als reine Funktionen an handgesetzten Werten (Schwellen und jede Zahl im Text, `tests/test_verdicts.py`); **Schnellstart-Szenarien** vollständig und passend zu den Welten (`tests/test_presets.py`); **Oberfläche:** AppTest-Rauchtest, Layout,
  Footer, Laufzeit-Importe.
- **Zahlen der README:** `tests/test_claims.py` (siehe „Zahl → Test“).

**140 Tests** in 13 Dateien (`pytest --collect-only -q tests`):

| Datei | Tests |
|---|---|
| `tests/test_algorithm.py` | 14 |
| `tests/test_app.py` | 3 |
| `tests/test_claims.py` | 18 |
| `tests/test_core.py` | 13 |
| `tests/test_eckfaelle.py` | 27 |
| `tests/test_edge_cases.py` | 10 |
| `tests/test_footer.py` | 2 |
| `tests/test_layout.py` | 18 |
| `tests/test_oracle_proportionalitaet.py` | 8 |
| `tests/test_presets.py` | 6 |
| `tests/test_runtime_imports.py` | 1 |
| `tests/test_scenario.py` | 8 |
| `tests/test_verdicts.py` | 12 |

Laufzeit der Suite: rund eine Minute (eine Messung auf dem Entwicklungsrechner: 37 Sekunden; sie hängt von der Rechnerlast ab), davon der größte Teil AppTest (Oberfläche); nicht je Teil gemessen. Die CI läuft mit Python 3.12.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Kopf, Schnellstart, vier Experimente, Grenzen, Formeln |
| `prp_core.py` | Kern, Kopie des gemeinsamen Kerns `uz_core.py` der Überlebenszeit-Linie (Stand 2026-11-10; SplitMix64, Eingabeprüfung, Kaplan–Meier, Cox, Schoenfeld, Score-Test) plus `schoenfeld_at`, `score_at` |
| `prp_algorithm.py` | Einheiten: Residuen-Tabelle, Phasenschätzung, Band, skalierte Residuen, Glätter, Wilson-Intervall, Tabelle einlesen |
| `prp_scenario.py` | Welten (Weibull-Gruppen, Abgleich der Skala), Simulation |
| `prp_evaluation.py` | Einstellungen, Analysen, Verdikte, Zugriff auf die Messdatei |
| `prp_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Schnellstart-Szenarien |
| `prp_presets.py` | Permalink (Begrenzen), Schnellstart (Seitenleiste, aktives Szenario hervorgehoben), Zufalls-Seed-Button |
| `prp_layout.py` | Fester Kopf (Stylesheet) |
| `prp_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `data/messung_prp.json` | eingefrorene Messung (200 Läufe je Zelle) |
| `tools/measure_prp.py` | Messskript (feste Seeds, rund drei Minuten) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `tests/` | siehe „Verifikation“ |

## Bewusst nicht umgesetzt

- **PDF-Export:** die Demo hat keinen; die Ergebnisse stehen in der App und in der Messdatei.
- **Schichten und zeitabhängige Merkmale** als weiterer Ausweg, ein stetiges Merkmal, mehr als zwei Gruppen, andere Verteilungen als Weibull, abhängige Zensierung.
- **Andere Tests auf Proportionalität** und andere Zeitfunktionen im Test.
- **Fremdpaket-Vergleich** (`lifelines`, `statsmodels`).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
python tools/measure_prp.py       # erzeugt data/messung_prp.json neu (rund drei Minuten)
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Überlebenszeit: zensierte Zeiten lesen](https://sebastianhanisch.net/konzepte-ueberlebenszeit.html).
