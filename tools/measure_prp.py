"""Messung für README und Tests der Demo „Proportionalität prüfen“ (feste Seeds, eingefrorenes Ergebnis).

    _venvs/test/Scripts/python.exe -X utf8 tools/measure_prp.py [Läufe]     (Standard 200 Läufe; schreibt data/messung_prp.json)

Alle Zahlen kommen mit dem Code der Demo (SplitMix64 für den Zufall, prp_core für Cox, Schoenfeld und Score-Test). Die Vormessung der Planung
(ueberlebenszeit-planung/vormessung, out_uz_v9_bis_v11.txt und out_uz_v16_bis_v19.txt) nutzte numpy-Zufall; die Zahlen hier weichen zufallsbedingt ab.

Inhalt der Datei:
  v9              Kreuzung (Formen 2 und 0,6, gleicher Median), n = 150 je Gruppe, Phasengrenze 4: β̂ gesamt, früh, spät (Mittel, Standardfehler, Läufe ohne Schätzer)
  welten_phasen   dieselben drei β̂ in den vier Welten von Experiment 3 (n = 150), dazu das wahre Hazard-Verhältnis bei Tag 2, 5, 10
  v16             Verwerfensrate des Score-Tests (Niveau 5 %) je Welt und n je Gruppe (100, 300)
  glaettung       Glättung der skalierten Residuen bei Tag 2, 5, 10 gegen das wahre log Hazard-Verhältnis (n = 300 je Gruppe)
  gegenprobe      V9 und fünf Zellen von V16 mit dreimal so vielen Läufen und anderem Seed-Bereich (Stabilität der Zahlen)
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import prp_algorithm as A  # noqa: E402
import prp_constants as C  # noqa: E402
from prp_core import SurvivalError  # noqa: E402
from prp_evaluation import violation_world  # noqa: E402
from prp_scenario import simulate  # noqa: E402

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUT = ROOT / "data" / "messung_prp.json"
GRID_DAYS = (2.0, 5.0, 10.0)


def mean_se(values):
    a = np.array([v for v in values if not math.isnan(v)], dtype=float)
    return {"mean": float(a.mean()), "se": float(a.std(ddof=1) / math.sqrt(a.size)), "n_ok": int(a.size), "runs": len(values)}


def phases_cell(world, n, seed0, runs):
    vals = {p: [] for p in A.PHASES}
    for r in range(runs):
        res = A.phase_estimates(simulate(world, n, seed0 + r), C.DEFAULT_CUT)
        for p in A.PHASES:
            vals[p].append(res[p].beta)
    return {p: mean_se(vals[p]) for p in A.PHASES}


def main():
    t0 = time.perf_counter()
    out = {"meta": {"runs": RUNS, "stand": "2026-11-10", "zensierung": f"U(0, {C.CENSOR_MAX:g}), unabhängig vom Ereignis", "phasengrenze": C.DEFAULT_CUT,
                    "niveau": C.ALPHA, "zufall": "SplitMix64"}}
    # V9: Kreuzung
    cross = violation_world(3)
    out["v9"] = {"n": 150, "seed0": 20000, **phases_cell(cross, 150, 20000, RUNS)}
    # Phasen in allen vier Welten
    wp = {}
    for i, (name, ka, kb, match) in enumerate(C.VIOLATIONS):
        w = violation_world(i)
        wp[str(i)] = {"name": name, "n": 150, "seed0": 21000 + 1000 * i,
                      "hr": dict(zip(["tag2", "tag5", "tag10"], [float(w.hazard_ratio(d)) for d in GRID_DAYS])),
                      "lam_b": w.lam_b, **phases_cell(w, 150, 21000 + 1000 * i, RUNS)}
    out["welten_phasen"] = wp
    # V16: Verwerfensrate
    v16 = {}
    for n in C.N3_OPTIONS:
        v16[str(n)] = {}
        for i, (name, ka, kb, match) in enumerate(C.VIOLATIONS):
            w = violation_world(i)
            rejects = undefined = 0
            seed0 = 30000 + 1000 * i + (500000 if n == 300 else 0)
            for r in range(RUNS):
                try:
                    res = A.ph_rejects(simulate(w, n, seed0 + r))
                except SurvivalError:
                    res = None
                if res is None:
                    undefined += 1
                else:
                    rejects += int(res)
            v16[str(n)][str(i)] = {"name": name, "rejects": rejects, "undefined": undefined, "runs": RUNS, "seed0": seed0}
    out["v16"] = v16
    # Glättung gegen die Wahrheit
    sm = {}
    for i, (name, ka, kb, match) in enumerate(C.VIOLATIONS):
        w = violation_world(i)
        vals = {d: [] for d in GRID_DAYS}
        for r in range(RUNS):
            try:
                s = A.scaled_schoenfeld(simulate(w, 300, 90000 + 1000 * i + r))
            except SurvivalError:
                continue
            for d in GRID_DAYS:
                vals[d].append(float(np.interp(d, s["t"], s["smooth"])))
        sm[str(i)] = {"name": name, "n": 300, "seed0": 90000 + 1000 * i,
                      "tage": {f"tag{int(d)}": {"wahr": float(np.log(w.hazard_ratio(d))), **mean_se(vals[d])} for d in GRID_DAYS}}
    out["glaettung"] = sm
    # Gegenprobe auf Stabilität (DEMO-PLAYBOOK §11a Punkt 5): mehr Läufe, anderer Seed-Bereich
    gp_runs = 3 * RUNS
    gp = {"runs": gp_runs, "v9": {"seed0": 555000, **phases_cell(cross, 150, 555000, gp_runs)}, "v16": {}}
    for n, i in ((100, 0), (100, 1), (100, 2), (300, 0), (300, 1)):
        w = violation_world(i)
        seed0 = 666000 + 1000 * i + (500000 if n == 300 else 0)
        k = sum(bool(A.ph_rejects(simulate(w, n, seed0 + r))) for r in range(gp_runs))
        gp["v16"][f"{n}_{i}"] = {"name": C.VIOLATIONS[i][0], "n": n, "rejects": k, "runs": gp_runs, "seed0": seed0}
    out["gegenprobe"] = gp
    out["meta"]["sekunden"] = round(time.perf_counter() - t0, 1)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"geschrieben: {OUT} nach {out['meta']['sekunden']} s")
    for p in A.PHASES:
        v = out["v9"][p]
        print(f"V9 {p:6s}: {v['mean']:+.3f} ± {v['se']:.3f} (Läufe mit Schätzer {v['n_ok']} von {v['runs']})")
    for n, cells in v16.items():
        for i, c in cells.items():
            print(f"V16 n={n} {c['name']:30s}: verwirft {c['rejects']}/{c['runs']} (nicht berechenbar {c['undefined']})")
    for i, c in wp.items():
        print(f"Phasen {c['name']:30s}: " + "  ".join(f"{p} {c[p]['mean']:+.3f}±{c[p]['se']:.3f}" for p in A.PHASES) + f"  HR {c['hr']}")
    for p in A.PHASES:
        v = gp["v9"][p]
        print(f"Gegenprobe V9 {p:6s}: {v['mean']:+.3f} ± {v['se']:.3f} ({gp_runs} Läufe)")
    for key, c in gp["v16"].items():
        print(f"Gegenprobe V16 n={c['n']} {c['name']:30s}: verwirft {c['rejects']}/{c['runs']}")
    for i, c in sm.items():
        print(f"Glättung {c['name']:30s}: " + "  ".join(f"{k} wahr {v['wahr']:+.2f} gemessen {v['mean']:+.2f}±{v['se']:.2f}" for k, v in c["tage"].items()))


if __name__ == "__main__":
    main()
