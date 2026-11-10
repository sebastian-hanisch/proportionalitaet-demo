"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prp_scenario import Sample  # noqa: E402


@pytest.fixture
def hand():
    """Vier Container, Merkmal x = 1, 0, 1, 0, Ereigniszeiten 1 bis 4 (alle beobachtet). Handrechnung der Residuen bei β = 0: 1/2, −1/3, 1/2, 0 (Mittel der Risikomengen 1/2, 1/3, 1/2, 0)."""
    return {"time": np.array([1.0, 2.0, 3.0, 4.0]), "event": np.array([1, 1, 1, 1]), "x": np.array([1.0, 0.0, 1.0, 0.0])}


@pytest.fixture
def mini_sample():
    """Acht Beobachtungen, Gruppe 0 (A) und 1 (B); Zeiten 1 bis 8, die Ereignisse sind 1, 1, 1, 0, 1, 1, 1, 0 (Zeiten 4 und 8 zensiert)."""
    return Sample(
        time=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        event=np.array([True, True, True, False, True, True, True, False]),
        group=np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
    )
