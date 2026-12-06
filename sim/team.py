"""Team-size rules (scalable teams, docs/SCALABLE_TEAMS_PLAN.md, D-021).

The default team of `sim.constants.DRONES` (3) drones is the original task and every rule here
reproduces it exactly. Larger and smaller teams are **nested**: drone i gets the same detector
draws, the same private report and, for links among drones 0-2, the same radio trace in every
team size, so results for different team sizes are paired by mission. Start positions are the
exception: they are re-spaced along the start line for each team size (`starts`). Quantities
of drones and links outside the original three come from separate random streams (keys in this
module), never from the streams of the original mission.
"""
from __future__ import annotations

import numpy as np

from sim.constants import ALTITUDE, DRONES, SIZE, STARTS

MIN_DRONES, MAX_DRONES = 1, 8
EXTRA_DETECTOR_STREAM = 703     # SeedSequence([seed, 703]): detector uniforms of drones 3+
EXTRA_REPORT_KEY = 1            # SeedSequence([seed, 702, 1]): private reports of drones 3+
_SPACING, _MARGIN = 9.0, 3.0


def check(n: int) -> int:
    """The team size as an int, refused outside [MIN_DRONES, MAX_DRONES]."""
    if int(n) != n or not MIN_DRONES <= n <= MAX_DRONES:
        raise ValueError(f"drones must be an integer in [{MIN_DRONES}, {MAX_DRONES}], got {n!r}")
    return int(n)


def starts(n: int = DRONES, size: int = SIZE) -> np.ndarray:
    """(n, 3) start positions: evenly spaced on y = 8 m, centred on x = size / 2.

    Spacing min(9, (size - 6) / (n - 1)) m keeps every start at least 3 m inside the area
    (EXP-012 map sizes: Gate S2 rules). n = 3 on the 42 m map returns `sim.constants.STARTS`.
    """
    n = check(n)
    if n == DRONES and size == SIZE:
        return STARTS.copy()
    span = size - 2 * _MARGIN
    spacing = _SPACING if n == 1 else min(_SPACING, span / (n - 1))
    x = size / 2 + spacing * (np.arange(n) - (n - 1) / 2)
    return np.column_stack([x, np.full(n, 8.0), np.full(n, ALTITUDE)])


def links(n: int = DRONES) -> list:
    """Directed links (src, dst) in the original order (source-major); 3 gives `constants.LINKS`."""
    n = check(n)
    return [(a, b) for a in range(n) for b in range(n) if a != b]
