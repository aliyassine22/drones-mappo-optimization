"""Map size as a parameter (EXP-012, D-027; rules in docs/SCALABLE_TEAMS_PLAN.md, Gate S2).

`arena(42)` is the original map and every value equals the module constants of
`sim.constants` exactly, so default code paths are unchanged. Other sides scale only the
quantities tied to the area (grid, time limit, report box, radio loss slots, particles); the
physical quantities (cell, speed, footprint, detection, report noise, drift limit) do not change.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from sim.constants import CELL, GRID, HORIZON, LOSS, REPORT_HIGH, REPORT_LOW, SIZE

MIN_SIZE, MAX_SIZE = 30, 72
LOSS_FRACTION = LOSS / HORIZON          # 0.25 of the slots of each lossy link


def check_size(size) -> int:
    """The map side in metres, refused unless a multiple of the cell in [MIN_SIZE, MAX_SIZE]."""
    if int(size) != size or not MIN_SIZE <= size <= MAX_SIZE or int(size) % CELL:
        raise ValueError(f"size must be a multiple of {CELL} m in [{MIN_SIZE}, {MAX_SIZE}], "
                         f"got {size!r}")
    return int(size)


@dataclass(frozen=True)
class Arena:
    size: int

    @property
    def original(self) -> bool:
        return self.size == SIZE

    @property
    def scale(self) -> float:
        return self.size / SIZE

    @property
    def grid(self) -> int:
        return GRID if self.original else self.size // CELL

    @property
    def cells(self) -> int:
        return self.grid * self.grid

    @property
    def horizon(self) -> int:
        return HORIZON if self.original else int(round(HORIZON * self.scale))

    @property
    def report_low(self) -> np.ndarray:
        return REPORT_LOW.copy() if self.original else REPORT_LOW * self.scale

    @property
    def report_high(self) -> np.ndarray:
        return REPORT_HIGH.copy() if self.original else REPORT_HIGH * self.scale

    def loss_slots(self, length: int = 1) -> int:
        """Blocked slots per lossy link: scattered (length 1) or whole bursts of `length`."""
        if self.original:
            return LOSS if length == 1 else (LOSS // length) * length
        if length == 1:
            return int(round(LOSS_FRACTION * self.horizon))
        return max(1, int(round(LOSS_FRACTION * self.horizon / length))) * length

    def particles(self, base: int) -> int:
        """Particles per viewer: `base` on the original map, scaled with the area otherwise."""
        return int(base) if self.original else int(round(base * self.scale ** 2))

    @property
    def centers(self) -> np.ndarray:
        g = np.arange(self.grid) * CELL + CELL / 2
        x, y = np.meshgrid(g, g)
        return np.stack([x.ravel(), y.ravel()], -1)

    def cell_index(self, xy: np.ndarray) -> np.ndarray:
        """Flat cell index (x fastest) of each position, clipped to the grid."""
        cell = np.clip((np.asarray(xy) / CELL).astype(int), 0, self.grid - 1)
        return cell[..., 0] + self.grid * cell[..., 1]


@lru_cache(maxsize=None)
def arena(size: int = SIZE) -> Arena:
    return Arena(check_size(size))
