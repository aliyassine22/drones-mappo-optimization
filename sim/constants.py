"""Mission constants (audit section 1.1; values unchanged from the old repository)."""
import numpy as np

# Bump whenever physics, radio or scenario behaviour changes (guide rule 8).
ENV_VERSION = "1.0"

DRONES = 3
HORIZON = 100
SIZE = 42
CELL = 3
GRID = SIZE // CELL
ALTITUDE = 4.0
RADIUS = 3.4
SPEED = 3.4
LOSS = 25
COST = 0.001
DETECTION_PROBABILITY = 0.75
SCAN = 8
RING = 8

STARTS = np.array([[12.0, 8.0, ALTITUDE], [21.0, 8.0, ALTITUDE], [30.0, 8.0, ALTITUDE]])

_angles = np.arange(8) * np.pi / 4
# Eight compass unit vectors followed by the zero command of the scan action.
DIRECTIONS = np.vstack([np.stack([np.cos(_angles), np.sin(_angles)], -1), [0.0, 0.0]])

_x, _y = np.meshgrid(np.arange(GRID) * CELL + CELL / 2, np.arange(GRID) * CELL + CELL / 2)
# Cell centres, x fastest: index = column + GRID * row.
CENTERS = np.stack([_x.ravel(), _y.ravel()], -1)

# Directed radio links, in the order used by the loss traces.
LINKS = [(a, b) for a in range(DRONES) for b in range(DRONES) if a != b]

REPORT_SIGMA = 6.8


# Box of the public report draw (scenario.make_scenario): report ~ U(REPORT_LOW, REPORT_HIGH).
REPORT_LOW = np.array([11.0, 14.0])
REPORT_HIGH = np.array([31.0, 30.0])


class Difficulty:
    """Task variant: scan radius and report noise. `standard` is the original task.

    `private` (EXP-007): no public report; each drone gets its own noisy report, shareable only
    over the radio. Everything else is the standard task.
    """

    def __init__(self, name: str, radius: float, report_sigma: float,
                 private: bool = False) -> None:
        self.name, self.radius, self.report_sigma = name, radius, report_sigma
        self.private = private


DIFFICULTIES = {"standard": Difficulty("standard", RADIUS, REPORT_SIGMA),
                "hard": Difficulty("hard", 2.4, 9.0),
                "private": Difficulty("private", RADIUS, REPORT_SIGMA, private=True)}

RADIOS = ("reliable", "scattered", "burst5", "burst25", "off")


def cell_index(xy: np.ndarray) -> np.ndarray:
    """Flat cell index of each position (last axis = x, y), clipped to the grid."""
    cell = np.clip((xy / CELL).astype(int), 0, GRID - 1)
    return cell[..., 0] + GRID * cell[..., 1]
