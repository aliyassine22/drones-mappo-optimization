"""CEM-tuned waypoint policies and the fixed scan, inference only (audit 1.7 and 1.8).

Ported without changing behaviour. Every policy reads only public mission data, own state and
scans, and delivered scan records (`env.remote`); none reads privileged state.

The B3 policies read the report and forecast per drone (`env.report_view()`,
`env.forecast_view()`): on standard and hard that is the public report for every drone; in the
private variant (EXP-007) it is the mean of the drone's own and delivered reports.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from sim.constants import DIFFICULTIES

from baselines.scripted import steer
from sim.constants import CENTERS, DIRECTIONS, DRONES, GRID, SCAN, cell_index

WEIGHTS = Path(__file__).resolve().parent / "weights"
CELLS = GRID * GRID


def require_supported_map(env) -> None:
    """EXP-014 re-tuned Lookahead: any team size and map of sim.arena, standard task only."""
    if env.difficulty.name != "standard":
        raise ValueError("the re-tuned Lookahead is defined for the standard task only")


def require_original_team(env) -> None:
    """The CEM-tuned policies are inference-only ports tuned for the original 3-drone team (their
    sectors and strips are built for three drones). Refuse any other team size (scalable teams)."""
    if getattr(env, "drones", DRONES) != DRONES:
        raise ValueError(f"CEM-tuned policies support only {DRONES} drones, not {env.drones}")
    if getattr(env, "size", 42) != 42:
        raise ValueError(f"CEM-tuned policies support only the 42 m map, not {env.size} m")


class LocalSearch:
    """Waypoint search with a decaying evidence map per drone (six parameters).

    EXP-014 (`any_size=True`, only through `RetunedLookahead`): the same rule for n drones on any
    map (sim.arena). The report-centred sectors generalise left/middle/right: n - 1 boundaries
    at report_x + 2 w (k - (n - 2) / 2), k = 0..n-2, which are report_x -/+ w for n = 3. The
    original 3-drone, 42 m behaviour is unchanged (same arrays, same order of operations).
    """

    any_size = False

    def __init__(self, n: int, weights) -> None:
        self.n = n
        self.weights = np.broadcast_to(weights, (n, 6)).T[:, :, None, None]
        self.log_evidence = None

    def _setup(self, env) -> None:
        """Arrays sized for the environment's team and map, on the first call."""
        if self.any_size:
            require_supported_map(env)
        else:
            require_original_team(env)
        ar = getattr(env, "arena", None)
        self.centers = CENTERS if ar is None or ar.original else ar.centers
        self.grid = GRID if ar is None or ar.original else ar.grid
        self.index = cell_index if ar is None or ar.original else ar.cell_index
        d, cells = env.drones, len(self.centers)
        self.log_evidence = np.zeros((self.n, d, cells))
        self.goal = np.zeros((self.n, d, 2))
        self.scanned = np.zeros((self.n, d), bool)
        self.last_remote = np.zeros((self.n, d, cells), dtype=np.int16)

    def waypoint_score(self, env, log_mass, distance, travel):
        return log_mass - travel * distance

    def teammate_evidence(self, env, radius, decay) -> float:
        """Add newly received scans to the evidence map, discounted by their age."""
        rows, agents, cells = np.nonzero(env.remote > self.last_remote)
        if len(rows):
            delta = self.centers[cells, None] - self.centers
            kernel = np.exp(-(delta ** 2).sum(-1) / (2 * radius[rows, 0, 0] ** 2)[:, None])
            age = env.t - env.remote[rows, agents, cells]
            kernel *= np.exp(-age / decay[rows, 0, 0])[:, None]
            np.add.at(self.log_evidence, (rows, agents), kernel)
        self.last_remote[:] = env.remote
        return 0.0

    def sectors(self, env, width) -> np.ndarray:
        """(N, drones, cells) bool: the cells drone i may choose (report-centred sectors)."""
        x = self.centers[:, 0]
        d = env.drones
        if d == DRONES:
            left = env.report_view()[:, :, 0, None] - width
            right = env.report_view()[:, :, 0, None] + width
            sector = np.arange(DRONES)[None, :, None]
            return np.where(sector == 0, x < left,
                            np.where(sector == 1, (x >= left) & (x <= right), x > right))
        bounds = band_bounds(env.report_view()[:, :, 0], width[:, :, 0], d,
                             getattr(env, "size", 42))                       # (N, d, d - 1)
        band = (x[None, None, :, None] > bounds[:, :, None, :]).sum(-1)       # 0..d-1 per cell
        valid = band == np.arange(d)[None, :, None]
        # never an empty sector (Gate B QA attempt 1): a drone without cells may choose any cell
        return valid | ~valid.any(-1, keepdims=True)

    def __call__(self, env) -> np.ndarray:
        if self.log_evidence is None:
            self._setup(env)
        scale, radius, penalty, travel, width, decay = self.weights
        xy = env.flight.pos[..., :2]
        d2 = ((xy[:, :, None] - self.centers) ** 2).sum(-1)
        self.log_evidence *= np.exp(-1 / decay)
        self.log_evidence += self.scanned[:, :, None] * np.exp(-d2 / (2 * radius ** 2))
        remote_evidence = self.teammate_evidence(env, radius, decay)
        center = env.forecast_view()[:, :, None, :]
        prior = ((self.centers - center) ** 2).sum(-1) / (2 * scale ** 2)
        mass = -prior - penalty * (self.log_evidence + remote_evidence)
        score = self.waypoint_score(env, mass, np.sqrt(d2), travel)
        valid = self.sectors(env, width)
        best = self.centers[np.where(valid, score, -np.inf).argmax(-1)]
        self.goal = np.where((self.scanned | (env.t == 0))[:, :, None], best, self.goal)
        action = steer(xy, self.goal)
        self.scanned = action == SCAN
        return action


class Transit(LocalSearch):
    """LocalSearch plus a predictive scan trigger during transit (eight parameters)."""

    def __init__(self, n: int, params) -> None:
        params = np.broadcast_to(params, (n, 8))
        super().__init__(n, params[:, :6])
        self.lead = params[:, 6, None, None]
        self.spacing = params[:, 7, None]
        self.last = None

    def __call__(self, env) -> np.ndarray:
        if self.last is None:
            self._setup(env)
            self.last = np.full((self.n, env.drones, 2), -100.0)
        previous = self.scanned
        xy = env.flight.pos[..., :2]
        self.last[previous] = xy[previous]
        super().__call__(env)
        coast = xy + env.flight.vel[..., :2] * self.lead
        direction = self.goal - xy
        action = (direction @ DIRECTIONS[:8].T).argmax(-1)
        scan = np.linalg.norm(self.goal - coast, axis=-1) < 1.85
        near = np.linalg.norm(coast - env.forecast_view(), axis=-1) < 13
        transit = (np.linalg.norm(coast - self.last, axis=-1) > self.spacing) & near
        self.scanned = scan | transit
        return np.where(self.scanned, SCAN, action)


class PathSearch(Transit):
    """Transit with a midpoint path-gain term and a neighbour footprint (eleven parameters)."""

    def __init__(self, n: int, weights) -> None:
        weights = np.broadcast_to(weights, (n, 11))
        super().__init__(n, weights[:, :8])
        self.midpoint_weight = weights[:, 8, None, None]
        self.neighbor_weight = weights[:, 9, None, None]
        self.time_weight = weights[:, 10, None, None]

    def waypoint_score(self, env, log_mass, distance, travel):
        g, d = self.grid, log_mass.shape[1]
        mass = np.exp(log_mass).reshape(env.n, d, g, g)
        pad = np.pad(mass, ((0, 0), (0, 0), (1, 1), (1, 1)))
        neighbors = (pad[:, :, 1:-1, :-2] + pad[:, :, 1:-1, 2:] + pad[:, :, :-2, 1:-1]
                     + pad[:, :, 2:, 1:-1])
        gain = (mass.reshape(log_mass.shape)
                + self.neighbor_weight * neighbors.reshape(log_mass.shape))
        midpoint = (env.flight.pos[:, :, :2][:, :, None, :] + self.centers) / 2
        intermediate = np.take_along_axis(gain, self.index(midpoint), axis=-1)
        separation = np.clip((distance - 3) / 6, 0, 1)
        path_gain = gain + self.midpoint_weight * intermediate * separation
        return (np.log(path_gain + 1e-20) - travel * distance
                - self.time_weight * np.log1p(distance / 3))


class RetunedLookahead:
    """EXP-014: B3 Lookahead (PathSearch) for n drones on a larger map, with the 11 weights
    re-tuned by CEM at that (team, map) pair (experiments/cem_tune.py), loaded from
    baselines/weights/lookahead-n<k>-s<L>.npy on the first call. Refused where no tuned
    weights exist (in particular the original 3 drones / 42 m: use `lookahead`)."""

    def __init__(self, n: int, weights=None) -> None:
        self.n, self.fixed, self.policy = n, weights, None

    def __call__(self, env) -> np.ndarray:
        if self.policy is None:
            if self.fixed is not None:
                w = np.asarray(self.fixed, float)
            else:
                path = retuned_weights_path(env.drones, getattr(env, "size", 42))
                if not path.exists():
                    raise ValueError(f"no re-tuned Lookahead weights for {env.drones} drones / "
                                     f"{getattr(env, 'size', 42)} m ({path.name})")
                w = np.load(path)
            self.policy = PathSearch(self.n, w)
            self.policy.any_size = True
        return self.policy(env)


def band_bounds(report_x, width, drones: int, size: int) -> np.ndarray:
    """(N, drones, drones - 1) sector boundaries of the extended Lookahead (EXP-014).

    Rule (experiments/EXP-014-rung-baselines.md): boundaries report_x + 2 w (k - (n - 2) / 2),
    k = 0..n-2 (report_x -/+ w for n = 3); the set is shifted, without changing its spacing, so
    that it lies in [3, size - 3] m, which leaves every sector at least one 3 m column of cells
    (spacing 2 w >= 5 m within the CEM bounds); if the set is wider than size - 6 m, the
    boundaries are the equal-width sectors size * k / n, k = 1..n-1 (as Sweep and Greedy).
    `report_x` is (N, drones), `width` is (N, 1) or broadcastable to it.
    """
    k = np.arange(drones - 1)
    bounds = report_x[..., None] + 2 * np.asarray(width)[..., None] * (k - (drones - 2) / 2)
    lo, hi = 3.0, size - 3.0
    bounds = bounds + np.maximum(0.0, lo - bounds[..., :1]) - np.maximum(0.0, bounds[..., -1:] - hi)
    too_wide = (bounds[..., -1] - bounds[..., 0]) > hi - lo
    even = size * (k + 1) / drones
    return np.where(too_wide[..., None], even, bounds)


def retuned_weights_path(drones: int, size: int) -> Path:
    return WEIGHTS / f"lookahead-n{drones}-s{size}.npy"


class BeliefSearch:
    """Miss-likelihood waypoint policy (five parameters plus the transit base parameters)."""

    def __init__(self, n: int, params, base) -> None:
        self.params = np.broadcast_to(params, (n, 5)).T[:, :, None, None]
        self.loglike = np.zeros((n, DRONES, CELLS))
        self.scan = np.zeros((n, DRONES), bool)
        self.last = np.full((n, DRONES, 2), -100.0)
        self.goal = np.zeros_like(self.last)
        self.remote = np.zeros((n, DRONES, CELLS), np.int16)
        self.base = base

    def __call__(self, env) -> np.ndarray:
        require_original_team(env)
        travel, edge, footprint, memory, power = self.params
        xy = env.flight.pos[..., :2]
        dist = np.linalg.norm(xy[:, :, None] - CENTERS, axis=-1)
        self.last[self.scan] = xy[self.scan]
        self.loglike *= np.exp(-1 / memory)
        radius = DIFFICULTIES[env.difficulty.belief].radius      # the assumed, not the true, radius
        p = 0.75 / (1 + np.exp(np.clip((dist - radius) / edge, -60, 60)))
        self.loglike += self.scan[:, :, None] * np.log1p(-p)
        row, agent, cell = np.nonzero(env.remote > self.remote)
        if len(row):
            age = env.t - env.remote[row, agent, cell]
            advected = CENTERS[cell] + age[:, None] * env.estimated_drift[row]
            d = np.linalg.norm(advected[:, None] - CENTERS, axis=-1)
            p = 0.75 / (1 + np.exp(np.clip((d - radius) / edge[row, 0, :], -60, 60)))
            np.add.at(self.loglike, (row, agent),
                      np.log1p(-p) * np.exp(-age[:, None] / memory[row, 0, :]))
        self.remote[:] = env.remote
        forecast = env.forecast_view()                                        # (N, DRONES, 2)
        prior = -np.square(CENTERS - forecast[:, :, None]).sum(-1) / (2 * self.base[0] ** 2)
        mass = np.exp(prior + power * self.loglike).reshape(env.n, DRONES, GRID, GRID)
        utility = mass.copy()
        weight = footprint[..., None]
        utility[:, :, 1:] += weight * mass[:, :, :-1]
        utility[:, :, :-1] += weight * mass[:, :, 1:]
        utility[:, :, :, 1:] += weight * mass[:, :, :, :-1]
        utility[:, :, :, :-1] += weight * mass[:, :, :, 1:]
        score = np.log(utility.reshape(dist.shape) + 1e-30) - travel * dist
        dx = CENTERS[:, 0] - env.report_view()[:, :, 0, None]                 # [m, drone, cell]
        valid = np.stack([dx[:, 0] < -self.base[4], abs(dx[:, 1]) <= self.base[4],
                          dx[:, 2] > self.base[4]], axis=1)
        chosen = CENTERS[np.where(valid, score, -np.inf).argmax(-1)]
        self.goal = np.where((self.scan | (env.t == 0))[:, :, None], chosen, self.goal)
        coast = xy + env.flight.vel[..., :2] * self.base[6]
        near = np.linalg.norm(coast - forecast, axis=-1) < 13
        self.scan = ((np.linalg.norm(self.goal - coast, axis=-1) < 1.85)
                     | ((np.linalg.norm(coast - self.last, axis=-1) > self.base[7]) & near))
        return np.where(self.scan, SCAN, ((self.goal - xy) @ DIRECTIONS[:8].T).argmax(-1))


class ReportSweep:
    """Three parallel strips around the forecast, two sampling columns each."""

    def __init__(self, n: int, spacing, depth) -> None:
        self.index = np.zeros((n, DRONES), int)
        self.spacing = spacing
        self.depth = depth

    def __call__(self, env) -> np.ndarray:
        require_original_team(env)
        s = self.spacing
        row = (self.index // 2) % 8
        col = np.where(row % 2 == 0, self.index % 2, 1 - self.index % 2)
        center = env.forecast()
        x = np.clip(center[:, 0, None], 2 + 2.5 * s, 40 - 2.5 * s)
        x = x + (2 * np.arange(DRONES) + col - 2.5) * s
        y = np.clip(center[:, 1, None] - self.depth + row * s, 2, 40)
        action = steer(env.flight.pos[..., :2], np.stack([x, y], -1))
        self.index += action == SCAN
        return action


class FixedScan:
    """The fixed scanning option: a report sweep with extra scans and a switch at step 40."""

    SWITCH = 40
    FIRST = [(4.5, 10, 0), (4.5, 10, 3.8), (5, 7, 3.5)]
    SECOND = [(0, 0), (0, 3.5), (3, 3.5)]

    def __init__(self, n: int) -> None:
        self.route = ReportSweep(n, 4.5, 10)
        self.last = np.full((n, DRONES, 2), -100.0)
        first = np.ones(n, int)
        self.route.spacing, self.route.depth, self.interval = (
            np.array(self.FIRST)[first].T[:, :, None])

    def _switch(self) -> None:
        shift, period = np.array(self.SECOND)[np.ones(len(self.last), int)].T
        self.route.index += shift.astype(int)[:, None]
        self.interval = period[:, None]

    def __call__(self, env) -> np.ndarray:
        if env.t == self.SWITCH:
            self._switch()
        action = self.route(env)
        xy = env.flight.pos[..., :2]
        extra = ((self.interval > 0)
                 & (np.linalg.norm(xy - self.last, axis=-1) > self.interval)
                 & (np.linalg.norm(xy - env.forecast()[:, None], axis=-1) < 17))
        action[extra] = SCAN
        self.last[action == SCAN] = xy[action == SCAN]
        return action


def transit(n: int) -> Transit:
    return Transit(n, np.load(WEIGHTS / "transit-weights.npy"))


def lookahead(n: int) -> PathSearch:
    return PathSearch(n, np.load(WEIGHTS / "lookahead-search.npy"))


def miss_likelihood(n: int) -> BeliefSearch:
    return BeliefSearch(n, np.load(WEIGHTS / "belief-update.npy"),
                        np.load(WEIGHTS / "transit-weights.npy"))


def fixed_scan(n: int) -> FixedScan:
    return FixedScan(n)
