"""Vectorized search environment: N missions in NumPy arrays (audit section 1.5)."""
from __future__ import annotations

import numpy as np

from sim.constants import (COST, DETECTION_PROBABILITY, DIFFICULTIES, DIRECTIONS, DRONES, GRID,
                           HORIZON, SCAN, SIZE, SPEED, STARTS, cell_index)
from sim.physics.flight import Flight
from sim.radio import Channel
from sim.scenario import make_scenario


class VecSearch:
    """N parallel search missions, one per (seed, radio condition).

    `reset()` returns observations; `step(actions)` returns `(obs, rewards, dones, info)`.
    Actions are ints in 0..8 of shape (N, DRONES); 8 scans. `rewards` is the shared team
    reward of shape (N,). `info` holds privileged quantities for critics and reward code
    only: actors must never receive it. Finished missions keep simulating with zero command.
    """

    def __init__(self, ids, radios, physics: str = "fast", event_radio: bool = False,
                 comm_action: bool = False, difficulty: str = "standard",
                 terminate_on_detection: bool = True) -> None:
        if comm_action:
            raise NotImplementedError("comm_action is added by increment G3")
        if physics not in ("fast", "bullet"):
            raise ValueError(physics)
        if len(ids) != len(radios):
            raise ValueError("ids and radios must have the same length")
        self.ids = np.asarray(ids)
        self.radios = list(radios)
        self.n = len(ids)
        self.physics = physics
        self.event_radio = event_radio
        # G1 training rollouts (guide 8): keep running after a real detection, as if every scan
        # missed. Evaluation always uses the default (real termination).
        self.terminate_on_detection = terminate_on_detection
        self.difficulty = DIFFICULTIES[difficulty]
        self.flight = None
        self.reset()

    def _make_flight(self):
        starts = np.broadcast_to(STARTS, (self.n, DRONES, 3))
        if self.physics == "bullet":
            from sim.physics.bullet_flight import BulletFlight
            return BulletFlight(starts)
        return Flight(starts)

    def reset(self):
        """Restart all missions and return the initial observations."""
        self.close()
        self.scenario = make_scenario(self.ids, self.difficulty.report_sigma,
                                      self.difficulty.drift_scale)
        self.channel = Channel(self.ids, self.radios)
        self.flight = self._make_flight()
        n, cells = self.n, GRID * GRID
        self.own = np.zeros((n, DRONES, cells), dtype=np.int16)
        self.team = np.zeros((n, cells), bool)
        self.team_stamp = np.zeros((n, cells), dtype=np.int16)
        self.active = np.ones(n, bool)
        self.found = np.zeros(n, bool)
        self.crashed = np.zeros(n, bool)
        self.time = np.full(n, HORIZON)
        self.returns = np.zeros(n)
        self.duplicate = np.zeros(n, int)
        self.searches = np.zeros(n, int)
        self.t = 0
        self._rows = np.arange(n)[:, None]
        return self.observe()

    def close(self) -> None:
        """Release the PyBullet client, if any."""
        if self.flight is not None and hasattr(self.flight, "close"):
            self.flight.close()

    @property
    def remote(self) -> np.ndarray:
        """Latest delivered scan stamp per cell, (N, DRONES, cells)."""
        return self.channel.remote

    @property
    def report(self) -> np.ndarray:
        return self.scenario.report

    @property
    def estimated_drift(self) -> np.ndarray:
        return self.scenario.estimated_drift

    def forecast(self) -> np.ndarray:
        """Public forecast of the target position at the current step."""
        return self.scenario.forecast(self.t)

    def target(self) -> np.ndarray:
        """True target position (privileged)."""
        return self.scenario.target(self.t)

    def observe(self) -> dict:
        """Observation arrays, indexed [mission, drone] except for `received`.

        Entry [m, i] contains only what drone i knows: its own state and scans, the scan
        records delivered to it, and public mission data. No team scans, link states, true
        target or true drift.

        With `event_radio`, `received` is a flat list of the records delivered this step to
        all drones. It is not indexed by drone: the actor of drone i must use only the rows
        with `drone == i`. The full list would reveal records that other drones received
        and drone i did not.
        """
        n = self.n
        obs = {
            "pos": self.flight.pos[..., :2].copy(),
            "vel": self.flight.vel[..., :2].copy(),
            "own": self.own.copy(),
            "remote": self.remote.copy(),
            "report": np.broadcast_to(self.report[:, None], (n, DRONES, 2)).copy(),
            "estimated_drift": np.broadcast_to(
                self.estimated_drift[:, None], (n, DRONES, 2)).copy(),
            "t": np.full((n, DRONES), self.t),
        }
        if self.event_radio:
            d = self.channel.delivered
            obs["received"] = {"mission": d.mission, "drone": d.dst, "source": d.src,
                               "cell": d.cell, "stamp": d.stamp}
        return obs

    def step(self, actions):
        """Advance every mission by one 0.5 s step."""
        actions = np.asarray(actions)
        running = self.active.copy()
        command = DIRECTIONS[actions] * SPEED
        xy = self.flight.pos[..., :2]
        # Geofence shared by all methods, evaluated before the move.
        outward = ((xy < 2) & (command < 0)) | ((xy > SIZE - 2) & (command > 0))
        command = np.where(outward, 0, command)
        self.flight.advance(np.where(running[:, None, None], command, 0))
        self.t += 1
        t = self.t
        xy = self.flight.pos[..., :2]
        cells = cell_index(xy)
        searching = (actions == SCAN) & running[:, None]
        recent = self.team_stamp[self._rows, cells]
        self.duplicate += (searching & (recent > 0) & (t - recent <= 10)).sum(axis=1)
        self.searches += searching.sum(axis=1)
        rows, drones = np.nonzero(searching)
        if rows.size:
            chosen = cells[rows, drones]
            self.own[rows, drones, chosen] = t
            self.team[rows, chosen] = True
            self.team_stamp[rows, chosen] = t
            self.channel.record(rows, drones, chosen, t)
        link_up = self.channel.link_up(t)
        delivered = self.channel.deliver(running, t)
        target = self.target()
        distance = np.linalg.norm(xy - target[:, None], axis=-1)
        hit = searching & (distance <= self.difficulty.radius)
        hit &= self.scenario.detectors[t - 1] < self.difficulty.detection_probability
        detected = hit.any(axis=1)
        contact = getattr(self.flight, "contact", False)
        crash = running & (contact | np.any(self.flight.pos[..., 2] < 0.3, axis=1)
                           | np.any((xy < -1) | (xy > SIZE + 1), axis=(1, 2)))
        detected &= ~crash
        reward = -COST * running + detected - crash.astype(float)
        self.returns += reward
        self.time[detected & ~self.found] = t        # first detection (same as `detected` by default)
        self.found |= detected
        self.crashed |= crash
        ended = crash | (t == HORIZON)
        if self.terminate_on_detection:
            ended = ended | detected
        self.active &= ~ended
        info = {
            "running": running,
            "target": target,
            "positions": self.flight.pos.copy(),
            "link_up": link_up,
            "scans": searching,
            "detected": detected,
            "crash": crash,
            "delivered": delivered,
        }
        return self.observe(), reward.astype(np.float32), ~self.active, info
