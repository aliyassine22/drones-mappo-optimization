"""Vectorized search environment: N missions in NumPy arrays (audit section 1.5)."""
from __future__ import annotations

import numpy as np

from sim.arena import arena
from sim.constants import (COST, DETECTION_PROBABILITY, DIFFICULTIES, DIRECTIONS, DRONES, GRID,
                           HORIZON, REPORT_HIGH, REPORT_LOW, SCAN, SIZE, SPEED, cell_index)
from sim.physics.flight import Flight
from sim.radio import Channel
from sim.scenario import make_scenario
from sim.team import check, starts


class VecSearch:
    """N parallel search missions, one per (seed, radio condition).

    `reset()` returns observations; `step(actions)` returns `(obs, rewards, dones, info)`.
    Actions are ints in 0..8 of shape (N, drones); 8 scans. `rewards` is the shared team
    reward of shape (N,). `info` holds privileged quantities for critics and reward code
    only: actors must never receive it. Finished missions keep simulating with zero command.

    `drones` (scalable teams, D-021) is the team size; the default is the original 3-drone
    task, unchanged. Other sizes follow the rules of `sim.team` (nested teams).
    """

    def __init__(self, ids, radios, physics: str = "fast", event_radio: bool = False,
                 comm_action: bool = False, difficulty: str = "standard",
                 terminate_on_detection: bool = True, drones: int = DRONES,
                 size: int = SIZE) -> None:
        if comm_action and (drones != DRONES or size != SIZE):
            raise ValueError("comm_action (G3, EXP-017) is defined for the original 3-drone, "
                             f"{SIZE} m task only")
        if physics not in ("fast", "bullet"):
            raise ValueError(physics)
        if len(ids) != len(radios):
            raise ValueError("ids and radios must have the same length")
        self.ids = np.asarray(ids)
        self.radios = list(radios)
        self.n = len(ids)
        self.drones = check(drones)
        self.arena = arena(size)               # EXP-012 map size (sim.arena); 42 = original
        self.size = self.arena.size
        self.horizon = self.arena.horizon
        if physics == "bullet" and not self.arena.original:
            raise ValueError("physics 'bullet' supports only the original 42 m map")
        if difficulty != "standard" and not self.arena.original:
            raise ValueError("other map sizes are defined for the standard task only (Gate S2)")
        self.physics = physics
        self.event_radio = event_radio
        # G3 (EXP-017): actions are (N, DRONES, 2) = (move/scan 0..8, send 0/1). A silent drone
        # transmits nothing that step; with every drone sending, behaviour equals comm_action=False.
        self.comm_action = comm_action
        # G1 training rollouts (guide 8): keep running after a real detection, as if every scan
        # missed. Evaluation always uses the default (real termination).
        self.terminate_on_detection = terminate_on_detection
        self.difficulty = DIFFICULTIES[difficulty]
        self.flight = None
        self.reset()

    def _make_flight(self):
        positions = np.broadcast_to(starts(self.drones, self.size), (self.n, self.drones, 3))
        if self.physics == "bullet":
            from sim.physics.bullet_flight import BulletFlight
            return BulletFlight(positions)
        return Flight(positions)

    def reset(self):
        """Restart all missions and return the initial observations."""
        self.close()
        self.private = self.difficulty.private
        self.scenario = make_scenario(self.ids, self.difficulty.report_sigma,
                                      drift_scale=self.difficulty.drift_scale, private=self.private,
                                      drones=self.drones, size=self.size)
        self.channel = Channel(self.ids, self.radios, private=self.private, drones=self.drones,
                               size=self.size)
        self.flight = self._make_flight()
        n, cells = self.n, self.arena.cells
        self.own = np.zeros((n, self.drones, cells), dtype=np.int16)
        self.team = np.zeros((n, cells), bool)
        self.team_stamp = np.zeros((n, cells), dtype=np.int16)
        self.active = np.ones(n, bool)
        self.found = np.zeros(n, bool)
        self.crashed = np.zeros(n, bool)
        self.time = np.full(n, self.horizon)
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
        """Latest delivered scan stamp per cell, (N, drones, cells)."""
        return self.channel.remote

    @property
    def report(self) -> np.ndarray:
        """Public report (N, 2). The private variant has none: use `report_view`."""
        if self.private:
            raise AttributeError("difficulty 'private' has no public report; use report_view()")
        return self.scenario.report

    @property
    def estimated_drift(self) -> np.ndarray:
        return self.scenario.estimated_drift

    def forecast(self) -> np.ndarray:
        """Public forecast of the target position at the current step."""
        if self.private:
            raise AttributeError("difficulty 'private' has no public forecast; use forecast_view()")
        return self.scenario.forecast(self.t)

    def report_view(self, received: bool = True) -> np.ndarray:
        """(N, drones, 2): the report each drone's scripted policy acts on.

        Standard and hard: the public report, the same for every drone. Private (EXP-007): the
        mean of drone i's own report and, with `received`, the reports delivered to it, clipped
        to the box of the public report draw (the input domain the scripted policies were
        tuned on). Row i uses only what drone i holds.
        """
        if not self.private:
            return np.broadcast_to(self.report[:, None], (self.n, self.drones, 2))
        d = self.drones
        held = (self.channel.report_known if received
                else np.broadcast_to(np.eye(d, dtype=bool), (self.n, d, d)))
        reports = self.scenario.private_reports[:, None]                  # [m, -, src]
        mean = (held[..., None] * reports).sum(2) / held.sum(2)[..., None]
        if self.arena.original:
            return np.clip(mean, REPORT_LOW, REPORT_HIGH)
        return np.clip(mean, self.arena.report_low, self.arena.report_high)

    def forecast_view(self, received: bool = True) -> np.ndarray:
        """(N, drones, 2): `report_view` advanced by the drift estimate, like `forecast`."""
        if not self.private:
            return np.broadcast_to(self.forecast()[:, None], (self.n, self.drones, 2))
        drift = self.estimated_drift[:, None] * self.t
        return np.clip(self.report_view(received) + drift, 0, self.size)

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

        Private variant: `report` [m, i] is drone i's own report; `reports` [m, i, j] is the
        report of drone j if drone i holds it (own or delivered), else NaN.
        """
        n = self.n
        if self.private:
            own_report = self.scenario.private_reports.copy()
        else:
            own_report = np.broadcast_to(self.report[:, None], (n, self.drones, 2)).copy()
        obs = {
            "pos": self.flight.pos[..., :2].copy(),
            "vel": self.flight.vel[..., :2].copy(),
            "own": self.own.copy(),
            "remote": self.remote.copy(),
            "report": own_report,
            "estimated_drift": np.broadcast_to(
                self.estimated_drift[:, None], (n, self.drones, 2)).copy(),
            "t": np.full((n, self.drones), self.t),
        }
        if self.private:
            held = self.channel.report_known[..., None]
            reports = self.scenario.private_reports[:, None]
            obs["reports"] = np.where(held, reports, np.nan)
        if self.event_radio:
            d = self.channel.delivered
            obs["received"] = {"mission": d.mission, "drone": d.dst, "source": d.src,
                               "cell": d.cell, "stamp": d.stamp}
        return obs

    def step(self, actions):
        """Advance every mission by one 0.5 s step."""
        actions = np.asarray(actions)
        send = None
        if self.comm_action:
            if actions.shape[-1] != 2 or actions.ndim != 3:
                raise ValueError("comm_action expects actions of shape (N, DRONES, 2)")
            send = actions[..., 1].astype(bool)
            actions = actions[..., 0]
        running = self.active.copy()
        command = DIRECTIONS[actions] * SPEED
        xy = self.flight.pos[..., :2]
        # Geofence shared by all methods, evaluated before the move.
        outward = ((xy < 2) & (command < 0)) | ((xy > self.size - 2) & (command > 0))
        command = np.where(outward, 0, command)
        self.flight.advance(np.where(running[:, None, None], command, 0))
        self.t += 1
        t = self.t
        xy = self.flight.pos[..., :2]
        cells = cell_index(xy) if self.arena.original else self.arena.cell_index(xy)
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
        delivered = self.channel.deliver(running, t, send)
        target = self.target()
        distance = np.linalg.norm(xy - target[:, None], axis=-1)
        hit = searching & (distance <= self.difficulty.radius)
        hit &= self.scenario.detectors[t - 1] < self.difficulty.detection_probability
        detected = hit.any(axis=1)
        contact = getattr(self.flight, "contact", False)
        crash = running & (contact | np.any(self.flight.pos[..., 2] < 0.3, axis=1)
                           | np.any((xy < -1) | (xy > self.size + 1), axis=(1, 2)))
        detected &= ~crash
        reward = -COST * running + detected - crash.astype(float)
        self.returns += reward
        self.time[detected & ~self.found] = t        # first detection (same as `detected` by default)
        self.found |= detected
        self.crashed |= crash
        ended = crash | (t == self.horizon)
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
        if self.private:
            info["delivered_reports"] = self.channel.delivered_reports
        if self.comm_action:
            info["send"] = send & running[:, None]
            info["bytes_attempted"] = self.channel.attempted.copy()
        return self.observe(), reward.astype(np.float32), ~self.active, info
