"""Loss traces and the message channel (audit sections 1.4 and 1.5; behaviour unchanged)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.arena import arena
from sim.constants import DRONES, LINKS, RADIOS, RING, SIZE
from sim.team import check, links

HEADER_BYTES = 4
RECORD_BYTES = 4


def _block(rng, kind: str, column: np.ndarray, size: int = SIZE) -> None:
    """Draw one link's offset and permutation from `rng` and block its slots in `column`.

    The number of blocked slots follows the map (`sim.arena`: 25 of 100 on the 42 m map)."""
    ar = arena(size)
    horizon = ar.horizon
    offset = rng.integers(0, horizon)
    shuffled = rng.permutation(horizon)
    if kind == "scattered":
        column[shuffled[:ar.loss_slots()]] = True
    elif kind in ("burst5", "burst25"):
        length = 5 if kind == "burst5" else 25
        slots = np.concatenate([np.arange(length) + i * (length + 11)
                                for i in range(ar.loss_slots(length) // length)])
        column[(offset + slots) % horizon] = True
    elif kind == "off":
        column[:] = True


def radio_trace(seed: int, kind: str, drones: int = DRONES, size: int = SIZE) -> np.ndarray:
    """Blocked slots, shape (horizon, links). Lossy kinds block exactly 25 per link on the
    42 m map (`size`, EXP-012: the map's horizon and loss slots, sim.arena).

    Offset and permutation are drawn for every kind, so one mission's traces use the same
    random stream in every radio condition.

    `drones` (scalable teams): columns follow `sim.team.links(drones)`. Links among drones 0-2
    take their column of the original 3-drone trace (same stream, same order); every other link
    (a, b) draws from its own stream SeedSequence([seed, 701, a, b]) with the same rule, so a
    link's trace is the same in every team size that contains it.
    """
    if kind not in RADIOS:
        raise ValueError(kind)
    drones = check(drones)
    horizon = arena(size).horizon
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 701]))
    base = np.zeros((horizon, len(LINKS)), bool)
    for link in range(len(LINKS)):
        _block(rng, kind, base[:, link], size)
    if drones == DRONES:
        return base
    pairs = links(drones)
    blocked = np.zeros((horizon, len(pairs)), bool)
    for k, (a, b) in enumerate(pairs):
        if a < DRONES and b < DRONES:
            blocked[:, k] = base[:, LINKS.index((a, b))]
        else:
            _block(np.random.default_rng(np.random.SeedSequence([int(seed), 701, a, b])), kind,
                   blocked[:, k], size)
    return blocked


@dataclass
class Delivered:
    """Scan records first delivered this step, one entry per (mission, dst, src, cell, stamp)."""

    mission: np.ndarray
    dst: np.ndarray
    src: np.ndarray
    cell: np.ndarray
    stamp: np.ndarray

    @staticmethod
    def empty() -> "Delivered":
        return Delivered(*(np.empty(0, dtype=int) for _ in range(5)))


@dataclass
class DeliveredReports:
    """Private reports (EXP-007) first delivered this step: the report of `src` reached `dst`."""

    mission: np.ndarray
    dst: np.ndarray
    src: np.ndarray

    @staticmethod
    def empty() -> "DeliveredReports":
        return DeliveredReports(*(np.empty(0, dtype=int) for _ in range(3)))


class Channel:
    """Scan-record rings and delivery over lossy directed links.

    Every step each unblocked link delivers the sender's whole ring; `remote` keeps the max
    stamp per cell. `delivered` reports each record once per receiver (provisional OQ-9:
    tracked regardless of the `event_radio` API flag, for the belief code).

    `private=True` (EXP-007): each drone also holds one report record, its own private
    report, which is in every packet it sends (one more record of RECORD_BYTES). It travels on
    the same links and slots as the scan records; `report_known[m, dst, src]` says whether
    dst holds src's report, and `delivered_reports` lists first deliveries only.
    """

    def __init__(self, ids, radios, private: bool = False, drones: int = DRONES,
                 size: int = SIZE) -> None:
        n = len(ids)
        self.n = n
        self.drones = d = check(drones)
        self.links = links(d)
        self.trace = np.stack([radio_trace(s, k, d, size) for s, k in zip(ids, radios)], axis=1)
        self.transmit = np.array([k != "off" for k in radios])
        self.ring_cells = np.full((n, d, RING), -1, int)
        self.ring_stamps = np.zeros((n, d, RING), int)
        self.slot = np.zeros((n, d), int)
        self.remote = np.zeros((n, d, arena(size).cells), dtype=np.int16)
        self.watermark = np.zeros((n, d, d), int)  # [mission, src, dst]
        self.sent = np.zeros(n, int)
        self.received = np.zeros(n, int)
        # G3 (comm_action): bytes each drone attempted to send in the last step, on all its
        # out-links, counted whenever it sends (blocked links and radio `off` included).
        self.attempted = np.zeros((n, d), int)
        self.delivered = Delivered.empty()
        self.private = private
        if private:
            eye = np.eye(d, dtype=bool)
            self.report_known = np.broadcast_to(eye, (n, d, d)).copy()
            self.delivered_reports = DeliveredReports.empty()

    def record(self, missions, drones, cells, t: int) -> None:
        """Append one scan record per (mission, drone) to the sender rings."""
        slot = self.slot[missions, drones]
        self.ring_cells[missions, drones, slot] = cells
        self.ring_stamps[missions, drones, slot] = t
        self.slot[missions, drones] = (slot + 1) % RING

    def link_up(self, t: int) -> np.ndarray:
        """(missions, drones, drones) bool: True if src -> dst was unblocked in step t."""
        up = np.zeros((self.n, self.drones, self.drones), bool)
        for link, (src, dst) in enumerate(self.links):
            up[:, src, dst] = ~self.trace[t - 1, :, link]
        return up

    def deliver(self, running: np.ndarray, t: int, send: np.ndarray | None = None) -> Delivered:
        """Transmit all rings for step t, updating `remote`, byte counts and `delivered`.

        `send` (G3, comm_action): (missions, DRONES) bool; a drone with False transmits nothing
        this step. None means every drone sends (the behaviour without comm_action).
        """
        new, reports = [], []
        self.attempted = np.zeros((self.n, self.drones), int)
        for link, (src, dst) in enumerate(self.links):
            sending = running if send is None else running & send[:, src]
            stamps = self.ring_stamps[:, src]
            count = np.count_nonzero(stamps, axis=-1)
            if self.private:
                count = count + 1  # the sender's own report record
            packet_bytes = HEADER_BYTES + RECORD_BYTES * count
            self.sent += np.where(sending & self.transmit & (count > 0), packet_bytes, 0)
            self.attempted[:, src] += np.where(sending & (count > 0), packet_bytes, 0)
            up = sending & ~self.trace[t - 1, :, link]
            self.received += np.where(up & (count > 0), packet_bytes, 0)
            row, packet = np.nonzero(up[:, None] & (stamps > 0))
            cells = self.ring_cells[row, src, packet]
            np.maximum.at(self.remote[:, dst], (row, cells), stamps[row, packet])
            mark = self.watermark[:, src, dst]
            unseen = stamps[row, packet] > mark[row]
            r, k = row[unseen], packet[unseen]
            if len(r):
                ticks = stamps[r, k]
                new.append((r, np.full_like(r, dst), np.full_like(r, src),
                            self.ring_cells[r, src, k], ticks))
                np.maximum.at(mark, r, ticks)
            if self.private:
                first = np.nonzero(up & ~self.report_known[:, dst, src])[0]
                self.report_known[first, dst, src] = True
                reports.append((first, np.full_like(first, dst), np.full_like(first, src)))
        if self.private:
            self.delivered_reports = (DeliveredReports(*(np.concatenate(c) for c in zip(*reports)))
                                      if reports else DeliveredReports.empty())   # no links: 1 drone
        self.delivered = (Delivered(*(np.concatenate(c) for c in zip(*new)))
                          if new else Delivered.empty())
        return self.delivered
