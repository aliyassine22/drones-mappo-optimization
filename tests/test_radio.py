"""Radio traces and channel (guide 5.3)."""
import numpy as np
import pytest

from sim.constants import DRONES, HORIZON, LINKS, RADIOS, RING
from sim.radio import Channel, radio_trace

LOSSY = ("scattered", "burst5", "burst25")


@pytest.mark.parametrize("kind", LOSSY)
def test_lossy_links_block_exactly_25_slots(kind):
    for seed in range(300):
        trace = radio_trace(seed, kind)
        assert trace.shape == (HORIZON, len(LINKS))
        assert (trace.sum(axis=0) == 25).all()


def test_reliable_and_off_controls():
    for seed in range(50):
        assert not radio_trace(seed, "reliable").any()
        assert radio_trace(seed, "off").all()


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        radio_trace(1, "foggy")


def test_burst_structure():
    """burst25 has one circular run of 25; scattered usually does not."""
    trace = radio_trace(3, "burst25")
    for link in range(len(LINKS)):
        column = trace[:, link].astype(int)
        starts = (np.diff(np.r_[column[-1], column]) == 1).sum()
        assert starts == 1


def test_traces_match_old_repository(old_mission):
    for seed in (0, 1, 17, 2520000, 10_000_123):
        for kind in RADIOS:
            assert np.array_equal(radio_trace(seed, kind), old_mission.radio_trace(seed, kind))


def make_channel(kind, n=1, seed=5):
    return Channel([seed + i for i in range(n)], [kind] * n)


def test_same_step_delivery_and_bytes():
    ch = make_channel("reliable")
    ch.record(np.array([0]), np.array([0]), np.array([7]), 1)
    got = ch.deliver(np.array([True]), 1)
    assert ch.remote[0, 1, 7] == 1 and ch.remote[0, 2, 7] == 1
    assert ch.remote[0, 0].sum() == 0  # a drone does not hear itself
    # Two links leave drone 0, each carrying one record: 4 + 4 * 1 bytes.
    assert ch.sent[0] == 16 and ch.received[0] == 16
    assert sorted(zip(got.dst, got.src, got.cell, got.stamp)) == [(1, 0, 7, 1), (2, 0, 7, 1)]


def test_blocked_slot_charges_sent_but_not_received():
    ch = make_channel("scattered")
    blocked = np.argwhere(ch.trace[:, 0, 0])[0][0]
    t = blocked + 1
    ch.record(np.array([0]), np.array([0]), np.array([7]), t)
    ch.deliver(np.array([True]), t)
    src, dst = LINKS[0]
    assert ch.remote[0, dst, 7] == 0
    assert ch.sent[0] == 16  # both outgoing links are charged
    assert ch.received[0] == 8 * int((~ch.trace[blocked, 0, [0, 1]]).sum())


def test_off_sends_nothing():
    ch = make_channel("off")
    ch.record(np.array([0]), np.array([0]), np.array([7]), 1)
    ch.deliver(np.array([True]), 1)
    assert ch.sent[0] == 0 and ch.received[0] == 0 and not ch.remote.any()


def test_records_delivered_once_per_receiver():
    ch = make_channel("reliable")
    ch.record(np.array([0]), np.array([0]), np.array([7]), 1)
    assert len(ch.deliver(np.array([True]), 1).stamp) == 2
    assert len(ch.deliver(np.array([True]), 2).stamp) == 0  # retransmission is deduplicated
    ch.record(np.array([0]), np.array([0]), np.array([7]), 3)  # an independent revisit
    assert len(ch.deliver(np.array([True]), 3).stamp) == 2


def test_late_delivery_reports_the_original_stamp():
    """After a 25-slot outage the first open slot delivers the record with its own stamp."""
    start = None
    for seed in range(200):
        ch = make_channel("burst25", seed=seed)
        blocked = ch.trace[:, 0, 0]
        first = int(np.flatnonzero(blocked)[0])
        # Use a seed whose outage does not wrap around the mission end.
        if blocked[first:first + 25].all() and first + 26 <= HORIZON and first > 0:
            start = first
            break
    assert start is not None
    t0 = start + 1
    ch.record(np.array([0]), np.array([0]), np.array([7]), t0)
    seen = []
    for t in range(t0, t0 + 26):
        d = ch.deliver(np.array([True]), t)
        seen += [(int(s), t) for s, dst, src in zip(d.stamp, d.dst, d.src)
                 if (src, dst) == LINKS[0]]
    assert seen == [(t0, t0 + 25)]


def test_ring_keeps_the_last_eight_records():
    ch = make_channel("off")
    for t in range(1, RING + 3):
        ch.record(np.array([0]), np.array([1]), np.array([t]), t)
    assert sorted(ch.ring_stamps[0, 1]) == list(range(3, RING + 3))


def test_inactive_missions_neither_send_nor_receive():
    ch = make_channel("reliable")
    ch.record(np.array([0]), np.array([0]), np.array([7]), 1)
    ch.deliver(np.array([False]), 1)
    assert ch.sent[0] == 0 and ch.received[0] == 0 and not ch.remote.any()


def test_link_up_matrix_matches_trace():
    ch = make_channel("scattered")
    up = ch.link_up(10)
    for link, (src, dst) in enumerate(LINKS):
        assert up[0, src, dst] == (not ch.trace[9, 0, link])
    assert not up[0, range(DRONES), range(DRONES)].any()
