"""EXP-018: hand-written send rules (baseline for G3)."""
import numpy as np

from baselines import cem_policies as cem
from baselines.send_rules import SendRule, WithSendRule
from eval.run_matrix import run

IDS = list(range(20_000_000, 20_000_010))


def test_on_new_sends_first_then_only_after_scans():
    r = SendRule(2, "on_new")
    assert r.decide(None).all()                      # first step: share the report
    assert not r.decide(None).any()                  # nothing new yet
    r.observe({"scans": np.array([[True, False, False], [False, False, True]])})
    s = r.decide(None)
    assert s.tolist() == [[1, 0, 0], [0, 0, 1]]
    assert not r.decide(None).any()                  # sent, so nothing pending


def test_always_rule_reproduces_the_policy_without_comm_action():
    for radio in ("reliable", "burst5"):
        a = run(IDS, [radio] * len(IDS), cem.transit, difficulty="private")
        b = run(IDS, [radio] * len(IDS), lambda n: WithSendRule(cem.transit(n), n, "always"),
                difficulty="private", comm_action=True)
        for k in ("found", "time", "sent", "searches"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


def test_on_new_sends_fewer_bytes_and_never_sends_none():
    always = run(IDS, ["reliable"] * len(IDS), lambda n: WithSendRule(cem.transit(n), n, "always"),
                 difficulty="private", comm_action=True)
    new = run(IDS, ["reliable"] * len(IDS), lambda n: WithSendRule(cem.transit(n), n, "on_new"),
              difficulty="private", comm_action=True)
    never = run(IDS, ["reliable"] * len(IDS), lambda n: WithSendRule(cem.transit(n), n, "never"),
                difficulty="private", comm_action=True)
    assert new.sent.sum() < always.sent.sum()
    assert never.sent.sum() == 0
