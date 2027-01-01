"""Regression tests for gating inside MultiObjectTracker.step assignment."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kh_tracker import MultiObjectTracker  # noqa: E402


def test_gated_assignment_picks_best_feasible_matching():
    """When the unconstrained Hungarian optimum includes an over-gate pair,
    gating must not discard it and leave a feasible alternative unmatched."""
    gate = 0.7
    t0_emb = np.array([0.0, 0.0])
    t1_emb = np.array([0.0, 0.1])
    d0_emb = np.array([-0.15, -0.1])
    d1_emb = np.array([0.65, -0.2])

    # With appearance_weight=1.0, assignment cost is purely L2 embedding distance.
    c00 = float(np.linalg.norm(t0_emb - d0_emb))
    c01 = float(np.linalg.norm(t0_emb - d1_emb))
    c10 = float(np.linalg.norm(t1_emb - d0_emb))
    c11 = float(np.linalg.norm(t1_emb - d1_emb))
    assert c00 + c11 < c01 + c10  # unconstrained optimum is diagonal (0,0)+(1,1)
    assert c11 > gate and c00 <= gate and c01 <= gate and c10 <= gate

    boxes = [(0.0, 0.0, 20.0, 20.0), (100.0, 100.0, 120.0, 120.0)]
    tracker = MultiObjectTracker(max_age=5, min_hits=5, cost_gate=gate, appearance_weight=1.0)
    initial = tracker.step(boxes, [t0_emb, t1_emb])
    assert len(initial) == 2
    initial_ids = {t.track_id for t in initial}
    t0_id = initial[0].track_id
    t1_id = initial[1].track_id
    by_id = {t.track_id: t for t in initial}

    # Feed detections in the same order d0_emb, d1_emb so both old tracks are present.
    out = tracker.step(boxes, [d0_emb, d1_emb])

    # Both original tracks should find a feasible match (cross assignment) and
    # no duplicate new track should be spawned from the already-matched detections.
    assert len(out) == 2
    assert {t.track_id for t in out} == initial_ids
    assert all(t.age == 0 and t.hits == 2 for t in out)
    assert np.allclose(by_id[t0_id].appearance, d1_emb)
    assert np.allclose(by_id[t1_id].appearance, d0_emb)


def test_gated_assignment_still_rejects_over_gate_pairs():
    tracker = MultiObjectTracker(max_age=5, min_hits=2, cost_gate=0.7, appearance_weight=1.0)
    boxes = [(0.0, 0.0, 20.0, 20.0)]
    tracker.step(boxes, [np.array([0.0, 0.0])])
    original_id = tracker.tracks[0].track_id

    # L2 distance is 5.0, far above gate=0.7: must not match.
    out = tracker.step(boxes, [np.array([0.0, 5.0])])
    assert len(out) == 2
    orig = next(t for t in out if t.track_id == original_id)
    assert orig.age == 1 and orig.hits == 0
