"""Determinism, aggregation, drop-out mechanics and tolerance tests."""

import numpy as np

from fleetbayes import gnb
from fleetbayes.engine import Simulation
from fleetbayes.lake import Lake


def _two_lakes():
    return Lake(seed=7), Lake(seed=7)


def test_deterministic_same_seed():
    a, b = _two_lakes()
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.labels, b.labels)
    for s in range(a.n_steps):
        for boat in range(a.n_boats):
            np.testing.assert_array_equal(
                a.batch_cells[s][boat], b.batch_cells[s][boat]
            )


def test_distributed_merge_equals_centralized():
    lake = Lake(seed=11)
    sim = Simulation(lake)
    ref = sim.centralized_stats()

    for s in range(lake.n_steps):
        sim.advance()
    for got, exp in zip(sim.global_stats, ref):
        np.testing.assert_allclose(got, exp, rtol=0, atol=1e-8)
    assert sim.max_score_gap() <= 5e-4


def test_offline_contributes_nothing_and_keeps_backlog():
    lake = Lake(seed=3)
    sim = Simulation(lake)

    sim.set_online(1, False)
    frame = sim.advance()

    # Boat B's stats never reached the server; A and C did.
    merged = sim.global_stats[0].sum()
    expected = (
        lake.batch(0, 0)[1].size + lake.batch(0, 2)[1].size
    )
    assert merged == expected
    assert sim.boats[1].queued_steps == [0]
    assert frame["boat_queued"][1] == 1
    assert frame["boat_online"][1] is False

    # Restore: backlog flushes on the next step, total equals two full steps.
    sim.set_online(1, True)
    restored_frame = sim.advance()
    assert sim.boats[1].queued_steps == []
    assert any("恢复补传" in e for e in restored_frame["events"])
    total = sim.global_stats[0].sum()
    expected_two_steps = sum(
        lake.batch(s, b)[1].size for s in range(2) for b in range(3)
    )
    assert total == expected_two_steps
    assert sim.boats[1].queued_steps == []


def test_restore_converges_to_centralized_within_tolerance():
    lake = Lake(seed=5)
    sim = Simulation(lake)
    ref = sim.centralized_stats()

    # Boat A offline for steps 0 and 1, restored at step 2.
    sim.set_online(0, False)
    sim.advance()
    sim.advance()
    assert sim.boats[0].queued_steps == [0, 1]
    sim.set_online(0, True)
    for s in range(2, lake.n_steps):
        sim.advance()
    sim.restore_all()

    stat_gap = max(
        float(np.abs(a - b).max())
        for a, b in zip(sim.global_stats, ref)
    )
    assert stat_gap < 1e-8
    assert sim.max_score_gap() <= 5e-4


def test_18_held_regions_and_score_shape():
    lake = Lake()
    assert len(lake.held_regions) == 18
    sim = Simulation(lake)
    frame = sim.frames[0]
    assert frame["region_scores"].shape == (lake.n_regions, lake.n_classes)
    non_held = np.setdiff1d(np.arange(lake.n_regions), lake.held_regions)
    assert np.all(frame["region_scores"][non_held] == 0.0)
    assert np.all(frame["region_scores"][lake.held_regions] > 0)


def test_probabilities_sum_to_one():
    lake = Lake(seed=9)
    sim = Simulation(lake)
    proba = sim.predict_grid()
    assert proba.shape == (lake.n_cells, lake.n_classes)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-10)


def test_gnb_stats_additivity():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 4))
    y = rng.integers(0, 3, size=200)
    full = gnb.empty_stats(3, 4)
    gnb.accumulate(full, x, y, 3)
    parts = gnb.empty_stats(3, 4)
    for sl in (slice(0, 70), slice(70, 130), slice(130, 200)):
        gnb.accumulate(parts, x[sl], y[sl], 3)
    for a, b in zip(full, parts):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_reset_clears_state():
    lake = Lake(seed=2)
    sim = Simulation(lake)
    sim.advance()
    assert sim.step == 1
    sim2 = Simulation(lake)
    assert sim2.step == 0
    assert len(sim2.frames) == 1
