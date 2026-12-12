"""End-to-end rotating-dropout verification and the 4-core performance budget."""

import numpy as np

from fleetbayes.bench import TIME_BUDGET, run_benchmark
from fleetbayes.engine import Simulation
from fleetbayes.lake import Lake
from fleetbayes.parallel import WorkerPool
from fleetbayes.verify import rotating_schedule, run_verification


def test_rotating_schedule_rotates_each_boat():
    flags = [rotating_schedule(s, 3) for s in range(6)]
    absent = [[i for i, on in enumerate(f) if not on][0] for f in flags]
    assert absent == [0, 1, 2, 0, 1, 2]
    assert all(sum(f) == 2 for f in flags)


def test_six_steps_three_boats_18_regions_tolerance():
    lake = Lake()
    assert lake.n_cells == 360_000
    pool = WorkerPool(lake, n_workers=4)
    try:
        result = run_verification(lake, pool, verbose=False)
    finally:
        pool.close()

    assert result["n_held_regions"] == 18
    assert len(result["per_step"]) == 6
    assert result["tolerance"] == 5e-4
    # Restore/catch-up must reproduce the centralized reference exactly.
    assert result["restore_stats_gap"] < 1e-8
    assert result["restore_gap"] <= 5e-4
    assert result["passed"] is True


def test_parallel_matches_serial_prediction():
    lake = Lake(seed=13)
    serial = Simulation(lake, pool=None)
    ref = serial.predict_grid()
    pool = WorkerPool(lake, n_workers=4)
    try:
        par = pool.predict_proba(lake.n_cells, *serial.model_params())
    finally:
        pool.close()
    np.testing.assert_allclose(ref, par, rtol=0, atol=1e-12)


def test_performance_budget_360k_four_cores():
    report = run_benchmark(workers=4, verbose=False)
    assert report["n_cells"] == 360_000
    assert report["verification_passed"] is True
    assert report["total_seconds"] < TIME_BUDGET
