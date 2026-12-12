"""Rotating-dropout fault-tolerance verification protocol."""

import numpy as np

from .engine import Simulation

TOLERANCE = 5e-4


def rotating_schedule(step, n_boats):
    """Boats A, B, C take turns sitting out one global step each."""
    absent = step % n_boats
    return [b != absent for b in range(n_boats)]


def run_verification(lake, pool=None, tolerance=TOLERANCE, verbose=True):
    sim = Simulation(lake, pool)
    ref_stats = sim.centralized_stats()

    log = []
    for step in range(lake.n_steps):
        schedule = rotating_schedule(step, lake.n_boats)
        frame = sim.advance(schedule)
        gap = sim.max_score_gap(frame, ref_stats)
        absent = step % lake.n_boats
        log.append(
            {
                "step": step + 1,
                "absent": lake.boat_names[absent],
                "gap": gap,
                "within_tolerance": gap <= tolerance,
            }
        )
        if verbose:
            print(
                f"第 {step + 1} 步  空席 {lake.boat_names[absent]}  "
                f"对集中参考最大得分差 {gap:.6f}"
            )

    final_frame = sim.restore_all()
    final_gap = sim.max_score_gap(final_frame, ref_stats)
    stat_gap = max(
        float(np.abs(a - b).max())
        for a, b in zip(sim.global_stats, ref_stats)
    )
    result = {
        "n_held_regions": len(lake.held_regions),
        "n_classes": lake.n_classes,
        "tolerance": tolerance,
        "per_step": log,
        "restore_gap": final_gap,
        "restore_stats_gap": stat_gap,
        "passed": final_gap <= tolerance and stat_gap <= tolerance,
        "held_accuracy": final_frame["held_accuracy"],
    }
    if verbose:
        print(
            f"恢复补传后  {len(lake.held_regions)} 个留出区 × "
            f"{lake.n_classes} 类  最大得分差 {final_gap:.6f}"
            f"（阈值 {tolerance}），统计量差 {stat_gap:.2e}"
        )
        print("结论：", "通过" if result["passed"] else "未通过")
    return result
