#!/usr/bin/env python3
"""Standalone acceptance check: rotating dropout, tolerance and timing.

Run:  python3 verify_acceptance.py
Exits non-zero if any acceptance criterion fails.
"""

import time

from fleetbayes.bench import run_benchmark
from fleetbayes.lake import Lake
from fleetbayes.parallel import WorkerPool
from fleetbayes.verify import run_verification

TOLERANCE = 5e-4
TIME_BUDGET = 6.0


def main():
    failures = []

    lake = Lake()
    print(f"湖格 {lake.n_cells:,} | 船 {lake.n_boats} | 步 {lake.n_steps} | "
          f"留出区 {len(lake.held_regions)} | 类别 {lake.n_classes}")
    if lake.n_cells != 360_000:
        failures.append("湖格总数不是 360000")
    if len(lake.held_regions) != 18:
        failures.append("留出区数量不是 18")

    pool = WorkerPool(lake, n_workers=4)
    try:
        result = run_verification(lake, pool)
    finally:
        pool.close()

    if len(result["per_step"]) != 6:
        failures.append("没有连续推进 6 步")
    absent_seq = [r["absent"] for r in result["per_step"]]
    if absent_seq != ["船A", "船B", "船C", "船A", "船B", "船C"]:
        failures.append(f"空席顺序不是三船轮流: {absent_seq}")
    for r in result["per_step"]:
        if r["gap"] > TOLERANCE:
            failures.append(
                f"第 {r['step']} 步得分差 {r['gap']} 超过 {TOLERANCE}"
            )
    if result["restore_gap"] > TOLERANCE:
        failures.append(
            f"恢复后得分差 {result['restore_gap']} 超过 {TOLERANCE}"
        )

    t0 = time.perf_counter()
    report = run_benchmark(workers=4, verbose=False)
    wall = time.perf_counter() - t0
    if report["total_seconds"] >= TIME_BUDGET:
        failures.append(
            f"四核耗时 {report['total_seconds']:.3f}s 超过 {TIME_BUDGET}s"
        )

    print(f"\n独立复测墙钟 {wall:.3f}s（含数据生成与基准全过程）")
    if failures:
        print("\n验收未通过：")
        for f in failures:
            print(" -", f)
        raise SystemExit(1)
    print("\n全部验收项通过：18 区 × 5 类得分差 ≤ 0.0005，四核 < 6s。")


if __name__ == "__main__":
    main()
