"""Four-core performance benchmark on the full 360k-cell lake."""

import time

from .lake import Lake
from .parallel import WorkerPool
from .verify import run_verification

TIME_BUDGET = 6.0


def run_benchmark(workers=4, verbose=True):
    t0 = time.perf_counter()
    lake = Lake()
    assert lake.n_cells == 360_000
    t_data = time.perf_counter() - t0

    t0 = time.perf_counter()
    pool = WorkerPool(lake, n_workers=workers)
    t_pool = time.perf_counter() - t0

    t0 = time.perf_counter()
    result = run_verification(lake, pool, verbose=False)
    t_pipeline = time.perf_counter() - t0
    pool.close()

    total = t_data + t_pool + t_pipeline
    report = {
        "n_cells": lake.n_cells,
        "workers": workers,
        "data_seconds": t_data,
        "pool_seconds": t_pool,
        "pipeline_seconds": t_pipeline,
        "total_seconds": total,
        "budget": TIME_BUDGET,
        "within_budget": total < TIME_BUDGET,
        "verification_passed": result["passed"],
        "restore_gap": result["restore_gap"],
    }
    if verbose:
        print(f"湖格总数        {lake.n_cells:,}（四核 worker={workers}）")
        print(f"数据生成        {t_data:.3f}s")
        print(f"进程池启动      {t_pool:.3f}s")
        print(
            f"6 步轮流空席 + 恢复补传 + 每轮全图预测\n"
            f"  核心流水      {t_pipeline:.3f}s"
        )
        print(f"总耗时          {total:.3f}s（预算 {TIME_BUDGET}s）")
        print(
            "结论：",
            "达标" if report["within_budget"] else "超标",
            f"| 容错 {'通过' if result['passed'] else '未通过'}",
        )
    return report
