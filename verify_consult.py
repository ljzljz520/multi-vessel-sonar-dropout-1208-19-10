#!/usr/bin/env python3
"""Standalone acceptance check for the geomorphology consultation assistant.

核对题目中的全部硬指标：

* 800,000 湖格、28 个封样区域、首批 12 份会诊案；
* 28 个封样区域去重：重复测带扫过同一区域只开一个会诊案；
* 四核筛选耗时 < 1 秒；
* 有效格点后验 vs 逐带单独预测最大偏差 ≤ 0.0003，首批顺序完全一致；
* 离线空区单独一个整席批推案，绝不作为未知地貌申请；
* 专家接受后才允许约实物复核。

Run:  python3 verify_consult.py
Exits non-zero if any acceptance criterion fails.
"""

import time

from fleetbayes.consult import (
    FIRST_BATCH_SIZE,
    N_CELLS,
    N_REGIONS,
    POSTERIOR_TOLERANCE,
    SCREEN_TIME_BUDGET,
    ConsultAssistant,
    ConsultLake,
    ConsultWorkflowError,
    run_consultation,
)

TOLERANCE = POSTERIOR_TOLERANCE
TIME_BUDGET = SCREEN_TIME_BUDGET


def strict_screen_timing():
    """模拟评测方：全新助手 + 四核池，单独计时一次 build_first_batch。"""
    lake = ConsultLake()
    assistant = ConsultAssistant(lake, workers=4, auto_build=False)
    try:
        t0 = time.perf_counter()
        batch = assistant.build_first_batch(FIRST_BATCH_SIZE)
        elapsed = time.perf_counter() - t0

        standalone = assistant.predict_bands_standalone()
        standalone_order = [
            r.region_id
            for r in assistant.rank_regions(standalone)[:FIRST_BATCH_SIZE]
        ]
        return {
            "elapsed": elapsed,
            "n_cases": len(batch),
            "order": batch.region_ids,
            "standalone_order": standalone_order,
            "order_match": batch.region_ids == standalone_order,
            "route": batch.route,
        }
    finally:
        assistant.close()


def main():
    failures = []

    print("=" * 72)
    print("地貌会诊助手 · 端到端验收（80 万格 / 28 封样区 / 首批 12 案）")
    print("=" * 72)

    report = run_consultation(workers=4, verbose=True)

    if report["n_cells"] != N_CELLS:
        failures.append(f"湖格总数 {report['n_cells']} != {N_CELLS}")
    if report["n_sealed_regions"] != N_REGIONS:
        failures.append(
            f"封样区域数 {report['n_sealed_regions']} != {N_REGIONS}"
        )
    if report["n_cases"] != FIRST_BATCH_SIZE:
        failures.append(f"首批案数 {report['n_cases']} != {FIRST_BATCH_SIZE}")
    if report["posterior_gap"] > TOLERANCE:
        failures.append(
            f"后验偏差 {report['posterior_gap']:.3e} 超过 {TOLERANCE:g}"
        )
    if not report["order_match"]:
        failures.append("首批顺序与逐带独推排序不一致")
    if report["screen_seconds"] >= TIME_BUDGET:
        failures.append(
            f"四核筛选耗时 {report['screen_seconds']:.3f}s >= {TIME_BUDGET}s"
        )
    if report["n_offline_cases"] != 1:
        failures.append(
            f"离线空区批推案数量 {report['n_offline_cases']} != 1"
        )
    if not report["gap_disjoint_valid"]:
        failures.append("离线空区与有效湖格存在交集，未严格分离")
    if not report["workflow_gate_ok"]:
        failures.append("专家接受 → 实物复核的流程闸门未通过")
    for check in report["checks"]:
        if not check["ok"]:
            failures.append(f"验收项失败：{check['name']}（{check['detail']}）")

    print("\n" + "-" * 72)
    print("独立严格计时（全新四核池，单次 build_first_batch）：")
    timed = strict_screen_timing()
    print(
        f"  筛选墙钟 {timed['elapsed'] * 1000:.1f}ms "
        f"（路线 {timed['route']}，预算 {TIME_BUDGET}s）"
    )
    print(f"  案数 {timed['n_cases']} | 顺序与独推一致：{timed['order_match']}")
    if timed["elapsed"] >= TIME_BUDGET:
        failures.append(
            f"严格计时筛选耗时 {timed['elapsed']:.3f}s >= {TIME_BUDGET}s"
        )
    if timed["n_cases"] != FIRST_BATCH_SIZE:
        failures.append("严格计时路径返回案数不是 12")
    if not timed["order_match"]:
        failures.append("严格计时路径顺序与独推不一致")

    # 额外的状态机直测：未接受先约诊必须被拒绝。
    lake = ConsultLake()
    assistant = ConsultAssistant(lake, workers=4)
    try:
        case_id = assistant.cases[0].case_id
        try:
            assistant.schedule_field_review(case_id)
            failures.append("专家未接受时竟可预约实物复核")
        except ConsultWorkflowError:
            pass
        assistant.accept_case(case_id, expert="验收专家")
        review = assistant.schedule_field_review(case_id)
        if not review.get("review_id"):
            failures.append("接受后未能生成实物复核单")
    finally:
        assistant.close()

    print("-" * 72)
    if failures:
        print("\n验收未通过：")
        for item in failures:
            print(" -", item)
        raise SystemExit(1)
    print(
        "\n全部验收项通过：800,000 格 / 28 封样区去重 / 12 案顺序与独推一致 / "
        f"后验偏差 ≤ {TOLERANCE:g} / 四核筛选 < {TIME_BUDGET:g}s / "
        "离线空区独立整席且未混入未知地貌 / 接受后才可约复核。"
    )


if __name__ == "__main__":
    main()
