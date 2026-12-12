"""地貌会诊助手验收测试。

覆盖题目全部硬指标：
- 800,000 图格 / 28 个封样区域 / 确定性种子；
- 28 个封样区域去重（56 条扫描记录 → 28 区，每区 2 条重复测带，只开一案）；
- 首批 12 案唯一且顺序与逐带单独预测完全一致，后验偏差 ≤ 0.0003；
- 四核（4 路线程分块 / 4 进程池）筛选 < 1 秒；
- 离线空区 45,000 格打包成唯一一个整席专席，且绝不进入未知地貌申请；
- 专家接受 → 实物复核预约的状态机闸门；
- run_consultation 端到端报告通过；
- Web 控制台 /api/consult/* 路由与静态资源可用。
"""

import gzip
import http.client
import json
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from fleetbayes.consult import (
    FIRST_BATCH_SIZE,
    N_CELLS,
    N_REGIONS,
    POSTERIOR_TOLERANCE,
    SCREEN_TIME_BUDGET,
    ConsultAssistant,
    ConsultLake,
    ConsultWorkflowError,
    dedupe_region_cases,
    lake_scan_records,
    run_consultation,
)
from fleetbayes.webapp import Session, make_handler

EXPECTED_ORDER = [2, 9, 16, 23, 26, 27, 1, 3, 5, 4, 7, 15]
NOVEL_REGIONS = [2, 9, 16, 23, 26]
GAP_REGIONS = list(range(21, 28))
N_VALID_CELLS = 560_000
N_GAP_CELLS = 45_000
N_SCAN_RECORDS = 56


@pytest.fixture(scope="module")
def lake():
    return ConsultLake()


@pytest.fixture
def assistant(lake):
    aux = ConsultAssistant(lake, workers=4, backend="threads", auto_build=False)
    try:
        yield aux
    finally:
        aux.close()


def test_scale_and_fixed_deterministic_geometry():
    first = ConsultLake()
    second = ConsultLake()
    assert first.n_cells == N_CELLS == 800_000
    assert (first.height, first.width) == (800, 1000)
    assert first.n_regions == N_REGIONS == 28
    assert first.valid_cells.size == N_VALID_CELLS
    assert first.gap_cells.size == N_GAP_CELLS
    assert first.offline_gap.region_ids == GAP_REGIONS
    assert first.offline_gap.planned_band_ids == ["BAND-D3"]
    # 固定种子：两次构建逐位一致，评测可复现排序。
    np.testing.assert_array_equal(first.x, second.x)
    np.testing.assert_array_equal(first.valid_cells, second.valid_cells)
    np.testing.assert_array_equal(first.gap_cells, second.gap_cells)
    # 离线空区与有效观测格严格不相交。
    assert np.intersect1d(first.gap_cells, first.valid_cells).size == 0


def test_dedup_28_sealed_regions_from_56_scan_records(lake):
    report = lake.dedup_report()
    assert report["sealed_regions"] == 28
    assert report["scan_region_records"] == N_SCAN_RECORDS
    assert report["distinct_regions_with_evidence"] == 28
    assert report["duplicate_scan_records"] == 28
    assert sorted(report["repeated_band_regions"]) == list(range(28))
    assert report["cases_before_dedup"] == 56
    assert report["cases_after_dedup"] == 28

    merged = dedupe_region_cases(lake_scan_records(lake))
    assert set(merged) == set(range(28))
    for rid, info in merged.items():
        assert info["scan_count"] == 2
        assert len(info["band_ids"]) == 2
        assert len(set(info["band_ids"])) == 2
        assert info["boats"]
    # 每区恰好被一对重复测带扫过。
    assert lake.region_band_ids[2] == ["BAND-A1", "BAND-A2"]
    assert lake.region_band_ids[23] == ["BAND-D1", "BAND-D2"]


def test_parallel_screen_matches_standalone_and_exact_order(lake, assistant):
    equiv = assistant.compare_with_standalone()
    assert equiv["n_compared_cells"] == N_VALID_CELLS
    assert equiv["posterior_gap"] <= POSTERIOR_TOLERANCE
    assert equiv["unknown_gap"] <= POSTERIOR_TOLERANCE
    assert equiv["within_tolerance"] is True
    assert equiv["order_match"] is True

    batch = assistant.build_first_batch(FIRST_BATCH_SIZE)
    assert len(batch) == FIRST_BATCH_SIZE == 12
    assert [c.case_id for c in batch] == [f"CONS-{i:03d}" for i in range(1, 13)]
    assert len(set(batch.region_ids)) == 12
    assert batch.region_ids == EXPECTED_ORDER
    assert batch.region_ids == equiv["standalone_order"][:12]
    assert batch.region_ids == equiv["parallel_order"][:12]

    top5 = [c.region_id for c in batch[:5]]
    assert top5 == NOVEL_REGIONS
    assert all(c.unknown_prob > 0.99 for c in batch[:5])
    # 入选案都必须确有观测证据。
    assert all(c.n_valid_cells >= 1 and c.band_ids for c in batch)


def test_four_core_screen_under_one_second(lake):
    aux = ConsultAssistant(lake, workers=4, backend="threads", auto_build=False)
    try:
        t0 = time.perf_counter()
        batch = aux.build_first_batch(FIRST_BATCH_SIZE)
        elapsed = time.perf_counter() - t0
    finally:
        aux.close()
    assert len(batch) == 12
    assert batch.route == "four-core-threads-4"
    assert batch.screen_seconds < SCREEN_TIME_BUDGET
    assert elapsed < SCREEN_TIME_BUDGET


def test_process_pool_backend_also_matches_standalone(lake):
    aux = ConsultAssistant(lake, workers=4, backend="process", auto_build=False)
    try:
        assert aux.backend == "process"
        equiv = aux.compare_with_standalone()
        assert equiv["posterior_gap"] <= POSTERIOR_TOLERANCE
        assert equiv["order_match"] is True
        batch = aux.build_first_batch(12)
        assert batch.region_ids == EXPECTED_ORDER
        assert batch.route == "four-core-process-pool"
    finally:
        aux.close()


def test_offline_gap_is_one_full_seat_never_geo_application(lake, assistant):
    batch = assistant.push_to_experts(FIRST_BATCH_SIZE)
    offline = batch.offline_case
    assert offline is not None
    assert offline.case_id == "CONS-OFFLINE-01"
    assert offline.kind == "offline_gap_batch"
    assert offline.n_gap_cells == N_GAP_CELLS
    assert offline.region_ids == GAP_REGIONS
    assert offline.slots == 1
    assert offline.seat == "offline-gap-full-seat"
    assert offline.unknown_prob is None
    assert offline.status == "pushed"

    geo_cases = list(batch)
    assert len(geo_cases) == 12
    assert all(c.kind == "unknown_geomorphology" for c in geo_cases)
    assert all(c.region_id is not None and c.n_valid_cells > 0 for c in geo_cases)
    # 离线空区格点从不进入有效格评分集合。
    assert not np.isin(lake.gap_cells, lake.valid_cells).any()
    # 状态载荷里地理案 12 份、离线专席恰好 1 份且相互独立。
    payload = assistant.state_dict()
    assert len(payload["cases"]) == 12
    assert payload["offline_case"]["case_id"] == "CONS-OFFLINE-01"
    assert all(c["kind"] == "unknown_geomorphology" for c in payload["cases"])


def test_workflow_gate_requires_accept_before_review(lake, assistant):
    assistant.push_to_experts()
    first = assistant.cases[0]
    second = assistant.cases[1]

    with pytest.raises(ConsultWorkflowError):
        assistant.schedule_field_review(first.case_id)

    accepted = assistant.accept_case(first.case_id, expert="验收专家")
    assert accepted.status == "accepted"
    assert accepted.expert == "验收专家"
    assert accepted.accepted_at

    review = assistant.schedule_field_review(first.case_id)
    assert review["review_id"].startswith("REV-")
    assert review["case_id"] == first.case_id
    assert first.status == "review_scheduled"

    # 已调度案重复接受是幂等的。
    assert assistant.accept_case(first.case_id).status == "review_scheduled"
    # 其他未接受案件仍然不能约诊。
    with pytest.raises(ConsultWorkflowError):
        assistant.schedule_field_review(second.case_id)

    # 离线整席专席走同一道闸门。
    offline_id = assistant.offline_case.case_id
    with pytest.raises(ConsultWorkflowError):
        assistant.schedule_field_review(offline_id)
    assistant.accept_case(offline_id, expert="值班地貌专家")
    offline_review = assistant.schedule_field_review(offline_id)
    assert offline_review["region_ids"] == GAP_REGIONS
    assert assistant.offline_case.status == "review_scheduled"


def test_reset_workflow_returns_all_cases_to_pushed(lake, assistant):
    batch = assistant.push_to_experts()
    assistant.accept_case(batch[0].case_id)
    assistant.schedule_field_review(batch[0].case_id)

    reset_batch = assistant.reset_workflow()
    assert len(reset_batch) == 12
    assert reset_batch.region_ids == EXPECTED_ORDER
    assert all(c.status == "pushed" for c in reset_batch)
    assert assistant.offline_case.status == "pushed"


def test_state_dict_is_json_serializable(lake, assistant):
    assistant.push_to_experts()
    payload = assistant.state_dict()
    text = json.dumps(payload, ensure_ascii=False)
    assert "CONS-001" in text
    assert payload["constants"]["n_workers"] == 4
    assert payload["equivalence"]["order_match"] is True
    assert len(payload["ranking"]) == 28
    assert set(payload["workflow"]) == {"accepted", "scheduled"}


def test_run_consultation_end_to_end_report_passes():
    report = run_consultation(workers=4, verbose=False)
    assert report["passed"] is True
    assert report["n_cells"] == N_CELLS
    assert report["n_sealed_regions"] == N_REGIONS
    assert report["n_cases"] == 12
    assert report["n_offline_cases"] == 1
    assert report["posterior_gap"] <= POSTERIOR_TOLERANCE
    assert report["order_match"] is True
    assert report["screen_seconds"] < SCREEN_TIME_BUDGET
    assert report["region_order"] == EXPECTED_ORDER
    assert report["dedup"]["scan_region_records"] == 56
    assert report["dedup"]["cases_after_dedup"] == 28
    assert all(check["ok"] for check in report["checks"])


def _http_request(port, method, path, body=None, decompress=True):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    conn.request(method, path, body=json.dumps(body) if body is not None else None,
                 headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    encoding = resp.getheader("Content-Encoding")
    conn.close()
    if decompress and encoding == "gzip":
        raw = gzip.decompress(raw)
    return resp.status, raw


def test_web_console_consult_routes_and_static_assets():
    session = Session(n_workers=4)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(session))
    port = httpd.server_address[1]
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()
    try:
        status, raw = _http_request(port, "GET", "/api/consult/state")
        assert status == 200
        state = json.loads(raw.decode("utf-8"))
        assert state["constants"]["n_cells"] == 800_000
        assert state["constants"]["backend"] == "threads"
        assert len(state["cases"]) == 12
        assert state["cases"][0]["case_id"] == "CONS-001"
        assert state["offline_case"]["case_id"] == "CONS-OFFLINE-01"
        cid = state["cases"][0]["case_id"]

        # 闸门：未接受先约诊必须返回 400。
        status, raw = _http_request(
            port, "POST", "/api/consult/schedule", {"case_id": cid}
        )
        assert status == 400
        assert "error" in json.loads(raw.decode("utf-8"))

        # 专家接受。
        status, raw = _http_request(
            port, "POST", "/api/consult/accept",
            {"case_id": cid, "expert": "HTTP 验收专家"},
        )
        assert status == 200
        accepted = json.loads(raw.decode("utf-8"))
        assert accepted["cases"][0]["status"] == "accepted"
        assert accepted["cases"][0]["expert"] == "HTTP 验收专家"

        # 接受后约实物复核成功。
        status, raw = _http_request(
            port, "POST", "/api/consult/schedule", {"case_id": cid}
        )
        assert status == 200
        scheduled = json.loads(raw.decode("utf-8"))
        assert scheduled["cases"][0]["status"] == "review_scheduled"
        assert scheduled["cases"][0]["review"]["review_id"].startswith("REV-")

        # 离线专席也能在控制台走接受 → 约诊。
        oid = state["offline_case"]["case_id"]
        status, _ = _http_request(
            port, "POST", "/api/consult/accept", {"case_id": oid}
        )
        assert status == 200
        status, raw = _http_request(
            port, "POST", "/api/consult/schedule", {"case_id": oid}
        )
        assert status == 200
        offline_scheduled = json.loads(raw.decode("utf-8"))
        assert offline_scheduled["offline_case"]["status"] == "review_scheduled"

        # 未知案号 → 400。
        status, _ = _http_request(
            port, "POST", "/api/consult/accept", {"case_id": "CONS-999"}
        )
        assert status == 400

        # 重置回到全部待接受。
        status, raw = _http_request(port, "POST", "/api/consult/reset", {})
        assert status == 200
        reset_state = json.loads(raw.decode("utf-8"))
        assert all(c["status"] == "pushed" for c in reset_state["cases"])
        assert reset_state["offline_case"]["status"] == "pushed"

        # 静态资源：会诊脚本与首页（含会诊区块和脚本引用）。
        status, js = _http_request(port, "GET", "/consult.js", decompress=False)
        assert status == 200
        assert b"data-consult-act" in js
        status, html = _http_request(port, "GET", "/", decompress=False)
        assert status == 200
        html_text = html.decode("utf-8")
        assert "地貌会诊助手" in html_text
        assert "consult.js" in html_text
        # 案件数据由 /api/consult/state 经 consult.js 渲染，首屏表格为空壳。
        assert 'id="consult-table"' in html_text
        assert "<tbody></tbody>" in html_text
    finally:
        httpd.shutdown()
        httpd.server_close()
        session.close()
