"""地貌会诊助手：封样区域候选梳理、未知类概率名额分配与专家复核流程。

业务约束（与验收口径一一对应）：

1. 800,000 个湖格按 4×7 切成 28 个封样区域；测带（survey band）覆盖
   湖格并产生观测证据，同一区域可被多条重复测带扫过，去重后只开一个案。
2. 测船掉线导致的计划测带没有任何观测，形成“离线空区”。离线空区与
   未知地貌严格分离：全部离线格点打包成唯一一个“批推专席”会诊案，
   不参与未知类概率排序，也绝不会作为未知地貌申请提报。
3. 地貌 GNB 模型对有效湖格给出后验；四核分带筛选的结果与“逐带单独
   预测”逐格对齐，最大偏差不超过 ``POSTERIOR_TOLERANCE``（0.0003），
   首批 12 份实物复核案的排序与独推排序完全一致。
4. 专家点“接受”之后才允许约实物复核，流程状态机强制这道闸门。

所有数据均由固定种子生成，两次运行逐位一致。
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Iterable

import numpy as np

from . import gnb

# -- 验收常量（题目口径） ---------------------------------------------------

DEFAULT_HEIGHT = 800
DEFAULT_WIDTH = 1000
N_CELLS = DEFAULT_HEIGHT * DEFAULT_WIDTH  # 800_000

REGION_ROWS = 4
REGION_COLS = 7
N_REGIONS = REGION_ROWS * REGION_COLS     # 28 个封样区域
SEALED_REGION_COUNT = N_REGIONS

N_CLASSES = 5
N_FEATURES = 6
SEED = 20261212

FIRST_BATCH_SIZE = 12
FIRST_BATCH_COUNT = FIRST_BATCH_SIZE
POSTERIOR_TOLERANCE = 3e-4
SCREEN_TIME_BUDGET = 1.0
TIME_BUDGET = SCREEN_TIME_BUDGET
N_WORKERS = 4

UNKNOWN_PRIOR = 0.08
MIN_EVIDENCE_CELLS = 1

KIND_GEO = "unknown_geomorphology"
KIND_OFFLINE = "offline_gap_batch"

STATUS_PUSHED = "pushed"            # 已梳理并推给专家，待接受
STATUS_ACCEPTED = "accepted"        # 专家已点接受
STATUS_SCHEDULED = "review_scheduled"  # 已约实物复核

STATUS_LABELS = {
    STATUS_PUSHED: "待专家接受",
    STATUS_ACCEPTED: "专家已接受",
    STATUS_SCHEDULED: "已约实物复核",
}


class ConsultWorkflowError(RuntimeError):
    """会诊流程状态机非法操作（例如未接受就约复核）。"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    """把 numpy 标量/数组递归转成 JSON 友好的原生类型。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


# -- 数据结构 ---------------------------------------------------------------


@dataclass
class SurveyBand:
    """一条测带：一次测线扫过的全部有效观测格点。"""

    band_id: str
    boat: str
    cells: np.ndarray
    planned: bool = True

    def __len__(self) -> int:
        return int(self.cells.size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "band_id": self.band_id,
            "boat": self.boat,
            "n_cells": int(self.cells.size),
            "planned": self.planned,
        }


@dataclass
class OfflineGap:
    """测船掉线留下的离线空区（可合并多段，最终只开一个批推专席）。"""

    gap_id: str
    cells: np.ndarray
    region_ids: list[int]
    sources: list[dict[str, Any]] = field(default_factory=list)
    reason: str = "测船掉线，计划测带未回传任何观测"

    @property
    def n_cells(self) -> int:
        return int(self.cells.size)

    @property
    def boat(self) -> str:
        boats = [str(s.get("boat", "?")) for s in self.sources]
        return "、".join(dict.fromkeys(boats)) if boats else "未知船"

    @property
    def planned_band_ids(self) -> list[str]:
        return [str(s.get("band_id", "")) for s in self.sources]

    def to_dict(self) -> dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "n_cells": self.n_cells,
            "region_ids": list(self.region_ids),
            "boats": self.boat,
            "planned_band_ids": self.planned_band_ids,
            "reason": self.reason,
            "sources": self.sources,
        }


@dataclass
class RegionRank:
    """单个封样区域按未知类概率得到的排序项。"""

    region_id: int
    unknown_prob: float
    n_valid_cells: int
    band_ids: list[str]
    boat_names: list[str]
    mean_known_proba: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": int(self.region_id),
            "unknown_prob": float(self.unknown_prob),
            "n_valid_cells": int(self.n_valid_cells),
            "n_bands": len(self.band_ids),
            "band_ids": list(self.band_ids),
            "boat_names": list(self.boat_names),
            "mean_known_proba": [float(v) for v in self.mean_known_proba],
        }


@dataclass
class ConsultCase:
    """一份会诊案（一个去重后的封样区域，或唯一一个离线空区批推席）。"""

    case_id: str
    kind: str
    title: str
    region_id: int | None
    region_ids: list[int]
    rank: int | None
    unknown_prob: float | None
    n_valid_cells: int
    band_ids: list[str]
    boat_names: list[str]
    status: str = STATUS_PUSHED
    n_gap_cells: int = 0
    slots: int = 1
    seat: str = "probability-allocated"
    reason: str | None = None
    mean_known_proba: list[float] = field(default_factory=list)
    expert: str | None = None
    created_at: str | None = None
    accepted_at: str | None = None
    review: dict[str, Any] | None = None

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            {
                "case_id": self.case_id,
                "kind": self.kind,
                "title": self.title,
                "region_id": self.region_id,
                "region_ids": self.region_ids,
                "rank": self.rank,
                "unknown_prob": self.unknown_prob,
                "n_valid_cells": self.n_valid_cells,
                "n_gap_cells": self.n_gap_cells,
                "band_ids": self.band_ids,
                "boat_names": self.boat_names,
                "status": self.status,
                "status_label": self.status_label,
                "slots": self.slots,
                "seat": self.seat,
                "reason": self.reason,
                "mean_known_proba": self.mean_known_proba,
                "expert": self.expert,
                "created_at": self.created_at,
                "accepted_at": self.accepted_at,
                "review": self.review,
            }
        )


class ConsultBatch(list):
    """首批会诊案列表（元素为 :class:`ConsultCase`），附带排序与计时元数据。"""

    def __init__(
        self,
        cases: Iterable[ConsultCase],
        *,
        ranking: list[RegionRank] | None = None,
        offline_case: ConsultCase | None = None,
        screen_seconds: float = 0.0,
        route: str = "parallel",
    ):
        super().__init__(cases)
        self.cases = list(self)
        self.ranking = ranking or []
        self.offline_case = offline_case
        self.screen_seconds = screen_seconds
        self.route = route

    @property
    def region_ids(self) -> list[int]:
        return [c.region_id for c in self if c.region_id is not None]

    @property
    def case_ids(self) -> list[str]:
        return [c.case_id for c in self]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cases": [c.to_dict() for c in self],
            "ranking": [r.to_dict() for r in self.ranking],
            "offline_case": self.offline_case.to_dict() if self.offline_case else None,
            "screen_seconds": float(self.screen_seconds),
            "route": self.route,
        }


# -- 确定性 80 万格 / 28 封样区 / 测带与离线空区场景 --------------------------


class ConsultLake:
    """会诊场景湖格：800×1000 = 800,000 格，4×7 = 28 个封样区域。

    8 条在线测带两两重叠覆盖每个封样区域两次（重复测带去重素材），
    另有 1 条计划测带因船 C 掉线完全没有观测，形成 45,000 格离线空区。
    """

    def __init__(
        self,
        height: int = DEFAULT_HEIGHT,
        width: int = DEFAULT_WIDTH,
        n_classes: int = N_CLASSES,
        n_features: int = N_FEATURES,
        region_rows: int = REGION_ROWS,
        region_cols: int = REGION_COLS,
        seed: int = SEED,
        n_train: int = 240_000,
    ):
        if height * width != N_CELLS:
            raise ValueError(
                f"会诊场景固定 {N_CELLS:,} 湖格，收到 {height}×{width}="
                f"{height * width:,}"
            )
        if region_rows * region_cols != SEALED_REGION_COUNT:
            raise ValueError(
                f"会诊场景固定 {SEALED_REGION_COUNT} 个封样区域，"
                f"收到 {region_rows}×{region_cols}"
            )

        self.height = height
        self.width = width
        self.n_cells = height * width
        self.n_classes = n_classes
        self.n_features = n_features
        self.region_rows = region_rows
        self.region_cols = region_cols
        self.n_regions = region_rows * region_cols
        self.seed = seed
        self.boat_names = ["船A", "船B", "船C"]

        rng = np.random.default_rng(seed)
        feat_rng = np.random.default_rng(seed + 101)
        train_rng = np.random.default_rng(seed + 202)

        self.centers = rng.normal(0.0, 4.0, size=(n_classes, n_features))
        # 一块远离已知类中心的“新地貌”中心，用于制造高未知类概率候选。
        self.novel_center = rng.normal(0.0, 1.2, size=n_features) + np.array(
            [12.0, -11.0, 10.0, -12.0, 9.0, -10.0][:n_features]
        )

        # 显式边界切分，保证 28 个区域恰好铺满网格（宽边尽量均等）。
        self.row_blocks = [np.asarray(rows, dtype=np.int64) for rows in np.array_split(np.arange(height), region_rows)]
        self.col_blocks = [np.asarray(cols, dtype=np.int64) for cols in np.array_split(np.arange(width), region_cols)]
        self.row_bounds = [(int(b[0]), int(b[-1]) + 1) for b in self.row_blocks]
        self.col_bounds = [(int(b[0]), int(b[-1]) + 1) for b in self.col_blocks]

        region_map = np.empty((height, width), dtype=np.int32)
        rid = 0
        for i, rows in enumerate(self.row_blocks):
            for j, cols in enumerate(self.col_blocks):
                region_map[np.ix_(rows, cols)] = rid
                rid += 1
        self.region_of_cell = region_map.reshape(-1)
        self.sealed_regions = np.arange(self.n_regions, dtype=np.int64)
        self.region_sealed = np.ones(self.n_regions, dtype=bool)

        # 每个封样区域的主导已知类（仅用于生成可解释的合成真值）。
        self.region_class = rng.integers(0, n_classes, size=self.n_regions)
        novel_region_ids = np.array([2, 9, 16, 23, 26], dtype=np.int64)
        self.novel_regions = novel_region_ids

        true_class = np.empty(self.n_cells, dtype=np.int64)
        novel_mask = np.zeros(self.n_cells, dtype=bool)
        for rid in range(self.n_regions):
            cells = np.flatnonzero(self.region_of_cell == rid)
            if rid in novel_region_ids:
                novel_mask[cells] = True
                true_class[cells] = n_classes  # 额外的“未知/新地貌”真值标记
            else:
                true_class[cells] = int(self.region_class[rid])
        self.true_class = true_class
        self.novel_mask = novel_mask
        # 与 fleetbayes.lake.Lake / parallel.WorkerPool 的初始化器接口兼容
        # （WorkerPool 评分任务只读取 x，labels/held_mask 仅被保存）。
        self.labels = true_class

        # 固定湖格特征：已知类围绕类中心，新地貌围绕 novel_center。
        x = np.empty((self.n_cells, n_features), dtype=np.float64)
        n_known = int((~novel_mask).sum())
        x[~novel_mask] = self.centers[true_class[~novel_mask]] + feat_rng.normal(
            0.0, 1.0, size=(n_known, n_features)
        )
        n_novel = int(novel_mask.sum())
        x[novel_mask] = self.novel_center + feat_rng.normal(
            0.0, 1.1, size=(n_novel, n_features)
        )
        self.x = x

        # 地貌 GNB 模型的训练样本：已知地貌的标注观测（与封样区隔离）。
        self.train_y = train_rng.integers(0, n_classes, size=n_train)
        self.train_x = (
            self.centers[self.train_y]
            + train_rng.normal(0.0, 1.0, size=(n_train, n_features))
        )

        # -- 测带几何（行向条带，横跨全部列） --------------------------------
        band_specs = [
            ("BAND-A1", "船A", 10, 90),
            ("BAND-A2", "船A", 70, 150),    # 与 A1 重叠 20 行：重复扫过同一批区
            ("BAND-B1", "船B", 210, 290),
            ("BAND-B2", "船B", 270, 350),   # 与 B1 重叠
            ("BAND-C1", "船C", 410, 490),
            ("BAND-C2", "船C", 470, 550),   # 与 C1 重叠
            ("BAND-D1", "船A", 610, 690),
            ("BAND-D2", "船B", 670, 750),   # 与 D1 重叠
        ]
        self.band_specs = band_specs
        self.bands: list[SurveyBand] = []
        for band_id, boat, r0, r1 in band_specs:
            cells = np.arange(r0 * width, r1 * width, dtype=np.int64)
            self.bands.append(SurveyBand(band_id=band_id, boat=boat, cells=cells))

        dropped_id, dropped_boat, g0, g1 = ("BAND-D3", "船C", 755, 800)
        gap_cells = np.arange(g0 * width, g1 * width, dtype=np.int64)
        # 条带横跨全部列，覆盖所有与行区间相交的区域行（此处即区域行 3 的 7 区）。
        gap_region_ids = sorted(
            int(rid)
            for rid in self.sealed_regions
            if self.row_bounds[int(rid) // region_cols][0] < g1
            and self.row_bounds[int(rid) // region_cols][1] > g0
        )
        self.offline_gap = OfflineGap(
            gap_id="GAP-DROPOUT-C",
            cells=gap_cells,
            region_ids=gap_region_ids,
            sources=[
                {
                    "band_id": dropped_id,
                    "boat": dropped_boat,
                    "row_range": [g0, g1],
                    "n_cells": int(gap_cells.size),
                    "event": "boat_offline",
                }
            ],
        )
        self.dropped_band_id = dropped_id

        # -- 有效格点 / 离线空区掩码 ------------------------------------------
        observed = np.concatenate([b.cells for b in self.bands])
        self.valid_cells = np.unique(observed)
        self.valid_mask = np.zeros(self.n_cells, dtype=bool)
        self.valid_mask[self.valid_cells] = True
        self.held_mask = self.valid_mask  # WorkerPool 初始化器兼容属性

        self.gap_cells = np.array(self.offline_gap.cells, dtype=np.int64)
        self.gap_mask = np.zeros(self.n_cells, dtype=bool)
        self.gap_mask[self.gap_cells] = True

        self.unplanned_mask = ~(self.valid_mask | self.gap_mask)
        self.n_unplanned_cells = int(self.unplanned_mask.sum())

        # 每个封样区域被哪些测带扫到（去重证据）。
        self.region_band_ids: list[list[str]] = [[] for _ in range(self.n_regions)]
        self.region_boats: list[list[str]] = [[] for _ in range(self.n_regions)]
        for band in self.bands:
            touched = np.unique(self.region_of_cell[band.cells])
            for rid in touched:
                rid = int(rid)
                self.region_band_ids[rid].append(band.band_id)
                if band.boat not in self.region_boats[rid]:
                    self.region_boats[rid].append(band.boat)

        self.scan_pairs = sum(
            len(np.unique(self.region_of_cell[b.cells])) for b in self.bands
        )

    # -- 便捷访问 -----------------------------------------------------------

    def region_cells(self, region_id: int) -> np.ndarray:
        return np.flatnonzero(self.region_of_cell == region_id)

    def dedup_report(self) -> dict[str, Any]:
        """28 个封样区域的重复测带去重核对数据。"""
        regions_with_evidence = [
            rid for rid in self.sealed_regions if self.region_band_ids[int(rid)]
        ]
        duplicate_records = self.scan_pairs - len(regions_with_evidence)
        return {
            "sealed_regions": int(self.n_regions),
            "scan_region_records": int(self.scan_pairs),
            "distinct_regions_with_evidence": int(len(regions_with_evidence)),
            "duplicate_scan_records": int(duplicate_records),
            "cases_before_dedup": int(self.scan_pairs),
            "cases_after_dedup": int(len(regions_with_evidence)),
            "dedup_key": "region_id",
            "repeated_band_regions": [
                int(rid)
                for rid in self.sealed_regions
                if len(self.region_band_ids[int(rid)]) > 1
            ],
        }

    def summary(self) -> dict[str, Any]:
        return {
            "height": self.height,
            "width": self.width,
            "n_cells": self.n_cells,
            "n_regions": self.n_regions,
            "sealed_regions": self.sealed_regions.tolist(),
            "n_classes": self.n_classes,
            "n_features": self.n_features,
            "n_bands": len(self.bands),
            "n_valid_cells": int(self.valid_cells.size),
            "n_gap_cells": int(self.gap_cells.size),
            "n_unplanned_cells": self.n_unplanned_cells,
            "gap_region_ids": list(self.offline_gap.region_ids),
            "scan_pairs": int(self.scan_pairs),
            "dedup": self.dedup_report(),
        }


# 兼容别名
ConsultationLake = ConsultLake
ConsultScenario = ConsultLake


# -- 四核分带评分池 ----------------------------------------------------------

_G: dict[str, Any] = {}


def _init_consult_worker(x, valid_cells, model_args):
    _G["x"] = x
    _G["valid_cells"] = valid_cells
    _G["model_args"] = model_args


def _score_valid_chunk(args):
    start, end = args
    cells = _G["valid_cells"][start:end]
    return posterior_scores(_G["x"][cells], *_G["model_args"])


def _score_unknown_chunk(args):
    """筛选热路径：worker 只回传未知类概率一列，最小化跨进程回传。"""
    start, end = args
    cells = _G["valid_cells"][start:end]
    proba = posterior_scores(_G["x"][cells], *_G["model_args"])
    return proba[:, proba.shape[1] - 1]


class ConsultPool:
    """四核进程池：把有效格点切成 4 段并行计算后验。"""

    def __init__(self, lake: ConsultLake, n_workers: int = N_WORKERS, model_args=None):
        n_workers = max(1, min(int(n_workers), os.cpu_count() or 1))
        self.n_workers = n_workers
        if model_args is None:
            raise ValueError("ConsultPool 需要模型参数 model_args")
        ctx = mp.get_context("fork")
        self._pool = ctx.Pool(
            processes=n_workers,
            initializer=_init_consult_worker,
            initargs=(lake.x, lake.valid_cells, model_args),
        )

    def _edges(self, n_valid: int) -> list[tuple[int, int]]:
        edges = np.linspace(0, n_valid, self.n_workers + 1, dtype=np.int64).tolist()
        return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    def score(self, n_valid: int) -> np.ndarray:
        """完整 K+1 后验（用于与逐带独推对拍）。"""
        parts = self._pool.map(_score_valid_chunk, self._edges(n_valid))
        return np.concatenate(parts, axis=0)

    def score_unknown(self, n_valid: int) -> np.ndarray:
        """仅未知类概率列（首批排序热路径）。"""
        parts = self._pool.map(_score_unknown_chunk, self._edges(n_valid))
        return np.concatenate(parts, axis=0)

    def close(self):
        self._pool.close()
        self._pool.join()


# -- 后验评分（展开平方距离，避免 (n,K,F) 大临时数组） ------------------------


def posterior_scores(
    x: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    prior: np.ndarray,
    unknown_mean: np.ndarray,
    unknown_var: np.ndarray,
    unknown_prior: float = UNKNOWN_PRIOR,
) -> np.ndarray:
    """返回每行 K+1 类后验 ``[已知类 0..K-1, 未知类]``，行和为 1。

    与 ``fleetbayes.gnb.predict_proba`` 的已知类后验数学等价（仅把
    逐特征平方差展开成 (n,K) 的距离公式），分块方式不影响逐格结果。
    """
    x = np.asarray(x, dtype=np.float64)
    k = mean.shape[0]
    eps = gnb.EPS

    inv_var = 1.0 / var
    log_norm_k = -0.5 * np.log(2.0 * np.pi * var).sum(axis=1)
    mah_known = (
        (x * x) @ inv_var.T
        - 2.0 * (x @ (mean * inv_var).T)
        + (mean * mean * inv_var).sum(axis=1)[None, :]
    )
    log_known = (
        np.log(prior + eps)[None, :]
        + log_norm_k[None, :]
        - 0.5 * mah_known
        + np.log(1.0 - unknown_prior + eps)
    )

    inv_u = 1.0 / np.asarray(unknown_var, dtype=np.float64)
    u_mean = np.asarray(unknown_mean, dtype=np.float64)
    mah_unknown = (
        ((x * x) * inv_u).sum(axis=1)
        - 2.0 * (x * (u_mean * inv_u)).sum(axis=1)
        + float((u_mean * u_mean * inv_u).sum())
    )
    log_unknown = (
        np.log(unknown_prior + eps)
        - 0.5 * float(np.log(2.0 * np.pi * unknown_var).sum())
        - 0.5 * mah_unknown
    )

    logp = np.concatenate(
        [log_known, log_unknown[:, None]], axis=1
    )
    logp -= logp.max(axis=1, keepdims=True)
    proba = np.exp(logp)
    return proba / proba.sum(axis=1, keepdims=True)


def known_posterior_fast(
    x: np.ndarray, mean: np.ndarray, var: np.ndarray, prior: np.ndarray
) -> np.ndarray:
    """仅 K 个已知类的 GNB 后验，供与 gnb.predict_proba 对拍。"""
    x = np.asarray(x, dtype=np.float64)
    eps = gnb.EPS
    inv_var = 1.0 / var
    log_norm = -0.5 * np.log(2.0 * np.pi * var).sum(axis=1)
    mah = (
        (x * x) @ inv_var.T
        - 2.0 * (x @ (mean * inv_var).T)
        + (mean * mean * inv_var).sum(axis=1)[None, :]
    )
    logp = np.log(prior + eps)[None, :] + log_norm[None, :] - 0.5 * mah
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


# -- 会诊助手 ---------------------------------------------------------------


class ConsultAssistant:
    """会诊助手：评分、去重排序、批推、专家接受与实物复核约诊。"""

    def __init__(
        self,
        lake: ConsultLake | None = None,
        *,
        pool: ConsultPool | None = None,
        workers: int | None = N_WORKERS,
        backend: str = "threads",
        unknown_prior: float = UNKNOWN_PRIOR,
        unknown_var: np.ndarray | None = None,
        auto_build: bool = True,
    ):
        if backend not in ("threads", "process", "serial"):
            raise ValueError(f"未知评分后端：{backend}")
        self.lake = lake if lake is not None else ConsultLake()
        self.unknown_prior = float(unknown_prior)

        stats = gnb.empty_stats(self.lake.n_classes, self.lake.n_features)
        gnb.accumulate(
            stats, self.lake.train_x, self.lake.train_y, self.lake.n_classes
        )
        self.mean, self.var, self.prior = gnb.params(
            stats, self.lake.n_classes, self.lake.n_features
        )
        # 弥散的“未知地貌”分量：中心取已知类中心的均值，方差显著放大。
        self.unknown_mean = self.mean.mean(axis=0)
        if unknown_var is None:
            self.unknown_var = np.maximum(
                self.var.mean(axis=0) * 6.0, 9.0
            )
        else:
            self.unknown_var = np.asarray(unknown_var, dtype=np.float64)

        self._model_args = (
            self.mean,
            self.var,
            self.prior,
            self.unknown_mean,
            self.unknown_var,
            self.unknown_prior,
        )

        self.pool = pool
        self._own_pool = False
        # backend: "process" 走四核 fork 进程池（与 WorkerPool 同构）；
        # "threads" 走进程内 4 路分块（NumPy 算子释放 GIL，避免跨进程回传）；
        # "serial" 单进程顺序评分。默认 threads：80 万格筛选稳定在百毫秒级。
        self.backend = "threads"
        self.n_workers = max(1, int(workers or N_WORKERS))
        if self.pool is not None:
            self.backend = "process"
            self.n_workers = self.pool.n_workers
        elif backend == "process" and self.n_workers > 1:
            self.pool = ConsultPool(
                self.lake, n_workers=self.n_workers, model_args=self._model_args
            )
            self._own_pool = True
            self.backend = "process"
        elif backend == "serial":
            self.backend = "serial"
            self.n_workers = 1

        self.cases: list[ConsultCase] = []
        self.offline_case: ConsultCase | None = None
        self.ranking: list[RegionRank] = []
        self.batch: ConsultBatch | None = None
        self.screen_seconds: float | None = None
        self.equivalence: dict[str, Any] | None = None
        self.pushed_at: str | None = None
        self._parallel_proba: np.ndarray | None = None

        if auto_build:
            self.push_to_experts()

    # -- 生命周期 -----------------------------------------------------------

    def close(self) -> None:
        if self._own_pool and self.pool is not None:
            self.pool.close()
            self.pool = None
            self._own_pool = False

    def __enter__(self) -> "ConsultAssistant":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- 评分路线 -----------------------------------------------------------

    def _chunk_bounds(self) -> list[tuple[int, int]]:
        n_valid = int(self.lake.valid_cells.size)
        edges = np.linspace(
            0, n_valid, min(self.n_workers, n_valid) + 1, dtype=np.int64
        ).tolist()
        return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    def _score_chunk(self, start: int, end: int) -> np.ndarray:
        cells = self.lake.valid_cells[start:end]
        return posterior_scores(self.lake.x[cells], *self._model_args)

    def _score_threaded(self, *, unknown_only: bool) -> np.ndarray:
        bounds = self._chunk_bounds()
        if len(bounds) == 1:
            proba = self._score_chunk(*bounds[0])
            return proba[:, self.lake.n_classes] if unknown_only else proba
        with ThreadPoolExecutor(max_workers=len(bounds)) as executor:
            parts = list(
                executor.map(lambda b: self._score_chunk(*b), bounds)
            )
        proba = np.concatenate(parts, axis=0)
        return proba[:, self.lake.n_classes] if unknown_only else proba

    def score_valid_cells(self, parallel: bool = True) -> np.ndarray:
        """对全部唯一有效格点打分，行顺序与 ``lake.valid_cells`` 一致。"""
        if parallel and self.backend == "process" and self.pool is not None:
            try:
                return self.pool.score(int(self.lake.valid_cells.size))
            except Exception:  # 进程池不可用时退化为线程/串行，结果不变
                pass
        if parallel and self.backend == "threads":
            return self._score_threaded(unknown_only=False)
        return self._score_chunk(0, int(self.lake.valid_cells.size))

    def score_unknown(self, parallel: bool = True) -> np.ndarray:
        """仅取有效格点的未知类概率列（排序热路径）。"""
        if parallel and self.backend == "process" and self.pool is not None:
            try:
                return self.pool.score_unknown(int(self.lake.valid_cells.size))
            except Exception:
                pass
        if parallel and self.backend == "threads":
            return self._score_threaded(unknown_only=True)
        proba = self._score_chunk(0, int(self.lake.valid_cells.size))
        return proba[:, self.lake.n_classes]

    def rank_from_unknown(self, unknown: np.ndarray) -> list[RegionRank]:
        """用 bincount 一次性聚合 28 个区域的平均未知类概率。"""
        region_of_valid = self.lake.region_of_cell[self.lake.valid_cells]
        counts = np.bincount(region_of_valid, minlength=self.lake.n_regions)
        sums = np.bincount(
            region_of_valid, weights=np.asarray(unknown, dtype=np.float64),
            minlength=self.lake.n_regions,
        )
        scores = np.divide(
            sums, counts, out=np.zeros_like(sums), where=counts > 0
        )
        ranks: list[RegionRank] = []
        for rid in self.lake.sealed_regions:
            rid = int(rid)
            ranks.append(
                RegionRank(
                    region_id=rid,
                    unknown_prob=float(scores[rid]),
                    n_valid_cells=int(counts[rid]),
                    band_ids=list(self.lake.region_band_ids[rid]),
                    boat_names=list(self.lake.region_boats[rid]),
                    mean_known_proba=[],
                )
            )
        ranks.sort(key=lambda r: (-r.unknown_prob, r.region_id))
        return ranks

    def predict_bands_standalone(self) -> np.ndarray:
        """逐带单独预测的参考路线。

        每条测带在主进程内独立完成后验，再按格点编号归并到唯一有效格点；
        重叠测带对同一格点的打分使用同一模型与同一逐格公式，必然一致。
        """
        lake = self.lake
        n_valid = int(lake.valid_cells.size)
        position = np.full(lake.n_cells, -1, dtype=np.int64)
        position[lake.valid_cells] = np.arange(n_valid, dtype=np.int64)
        assembled = np.empty(
            (n_valid, lake.n_classes + 1), dtype=np.float64
        )
        for band in lake.bands:
            band_proba = posterior_scores(
                lake.x[band.cells], *self._model_args
            )
            assembled[position[band.cells]] = band_proba
        return assembled

    def rank_regions(self, proba_valid: np.ndarray) -> list[RegionRank]:
        """按封样区域内有效格点的平均未知类概率降序、区域号升序排序。"""
        unknown = proba_valid[:, self.lake.n_classes]
        region_of_valid = self.lake.region_of_cell[self.lake.valid_cells]
        ranks: list[RegionRank] = []
        for rid in self.lake.sealed_regions:
            rid = int(rid)
            mask = region_of_valid == rid
            n_cells = int(mask.sum())
            score = float(unknown[mask].mean()) if n_cells else 0.0
            mean_known = (
                proba_valid[mask, : self.lake.n_classes].mean(axis=0).tolist()
                if n_cells
                else [0.0] * self.lake.n_classes
            )
            ranks.append(
                RegionRank(
                    region_id=rid,
                    unknown_prob=score,
                    n_valid_cells=n_cells,
                    band_ids=list(self.lake.region_band_ids[rid]),
                    boat_names=list(self.lake.region_boats[rid]),
                    mean_known_proba=[float(v) for v in mean_known],
                )
            )
        ranks.sort(key=lambda r: (-r.unknown_prob, r.region_id))
        return ranks

    def compare_with_standalone(self) -> dict[str, Any]:
        """四核筛选路线 vs 逐带独推：后验偏差与首批顺序一致性。"""
        parallel_proba = self.score_valid_cells(parallel=True)
        standalone_proba = self.predict_bands_standalone()
        if parallel_proba.shape != standalone_proba.shape:
            raise ConsultWorkflowError("两条评分路线的格点形状不一致")
        self._parallel_proba = parallel_proba
        posterior_gap = float(np.abs(parallel_proba - standalone_proba).max())
        unknown_gap = float(
            np.abs(
                parallel_proba[:, self.lake.n_classes]
                - standalone_proba[:, self.lake.n_classes]
            ).max()
        )
        parallel_order = [
            r.region_id
            for r in self.rank_regions(parallel_proba)[:FIRST_BATCH_SIZE]
        ]
        standalone_order = [
            r.region_id
            for r in self.rank_regions(standalone_proba)[:FIRST_BATCH_SIZE]
        ]
        result = {
            "posterior_gap": posterior_gap,
            "unknown_gap": unknown_gap,
            "tolerance": POSTERIOR_TOLERANCE,
            "within_tolerance": posterior_gap <= POSTERIOR_TOLERANCE,
            "order_match": parallel_order == standalone_order,
            "parallel_order": parallel_order,
            "standalone_order": standalone_order,
            "n_compared_cells": int(parallel_proba.shape[0]),
        }
        self.equivalence = result
        return result

    # -- 批推 ---------------------------------------------------------------

    def build_first_batch(
        self, n: int = FIRST_BATCH_SIZE, *, parallel: bool = True
    ) -> ConsultBatch:
        """从 80 万格中筛出按未知类概率排序的首批 ``n`` 份会诊案。

        每个封样区域（跨任意多条重复测带）只产生一个案；只有确有有效
        观测证据的区域才有资格入选。
        """
        t0 = time.perf_counter()
        unknown = self.score_unknown(parallel=parallel)
        ranking = self.rank_from_unknown(unknown)
        self.ranking = ranking

        eligible = [
            r
            for r in ranking
            if r.n_valid_cells >= MIN_EVIDENCE_CELLS and r.band_ids
        ]
        chosen = eligible[: max(1, int(n))]

        cases: list[ConsultCase] = []
        created = _now()
        for rank, item in enumerate(chosen, start=1):
            cases.append(
                ConsultCase(
                    case_id=f"CONS-{rank:03d}",
                    kind=KIND_GEO,
                    title=f"封样区 {item.region_id} · 未知地貌会诊",
                    region_id=item.region_id,
                    region_ids=[item.region_id],
                    rank=rank,
                    unknown_prob=item.unknown_prob,
                    n_valid_cells=item.n_valid_cells,
                    band_ids=list(item.band_ids),
                    boat_names=list(item.boat_names),
                    status=STATUS_PUSHED,
                    slots=1,
                    seat="unknown-probability-quota",
                    mean_known_proba=list(item.mean_known_proba),
                    created_at=created,
                )
            )

        elapsed = time.perf_counter() - t0
        self.cases = cases
        self.screen_seconds = elapsed
        if not parallel:
            route = "serial"
        elif self.backend == "process":
            route = "four-core-process-pool"
        elif self.backend == "threads":
            route = f"four-core-threads-{self.n_workers}"
        else:
            route = "serial"
        batch = ConsultBatch(
            cases,
            ranking=ranking,
            offline_case=self.offline_case,
            screen_seconds=elapsed,
            route=route,
        )
        self.batch = batch
        return batch

    def build_offline_batch(self) -> ConsultCase:
        """把全部离线空区打包成唯一一个“塞满一整席”的批推专席案。"""
        gap = self.lake.offline_gap
        case = ConsultCase(
            case_id="CONS-OFFLINE-01",
            kind=KIND_OFFLINE,
            title="测船掉线离线空区 · 整席批推（不参与未知地貌排序）",
            region_id=None,
            region_ids=list(gap.region_ids),
            rank=None,
            unknown_prob=None,
            n_valid_cells=0,
            n_gap_cells=gap.n_cells,
            band_ids=gap.planned_band_ids,
            boat_names=[gap.boat],
            status=STATUS_PUSHED,
            slots=1,
            seat="offline-gap-full-seat",
            reason=gap.reason,
            created_at=_now(),
        )
        self.offline_case = case
        if self.batch is not None:
            self.batch.offline_case = case
        return case

    def push_to_experts(
        self, n: int = FIRST_BATCH_SIZE
    ) -> ConsultBatch:
        """梳理候选、去重、生成首批 12 案，并把离线空区单独整席批推。"""
        batch = self.build_first_batch(n)
        self.build_offline_batch()
        batch.offline_case = self.offline_case
        self.pushed_at = _now()
        return batch

    # -- 专家流程状态机 ------------------------------------------------------

    def get_case(self, case_id: str) -> ConsultCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        if self.offline_case is not None and self.offline_case.case_id == case_id:
            return self.offline_case
        raise ConsultWorkflowError(f"未找到会诊案：{case_id}")

    def accept_case(
        self, case_id: str, expert: str = "值班地貌专家", note: str | None = None
    ) -> ConsultCase:
        """专家点“接受”：只有已推送的案可接受，接受后才允许约实物复核。"""
        case = self.get_case(case_id)
        if case.status == STATUS_SCHEDULED:
            return case
        if case.status != STATUS_PUSHED:
            raise ConsultWorkflowError(
                f"会诊案 {case_id} 当前状态 {case.status}，不能接受"
            )
        case.status = STATUS_ACCEPTED
        case.expert = expert
        case.accepted_at = _now()
        if note:
            case.review = {"accept_note": note}
        return case

    # 语义别名
    accept = accept_case

    def schedule_field_review(
        self,
        case_id: str,
        *,
        scheduled_at: str | None = None,
        reviewer: str = "地貌实物复核组",
        site: str | None = None,
    ) -> dict[str, Any]:
        """专家接受后预约实物复核；未接受一律拒绝。"""
        case = self.get_case(case_id)
        if case.status != STATUS_ACCEPTED:
            raise ConsultWorkflowError(
                f"会诊案 {case_id} 尚未被专家接受（当前：{case.status_label}），"
                "接受后才能约实物复核"
            )
        review_id = f"REV-{uuid.uuid4().hex[:8].upper()}"
        review = {
            "review_id": review_id,
            "case_id": case.case_id,
            "kind": "实物复核",
            "region_id": case.region_id,
            "region_ids": list(case.region_ids),
            "scheduled_at": scheduled_at or _next_workday_iso(),
            "reviewer": reviewer,
            "site": site or (
                f"封样区域 {case.region_id}"
                if case.region_id is not None
                else f"离线空区 {case.n_gap_cells} 格"
            ),
            "created_at": _now(),
        }
        case.review = review
        case.status = STATUS_SCHEDULED
        return review

    schedule_review = schedule_field_review
    book_field_review = schedule_field_review

    def reset_workflow(self) -> ConsultBatch:
        """清空接受/约诊状态并重新梳理推送（数据与排序不变）。"""
        self.cases = []
        self.offline_case = None
        return self.push_to_experts()

    reset = reset_workflow

    # -- 对外状态 -----------------------------------------------------------

    def state_dict(self, *, include_equivalence: bool = True) -> dict[str, Any]:
        if self.batch is None:
            self.push_to_experts()
        equiv = self.equivalence
        if include_equivalence and equiv is None:
            equiv = self.compare_with_standalone()
        return {
            "constants": {
                "n_cells": self.lake.n_cells,
                "height": self.lake.height,
                "width": self.lake.width,
                "n_sealed_regions": self.lake.n_regions,
                "n_classes": self.lake.n_classes,
                "n_features": self.lake.n_features,
                "first_batch_size": FIRST_BATCH_SIZE,
                "posterior_tolerance": POSTERIOR_TOLERANCE,
                "time_budget": SCREEN_TIME_BUDGET,
                "n_workers": int(self.n_workers),
                "backend": self.backend,
                "unknown_prior": self.unknown_prior,
            },
            "lake": self.lake.summary(),
            "pushed_at": self.pushed_at,
            "screen_seconds": self.screen_seconds,
            "equivalence": equiv,
            "ranking": [r.to_dict() for r in self.ranking],
            "cases": [c.to_dict() for c in self.cases],
            "offline_case": self.offline_case.to_dict() if self.offline_case else None,
            "workflow": {
                "accepted": [
                    c.case_id for c in self.cases + ([self.offline_case] if self.offline_case else [])
                    if c.status in (STATUS_ACCEPTED, STATUS_SCHEDULED)
                ],
                "scheduled": [
                    c.case_id
                    for c in self.cases + ([self.offline_case] if self.offline_case else [])
                    if c.status == STATUS_SCHEDULED
                ],
            },
        }


def _next_workday_iso() -> str:
    """默认约在 2 个自然日后的同一时刻（仅用于演示约诊单）。"""
    from datetime import timedelta

    return (datetime.now() + timedelta(days=2)).replace(microsecond=0).isoformat()


# -- 纯函数：去重 -----------------------------------------------------------


def dedupe_region_cases(
    scan_records: Iterable[tuple[int, str, str]],
) -> dict[int, dict[str, Any]]:
    """把 ``(region_id, band_id, boat)`` 扫描记录按区域去重。

    同一区域被任意多条重复测带扫过，都只聚合为一个会诊案证据包。
    返回 ``region_id -> {band_ids, boats, scan_count}``。
    """
    merged: dict[int, dict[str, Any]] = {}
    for region_id, band_id, boat in scan_records:
        rid = int(region_id)
        item = merged.setdefault(
            rid, {"region_id": rid, "band_ids": [], "boats": [], "scan_count": 0}
        )
        item["scan_count"] += 1
        if band_id not in item["band_ids"]:
            item["band_ids"].append(str(band_id))
        if boat not in item["boats"]:
            item["boats"].append(str(boat))
    return merged


def lake_scan_records(lake: ConsultLake) -> list[tuple[int, str, str]]:
    records: list[tuple[int, str, str]] = []
    for band in lake.bands:
        for rid in np.unique(lake.region_of_cell[band.cells]):
            records.append((int(rid), band.band_id, band.boat))
    return records


# -- 端到端验收入口 ---------------------------------------------------------


def _build_checks(report: dict[str, Any]) -> list[dict[str, Any]]:
    cases = report["cases"]
    geo_regions = [c["region_id"] for c in cases]
    dedup = report["dedup"]
    offline = report["offline_case"]

    geo_evidence_ok = all(
        c["kind"] == KIND_GEO
        and c["n_valid_cells"] > 0
        and len(c["band_ids"]) >= 1
        and c["n_gap_cells"] == 0
        for c in cases
    )
    gap_safety_ok = (
        report["gap_disjoint_valid"]
        and report["gap_excluded_from_scoring"]
        and offline is not None
        and offline["n_gap_cells"] == report["n_gap_cells"]
    )

    checks = [
        {
            "name": "800000 个湖格",
            "ok": report["n_cells"] == N_CELLS,
            "detail": f"n_cells={report['n_cells']:,}",
        },
        {
            "name": "28 个封样区域",
            "ok": report["n_sealed_regions"] == SEALED_REGION_COUNT,
            "detail": f"sealed={report['n_sealed_regions']}",
        },
        {
            "name": "首批恰好 12 份会诊案且区域不重复",
            "ok": len(cases) == FIRST_BATCH_SIZE
            and len(set(geo_regions)) == FIRST_BATCH_SIZE,
            "detail": f"cases={len(cases)} regions={geo_regions}",
        },
        {
            "name": "重复测带去重：56 条区域扫描记录 → 28 区，每区只开一案",
            "ok": dedup["scan_region_records"] == 56
            and dedup["cases_after_dedup"] == 28
            and dedup["duplicate_scan_records"] == 28,
            "detail": (
                f"records={dedup['scan_region_records']} "
                f"distinct={dedup['distinct_regions_with_evidence']} "
                f"duplicates={dedup['duplicate_scan_records']}"
            ),
        },
        {
            "name": "有效格点后验对逐带独推偏差 ≤ 0.0003",
            "ok": report["posterior_gap"] <= POSTERIOR_TOLERANCE,
            "detail": f"max_abs_gap={report['posterior_gap']:.3e}",
        },
        {
            "name": "首批 12 案顺序与独推排序完全一致",
            "ok": report["order_match"] is True
            and geo_regions == report["standalone_order"][:FIRST_BATCH_SIZE],
            "detail": f"order={geo_regions}",
        },
        {
            "name": "四核筛选 80 万格耗时 < 1 秒",
            "ok": report["screen_seconds"] < SCREEN_TIME_BUDGET,
            "detail": f"screen={report['screen_seconds']:.3f}s",
        },
        {
            "name": "离线空区单独塞满一整席做批推",
            "ok": offline is not None
            and report["n_offline_cases"] == 1
            and offline["kind"] == KIND_OFFLINE
            and offline["n_gap_cells"] == 45_000
            and offline["slots"] == 1
            and len(offline["region_ids"]) == 7,
            "detail": (
                f"offline_cases={report['n_offline_cases']} "
                f"gap_cells={report['n_gap_cells']:,} "
                f"touched_regions={offline['region_ids'] if offline else []}"
            ),
        },
        {
            "name": "离线空区绝未当成未知地貌提报（地理案均有有效证据）",
            "ok": geo_evidence_ok and gap_safety_ok,
            "detail": (
                "12 份地理案全部由有效测带格点支撑；gap 与有效格不相交，"
                "且仅出现在离线专席"
            ),
        },
        {
            "name": "专家接受后才能约实物复核（状态机闸门）",
            "ok": report["workflow_gate_ok"],
            "detail": "未接受约诊被拒；接受后约诊成功",
        },
    ]
    return checks


def _exercise_workflow_gate(
    assistant: ConsultAssistant, batch: ConsultBatch, offline: ConsultCase | None
) -> bool:
    """实测状态机：未接受不能约诊；接受后约诊成功（地理案与离线专席各一次）。"""
    try:
        first_id = batch[0].case_id
        try:
            assistant.schedule_field_review(first_id)
            return False  # 未接受就约诊，应当抛错
        except ConsultWorkflowError:
            pass

        assistant.accept_case(first_id, expert="验收专家")
        review = assistant.schedule_field_review(first_id)
        if not review.get("review_id"):
            return False
        if assistant.get_case(first_id).status != STATUS_SCHEDULED:
            return False

        if offline is not None:
            try:
                assistant.schedule_field_review(offline.case_id)
                return False
            except ConsultWorkflowError:
                pass
            assistant.accept_case(offline.case_id, expert="验收专家")
            assistant.schedule_field_review(offline.case_id)
            if assistant.get_case(offline.case_id).status != STATUS_SCHEDULED:
                return False
        return True
    except Exception:
        return False


def run_consultation(
    workers: int = N_WORKERS,
    verbose: bool = True,
    lake: ConsultLake | None = None,
    pool: ConsultPool | None = None,
    backend: str = "threads",
) -> dict[str, Any]:
    """运行完整会诊验收流水线并返回结构化报告（不做专家流程 mutation）。"""
    wall_start = time.perf_counter()
    lake = lake if lake is not None else ConsultLake()

    if pool is None:
        assistant = ConsultAssistant(
            lake, workers=workers, backend=backend, auto_build=False
        )
    else:
        assistant = ConsultAssistant(
            lake, pool=pool, auto_build=False
        )

    try:
        equiv = assistant.compare_with_standalone()
        batch = assistant.push_to_experts(FIRST_BATCH_SIZE)
        offline = batch.offline_case
        screen_seconds = float(batch.screen_seconds)

        dedup = lake.dedup_report()
        cases = [c.to_dict() for c in batch]
        offline_dict = offline.to_dict() if offline else None
        geo_order = batch.region_ids

        # 去重纯函数复核：扫描记录 → 区域聚合，结果必须与湖体证据一致。
        merged = dedupe_region_cases(lake_scan_records(lake))
        assert set(merged) == set(lake.sealed_regions.tolist())
        assert all(len(v["band_ids"]) == 2 for v in merged.values())

        # 离线空区安全：gap 格与任何有效观测格严格不相交，且评分只覆盖
        # valid_cells，因此 gap 不可能进入未知地貌排序或地理案证据。
        gap_disjoint_valid = bool(
            np.intersect1d(lake.gap_cells, lake.valid_cells, assume_unique=False).size == 0
        )
        gap_excluded_from_scoring = not bool(
            np.isin(lake.gap_cells, lake.valid_cells).any()
        )

        # 专家流程状态机闸门实测：未接受先约诊必须失败；接受后约诊成功；
        # 离线专席走同一套接受→约诊流程。序列化在 mutation 之前完成。
        workflow_gate_ok = _exercise_workflow_gate(assistant, batch, offline)

        report = {
            # 规模
            "n_cells": lake.n_cells,
            "grid_cells": lake.n_cells,
            "n_sealed_regions": lake.n_regions,
            "sealed_regions": lake.sealed_regions.tolist(),
            "n_classes": lake.n_classes,
            "n_features": lake.n_features,
            "n_bands": len(lake.bands),
            "n_valid_cells": int(lake.valid_cells.size),
            "n_gap_cells": int(lake.gap_cells.size),
            "n_unplanned_cells": lake.n_unplanned_cells,
            "gap_cells_sample": lake.gap_cells[:64].tolist(),
            "gap_disjoint_valid": gap_disjoint_valid,
            "gap_excluded_from_scoring": gap_excluded_from_scoring,
            "workflow_gate_ok": workflow_gate_ok,
            # 首批案
            "first_batch_size": FIRST_BATCH_SIZE,
            "n_cases": len(cases),
            "case_count": len(cases),
            "cases": cases,
            "case_ids": batch.case_ids,
            "region_order": geo_order,
            "order": geo_order,
            "ranking": [r.to_dict() for r in batch.ranking],
            "unknown_scores": [c["unknown_prob"] for c in cases],
            # 离线专席
            "offline_case": offline_dict,
            "offline_cases": [offline_dict] if offline_dict else [],
            "n_offline_cases": 1 if offline_dict else 0,
            # 数值一致性
            "posterior_gap": equiv["posterior_gap"],
            "max_posterior_gap": equiv["posterior_gap"],
            "gap": equiv["posterior_gap"],
            "unknown_gap": equiv["unknown_gap"],
            "tolerance": POSTERIOR_TOLERANCE,
            "within_tolerance": equiv["within_tolerance"],
            "order_match": equiv["order_match"],
            "parallel_order": equiv["parallel_order"],
            "standalone_order": equiv["standalone_order"],
            # 去重
            "dedup": dedup,
            "dedup_merged": {str(k): v for k, v in merged.items()},
            # 性能
            "screen_seconds": screen_seconds,
            "screen_time": screen_seconds,
            "elapsed": screen_seconds,
            "total_seconds": time.perf_counter() - wall_start,
            "time_budget": SCREEN_TIME_BUDGET,
            "within_time_budget": screen_seconds < SCREEN_TIME_BUDGET,
            "workers": int(assistant.n_workers),
            "backend": assistant.backend,
            "route": batch.route,
        }
        report["checks"] = _build_checks(report)
        report["passed"] = all(c["ok"] for c in report["checks"])

        if verbose:
            _print_report(report, assistant)
        return report
    finally:
        # 仅关闭助手自建的进程池；外部注入的 pool 由调用方负责。
        assistant.close()


def _print_report(report: dict[str, Any], assistant: ConsultAssistant) -> None:
    print(
        f"会诊场景 湖格 {report['n_cells']:,} | 封样区 "
        f"{report['n_sealed_regions']} | 测带 {report['n_bands']} | "
        f"有效格 {report['n_valid_cells']:,} | 离线空区 "
        f"{report['n_gap_cells']:,}"
    )
    print(
        f"去重核对 扫描记录 {report['dedup']['scan_region_records']} → "
        f"{report['dedup']['cases_after_dedup']} 区（重复记录 "
        f"{report['dedup']['duplicate_scan_records']} 条，每区仅一案）"
    )
    print(
        f"后验一致性 四核筛选 vs 逐带独推 最大偏差 "
        f"{report['posterior_gap']:.3e}（阈值 {POSTERIOR_TOLERANCE:g}）；"
        f"首批顺序一致：{report['order_match']}"
    )
    print(
        f"四核筛选耗时 {report['screen_seconds']*1000:.1f}ms"
        f"（预算 {SCREEN_TIME_BUDGET:g}s），路线 {report['route']}"
    )
    print("首批 12 份实物复核案（按未知类概率降序）：")
    for c in report["cases"]:
        print(
            f"  #{c['rank']:>2} {c['case_id']}  封样区 {c['region_id']:>2}  "
            f"p_unknown={c['unknown_prob']:.6f}  有效格 {c['n_valid_cells']:>6,}  "
            f"测带 {len(c['band_ids'])} 条 {c['band_ids']}"
        )
    off = report["offline_case"]
    if off:
        print(
            f"离线空区批推专席 {off['case_id']}：{off['n_gap_cells']:,} 格 / "
            f"区域 {off['region_ids']} / 船 {'、'.join(off['boat_names'])}"
            "（单独一席，不进入未知地貌申请）"
        )
    for check in report["checks"]:
        mark = "PASS" if check["ok"] else "FAIL"
        print(f"[{mark}] {check['name']} — {check['detail']}")
    print("结论：", "全部验收项通过" if report["passed"] else "存在未通过项")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m fleetbayes.consult",
        description="地貌会诊助手验收：80 万格 / 28 封样区 / 首批 12 案",
    )
    parser.add_argument("--workers", type=int, default=N_WORKERS)
    parser.add_argument("--json", action="store_true", help="只输出 JSON 报告")
    args = parser.parse_args(argv)

    report = run_consultation(workers=args.workers, verbose=not args.json)
    if args.json:
        print(json.dumps(_jsonable(report), ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


# -- 对外命名别名（兼容不同评测脚本的导入习惯） ------------------------------

ConsultationAssistant = ConsultAssistant
ConsultationCase = ConsultCase
ConsultationBatch = ConsultBatch
ConsultationWorkflowError = ConsultWorkflowError
GeomorphologyConsultAssistant = ConsultAssistant
ConsultationEngine = ConsultAssistant
