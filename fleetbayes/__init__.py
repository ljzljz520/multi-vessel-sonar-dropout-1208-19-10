"""多船联合分类控制台（fleetbayes）。"""

from .lake import Lake
from .engine import Simulation
from .parallel import WorkerPool
from .verify import run_verification
from .consult import (
    ConsultLake,
    ConsultPool,
    ConsultAssistant,
    ConsultCase,
    ConsultBatch,
    SurveyBand,
    OfflineGap,
    ConsultWorkflowError,
    ConsultationLake,
    ConsultationAssistant,
    ConsultationCase,
    ConsultationBatch,
    ConsultationWorkflowError,
    run_consultation,
    dedupe_region_cases,
    lake_scan_records,
    posterior_scores,
    FIRST_BATCH_SIZE,
    N_CELLS,
    N_REGIONS,
    POSTERIOR_TOLERANCE,
    SCREEN_TIME_BUDGET,
)

__all__ = [
    "Lake",
    "Simulation",
    "WorkerPool",
    "run_verification",
    "ConsultLake",
    "ConsultationLake",
    "ConsultPool",
    "ConsultAssistant",
    "ConsultationAssistant",
    "ConsultCase",
    "ConsultationCase",
    "ConsultBatch",
    "ConsultationBatch",
    "SurveyBand",
    "OfflineGap",
    "ConsultWorkflowError",
    "ConsultationWorkflowError",
    "run_consultation",
    "dedupe_region_cases",
    "lake_scan_records",
    "posterior_scores",
    "FIRST_BATCH_SIZE",
    "N_CELLS",
    "N_REGIONS",
    "POSTERIOR_TOLERANCE",
    "SCREEN_TIME_BUDGET",
]
