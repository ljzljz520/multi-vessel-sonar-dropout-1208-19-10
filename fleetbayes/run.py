#!/usr/bin/env python3
"""Command-line entry point for the multi-boat classification console."""

import argparse
import json

from .bench import run_benchmark
from .consult import _jsonable, run_consultation
from .lake import Lake
from .parallel import WorkerPool
from .verify import run_verification
from .webapp import serve


def main():
    parser = argparse.ArgumentParser(
        prog="fleetbayes",
        description="多船联合分类控制台：手动掉线/恢复、逐轮湖图追看、"
        "地貌会诊助手与容错性能验证",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_console = sub.add_parser("console", help="启动 Web 控制台")
    p_console.add_argument("--host", default="127.0.0.1")
    p_console.add_argument("--port", type=int, default=8765)
    p_console.add_argument("--workers", type=int, default=4)
    p_console.add_argument("--open", action="store_true")

    sub.add_parser("verify", help="三船轮流空席容错验证")
    p_bench = sub.add_parser("bench", help="四核 36 万湖格性能基准")
    p_bench.add_argument("--workers", type=int, default=4)

    p_consult = sub.add_parser(
        "consult", help="地貌会诊助手验收（80 万格 / 28 封样区 / 首批 12 案）"
    )
    p_consult.add_argument("--workers", type=int, default=4)
    p_consult.add_argument(
        "--backend",
        choices=("threads", "process", "serial"),
        default="threads",
        help="筛选评分后端（默认 4 路线程分块；process 为四核进程池对拍）",
    )
    p_consult.add_argument("--json", action="store_true", help="只输出 JSON 报告")

    args = parser.parse_args()

    if args.cmd == "console":
        serve(args.host, args.port, n_workers=args.workers,
              open_browser=args.open)
    elif args.cmd == "verify":
        lake = Lake()
        pool = WorkerPool(lake, n_workers=4)
        try:
            result = run_verification(lake, pool)
        finally:
            pool.close()
        raise SystemExit(0 if result["passed"] else 1)
    elif args.cmd == "bench":
        report = run_benchmark(workers=args.workers)
        raise SystemExit(0 if report["within_budget"] else 1)
    elif args.cmd == "consult":
        report = run_consultation(
            workers=args.workers, verbose=not args.json, backend=args.backend
        )
        if args.json:
            print(json.dumps(_jsonable(report), ensure_ascii=False, indent=2))
        raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
