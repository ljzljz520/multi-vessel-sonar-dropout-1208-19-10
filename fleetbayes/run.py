#!/usr/bin/env python3
"""Command-line entry point for the multi-boat classification console."""

import argparse

from .bench import run_benchmark
from .lake import Lake
from .parallel import WorkerPool
from .verify import run_verification
from .webapp import serve


def main():
    parser = argparse.ArgumentParser(
        prog="fleetbayes",
        description="多船联合分类控制台：手动掉线/恢复、逐轮湖图追看、容错与性能验证",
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


if __name__ == "__main__":
    main()
