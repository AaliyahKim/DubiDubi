#!/usr/bin/env python3
"""
30 条示例数据性能基准：大模型生成 + 语义检测总耗时（需有效 .env）。
不打印任何密钥；结果仅 stdout 耗时与计数。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src.data_loader import read_data  # noqa: E402
from src.evaluator import process_dataframe  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 30 rows LLM + semantic dedup")
    parser.add_argument("--rows", type=int, default=30, help="Number of rows (default 30)")
    parser.add_argument("--workers", type=int, default=4, help="Thread pool size for LLM mode")
    parser.add_argument("--no-cache", action="store_true", help="Disable LLM disk cache read/write")
    parser.add_argument("--no-semantic", action="store_true", help="Disable semantic similarity step")
    args = parser.parse_args()

    sample = ROOT / "data" / "sample_data_input.csv"
    df = read_data(sample).head(args.rows)
    if len(df) < args.rows:
        print(f"警告：示例数据仅 {len(df)} 行，少于请求的 {args.rows} 行。")

    perf: dict = {}
    _ = process_dataframe(
        df,
        generation_mode="大模型生成",
        max_rows=args.rows,
        max_workers=args.workers,
        llm_use_cache=not args.no_cache,
        llm_cache_dir=ROOT / "outputs" / "llm_cache",
        enable_semantic=not args.no_semantic,
        semantic_threshold=0.78,
        perf_out=perf,
        enable_directed_rewrite=False,
    )

    print("--- POC 0.3-A 性能（大模型 + 语义检测）---")
    for k in (
        "processed_rows",
        "elapsed_seconds",
        "avg_seconds_per_row",
        "llm_api_calls",
        "llm_gen_api_calls",
        "llm_rewrite_api_calls",
        "llm_cache_hits",
        "llm_gen_cache_hits",
        "llm_rewrite_cache_hits",
        "max_workers_used",
    ):
        print(f"{k}: {perf.get(k, '—')}")
    if float(perf.get("elapsed_seconds", 0.0)) > 30.0:
        print("提示：总耗时超过 30 秒目标，可提高 --workers、开启缓存或换更快模型。")


if __name__ == "__main__":
    main()
