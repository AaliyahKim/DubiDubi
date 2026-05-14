#!/usr/bin/env python3
"""用 3 条示例数据验证：LLM、缓存列、二次命中缓存、并发。"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src.data_loader import read_data  # noqa: E402
from src.evaluator import process_dataframe  # noqa: E402


def _streamlit_health_check() -> None:
    exe = sys.executable
    proc = subprocess.Popen(
        [exe, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless", "true", "--server.port", "9876"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(40):
            try:
                urllib.request.urlopen("http://127.0.0.1:9876/_stcore/health", timeout=1)
                print("Streamlit 健康检查通过（/_stcore/health）")
                return
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)
        raise RuntimeError("Streamlit 启动超时，请检查端口 9876 是否被占用")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    _streamlit_health_check()

    sample = ROOT / "data" / "sample_data_input.csv"
    df = read_data(sample)
    df = df.head(3)
    if len(df) < 3:
        raise SystemExit("示例数据不足 3 行")

    cache_dir = Path(tempfile.mkdtemp(prefix="xhs_llm_cache_"))
    print("临时缓存目录:", cache_dir)

    common = {
        "similarity_threshold": 0.45,
        "ngram_size": 3,
        "generation_mode": "大模型生成",
        "max_rows": 3,
        "max_workers": 3,
        "llm_use_cache": True,
        "llm_cache_dir": cache_dir,
        "enable_directed_rewrite": False,
    }

    r1 = process_dataframe(df, **common)
    if "是否命中缓存" not in r1.columns:
        raise AssertionError("结果表缺少「是否命中缓存」列")

    ok_llm = (r1["是否 LLM 生成成功"] == "是").all()
    if not ok_llm:
        print("警告：LLM 未全部成功（请检查 LLM_API_KEY / LLM_MODEL 等），跳过缓存命中断言")
        print(r1[["是否 LLM 生成成功", "是否命中缓存", "LLM 错误信息"]])
        return

    if not (r1["是否命中缓存"] == "否").all():
        raise AssertionError("首次运行应全部为未命中缓存（否）")

    r2 = process_dataframe(df, **common)
    if not (r2["是否命中缓存"] == "是").all():
        raise AssertionError("第二次相同参数应对全部命中缓存（是）")

    print("LLM 全部成功；首次未命中、二次全部命中缓存；并发数=3 运行完成。")


if __name__ == "__main__":
    main()
