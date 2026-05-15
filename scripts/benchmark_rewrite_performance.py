#!/usr/bin/env python3
"""POC 0.3-B 重写性能：严格触发、并发与分账统计（mock LLM，不消耗 API）。"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.copy_generator import GeneratedCopy, _point, evaluate_copy_quality
from src.data_loader import read_data
from src.dedup import append_dedup_columns
from src.evaluator import process_dataframe
from src.llm_perf import LLMPerfCounters
from src.rewrite_pipeline import apply_directed_rewrites, ensure_rewrite_columns, row_needs_llm_rewrite
from src.title_diversity import append_title_diversity_audit
from src.route_planner import RewriteRouteAssignment

PAGE_TITLE = "小红书 AI 文案-POC"

_concurrent = {"n": 0, "peak": 0}
_con_lock = threading.Lock()


def _mock_rewrite_gc(
    row: dict,
    persona,
    points,
    plan,
    *,
    old_title: str,
    old_body: str,
    trigger_reason: str,
    assignment: RewriteRouteAssignment,
    use_cache: bool = True,
    cache_dir=None,
    llm_perf=None,
    **kwargs: object,
) -> GeneratedCopy:
    time.sleep(0.06)
    with _con_lock:
        _concurrent["n"] += 1
        _concurrent["peak"] = max(_concurrent["peak"], _concurrent["n"])
    try:
        primary = _point(points, plan.primary_point_index)
        title = f"性能测试换题十五字不重复{hash(old_title) % 10000:04d}"
        body = (
            "换写后正文：场景从通勤切到周末，再写面料触感与版型松弛度，"
            "给一条下装搭配，最后点到适合不想费力穿搭的人。"
            f"后缀区分{hash(old_body) % 100000}。"
        )
        q = evaluate_copy_quality(title, body, row, persona, primary, plan)
        return GeneratedCopy(
            title=title,
            body=body,
            llm_prompt="bench-mock",
            generator="mock-rewrite",
            generation_mode="大模型生成",
            llm_success=True,
            llm_error="",
            used_primary_point=primary.get("卖点名称", ""),
            used_secondary_point=_point(points, plan.secondary_point_index).get("卖点名称", ""),
            style_reason="bench",
            content_angle="bench",
            title_type=assignment.title_type,
            persona_usage="bench",
            xhs_quality_reason="bench",
            raw_llm_response="{}",
            cache_hit=False,
            **q,
        )
    finally:
        with _con_lock:
            _concurrent["n"] -= 1


def main() -> None:
    app_text = (ROOT / "app.py").read_text(encoding="utf-8")
    assert PAGE_TITLE in app_text
    assert 'page_title="小红书 AI 文案-POC"' in app_text

    df = read_data(ROOT / "data" / "sample_data_input.csv").head(8)
    n_rows = len(df)
    if n_rows < 6:
        raise SystemExit("示例数据不足 6 行")

    perf_gen: dict = {}
    t0 = time.perf_counter()
    base = process_dataframe(
        df,
        use_llm=False,
        generation_mode="模板生成",
        max_rows=n_rows,
        enable_semantic=True,
        semantic_threshold=0.78,
        enable_directed_rewrite=False,
        perf_out=perf_gen,
        max_workers=5,
    )
    t_gen = time.perf_counter() - t0

    dup_body = (
        "benchmark专用重复稿：夏天通勤透气棉质贴肤不闷汗，配西装裤利落，"
        "周末逛街也能穿，版型不挑人。"
    )
    dup_title = "benchmark夏天通勤短袖省心好搭十五字"

    work = base.copy()
    for i in range(len(work)):
        idx = work.index[i]
        sku = str(work.loc[idx, "款号"] or "").strip()
        if not sku:
            continue
        t = str(work.loc[idx, "生成正文"] or "")
        if sku in t:
            work.loc[idx, "生成正文"] = t.replace(sku, "这件单品")
    for j in range(3):
        idx = work.index[j]
        work.loc[idx, "生成标题"] = dup_title
        work.loc[idx, "生成正文"] = dup_body
    work = append_dedup_columns(work, ngram_threshold=0.92, n=3, enable_semantic=True, semantic_threshold=0.95)
    work = append_title_diversity_audit(work)

    lp = LLMPerfCounters()
    _concurrent["peak"] = 0
    t_rw0 = time.perf_counter()
    with patch("src.rewrite_pipeline._rewrite_llm_configured", return_value=True), patch(
        "src.rewrite_pipeline.rewrite_copy_llm", side_effect=_mock_rewrite_gc
    ):
        _out2, rw_count, rw_stats = apply_directed_rewrites(
            work,
            ngram_threshold=0.92,
            ngram_size=3,
            enable_semantic=True,
            semantic_threshold=0.95,
            max_rewrite_attempts=1,
            llm_use_cache=False,
            llm_cache_dir=ROOT / "outputs" / "llm_cache_bench_rw",
            llm_perf=lp,
            rewrite_trigger_mode="严格",
            rewrite_max_workers=5,
        )
    t_rw = time.perf_counter() - t_rw0

    rate = rw_count / n_rows if n_rows else 0.0
    assert 2 <= rw_count <= 5, f"期望约 3 条严格重写，实际 {rw_count}"
    assert rw_count < n_rows, "严格模式下不应 100% 触发 LLM 重写"
    assert rw_stats.get("rewrite_workers_used") == 5
    if rw_count >= 3:
        assert t_rw < 0.35, f"多路并发应显著低于顺序耗时，rewrite_elapsed={t_rw:.2f}s rw={rw_count}"

    small = read_data(ROOT / "data" / "sample_data_input.csv").head(2)
    b2 = process_dataframe(
        small,
        use_llm=False,
        generation_mode="模板生成",
        max_rows=2,
        enable_directed_rewrite=False,
        perf_out=None,
    )
    b2 = ensure_rewrite_columns(b2)
    for i in range(len(b2)):
        idx = b2.index[i]
        sku = str(b2.loc[idx, "款号"] or "").strip()
        if sku and sku in str(b2.loc[idx, "生成正文"] or ""):
            b2.loc[idx, "生成正文"] = str(b2.loc[idx, "生成正文"]).replace(sku, "这件单品")
    b2.loc[b2.index[0], "生成标题"] = "一二三四五六七夏通勤穿搭心得分享"
    b2.loc[b2.index[1], "生成标题"] = "一二三四五六日周末休闲搭配参考"
    b2.loc[b2.index[0], "生成正文"] = "正文A：" + "不同内容" * 40
    b2.loc[b2.index[1], "生成正文"] = "正文B：" + "另一套字" * 40
    b2 = append_dedup_columns(b2, ngram_threshold=0.45, n=3, enable_semantic=True, semantic_threshold=0.78)
    b2 = append_title_diversity_audit(b2)
    calls = {"n": 0}

    def counting_rw(*a, **k):
        calls["n"] += 1
        return _mock_rewrite_gc(*a, **k)

    with patch("src.rewrite_pipeline._rewrite_llm_configured", return_value=True), patch(
        "src.rewrite_pipeline.rewrite_copy_llm", side_effect=counting_rw
    ):
        out3, _rw3, _ = apply_directed_rewrites(
            b2,
            ngram_threshold=0.45,
            ngram_size=3,
            enable_semantic=True,
            semantic_threshold=0.78,
            max_rewrite_attempts=1,
            llm_use_cache=False,
            llm_cache_dir=ROOT / "outputs" / "llm_cache_bench_rw2",
            llm_perf=None,
            rewrite_trigger_mode="严格",
            rewrite_max_workers=2,
        )
    assert (b2["标题句式是否相似"] == "是").any(), "构造应对齐首六字以触发标题句式相似"
    n0, _ = row_needs_llm_rewrite(
        out3.iloc[0],
        rewrite_trigger_mode="严格",
        ngram_threshold=0.45,
        semantic_threshold=0.78,
        enable_semantic=True,
    )
    n1, _ = row_needs_llm_rewrite(
        out3.iloc[1],
        rewrite_trigger_mode="严格",
        ngram_threshold=0.45,
        semantic_threshold=0.78,
        enable_semantic=True,
    )
    if not n0 and not n1:
        assert calls["n"] == 0, "仅标题句式相似且未达严格阈值时不应调用全文重写 LLM"
        assert (out3["标题本地优化"] == "是").any(), "应至少一行执行本地标题优化"

    total_t = time.perf_counter() - t0
    print("--- benchmark_rewrite_performance ---")
    print("总耗时（秒）", round(total_t, 3))
    print("初次生成耗时（秒）", round(t_gen, 3))
    print("重写耗时（秒）", round(t_rw, 3))
    print("重写条数", rw_count)
    print("重写触发率", round(rate, 4))
    print("生成缓存命中数", perf_gen.get("llm_gen_cache_hits", perf_gen.get("llm_cache_hits", 0)))
    print("重写缓存命中数", lp.llm_rewrite_cache_hits)
    print("重写 LLM 调用次数", lp.llm_rewrite_api_calls)
    print("重写并发数", rw_stats.get("rewrite_workers_used"))
    print("并发峰值（mock sleep 内）", _concurrent["peak"])
    print("benchmark_rewrite_performance: 通过。")


if __name__ == "__main__":
    main()
