#!/usr/bin/env python3
"""验证 POC 0.3-B：疑似重复行定向重写、仅作用于问题行、改写后相似度下降（LLM 使用 mock）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.copy_generator import GeneratedCopy, evaluate_copy_quality, _point
from src.data_loader import read_data
from src.dedup import append_dedup_columns, ngram_similarity
from src.evaluator import process_dataframe
from src.llm_perf import LLMPerfCounters
from src.route_planner import RewriteRouteAssignment
from src.title_diversity import append_title_diversity_audit

_mock_ctr = {"n": 0}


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
    _mock_ctr["n"] += 1
    n = _mock_ctr["n"]
    primary = _point(points, plan.primary_point_index)
    title = f"秋冬叠穿内搭层次更自然第{n}种十五字补足"
    body = (
        "换一套叙事：先从早晚温差说起，再落到贴肤面料的细腻度，"
        "接着给一条下装搭配思路，最后点到适合想省心通勤的人。"
        "全程不提任何内部编号，只保留卖点里已有的信息。"
        f"本段为第{n}稿专用后缀，避免批内撞车。" * 3
    )
    q = evaluate_copy_quality(title, body, row, persona, primary, plan)
    return GeneratedCopy(
        title=title,
        body=body,
        llm_prompt="mock-rewrite",
        generator="mock-rewrite",
        generation_mode="大模型生成",
        llm_success=True,
        llm_error="",
        used_primary_point=primary.get("卖点名称", ""),
        used_secondary_point=_point(points, plan.secondary_point_index).get("卖点名称", ""),
        style_reason="mock",
        content_angle="mock",
        title_type=assignment.title_type,
        persona_usage="mock",
        xhs_quality_reason="mock",
        raw_llm_response="{}",
        cache_hit=False,
        **q,
    )


def main() -> None:
    df = read_data(ROOT / "data" / "sample_data_input.csv").head(2)
    base = process_dataframe(
        df,
        use_llm=False,
        generation_mode="模板生成",
        max_rows=2,
        enable_semantic=True,
        semantic_threshold=0.78,
        enable_directed_rewrite=False,
        perf_out=None,
    )
    dup_body = (
        "这件夏天通勤穿很透气，棉质贴肤不闷汗，配西装裤也利落。"
        "周末逛街也能穿，版型不挑人，日常好搭。"
    )
    dup_title = "夏天通勤这件短袖真的省心又好搭十五字"
    work = base.copy()
    work["生成标题"] = dup_title
    work["生成正文"] = dup_body
    work = append_dedup_columns(
        work,
        ngram_threshold=0.45,
        n=3,
        enable_semantic=True,
        semantic_threshold=0.78,
    )
    work = append_title_diversity_audit(work)
    assert work["是否疑似重复"].eq("是").all(), "两条完全相同的稿应被判为疑似重复"

    sim_before = float(work.loc[0, "最大相似度"])
    sem_before = float(work.loc[0, "最大语义相似度"])

    from src.rewrite_pipeline import apply_directed_rewrites

    perf = LLMPerfCounters()
    with patch("src.rewrite_pipeline._rewrite_llm_configured", return_value=True), patch(
        "src.rewrite_pipeline.rewrite_copy_llm", side_effect=_mock_rewrite_gc
    ):
        out, rw_count, _stats = apply_directed_rewrites(
            work,
            ngram_threshold=0.45,
            ngram_size=3,
            enable_semantic=True,
            semantic_threshold=0.78,
            max_rewrite_attempts=1,
            llm_use_cache=False,
            llm_cache_dir=ROOT / "outputs" / "llm_cache_test_rw",
            llm_perf=perf,
            rewrite_trigger_mode="严格",
            rewrite_max_workers=5,
        )

    assert rw_count == 2, f"两条问题稿均应成功重写，实际 {rw_count}"
    assert out["是否触发重写"].eq("是").all()

    t0, t1 = out.loc[out.index[0], "生成标题"], out.loc[out.index[1], "生成标题"]
    assert t0 != dup_title and t1 != dup_title, "标题应被改写"
    assert out.loc[out.index[0], "生成正文"] != dup_body

    sim_after = float(out.loc[out.index[0], "最大相似度"])
    sem_after = float(out.loc[out.index[0], "最大语义相似度"])
    assert sim_after <= sim_before + 1e-6, "重写后 n-gram 最大相似度应不升高"
    assert sem_after <= sem_before + 1e-6, "重写后语义相似度应不升高"

    # 明显变化：与旧稿 n-gram 交集应变低
    old_pair = dup_title + "\n" + dup_body
    new_pair = str(out.loc[out.index[0], "生成标题"]) + "\n" + str(out.loc[out.index[0], "生成正文"])
    assert ngram_similarity(old_pair, new_pair, n=3) < 0.55, "新旧稿字面重合应明显下降"

    leak_terms = ("32527A029S85", "32537A014S59", "DA00051593", "DA00458499", "王雪廷", "汪於芝")
    blob = "\n".join(out["生成标题"].astype(str) + out["生成正文"].astype(str))
    for w in leak_terms:
        assert w not in blob, f"正文/标题不应泄露内部字段片段: {w}"

    print("verify_rewrite_pipeline: 全部断言通过。")


if __name__ == "__main__":
    main()
