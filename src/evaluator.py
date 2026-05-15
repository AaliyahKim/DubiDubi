from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.copy_generator import generate_copy
from src.dedup import append_dedup_columns
from src.llm_perf import LLMPerfCounters
from src.persona import assign_persona
from src.route_planner import plan_route
from src.selling_points import parse_selling_points, selling_points_to_json, summarize_selling_points
from src.title_diversity import (
    append_title_diversity_audit,
    assign_title_types_for_batch,
    distinct_title_types_count,
    title_type_max_share,
)
from src.copy_structure_diversity import assign_body_structures_for_batch, assign_emoji_styles_for_batch
from src.rewrite_pipeline import (
    apply_directed_rewrites,
    build_suggest_optimization_notes,
    ensure_rewrite_columns,
    finalize_pass_series,
)


def _ensure_structure_audit_columns(df: pd.DataFrame) -> pd.DataFrame:
    """保证导出 CSV 中结构类验收列存在。"""
    out = df.copy()
    for col in (
        "标题结构类型",
        "正文结构类型",
        "emoji使用方式",
        "主卖点",
        "内容角度",
        "语气变量",
        "是否正文超长",
        "正文长度状态",
    ):
        if col not in out.columns:
            out[col] = ""
    if "主卖点" in out.columns and "使用主卖点" in out.columns:
        m = out["主卖点"].astype(str).str.strip().eq("") | out["主卖点"].isna()
        out.loc[m, "主卖点"] = out.loc[m, "使用主卖点"].astype(str)
    return out


def _resolve_cache_dir(llm_cache_dir: str | Path | None) -> Path | None:
    if llm_cache_dir is None:
        return None
    return Path(llm_cache_dir)


def _title_diversity_hint(batch_index: int, title_plan: list[str]) -> str:
    if batch_index <= 0:
        return "本批次多行生成：请勿套同一标题公式；避免与上一条标题开头六字雷同。"
    pre = "、".join(title_plan[:batch_index])
    return f"本批次前序行已用标题类型（供避让，勿机械照抄句式）：{pre}。请勿与上一条标题首六字相同。"


def _body_structure_hint(batch_index: int, body_plan: list[str]) -> str:
    if batch_index <= 0:
        return "本批次多行：避免每条正文都用「城市/天气/宏大场景→卖点→搭配」同一叙事顺序；按本次 body_structure 换切入角度。"
    pre = "；".join(body_plan[:batch_index])
    return f"本批次前序行已用正文结构（供叙事避让，仍须严格满足本条 body_structure）：{pre}。"


def _process_one_row(
    zero_index: int,
    row_dict: dict[str, Any],
    *,
    use_llm: bool,
    generation_mode: str,
    llm_use_cache: bool,
    llm_cache_dir: Path | None,
    llm_perf: LLMPerfCounters | None,
    assigned_title_type: str,
    assigned_body_structure: str,
    assigned_emoji_style: str,
    title_diversity_hint: str,
    body_diversity_hint: str,
    title_type_repeat_index: int,
) -> tuple[int, dict[str, Any]]:
    row_number = zero_index + 1
    selected_mode = "大模型生成" if use_llm else generation_mode

    persona = assign_persona(
        guide_id=row_dict.get("DA工号", ""),
        guide_name=row_dict.get("导购姓名", ""),
        city=row_dict.get("城市", ""),
    )
    selling_points = parse_selling_points(row_dict.get("必买理由", ""))
    route_plan = plan_route(
        sku=row_dict.get("款号", ""),
        row_number=row_number,
        selling_point_count=len(selling_points),
    )
    copy = generate_copy(
        row_dict,
        persona,
        selling_points,
        route_plan,
        use_llm=use_llm,
        generation_mode=selected_mode,
        llm_use_cache=llm_use_cache,
        llm_cache_dir=llm_cache_dir,
        llm_perf=llm_perf,
        assigned_title_type=assigned_title_type,
        assigned_body_structure=assigned_body_structure,
        assigned_emoji_style=assigned_emoji_style,
        title_diversity_hint=title_diversity_hint,
        body_diversity_hint=body_diversity_hint,
        batch_row_index=zero_index,
        title_type_repeat_index=title_type_repeat_index,
    )

    primary = selling_points[route_plan.primary_point_index % len(selling_points)] if selling_points else {}
    secondary = selling_points[route_plan.secondary_point_index % len(selling_points)] if selling_points else {}

    merged = {
        "原始行号": row_number,
        **row_dict,
        **persona.to_dict(),
        "结构化卖点JSON": selling_points_to_json(selling_points),
        "卖点摘要": summarize_selling_points(selling_points),
        "主卖点名称": primary.get("卖点名称", ""),
        "主卖点类型": primary.get("卖点类型", ""),
        "主卖点用户价值": primary.get("用户价值", ""),
        "辅卖点名称": secondary.get("卖点名称", ""),
        "辅卖点类型": secondary.get("卖点类型", ""),
        **route_plan.to_dict(),
        **copy.to_dict(),
    }
    return row_number, merged


def _finalize_perf_out(
    perf_out: dict[str, Any],
    *,
    elapsed: float,
    processed_rows: int,
    max_workers_used: int,
    llm_perf: LLMPerfCounters | None,
    initial_elapsed: float | None = None,
    rewrite_elapsed: float | None = None,
    rewrite_row_count: int | None = None,
    rewrite_trigger_rate: float | None = None,
    rewrite_max_workers_used: int | None = None,
) -> None:
    perf_out["elapsed_seconds"] = round(float(elapsed), 3)
    if initial_elapsed is not None:
        perf_out["initial_elapsed_seconds"] = round(float(initial_elapsed), 3)
    if rewrite_elapsed is not None:
        perf_out["rewrite_elapsed_seconds"] = round(float(rewrite_elapsed), 3)
    if rewrite_row_count is not None:
        perf_out["rewrite_row_count"] = int(rewrite_row_count)
    if rewrite_trigger_rate is not None:
        perf_out["rewrite_trigger_rate"] = round(float(rewrite_trigger_rate), 4)
    if rewrite_max_workers_used is not None:
        perf_out["rewrite_max_workers_used"] = int(rewrite_max_workers_used)
    perf_out["processed_rows"] = int(processed_rows)
    perf_out["avg_seconds_per_row"] = round(float(elapsed) / processed_rows, 3) if processed_rows else 0.0
    perf_out["max_workers_used"] = int(max_workers_used)
    if llm_perf is not None:
        perf_out["llm_gen_api_calls"] = int(llm_perf.llm_gen_api_calls)
        perf_out["llm_rewrite_api_calls"] = int(llm_perf.llm_rewrite_api_calls)
        perf_out["llm_api_calls"] = int(llm_perf.llm_api_calls)
        perf_out["llm_gen_cache_hits"] = int(llm_perf.llm_gen_cache_hits)
        perf_out["llm_rewrite_cache_hits"] = int(llm_perf.llm_rewrite_cache_hits)
        perf_out["llm_cache_hits"] = int(llm_perf.llm_cache_hits)
    else:
        perf_out["llm_gen_api_calls"] = 0
        perf_out["llm_rewrite_api_calls"] = 0
        perf_out["llm_api_calls"] = 0
        perf_out["llm_gen_cache_hits"] = 0
        perf_out["llm_rewrite_cache_hits"] = 0
        perf_out["llm_cache_hits"] = 0


def process_dataframe(
    df: pd.DataFrame,
    similarity_threshold: float = 0.45,
    ngram_size: int = 3,
    use_llm: bool = False,
    generation_mode: str = "模板生成",
    *,
    max_rows: int = 0,
    max_workers: int = 1,
    llm_use_cache: bool = True,
    llm_cache_dir: str | Path | None = None,
    enable_semantic: bool = True,
    semantic_threshold: float = 0.78,
    perf_out: dict[str, Any] | None = None,
    enable_directed_rewrite: bool = True,
    max_rewrite_attempts: int = 1,
    rewrite_trigger_mode: str = "严格",
) -> pd.DataFrame:
    t0 = time.perf_counter()
    work_df = df if max_rows <= 0 else df.head(int(max_rows))
    tasks = [(i, row.to_dict()) for i, (_, row) in enumerate(work_df.iterrows())]

    llm_mode = use_llm or generation_mode == "大模型生成"
    n_tasks = len(tasks)
    workers = max(1, min(int(max_workers), n_tasks)) if n_tasks else 1
    if not llm_mode:
        workers = 1

    llm_perf: LLMPerfCounters | None = LLMPerfCounters() if perf_out is not None else None

    cache_path = _resolve_cache_dir(llm_cache_dir)

    row_keys = [f"{rd.get('款号', '')}|{i}" for i, rd in tasks]
    title_plan = assign_title_types_for_batch(len(tasks), row_keys)
    body_plan = assign_body_structures_for_batch(len(tasks), row_keys)
    emoji_plan = assign_emoji_styles_for_batch(len(tasks), row_keys)
    type_repeat_counts: dict[str, int] = {}
    title_type_repeat_ordinals: list[int] = []
    for tt in title_plan:
        type_repeat_counts[tt] = type_repeat_counts.get(tt, 0) + 1
        title_type_repeat_ordinals.append(type_repeat_counts[tt])

    if workers == 1:
        ordered = [
            _process_one_row(
                i,
                rd,
                use_llm=use_llm,
                generation_mode=generation_mode,
                llm_use_cache=llm_use_cache,
                llm_cache_dir=cache_path,
                llm_perf=llm_perf,
                assigned_title_type=title_plan[i],
                assigned_body_structure=body_plan[i],
                assigned_emoji_style=emoji_plan[i],
                title_diversity_hint=_title_diversity_hint(i, title_plan),
                body_diversity_hint=_body_structure_hint(i, body_plan),
                title_type_repeat_index=title_type_repeat_ordinals[i],
            )
            for i, rd in tasks
        ]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _process_one_row,
                    i,
                    rd,
                    use_llm=use_llm,
                    generation_mode=generation_mode,
                    llm_use_cache=llm_use_cache,
                    llm_cache_dir=cache_path,
                    llm_perf=llm_perf,
                    assigned_title_type=title_plan[i],
                    assigned_body_structure=body_plan[i],
                    assigned_emoji_style=emoji_plan[i],
                    title_diversity_hint=_title_diversity_hint(i, title_plan),
                    body_diversity_hint=_body_structure_hint(i, body_plan),
                    title_type_repeat_index=title_type_repeat_ordinals[i],
                )
                for i, rd in tasks
            ]
            ordered = [f.result() for f in futures]

    ordered.sort(key=lambda item: item[0])
    generated_rows = [row for _, row in ordered]

    result_df = pd.DataFrame(generated_rows)
    elapsed = time.perf_counter() - t0

    if result_df.empty:
        if perf_out is not None:
            _finalize_perf_out(
                perf_out,
                elapsed=elapsed,
                processed_rows=n_tasks,
                max_workers_used=workers,
                llm_perf=llm_perf,
                initial_elapsed=elapsed,
                rewrite_elapsed=0.0,
                rewrite_row_count=0,
                rewrite_trigger_rate=0.0,
                rewrite_max_workers_used=0,
            )
        return result_df

    out = append_dedup_columns(
        result_df,
        ngram_threshold=similarity_threshold,
        n=ngram_size,
        enable_semantic=enable_semantic,
        semantic_threshold=semantic_threshold,
    )
    out = append_title_diversity_audit(out)
    elapsed_initial = time.perf_counter() - t0

    rewrite_elapsed = 0.0
    rewrite_row_count = 0
    rw_stats: dict[str, Any] = {"rewrite_workers_used": 0}
    rw_attempts = max(0, min(2, int(max_rewrite_attempts)))
    rewrite_workers = max(1, min(5, int(max_workers)))
    if enable_directed_rewrite and rw_attempts > 0 and not out.empty:
        t_rw = time.perf_counter()
        out, rewrite_row_count, rw_stats = apply_directed_rewrites(
            out,
            ngram_threshold=similarity_threshold,
            ngram_size=ngram_size,
            enable_semantic=enable_semantic,
            semantic_threshold=semantic_threshold,
            max_rewrite_attempts=rw_attempts,
            llm_use_cache=llm_use_cache,
            llm_cache_dir=cache_path,
            llm_perf=llm_perf,
            rewrite_trigger_mode=rewrite_trigger_mode,
            rewrite_max_workers=rewrite_workers,
        )
        rewrite_elapsed = time.perf_counter() - t_rw
    else:
        out = ensure_rewrite_columns(out)
        out["建议优化说明"] = out.apply(build_suggest_optimization_notes, axis=1)
        out["最终是否通过"] = finalize_pass_series(out)
    elapsed = time.perf_counter() - t0
    if perf_out is not None:
        perf_out["title_type_max_share"] = round(title_type_max_share(out), 4)
        perf_out["title_type_distinct_count"] = distinct_title_types_count(out)
        rw_rate = (rewrite_row_count / n_tasks) if n_tasks else 0.0
        _finalize_perf_out(
            perf_out,
            elapsed=elapsed,
            processed_rows=n_tasks,
            max_workers_used=workers,
            llm_perf=llm_perf,
            initial_elapsed=elapsed_initial,
            rewrite_elapsed=rewrite_elapsed,
            rewrite_row_count=rewrite_row_count,
            rewrite_trigger_rate=rw_rate,
            rewrite_max_workers_used=int(rw_stats.get("rewrite_workers_used", 0)),
        )
    return _ensure_structure_audit_columns(out)


def calculate_metrics(result_df: pd.DataFrame) -> dict[str, Any]:
    if result_df.empty:
        return {
            "total": 0,
            "suspected_count": 0,
            "duplicate_rate": 0.0,
            "avg_similarity": 0.0,
            "max_similarity": 0.0,
            "semantic_suspected_count": 0,
            "max_semantic_similarity": 0.0,
            "high_risk_count": 0,
            "poc_score": 0,
        }

    similarities = pd.to_numeric(result_df["最大相似度"], errors="coerce").fillna(0)
    suspected = result_df["是否疑似重复"].eq("是")
    high_risk = result_df["重复风险"].eq("高")
    duplicate_rate = suspected.mean()
    avg_similarity = similarities.mean()
    max_similarity = similarities.max()

    if "语义超阈" in result_df.columns:
        semantic_suspected = result_df["语义超阈"].eq("是").sum()
    else:
        semantic_suspected = 0
    sem_col = pd.to_numeric(result_df.get("最大语义相似度", pd.Series(dtype=float)), errors="coerce").fillna(0)
    max_semantic_similarity = float(sem_col.max()) if len(sem_col) else 0.0

    score = 100
    score -= min(45, duplicate_rate * 100 * 0.6)
    score -= min(25, max(0, max_similarity - 0.45) * 100 * 0.7)
    score -= min(20, max(0, avg_similarity - 0.28) * 100 * 0.8)
    score -= min(10, high_risk.mean() * 100 * 0.4)

    return {
        "total": int(len(result_df)),
        "suspected_count": int(suspected.sum()),
        "duplicate_rate": float(duplicate_rate),
        "avg_similarity": float(avg_similarity),
        "max_similarity": float(max_similarity),
        "semantic_suspected_count": int(semantic_suspected),
        "max_semantic_similarity": max_semantic_similarity,
        "high_risk_count": int(high_risk.sum()),
        "poc_score": max(0, round(score, 1)),
        "route_distribution": result_df["卖点路线"].value_counts().to_dict(),
        "model_distribution": result_df["模型组合ID"].value_counts().to_dict(),
    }


def save_result_csv(result_df: pd.DataFrame, output_dir: str | Path = "outputs") -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    filename = f"xhs_copy_dedup_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    target = output_path / filename
    result_df.to_csv(target, index=False, encoding="utf-8-sig")
    return target


def to_csv_bytes(result_df: pd.DataFrame) -> bytes:
    return result_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
