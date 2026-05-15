"""POC 0.3-B：定向 LLM 重写（严格触发）+ 标题句式相似本地换题；支持并发重写与分账缓存统计。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from src.copy_generator import (
    _limit,
    _point,
    evaluate_copy_quality,
    rewrite_copy_llm,
    sanitize_output_text,
    _has_internal_info,
    _contains_any,
)
from src.data_loader import REQUIRED_COLUMNS
from src.dedup import append_dedup_columns
from src.llm_perf import LLMPerfCounters
from src.persona import assign_persona
from src.route_planner import RoutePlan, reassign_route_for_rewrite, route_plan_with_rewrite
from src.selling_points import parse_selling_points, selling_points_to_json, summarize_selling_points
from src.title_diversity import TITLE_TYPES_ALL, append_title_diversity_audit, pick_template_title
from src.copy_structure_diversity import next_body_structure_for_rewrite, next_emoji_style_for_rewrite

# 触发「严格模式」LLM 重写的泄露类检测（正文/标题）
_LEAK_TRIGGER_TERMS = [
    "价格",
    "库存",
    "联系方式",
    "微信",
    "电话",
    "加微信",
    "私信",
    "最低价",
    "仅剩",
]

REWRITE_COLUMN_DEFAULTS: dict[str, Any] = {
    "是否触发重写": "否",
    "重写原因": "",
    "重写次数": 0,
    "重写前标题": "",
    "重写前正文": "",
    "重写后标题": "",
    "重写后正文": "",
    "重写后最大 n-gram 相似度": "",
    "重写后最大语义相似度": "",
    "最终是否通过": "",
    "标题本地优化": "否",
    "建议优化说明": "",
}


def _rewrite_llm_configured() -> bool:
    import os

    from dotenv import load_dotenv

    from src.copy_generator import PROJECT_ROOT

    load_dotenv(PROJECT_ROOT / ".env", override=True)
    return bool(os.getenv("LLM_API_KEY", "").strip() and os.getenv("LLM_MODEL", "").strip())


def row_has_strict_leak(row: pd.Series, title: str, body: str) -> bool:
    rd = _input_row_dict(row)
    persona = assign_persona(
        guide_id=str(rd.get("DA工号", "")),
        guide_name=str(rd.get("导购姓名", "")),
        city=str(rd.get("城市", "")),
    )
    text = f"{title}\n{body}"
    if _has_internal_info(text, rd, persona):
        return True
    sku = str(row.get("款号", "")).strip()
    if sku and sku in text:
        return True
    if _contains_any(text, _LEAK_TRIGGER_TERMS):
        return True
    return False


def collect_strict_llm_tags(
    row: pd.Series,
    *,
    ngram_threshold: float,
    semantic_threshold: float,
    enable_semantic: bool,
) -> list[str]:
    tags: list[str] = []
    if row.get("标题是否重复") == "是":
        tags.append("标题完全重复")
    if str(row.get("是否正文超长", "")).strip() == "是":
        tags.append("正文超长")
    try:
        n_sim = float(row.get("最大相似度", 0) or 0)
    except (TypeError, ValueError):
        n_sim = 0.0
    if n_sim >= ngram_threshold:
        tags.append("n-gram字面重复")
    if enable_semantic:
        try:
            s_sim = float(row.get("最大语义相似度", 0) or 0)
        except (TypeError, ValueError):
            s_sim = 0.0
        if s_sim >= semantic_threshold:
            tags.append("语义相似")
    title = str(row.get("生成标题", "") or "")
    body = str(row.get("生成正文", "") or "")
    if row_has_strict_leak(row, title, body):
        tags.append("内部字段或违规信息泄露")
    return tags


def collect_loose_extra_llm_tags(row: pd.Series) -> list[str]:
    tags: list[str] = []
    if row.get("是否内容偏短") == "是":
        tags.append("内容偏短")
    if row.get("是否卖点弱") == "是":
        tags.append("卖点弱")
    if row.get("是否缺少场景") == "是":
        tags.append("缺少场景")
    if row.get("是否缺少搭配建议") == "是":
        tags.append("缺少搭配建议")
    if row.get("是否出现禁用词") == "是":
        tags.append("禁用词")
    if row.get("是否人设植入生硬") == "是":
        tags.append("人设植入生硬")
    return tags


def build_suggest_optimization_notes(row: pd.Series) -> str:
    parts: list[str] = []
    if row.get("标题句式是否相似") == "是":
        parts.append("标题句式与其他稿雷同")
    if row.get("是否内容偏短") == "是":
        parts.append("内容偏短")
    if str(row.get("是否正文超长", "")).strip() == "是":
        parts.append("正文超长")
    if row.get("是否卖点弱") == "是":
        parts.append("卖点弱")
    if row.get("是否缺少场景") == "是":
        parts.append("缺少场景")
    if row.get("是否缺少搭配建议") == "是":
        parts.append("缺少搭配建议")
    rq = str(row.get("小红书质量理由", "")).strip()
    if len(rq) < 10:
        parts.append("小红书质量理由可加强")
    return "；".join(dict.fromkeys(parts))


def collect_llm_rewrite_tags(
    row: pd.Series,
    *,
    rewrite_trigger_mode: str,
    ngram_threshold: float,
    semantic_threshold: float,
    enable_semantic: bool,
) -> list[str]:
    strict = collect_strict_llm_tags(
        row,
        ngram_threshold=ngram_threshold,
        semantic_threshold=semantic_threshold,
        enable_semantic=enable_semantic,
    )
    if rewrite_trigger_mode.strip() == "宽松":
        extra = collect_loose_extra_llm_tags(row)
        return list(dict.fromkeys([*strict, *extra]))
    return strict


def row_needs_llm_rewrite(
    row: pd.Series,
    *,
    rewrite_trigger_mode: str,
    ngram_threshold: float,
    semantic_threshold: float,
    enable_semantic: bool,
) -> tuple[bool, str]:
    tags = collect_llm_rewrite_tags(
        row,
        rewrite_trigger_mode=rewrite_trigger_mode,
        ngram_threshold=ngram_threshold,
        semantic_threshold=semantic_threshold,
        enable_semantic=enable_semantic,
    )
    if not tags:
        return False, ""
    return True, "；".join(tags)


def row_needs_local_title_only(
    row: pd.Series,
    *,
    rewrite_trigger_mode: str,
    ngram_threshold: float,
    semantic_threshold: float,
    enable_semantic: bool,
) -> bool:
    """仅标题句式相似，且无严格/宽松 LLM 触发项时，做本地换标题。"""
    if row.get("标题句式是否相似") != "是":
        return False
    need_llm, _ = row_needs_llm_rewrite(
        row,
        rewrite_trigger_mode=rewrite_trigger_mode,
        ngram_threshold=ngram_threshold,
        semantic_threshold=semantic_threshold,
        enable_semantic=enable_semantic,
    )
    return not need_llm


def route_plan_from_result_row(row: pd.Series) -> RoutePlan:
    try:
        pri = max(0, int(row.get("主卖点序号", 1) or 1) - 1)
    except (TypeError, ValueError):
        pri = 0
    try:
        sec = max(0, int(row.get("辅卖点序号", 1) or 1) - 1)
    except (TypeError, ValueError):
        sec = 0
    return RoutePlan(
        route_id=str(row.get("卖点路线ID", "A") or "A"),
        route_name=str(row.get("卖点路线", "") or ""),
        route_opening=str(row.get("路线说明", "") or ""),
        variable_combo_id=str(row.get("变量组合ID", "B01") or "B01"),
        scene=str(row.get("场景变量", "") or ""),
        structure=str(row.get("文案结构变量", "") or ""),
        tone=str(row.get("语气变量", "") or ""),
        model_combo_id=str(row.get("模型组合ID", "C1") or "C1"),
        model_combo=str(row.get("模型组合", "") or ""),
        model_reason=str(row.get("模型组合说明", "") or ""),
        primary_point_index=pri,
        secondary_point_index=sec,
    )


def _input_row_dict(row: pd.Series) -> dict[str, Any]:
    d = row.to_dict()
    for col in REQUIRED_COLUMNS:
        if col not in d:
            d[col] = ""
    return d


def _final_pass_ok(row: pd.Series) -> str:
    if row.get("是否疑似重复") != "否":
        return "否"
    if row.get("标题是否重复") == "是" or row.get("标题句式是否相似") == "是":
        return "否"
    checks = [
        "是否正文超长",
        "是否内容偏短",
        "是否卖点弱",
        "是否缺少场景",
        "是否缺少搭配建议",
        "是否出现禁用词",
        "是否泄露内部信息",
    ]
    for c in checks:
        if row.get(c) == "是":
            return "否"
    return "是"


def finalize_pass_series(df: pd.DataFrame) -> pd.Series:
    return df.apply(_final_pass_ok, axis=1)


def ensure_rewrite_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, default in REWRITE_COLUMN_DEFAULTS.items():
        if col not in out.columns:
            out[col] = default
    return out


def _filter_tags_for_route(tags: list[str]) -> list[str]:
    """路线重分配不需要「标题句式」类（已由本地处理）。"""
    skip = {"标题句式相似"}
    return [t for t in tags if t not in skip]


def _yes_no(value: bool) -> str:
    return "是" if value else "否"


def _pack_quality_for_row(q: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    mapping = {
        "body_char_count": "正文字数",
        "is_content_short": "是否内容偏短",
        "is_body_too_long": "是否正文超长",
        "body_length_status": "正文长度状态",
        "is_selling_point_weak": "是否卖点弱",
        "is_missing_scene": "是否缺少场景",
        "is_missing_styling_suggestion": "是否缺少搭配建议",
        "has_forbidden_term": "是否出现禁用词",
        "has_internal_info_leak": "是否泄露内部信息",
        "has_stiff_persona_insert": "是否人设植入生硬",
    }
    for k, col in mapping.items():
        if k not in q:
            continue
        v = q[k]
        if k == "body_length_status":
            out[col] = str(v)
        elif isinstance(v, bool):
            out[col] = _yes_no(v)
        else:
            out[col] = v
    return out


def _apply_local_title_for_row(
    row: pd.Series,
    pos_index: int,
) -> dict[str, Any]:
    """从标题公式库换题，不改正文。"""
    rd = _input_row_dict(row)
    persona = assign_persona(
        guide_id=str(rd.get("DA工号", "")),
        guide_name=str(rd.get("导购姓名", "")),
        city=str(rd.get("城市", "")),
    )
    points = parse_selling_points(rd.get("必买理由", ""))
    plan0 = route_plan_from_result_row(row)
    primary = _point(points, plan0.primary_point_index)
    primary_name = primary.get("卖点名称", "")
    cur_tt = str(row.get("标题类型", "") or "").strip()
    if cur_tt in TITLE_TYPES_ALL:
        ti = TITLE_TYPES_ALL.index(cur_tt)
    else:
        ti = 0
    new_tt = TITLE_TYPES_ALL[(ti + 1 + pos_index) % len(TITLE_TYPES_ALL)]
    row_key = f"{rd.get('款号', '')}|local-title|{pos_index}"
    type_repeat = int(row.get("原始行号", pos_index + 1) or 1) % 50 + pos_index
    raw_title = pick_template_title(new_tt, row_key, primary_name, pos_index, type_repeat)
    title = _limit(sanitize_output_text(raw_title, rd, persona), 28)
    body = str(row.get("生成正文", "") or "")
    q = evaluate_copy_quality(title, body, rd, persona, primary, plan0)
    patch: dict[str, Any] = {
        "生成标题": title,
        "标题类型": new_tt,
        "标题结构类型": new_tt,
        "标题本地优化": "是",
    }
    patch.update(_pack_quality_for_row(q))
    return patch


def _rewrite_one_llm_job(
    job: dict[str, Any],
    *,
    llm_use_cache: bool,
    llm_cache_dir: Path | None,
    llm_perf: LLMPerfCounters | None,
) -> tuple[int, dict[str, Any] | None]:
    """返回 (行位置索引, 成功时的应用载荷；失败为 None)。"""
    i = job["pos_index"]
    row = job["row_series"]
    trigger = job["trigger"]
    tags = job["tags_for_route"]
    rd = job["rd"]
    try:
        persona = assign_persona(
            guide_id=str(rd.get("DA工号", "")),
            guide_name=str(rd.get("导购姓名", "")),
            city=str(rd.get("城市", "")),
        )
        points = job["points"]
        plan0 = job["plan0"]
        primary = _point(points, plan0.primary_point_index)
        secondary = _point(points, plan0.secondary_point_index)
        row_salt = job["row_salt"]
        assignment = reassign_route_for_rewrite(
            plan0,
            _filter_tags_for_route(tags),
            str(row.get("标题类型", "") or ""),
            primary,
            secondary,
            points,
            row_salt=row_salt,
        )
        new_plan = route_plan_with_rewrite(plan0, assignment)
        old_title = str(row.get("生成标题", "") or "")
        old_body = str(row.get("生成正文", "") or "")
        rw_salt = f"{old_title}|{old_body}|{row_salt}"
        new_bs = next_body_structure_for_rewrite(str(row.get("正文结构类型", "") or ""), rw_salt)
        new_es = next_emoji_style_for_rewrite(str(row.get("emoji使用方式", "") or "none"), rw_salt)
        gc = rewrite_copy_llm(
            rd,
            persona,
            points,
            new_plan,
            old_title=old_title,
            old_body=old_body,
            trigger_reason=trigger,
            assignment=assignment,
            use_cache=llm_use_cache,
            cache_dir=llm_cache_dir,
            llm_perf=llm_perf,
            rewrite_body_structure=new_bs,
            rewrite_emoji_style=new_es,
        )
        if not gc.llm_success:
            return i, None
        return i, {
            "gc": gc,
            "new_plan": new_plan,
            "trigger": trigger,
            "points": points,
            "rd": rd,
        }
    except Exception:  # noqa: BLE001
        return i, None


def apply_directed_rewrites(
    df: pd.DataFrame,
    *,
    ngram_threshold: float,
    ngram_size: int,
    enable_semantic: bool,
    semantic_threshold: float,
    max_rewrite_attempts: int,
    llm_use_cache: bool,
    llm_cache_dir: Path | None,
    llm_perf: LLMPerfCounters | None,
    rewrite_trigger_mode: str = "严格",
    rewrite_max_workers: int = 1,
) -> tuple[pd.DataFrame, int, dict[str, Any]]:
    """
    返回 (DataFrame, LLM 成功重写累计次数, 统计信息)。
    统计信息含 rewrite_workers_used。
    """
    stats: dict[str, Any] = {"rewrite_workers_used": 0}
    out = ensure_rewrite_columns(df)
    if out.empty:
        out["最终是否通过"] = finalize_pass_series(out)
        return out, 0, stats
    if max_rewrite_attempts <= 0:
        out["最终是否通过"] = finalize_pass_series(out)
        return out, 0, stats
    if not _rewrite_llm_configured():
        out["建议优化说明"] = out.apply(build_suggest_optimization_notes, axis=1)
        out["最终是否通过"] = finalize_pass_series(out)
        return out, 0, stats

    mode = rewrite_trigger_mode.strip() or "严格"
    rw_workers = max(1, min(5, int(rewrite_max_workers)))
    stats["rewrite_workers_used"] = rw_workers

    total_success = 0
    for _attempt in range(max_rewrite_attempts):
        # 建议优化（每轮刷新）
        out["建议优化说明"] = out.apply(build_suggest_optimization_notes, axis=1)

        # 1) 本地标题（仅句式相似且无 LLM 触发）
        local_changed = 0
        for i in range(len(out)):
            row = out.iloc[i]
            if not row_needs_local_title_only(
                row,
                rewrite_trigger_mode=mode,
                ngram_threshold=ngram_threshold,
                semantic_threshold=semantic_threshold,
                enable_semantic=enable_semantic,
            ):
                continue
            idx_label = out.index[i]
            patch = _apply_local_title_for_row(row, i)
            for k, v in patch.items():
                if k in out.columns:
                    out.loc[idx_label, k] = v
            local_changed += 1

        if local_changed:
            out = append_dedup_columns(
                out,
                ngram_threshold=ngram_threshold,
                n=ngram_size,
                enable_semantic=enable_semantic,
                semantic_threshold=semantic_threshold,
            )
            out = append_title_diversity_audit(out)

        # 2) LLM 定向重写
        llm_indices: list[int] = []
        for i in range(len(out)):
            row = out.iloc[i]
            need, _ = row_needs_llm_rewrite(
                row,
                rewrite_trigger_mode=mode,
                ngram_threshold=ngram_threshold,
                semantic_threshold=semantic_threshold,
                enable_semantic=enable_semantic,
            )
            if need:
                llm_indices.append(i)

        if not llm_indices:
            break

        jobs: list[dict[str, Any]] = []
        for i in llm_indices:
            row = out.iloc[i]
            need, trigger = row_needs_llm_rewrite(
                row,
                rewrite_trigger_mode=mode,
                ngram_threshold=ngram_threshold,
                semantic_threshold=semantic_threshold,
                enable_semantic=enable_semantic,
            )
            if not need:
                continue
            tags = collect_llm_rewrite_tags(
                row,
                rewrite_trigger_mode=mode,
                ngram_threshold=ngram_threshold,
                semantic_threshold=semantic_threshold,
                enable_semantic=enable_semantic,
            )
            rd = _input_row_dict(row)
            points = parse_selling_points(rd.get("必买理由", ""))
            plan0 = route_plan_from_result_row(row)
            jobs.append(
                {
                    "pos_index": i,
                    "row_series": row,
                    "trigger": trigger,
                    "tags_for_route": tags,
                    "rd": rd,
                    "points": points,
                    "plan0": plan0,
                    "row_salt": f"{rd.get('款号', '')}|{row.get('原始行号', i + 1)}|attempt{_attempt}",
                }
            )

        success_this_round = 0
        results: dict[int, dict[str, Any] | None] = {}
        pool_workers = min(rw_workers, len(jobs))
        if len(jobs) == 1:
            i0, payload = _rewrite_one_llm_job(
                jobs[0], llm_use_cache=llm_use_cache, llm_cache_dir=llm_cache_dir, llm_perf=llm_perf
            )
            results[i0] = payload
        else:
            with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                future_map = {
                    pool.submit(
                        _rewrite_one_llm_job,
                        j,
                        llm_use_cache=llm_use_cache,
                        llm_cache_dir=llm_cache_dir,
                        llm_perf=llm_perf,
                    ): j["pos_index"]
                    for j in jobs
                }
                for fut in as_completed(future_map):
                    i0, payload = fut.result()
                    results[i0] = payload

        for i in sorted(results.keys()):
            payload = results[i]
            if not payload:
                continue
            idx_label = out.index[i]
            row = out.iloc[i]
            need, trigger = row_needs_llm_rewrite(
                row,
                rewrite_trigger_mode=mode,
                ngram_threshold=ngram_threshold,
                semantic_threshold=semantic_threshold,
                enable_semantic=enable_semantic,
            )
            if not need:
                continue
            gc = payload["gc"]
            new_plan = payload["new_plan"]
            points = payload["points"]
            rd = payload["rd"]
            old_title = str(row.get("生成标题", "") or "")
            old_body = str(row.get("生成正文", "") or "")
            if str(out.loc[idx_label, "是否触发重写"] or "") != "是":
                out.loc[idx_label, "重写前标题"] = old_title
                out.loc[idx_label, "重写前正文"] = old_body
            cdict = gc.to_dict()
            for k, v in cdict.items():
                if k in out.columns:
                    out.loc[idx_label, k] = v
            pri = _point(points, new_plan.primary_point_index)
            sec = _point(points, new_plan.secondary_point_index)
            out.loc[idx_label, "主卖点名称"] = pri.get("卖点名称", "")
            out.loc[idx_label, "主卖点类型"] = pri.get("卖点类型", "")
            out.loc[idx_label, "主卖点用户价值"] = pri.get("用户价值", "")
            out.loc[idx_label, "辅卖点名称"] = sec.get("卖点名称", "")
            for k, v in new_plan.to_dict().items():
                if k in out.columns:
                    out.loc[idx_label, k] = v
            out.loc[idx_label, "结构化卖点JSON"] = selling_points_to_json(points)
            out.loc[idx_label, "卖点摘要"] = summarize_selling_points(points)
            out.loc[idx_label, "是否触发重写"] = "是"
            out.loc[idx_label, "重写原因"] = trigger
            try:
                prev_n = int(out.loc[idx_label, "重写次数"] or 0)
            except (TypeError, ValueError):
                prev_n = 0
            out.loc[idx_label, "重写次数"] = prev_n + 1
            out.loc[idx_label, "重写后标题"] = gc.title
            out.loc[idx_label, "重写后正文"] = gc.body
            total_success += 1
            success_this_round += 1

        out = append_dedup_columns(
            out,
            ngram_threshold=ngram_threshold,
            n=ngram_size,
            enable_semantic=enable_semantic,
            semantic_threshold=semantic_threshold,
        )
        out = append_title_diversity_audit(out)

        if success_this_round == 0:
            break

    for i in range(len(out)):
        idx = out.index[i]
        if str(out.loc[idx, "是否触发重写"]) == "是":
            try:
                out.loc[idx, "重写后最大 n-gram 相似度"] = round(float(out.loc[idx, "最大相似度"]), 4)
            except (TypeError, ValueError):
                out.loc[idx, "重写后最大 n-gram 相似度"] = ""
            try:
                out.loc[idx, "重写后最大语义相似度"] = round(float(out.loc[idx, "最大语义相似度"]), 4)
            except (TypeError, ValueError):
                out.loc[idx, "重写后最大语义相似度"] = ""
    out["最终是否通过"] = finalize_pass_series(out)
    return out, total_success, stats
