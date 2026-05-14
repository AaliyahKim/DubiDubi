from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.copy_generator import generate_copy
from src.dedup import append_dedup_columns
from src.persona import assign_persona
from src.route_planner import plan_route
from src.selling_points import parse_selling_points, selling_points_to_json, summarize_selling_points


def process_dataframe(
    df: pd.DataFrame,
    similarity_threshold: float = 0.45,
    ngram_size: int = 3,
    use_llm: bool = False,
    generation_mode: str = "模板生成",
) -> pd.DataFrame:
    generated_rows: list[dict[str, Any]] = []
    selected_mode = "大模型生成" if use_llm else generation_mode

    for zero_index, (_, row) in enumerate(df.iterrows()):
        row_number = zero_index + 1
        row_dict = row.to_dict()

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
        )

        primary = selling_points[route_plan.primary_point_index % len(selling_points)] if selling_points else {}
        secondary = selling_points[route_plan.secondary_point_index % len(selling_points)] if selling_points else {}

        generated_rows.append(
            {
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
        )

    result_df = pd.DataFrame(generated_rows)
    if result_df.empty:
        return result_df

    return append_dedup_columns(
        result_df,
        threshold=similarity_threshold,
        n=ngram_size,
    )


def calculate_metrics(result_df: pd.DataFrame) -> dict[str, Any]:
    if result_df.empty:
        return {
            "total": 0,
            "suspected_count": 0,
            "duplicate_rate": 0.0,
            "avg_similarity": 0.0,
            "max_similarity": 0.0,
            "high_risk_count": 0,
            "poc_score": 0,
        }

    similarities = pd.to_numeric(result_df["最大相似度"], errors="coerce").fillna(0)
    suspected = result_df["是否疑似重复"].eq("是")
    high_risk = result_df["重复风险"].eq("高")
    duplicate_rate = suspected.mean()
    avg_similarity = similarities.mean()
    max_similarity = similarities.max()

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
