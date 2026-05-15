#!/usr/bin/env python3
"""
验收小红书正文长度规则（不调用真实 LLM API）：
- 去空白后正文 ≤100 字（模板批处理）
- 截断/压缩函数 `_limit_body_compact` 可将超长正文压至上限内
- `evaluate_copy_quality` / `正文长度状态` / `是否正文超长` / `是否内容偏短` 口径
- 导出列含「正文字数」「正文长度状态」等
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.copy_generator import (  # noqa: E402
    BODY_MAX_COMPACT_CHARS,
    evaluate_copy_quality,
    body_length_status_label,
    _body_char_count,
    _limit_body_compact,
    _point,
)
from src.data_loader import read_data  # noqa: E402
from src.evaluator import process_dataframe  # noqa: E402
from src.persona import assign_persona  # noqa: E402
from src.route_planner import plan_route  # noqa: E402
from src.selling_points import parse_selling_points  # noqa: E402


def main() -> None:
    assert body_length_status_label(39) == "内容偏短"
    assert body_length_status_label(40) == "略短"
    assert body_length_status_label(60) == "合格"
    assert body_length_status_label(100) == "合格"
    assert body_length_status_label(101) == "正文超长"

    long_body = "测" * 160
    clipped = _limit_body_compact(long_body, BODY_MAX_COMPACT_CHARS)
    assert _body_char_count(clipped) <= BODY_MAX_COMPACT_CHARS

    sample = read_data(ROOT / "data" / "sample_data_input.csv").iloc[0].to_dict()
    persona = assign_persona(
        guide_id=str(sample.get("DA工号", "")),
        guide_name=str(sample.get("导购姓名", "")),
        city=str(sample.get("城市", "")),
    )
    points = parse_selling_points(sample.get("必买理由", ""))
    plan = plan_route(
        sku=str(sample.get("款号", "")),
        row_number=1,
        selling_point_count=max(1, len(points)),
    )
    primary = _point(points, plan.primary_point_index)
    title = "十五字测试标题补足到十五字整"

    q_short = evaluate_copy_quality(title, "哈" * 35, sample, persona, primary, plan)
    assert q_short["is_content_short"] is True
    assert q_short["is_body_too_long"] is False
    assert q_short["body_length_status"] == "内容偏短"

    q_mid = evaluate_copy_quality(title, "哈" * 50, sample, persona, primary, plan)
    assert q_mid["is_content_short"] is False
    assert q_mid["body_length_status"] == "略短"

    q_ok = evaluate_copy_quality(title, "哈" * 80, sample, persona, primary, plan)
    assert q_ok["body_length_status"] == "合格"

    q_long = evaluate_copy_quality(title, "哈" * 120, sample, persona, primary, plan)
    assert q_long["is_body_too_long"] is True
    assert q_long["body_length_status"] == "正文超长"

    out = process_dataframe(
        read_data(ROOT / "data" / "sample_data_input.csv").head(15),
        generation_mode="模板生成",
        max_rows=15,
        enable_semantic=False,
        enable_directed_rewrite=False,
    )
    for col in ("正文字数", "是否正文超长", "正文长度状态", "是否内容偏短"):
        assert col in out.columns, f"缺少列: {col}"

    for _, row in out.iterrows():
        body = str(row.get("生成正文", "") or "")
        assert _body_char_count(body) <= BODY_MAX_COMPACT_CHARS, f"正文超长: {_body_char_count(body)}"
    assert (out["是否正文超长"].astype(str).str.strip() == "否").all()

    # 合格 / 略短 应覆盖模板批（不强制全为「合格」）
    st = set(out["正文长度状态"].astype(str).str.strip().unique())
    assert "合格" in st, "应有「合格」长度状态"
    assert "正文超长" not in st, "模板生成不应标记正文超长"

    print("verify_body_length_limit: OK")


if __name__ == "__main__":
    main()
