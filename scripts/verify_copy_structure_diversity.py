#!/usr/bin/env python3
"""
表达结构多样性验收（默认模板生成 30 条，不调用 LLM）：
- 标题结构类型 ≥ 8 种；正文结构类型 ≥ 8 种；emoji 使用方式 ≥ 3 种
- 正文 ≥70% 为 2 段以上
- 指定正文结构标签至少各出现 1 次（与池中名称前缀一致）
- 标题/正文不含款号、DA、导购姓名；不含低质营销词
- 导出列含结构验收字段
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.copy_generator import _body_char_count  # noqa: E402
from src.copy_structure_diversity import count_text_paragraphs  # noqa: E402
from src.data_loader import read_data  # noqa: E402
from src.evaluator import process_dataframe  # noqa: E402

LOW_QUALITY = ("必入", "闭眼冲", "爆款", "神仙单品")

# 与 BODY_STRUCTURE_NAMES / 用户命名一致的前缀或子串
MUST_BODY_SUBSTR = [
    "清单型：喜欢的 3 个点",
    "一句话分段型：每段一句，像备忘录",
    "反差开头 + 上身体验 + 搭配落点",
    "试穿日记型：今天穿去哪 + 上身反馈",
    "轻测评型：优点 + 注意点 + 搭配建议",
]


def main() -> None:
    sample = ROOT / "data" / "sample_data_input.csv"
    df = read_data(sample).head(30)
    n = len(df)
    if n < 30:
        print(f"警告：示例仅 {n} 行，不足 30 条，将按实际行数验证。")

    perf: dict = {}
    out = process_dataframe(
        df,
        generation_mode="模板生成",
        max_rows=30,
        enable_semantic=False,
        perf_out=perf,
        enable_directed_rewrite=False,
    )

    for col in (
        "标题结构类型",
        "正文结构类型",
        "emoji使用方式",
        "主卖点",
        "内容角度",
        "语气变量",
        "正文字数",
        "是否正文超长",
        "正文长度状态",
    ):
        assert col in out.columns, f"缺少列: {col}"

    if n >= 8:
        assert out["标题结构类型"].astype(str).nunique() >= 8, "标题结构类型不足 8 种"
        assert out["正文结构类型"].astype(str).nunique() >= 8, "正文结构类型不足 8 种"
        assert out["emoji使用方式"].astype(str).nunique() >= 3, "emoji 使用方式不足 3 种"

    multi = 0
    for _, row in out.iterrows():
        body = str(row.get("生成正文", "") or "")
        if count_text_paragraphs(body) >= 2:
            multi += 1
    if n > 0:
        assert multi / n >= 0.69, f"多段正文占比应 ≥70%，实际 {multi / n:.1%}"

    bs_col = out["正文结构类型"].astype(str)
    for sub in MUST_BODY_SUBSTR:
        assert bs_col.str.contains(sub, regex=False).any(), f"正文结构未覆盖必选类型: {sub}"

    for _, row in out.iterrows():
        blob = str(row.get("生成标题", "")) + "\n" + str(row.get("生成正文", ""))
        sku = str(row.get("款号", "")).strip()
        if sku and sku in blob:
            raise AssertionError(f"文案含款号/SKU: {sku}")
        name = str(row.get("导购姓名", "")).strip()
        if name and name in blob:
            raise AssertionError("文案含导购姓名")
        gid = str(row.get("DA工号", "")).strip()
        if gid and gid in blob:
            raise AssertionError("文案含 DA 工号")
        for w in LOW_QUALITY:
            if w in blob:
                raise AssertionError(f"含低质营销词: {w}")
        bc = _body_char_count(str(row.get("生成正文", "") or ""))
        assert bc <= 100, f"正文超过100字（去空白计）: {bc}"

    assert (out["是否正文超长"].astype(str).str.strip() == "否").all(), "模板生成不应出现正文超长"
    print("标题结构种数:", out["标题结构类型"].nunique())
    print("正文结构种数:", out["正文结构类型"].nunique())
    print("emoji 策略种数:", out["emoji使用方式"].nunique())
    print("多段正文占比:", f"{(multi / n):.1%}" if n else "N/A")


if __name__ == "__main__":
    main()
