#!/usr/bin/env python3
"""
标题多样性验收（默认模板生成 30 条，无需 LLM）：
- 标题不含款号/SKU/DA/导购姓名
- 至少 6 种不同标题类型
- 任一标题类型占比 ≤ 40%
- 标题完全重复数为 0
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.data_loader import read_data  # noqa: E402
from src.evaluator import process_dataframe  # noqa: E402
from src.title_diversity import distinct_title_types_count, title_type_max_share  # noqa: E402


def main() -> None:
    sample = ROOT / "data" / "sample_data_input.csv"
    df = read_data(sample).head(30)
    if len(df) < 30:
        print(f"警告：示例仅 {len(df)} 行，不足 30 条，将按实际行数验证。")

    perf: dict = {}
    out = process_dataframe(
        df,
        generation_mode="模板生成",
        max_rows=30,
        enable_semantic=False,
        perf_out=perf,
        enable_directed_rewrite=False,
    )

    for _, row in out.iterrows():
        t = str(row["生成标题"])
        sku = str(row.get("款号", "")).strip()
        if sku and sku in t:
            raise AssertionError(f"标题含款号/SKU: {t}")
        name = str(row.get("导购姓名", "")).strip()
        if name and name in t:
            raise AssertionError(f"标题含导购姓名: {t}")
        gid = str(row.get("DA工号", "")).strip()
        if gid and gid in t:
            raise AssertionError(f"标题含 DA 工号: {t}")

    dup = (out["标题是否重复"] == "是").sum()
    assert dup == 0, f"标题完全重复数应为 0，实际 {dup}"

    n_types = distinct_title_types_count(out)
    if len(out) >= 6:
        assert n_types >= 6, f"标题类型至少 6 种，实际 {n_types}"

    share = title_type_max_share(out)
    assert share <= 0.40001, f"单一标题类型占比应 ≤40%，实际 {share:.2%}"

    print("标题多样性验证通过。")
    print("distinct title types:", n_types, "max share:", round(share, 4))
    print("perf title_type_max_share:", perf.get("title_type_max_share"))


if __name__ == "__main__":
    main()
