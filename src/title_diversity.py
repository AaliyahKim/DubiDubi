from __future__ import annotations

import hashlib
import re
from typing import Any

import pandas as pd

# 12 类标题方向（名称与示例句式，不含款号/SKU）
TITLE_DIVERSITY_LIBRARY: list[dict[str, Any]] = [
    {
        "name": "场景切入型",
        "templates": ["上班通勤这样穿真的省心", "早晚温差大可以这样搭", "周末出门想轻松一点可以看这套"],
    },
    {
        "name": "试穿反馈型",
        "templates": ["这件上身比想象中更有型", "试完发现细节真的挺加分", "上身之后才知道它不是普通基础款"],
    },
    {
        "name": "反差型",
        "templates": ["看着基础，上身其实很有细节", "以为会普通，结果还挺好搭", "不是很张扬，但越看越耐穿"],
    },
    {
        "name": "卖点直给型",
        "templates": ["喜欢宽松不塌的版型可以看这件", "想要清爽又有细节的白 T 可以试试", "这类不贴身的版型真的更适合日常"],
    },
    {
        "name": "人群推荐型",
        "templates": ["小个子也能穿得很利落", "喜欢松弛感穿搭的可以参考", "上班不想穿太正式的人可以看看"],
    },
    {
        "name": "搭配建议型",
        "templates": ["白 T 和短裤这样搭真的很稳", "这件配宽松长裤会更有街头感", "想穿得干净一点可以这样组合"],
    },
    {
        "name": "材质感受型",
        "templates": ["这件摸起来比普通棉更细一点", "夏天想要舒服一点可以看这种面料", "贴身穿也不会觉得粗糙的一件"],
    },
    {
        "name": "版型体验型",
        "templates": ["不贴身但也不显拖沓的版型", "肩线和衣身空间都刚刚好", "想要松弛但不邋遢可以试试"],
    },
    {
        "name": "设计细节型",
        "templates": ["小标细节让基础款没那么无聊", "领口这个细节真的挺提气质", "低调但有存在感的一件"],
    },
    {
        "name": "情绪种草型",
        "templates": ["这套有种干净又放松的感觉", "最近很喜欢这种不费力的穿法", "简单但很舒服的日常搭配"],
    },
    {
        "name": "问题解决型",
        "templates": ["不知道通勤穿什么可以先看这套", "想穿得舒服又不随便可以这样选", "基础款怕无聊就看这种小细节"],
    },
    {
        "name": "清单/重点型",
        "templates": ["这件主要看这 3 个细节", "日常好穿的原因我总结了几点", "适合通勤的点主要在这里"],
    },
]

TITLE_TYPES_ALL: list[str] = [item["name"] for item in TITLE_DIVERSITY_LIBRARY]

LOW_QUALITY_TITLE_PHRASES = [
    "试穿后发现综合卖点",
    "这件商品很适合日常",
    "高级舒适百搭时尚单品",
    "必入爆款推荐",
    "闭眼冲的神仙单品",
    "闭眼入",
    "绝绝子",
    "YYDS",
    "yyds",
]


def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def assign_title_types_for_batch(n: int, row_keys: list[str]) -> list[str]:
    """
    为批内每一行分配标题类型：轮换 + 哈希打散，并尽量避免与上一条相同。
    row_keys 建议含行索引与款号等，保证不同批次有变化。
    """
    names = TITLE_TYPES_ALL[:]
    if n <= 0:
        return []
    seed = _stable_int("|".join(row_keys) if row_keys else "empty")
    rotate = seed % len(names)
    names = names[rotate:] + names[:rotate]

    out: list[str] = []
    prev: str | None = None
    for i in range(n):
        key = row_keys[i] if i < len(row_keys) else str(i)
        base = (seed // (i + 3) + i * 5 + _stable_int(key) % 7) % len(names)
        cand = names[base]
        step = 0
        while cand == prev and step < len(names):
            base = (base + 1) % len(names)
            cand = names[base]
            step += 1
        out.append(cand)
        prev = cand
    return out


def examples_for_title_type(title_type: str) -> list[str]:
    for item in TITLE_DIVERSITY_LIBRARY:
        if item["name"] == title_type:
            return list(item["templates"])
    return TITLE_DIVERSITY_LIBRARY[0]["templates"]


def pick_template_title(
    title_type: str,
    row_key: str,
    primary_hint: str,
    batch_row_index: int = 0,
    type_repeat_index: int = 1,
) -> str:
    """模板用：从该类型示例中选一条，绝不写入款号/SKU；用轻量后缀拉开同句重复。"""
    examples = examples_for_title_type(title_type)
    idx = _stable_int(f"{type_repeat_index}|{batch_row_index}|{row_key}|{title_type}|{primary_hint}") % len(examples)
    base = examples[idx]
    flavors = [
        "",
        "｜好搭",
        "｜耐看",
        "｜清爽",
        "｜实穿",
        "｜通勤向",
        "｜周末感",
        "｜松弛感",
        "｜质感向",
        "｜显瘦思路",
        "｜不费脑",
        "｜日常向",
    ]
    rk = _stable_int(f"{row_key}|{title_type}|template-flavor")
    fl = flavors[(type_repeat_index * 7 + batch_row_index * 3 + rk) % len(flavors)]
    candidate = base + fl
    if len(candidate) <= 26:
        return candidate
    return base


def title_type_max_share(df: pd.DataFrame, col: str = "标题类型") -> float:
    if df.empty or col not in df.columns:
        return 0.0
    vc = df[col].astype(str).value_counts(normalize=True)
    return float(vc.max()) if len(vc) else 0.0


def distinct_title_types_count(df: pd.DataFrame, col: str = "标题类型") -> int:
    if df.empty or col not in df.columns:
        return 0
    return int(df[col].astype(str).nunique())


def append_title_diversity_audit(df: pd.DataFrame, title_col: str = "生成标题", type_col: str = "标题类型") -> pd.DataFrame:
    """批内：完全相同标题、开头 6 字相同（跨行）。可安全重复调用。"""
    out = df.copy()
    for c in ("标题是否重复", "标题句式是否相似"):
        if c in out.columns:
            out = out.drop(columns=[c])
    titles = out[title_col].fillna("").astype(str).tolist() if title_col in out.columns else [""] * len(out)
    dup_exact = []
    dup_prefix = []
    n = len(titles)
    for i in range(n):
        t = titles[i].strip()
        norm = re.sub(r"\s+", "", t)
        exact_hit = False
        prefix_hit = False
        for j in range(n):
            if i == j:
                continue
            u = titles[j].strip()
            un = re.sub(r"\s+", "", u)
            if norm and norm == un:
                exact_hit = True
            if len(t) >= 6 and len(u) >= 6 and t[:6] == u[:6]:
                prefix_hit = True
        dup_exact.append("是" if exact_hit else "否")
        dup_prefix.append("是" if prefix_hit else "否")
    out["标题是否重复"] = dup_exact
    out["标题句式是否相似"] = dup_prefix
    return out
