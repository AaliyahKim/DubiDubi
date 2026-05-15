from __future__ import annotations

"""标题结构池与模板参考句式。

结构名称全集 `TITLE_TYPES_ALL` 用于批内分配与 LLM prompt；策略说明见 `PROMPT_STRATEGY.md`，
与正文池、emoji 策略共同的 LLM 导语见 `src/prompt_rules.py`。
"""

import hashlib
import re
from typing import Any

import pandas as pd

# 15 类标题结构（名称与参考句式；禁止写入款号/SKU）
TITLE_DIVERSITY_LIBRARY: list[dict[str, Any]] = [
    {
        "name": "今日人设型",
        "templates": ["今天走清爽通勤人设", "想扮成不费力的松弛姐姐", "今日设定：干净利落的上班族"],
    },
    {
        "name": "场景切入型",
        "templates": ["通勤开会穿它，真的省心很多", "周末出门想轻松一点可以看这套", "空调房里穿这件刚刚好"],
    },
    {
        "name": "试穿反馈型",
        "templates": ["试完才知道，这件不只是基础款", "上身之后才发现细节挺加分", "试穿一圈，这件我会多留意"],
    },
    {
        "name": "反差型",
        "templates": ["看着很简单，上身细节其实不少", "以为会普通，结果还挺耐看", "不是很张扬，但越看越顺眼"],
    },
    {
        "name": "情绪种草型",
        "templates": ["最近很爱这种不费力的干净感", "这套有种放松但不邋遢的气质", "简单但很舒服的日常向"],
    },
    {
        "name": "审美标签型",
        "templates": ["偏清冷挂的一件", "有点韩系的松弛感", "轻熟里很耐看的那类"],
    },
    {
        "name": "问题解决型",
        "templates": ["夏天想穿得清爽又不单薄，可以看这件", "通勤想省心又不想太随便，这套很合适", "早晚温差大的时候，这样穿更稳"],
    },
    {
        "name": "细节放大型",
        "templates": ["这个领口细节，比想象中更显精神", "腰线这里做得挺克制，但很提比例", "小标细节让基础款没那么无聊"],
    },
    {
        "name": "人群推荐型",
        "templates": ["小骨架穿这类版型真的很友好", "梨形身材也可以试试这种松量", "轻熟通勤党会很爱这种稳"],
    },
    {
        "name": "搭配建议型",
        "templates": ["白 T 配西裤，通勤也能很松弛", "这件配宽松长裤会更有街头感", "想穿得干净一点可以这样组合"],
    },
    {
        "name": "轻清单型",
        "templates": ["这件我主要看中 3 个点", "日常好穿的原因我总结了几点", "适合通勤的点主要在这里"],
    },
    {
        "name": "口语碎碎念型",
        "templates": ["这件我会留，原因挺简单", "反正我最近常穿它", "说实话这件上身比预期好"],
    },
    {
        "name": "emoji 轻种草型",
        "templates": ["这套通勤感，真的很稳 🍃", "干净清爽的一件 🤍", "日常穿搭里它很加分 ✨"],
    },
    {
        "name": "对比判断型",
        "templates": ["比普通基础款更耐看的地方在这里", "和同类型比，这件胜在细节", "看起来差不多，上身差别还挺明显"],
    },
    {
        "name": "氛围感型",
        "templates": ["很有夏天空气感的一件", "穿上整体氛围会更干净", "低调但氛围很对的一件"],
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
    "必入",
    "闭眼冲",
    "爆款",
    "神仙单品",
    "绝绝子",
    "YYDS",
    "yyds",
]


def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def assign_title_types_for_batch(n: int, row_keys: list[str]) -> list[str]:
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
        "｜轻熟向",
        "｜干净感",
        "｜利落感",
        "｜叠穿向",
    ]
    rk = _stable_int(f"{row_key}|{title_type}|template-flavor")
    fl = flavors[(type_repeat_index * 7 + batch_row_index * 3 + rk) % len(flavors)]
    tail = ["", "·实穿", "·通勤", "·周末", "·清爽", "·松弛", "·利落", "·耐看", "·质感"]
    suf = tail[(rk + batch_row_index * 5 + type_repeat_index * 11) % len(tail)]
    candidate = base + fl + suf
    if len(candidate) <= 28:
        return candidate
    candidate = base + fl
    if len(candidate) <= 28:
        return candidate
    candidate = base + suf
    if len(candidate) <= 28:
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
