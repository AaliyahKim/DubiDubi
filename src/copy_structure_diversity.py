"""正文结构、emoji 策略与批内轮换（与去重检测解耦，仅影响生成侧表达）。

策略总览与接手说明见项目根目录 `PROMPT_STRATEGY.md`；LLM 导语片段见 `src/prompt_rules.py`。
"""
from __future__ import annotations

import hashlib
import re

# 与 prompt / 结果列一致；避免每篇都是「城市天气→卖点→搭配」同一套路
BODY_STRUCTURE_NAMES: list[str] = [
    "场景开头 + 卖点体验 + 搭配建议",
    "先结论 + 三点原因 + 适合人群",
    "今日人设 + 单品细节 + 场景转换",
    "反差开头 + 上身体验 + 搭配落点",
    "情绪开头 + 面料体验 + 版型体验",
    "清单型：喜欢的 3 个点",
    "问题解决型：怕闷/怕显胖/怕普通 → 这件怎么解决",
    "试穿日记型：今天穿去哪 + 上身反馈",
    "细节拆解型：领口/肩线/腰线/面料",
    "搭配公式型：上装 + 下装 + 鞋包 + 场景",
    "人群推荐型：通勤党/小个子/梨形/轻熟风",
    "双场景型：上班能穿，周末也能穿",
    "一句话分段型：每段一句，像备忘录",
    "轻 emoji 分段型：每段一个轻标记",
    "风格解释型：为什么有清冷感/松弛感/韩味",
    "体感优先型：舒服、透气、松量、不贴身",
    "氛围优先型：颜色、风格、生活场景",
    "轻测评型：优点 + 注意点 + 搭配建议",
    "种草结尾型：适合什么日子/什么人",
    "口语碎碎念型：更像导购本人随手分享",
]

BODY_STRUCTURE_INSTRUCTIONS: dict[str, str] = {
    "场景开头 + 卖点体验 + 搭配建议": (
        "【≤100字去空白】2～3段。一句场景/出门；一句卖点体感；一句搭配。勿堆城市名。"
    ),
    "先结论 + 三点原因 + 适合人群": (
        "【≤100字】结论一句；原因用①②③各极短一句（可两行）；适合谁一句收。勿长段铺陈。"
    ),
    "今日人设 + 单品细节 + 场景转换": (
        "【≤100字】人设一句；细节+卖点一句；场景切换一句（如通勤↔周末）。"
    ),
    "反差开头 + 上身体验 + 搭配落点": (
        "【≤100字】反差一句；上身一句；搭配落点一句（鞋/下装即可）。"
    ),
    "情绪开头 + 面料体验 + 版型体验": (
        "【≤100字】情绪一句；面料一句；版型/松量一句，各压缩在20字内为佳。"
    ),
    "清单型：喜欢的 3 个点": (
        "【≤100字】「喜欢的3点：」后每点一行短句，不写长解释；合计仍须含场景或搭配之一。"
    ),
    "问题解决型：怕闷/怕显胖/怕普通 → 这件怎么解决": (
        "【≤100字】点出痛点一句；解法结合卖点一句；穿法/人群一句。"
    ),
    "试穿日记型：今天穿去哪 + 上身反馈": (
        "【≤100字】一句去哪/做什么；一句上身反馈；一句搭配或会不会再穿。"
    ),
    "细节拆解型：领口/肩线/腰线/面料": (
        "【≤100字】只拆1～2个核心细节（如领口+面料），每点短句；末句可带搭配。"
    ),
    "搭配公式型：上装 + 下装 + 鞋包 + 场景": (
        "【≤100字】四行各一句极简：上装/下装/鞋包/场景；不写 SKU 列表腔。"
    ),
    "人群推荐型：通勤党/小个子/梨形/轻熟风": (
        "【≤100字】人群标签一句；版型体感一句；搭配一句。"
    ),
    "双场景型：上班能穿，周末也能穿": (
        "【≤100字】上班一句；周末换法一句；体感收束一句，避免重复形容词。"
    ),
    "一句话分段型：每段一句，像备忘录": (
        "【≤100字】3段左右，每段仅一句；仍含场景+搭配信息，不写流水账。"
    ),
    "轻 emoji 分段型：每段一个轻标记": (
        "【≤100字】2～3段，段首可轻 emoji；段内短句；全文 emoji≤3。"
    ),
    "风格解释型：为什么有清冷感/松弛感/韩味": (
        "【≤100字】选1～2个角度（线条/颜色/松量）短解释；末句一句穿法。"
    ),
    "体感优先型：舒服、透气、松量、不贴身": (
        "【≤100字】舒服/透气/松量各一句短写，穿插卖点转译，末句搭配。"
    ),
    "氛围优先型：颜色、风格、生活场景": (
        "【≤100字】颜色氛围一句；风格一句；场景+搭配一句。"
    ),
    "轻测评型：优点 + 注意点 + 搭配建议": (
        "【≤100字】优点一句；注意点一句（克制）；搭配一句。不写长篇测评。"
    ),
    "种草结尾型：适合什么日子/什么人": (
        "【≤100字】体验两句内；末句「更适合…」收束，不用硬广词。"
    ),
    "口语碎碎念型：更像导购本人随手分享": (
        "【≤100字】2～3短段口语；含场景与搭配；不写内部编号。"
    ),
}


EMOJI_STYLE_KEYS: list[str] = ["none", "title_only", "body_light", "section_marker", "soft_xhs"]

EMOJI_STYLE_LABELS: dict[str, str] = {
    "none": "none（正文与标题均不使用 emoji）",
    "title_only": "title_only（仅标题最多 1 个 emoji）",
    "body_light": "body_light（正文轻量 1～2 个 emoji）",
    "section_marker": "section_marker（分段开头轻量 emoji）",
    "soft_xhs": "soft_xhs（标题或正文少量 emoji，整体更小红书）",
}

ALLOWED_EMOJI_CHARS: frozenset[str] = frozenset("🍃🤍✨🧺🪞☁️👟👜🌿")
FORBIDDEN_EMOJI_CHARS: frozenset[str] = frozenset("🔥💥😍😭‼️")


def body_instruction(name: str) -> str:
    return BODY_STRUCTURE_INSTRUCTIONS.get(
        name,
        "请用 2～4 个自然段组织正文，每段 1～3 句，段与段之间空一行；避免通篇同一叙事公式。",
    )


def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def assign_body_structures_for_batch(n: int, row_keys: list[str]) -> list[str]:
    """轮换：在打乱起点后按池顺序循环，保证 20 类在首周期内各出现一次，且相邻行结构不同。"""
    names = BODY_STRUCTURE_NAMES[:]
    if n <= 0:
        return []
    seed = _stable_int("|".join(row_keys) if row_keys else "body-empty")
    rotate = seed % len(names)
    names = names[rotate:] + names[:rotate]
    return [names[i % len(names)] for i in range(n)]


def assign_emoji_styles_for_batch(n: int, row_keys: list[str]) -> list[str]:
    styles = EMOJI_STYLE_KEYS[:]
    if n <= 0:
        return []
    seed = _stable_int("|".join(row_keys) if row_keys else "emoji-empty")
    rotate = seed % len(styles)
    styles = styles[rotate:] + styles[:rotate]

    out: list[str] = []
    prev: str | None = None
    for i in range(n):
        key = row_keys[i] if i < len(row_keys) else str(i)
        base = (seed // (i + 7) + i * 3 + _stable_int(f"e|{key}") % 5) % len(styles)
        cand = styles[base]
        step = 0
        while cand == prev and step < len(styles):
            base = (base + 1) % len(styles)
            cand = styles[base]
            step += 1
        out.append(cand)
        prev = cand
    return out


def next_body_structure_for_rewrite(current: str, salt: str) -> str:
    names = BODY_STRUCTURE_NAMES
    h = _stable_int(f"{salt}|rewrite-bs") % len(names)
    try:
        i = names.index(current.strip())
    except ValueError:
        return names[h]
    return names[(i + 1 + h % 3) % len(names)]


def next_emoji_style_for_rewrite(current: str, salt: str) -> str:
    styles = EMOJI_STYLE_KEYS
    h = _stable_int(f"{salt}|rewrite-em") % len(styles)
    try:
        i = styles.index(current.strip())
    except ValueError:
        return styles[h]
    return styles[(i + 1) % len(styles)]


def emoji_label(style_key: str) -> str:
    return EMOJI_STYLE_LABELS.get(style_key, style_key)


def count_text_paragraphs(text: str) -> int:
    if not str(text).strip():
        return 0
    parts = re.split(r"\n\s*\n", str(text).strip())
    if len(parts) >= 2:
        return sum(1 for p in parts if p.strip())
    lines = [ln.strip() for ln in str(text).split("\n") if ln.strip()]
    if not lines:
        return 0
    if len(lines) >= 2:
        return len(lines)
    return 1
