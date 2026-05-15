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
        "可用天气/出门场景之一句切入，但不要堆砌城市名；接着写卖点带来的体感；最后给搭配落点。"
        "禁止三段都用同一连接词；2～4 段，段间空一行。"
    ),
    "先结论 + 三点原因 + 适合人群": (
        "第1段一句结论（像笔记标题下第一句）；第2段用①②③或三短句写原因，对应卖点转译；"
        "第3段写适合谁。不要先写长段天气再结论。"
    ),
    "今日人设 + 单品细节 + 场景转换": (
        "第1段用「今天想扮演…/今天走…路线」式轻人设，不写具体尺码数字；"
        "第2段落到单品细节与卖点；第3段场景切换到另一场合（如下班/周末）。"
    ),
    "反差开头 + 上身体验 + 搭配落点": (
        "开头用「以为…其实…」反差；中段写上身真实感受；末段给具体搭配落点（单品关系即可）。"
    ),
    "情绪开头 + 面料体验 + 版型体验": (
        "先一句情绪/氛围（不费力的干净、松弛等）；再写面料触感与透气；再写版型松量与肩腰感受。"
    ),
    "清单型：喜欢的 3 个点": (
        "用「喜欢的 3 点：」起头，分点各占一段或独立行；每点对应真实卖点转译，不写 SKU。"
    ),
    "问题解决型：怕闷/怕显胖/怕普通 → 这件怎么解决": (
        "先点出怕闷/怕显胖/怕普通里与本次卖点相关的一种；再写这件怎么缓解；"
        "最后一句适合人群或穿法建议。"
    ),
    "试穿日记型：今天穿去哪 + 上身反馈": (
        "日记口吻：先写今天穿去哪/做什么；再写上身反馈；可收一句会不会再穿。"
        "不必交代城市全名。"
    ),
    "细节拆解型：领口/肩线/腰线/面料": (
        "按领口、肩线、腰线、面料择要分段，每段1～2句，像笔记拆细节；不必四项全写。"
    ),
    "搭配公式型：上装 + 下装 + 鞋包 + 场景": (
        "四行或四小段：上装、下装、鞋包、场景各一句，口语化；不要写成电商 SKU 列表。"
    ),
    "人群推荐型：通勤党/小个子/梨形/轻熟风": (
        "开头点人群标签（择一或组合语气）；中段写版型/体感；末段给搭配提示。"
    ),
    "双场景型：上班能穿，周末也能穿": (
        "一段写上班怎么穿得体；一段写周末怎么换松弛；一段收束卖点感受。避免重复同一形容词。"
    ),
    "一句话分段型：每段一句，像备忘录": (
        "每段只允许 1 句完整中文句号结尾，共 3～5 段，像备忘录条列；内容仍须含场景与搭配信息。"
    ),
    "轻 emoji 分段型：每段一个轻标记": (
        "每段开头允许 1 个白名单内轻 emoji 作分段标记，段内正文克制；全文 emoji 仍≤3。"
    ),
    "风格解释型：为什么有清冷感/松弛感/韩味": (
        "解释「为什么看起来有某风格」：从颜色、线条、松量、材质里选 2～3 个角度分段说明，再补一句穿法。"
    ),
    "体感优先型：舒服、透气、松量、不贴身": (
        "以舒服/透气/松量/不贴身为叙事主线分段写，少提城市；穿插卖点转译与一句搭配。"
    ),
    "氛围优先型：颜色、风格、生活场景": (
        "先写颜色与整体氛围；再写风格关键词；再落到生活场景与搭配建议。"
    ),
    "轻测评型：优点 + 注意点 + 搭配建议": (
        "三段：优点（结合卖点）；注意点（克制、不恐吓）；搭配建议。"
    ),
    "种草结尾型：适合什么日子/什么人": (
        "前两段写体验与卖点；最后一段以「更适合…的日子/人群」收束，不用硬广词。"
    ),
    "口语碎碎念型：更像导购本人随手分享": (
        "短句、口语、可穿插「其实」「反正」「我个人」；2～4 段；仍须含场景与搭配，不写内部编号。"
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
