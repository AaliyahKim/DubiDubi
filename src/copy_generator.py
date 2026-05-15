from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.llm_cache import cache_key, read_cached_raw, write_cached_raw
from src.llm_perf import LLMPerfCounters
from src.persona import Persona
from src.route_planner import RewriteRouteAssignment, RoutePlan
from src.title_diversity import TITLE_TYPES_ALL, examples_for_title_type, pick_template_title
from src.copy_structure_diversity import (
    ALLOWED_EMOJI_CHARS,
    BODY_STRUCTURE_NAMES,
    EMOJI_STYLE_KEYS,
    FORBIDDEN_EMOJI_CHARS,
    body_instruction,
)
from src.prompt_rules import LLM_BODY_LENGTH_RULES, LLM_REWRITE_STYLE_ALIGN, LLM_XHS_INTRO_BLOCK


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# 正文长度（与业务「不超过 100 字」一致）：按去空白后的字符数统计，与 `_body_char_count` 相同。
BODY_MAX_COMPACT_CHARS = 100
BODY_RECOMMENDED_MIN_CHARS = 60
BODY_CONTENT_SHORT_THRESHOLD = 39  # ≤39 为「内容偏短」

FORBIDDEN_TERMS = [
    "价格",
    "库存",
    "联系方式",
    "微信",
    "电话",
    "绝对化承诺",
    "必瘦",
    "全网最低",
    "必买",
    "最低价",
    "仅剩",
    "库存不多",
    "加微信",
    "私信下单",
    "保证",
    "100%",
    "闭眼入",
    "绝绝子",
    "YYDS",
    "yyds",
    "夸张承诺",
    "导购姓名",
    "DA工号",
    "DA 工号",
    "导购ID",
    "导购 ID",
    "内部门店编号",
    "内部账号ID",
    "内部账号 ID",
    "买爆",
    "必须买",
    "必入",
    "闭眼冲",
    "爆款",
    "神仙单品",
]

SENSITIVE_FIELD_NAMES = [
    "导购姓名",
    "DA工号",
    "导购ID",
    "导购 ID",
    "门店编号",
    "内部门店编号",
    "内部账号编号",
    "内部账号ID",
    "内部账号 ID",
]

TITLE_TYPES = TITLE_TYPES_ALL

SCENE_KEYWORDS = [
    "通勤",
    "上班",
    "办公室",
    "空调房",
    "见客户",
    "出门",
    "逛街",
    "约会",
    "聚会",
    "旅行",
    "周末",
    "日常",
    "早晚温差",
    "南方",
    "北方",
    "春夏",
    "秋冬",
    "单穿",
    "叠穿",
    "城市",
]

STYLING_KEYWORDS = [
    "搭",
    "搭配",
    "配",
    "下装",
    "半裙",
    "牛仔",
    "西装裤",
    "阔腿裤",
    "短裤",
    "鞋",
    "包",
    "内搭",
    "外套",
    "叠穿",
    "单穿",
    "成套",
    "下半身",
]


def _yes_no(value: bool) -> str:
    return "是" if value else "否"


@dataclass(frozen=True)
class GeneratedCopy:
    title: str
    body: str
    llm_prompt: str
    generator: str
    generation_mode: str
    llm_success: bool | None = None
    llm_error: str = ""
    used_primary_point: str = ""
    used_secondary_point: str = ""
    main_selling_point: str = ""
    style_reason: str = ""
    content_angle: str = ""
    title_type: str = ""
    title_structure: str = ""
    body_structure: str = ""
    emoji_style: str = ""
    persona_usage: str = ""
    xhs_quality_reason: str = ""
    body_char_count: int = 0
    is_content_short: bool = False
    is_body_too_long: bool = False
    body_length_status: str = ""
    is_selling_point_weak: bool = False
    is_missing_scene: bool = False
    is_missing_styling_suggestion: bool = False
    has_forbidden_term: bool = False
    has_internal_info_leak: bool = False
    has_stiff_persona_insert: bool = False
    raw_llm_response: str = ""
    cache_hit: bool | None = None

    def to_dict(self) -> dict[str, object]:
        if self.llm_success is None:
            llm_success_text = "不适用"
        else:
            llm_success_text = "是" if self.llm_success else "否"

        if self.cache_hit is None:
            cache_hit_text = "不适用"
        else:
            cache_hit_text = "是" if self.cache_hit else "否"

        ts = self.title_structure or self.title_type
        msp = (self.main_selling_point or self.used_primary_point or "").strip()
        return {
            "生成模式": self.generation_mode,
            "生成标题": self.title,
            "生成正文": self.body,
            "LLM Prompt预留": self.llm_prompt,
            "生成方式": self.generator,
            "是否 LLM 生成成功": llm_success_text,
            "是否命中缓存": cache_hit_text,
            "LLM 错误信息": self.llm_error,
            "使用主卖点": self.used_primary_point,
            "使用辅卖点": self.used_secondary_point,
            "主卖点": msp,
            "人设匹配理由": self.style_reason,
            "标题结构类型": ts,
            "标题类型": self.title_type,
            "正文结构类型": self.body_structure,
            "emoji使用方式": self.emoji_style,
            "内容角度": self.content_angle,
            "小红书质量理由": self.xhs_quality_reason,
            "人设使用说明": self.persona_usage,
            "正文字数": self.body_char_count,
            "是否内容偏短": _yes_no(self.is_content_short),
            "是否正文超长": _yes_no(self.is_body_too_long),
            "正文长度状态": self.body_length_status,
            "是否卖点弱": _yes_no(self.is_selling_point_weak),
            "是否缺少场景": _yes_no(self.is_missing_scene),
            "是否缺少搭配建议": _yes_no(self.is_missing_styling_suggestion),
            "是否出现禁用词": _yes_no(self.has_forbidden_term),
            "是否泄露内部信息": _yes_no(self.has_internal_info_leak),
            "是否人设植入生硬": _yes_no(self.has_stiff_persona_insert),
        }


def _point(points: list[dict[str, str]], index: int) -> dict[str, str]:
    if not points:
        return {
            "卖点名称": "商品整体质感",
            "卖点类型": "综合卖点",
            "用户价值": "日常更好搭",
            "卖点描述": "适合日常穿搭",
        }
    return points[index % len(points)]


def _limit(text: str, max_len: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip("，。；、 ") + "…"


def _compact_body_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def _split_into_sentences_for_trim(text: str) -> list[str]:
    """按句末标点切句，尽量用于「少砍断语义」的压缩。"""
    out: list[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in "。！？；":
            s = buf.strip()
            if s:
                out.append(s)
            buf = ""
    if buf.strip():
        out.append(buf.strip())
    return out if out else [str(text).strip()]


def _limit_body_compact(text: str, max_compact: int) -> str:
    """按去空白后的字符数压缩至 max_compact；优先保留完整段落与句段，再逐字截断。"""
    t = str(text).strip()
    if max_compact < 1:
        return ""
    if _compact_body_len(t) <= max_compact:
        return t

    paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
    picked: list[str] = []
    for p in paras:
        cand = "\n\n".join(picked + [p]) if picked else p
        if _compact_body_len(cand) <= max_compact:
            picked.append(p)
        else:
            break

    if picked:
        head = "\n\n".join(picked)
        if _compact_body_len(t) > _compact_body_len(head):
            return head.rstrip() + "…"
        return head

    # 首段过长：按句贪心拼接，段间仍用空行保持笔记感
    first = paras[0] if paras else re.sub(r"\s+", " ", t).strip()
    sents = _split_into_sentences_for_trim(first)
    acc_s: list[str] = []
    for s in sents:
        cand = "\n\n".join(acc_s + [s]) if acc_s else s
        if _compact_body_len(cand) <= max_compact:
            acc_s.append(s)
        else:
            break
    if acc_s:
        joined = "\n\n".join(acc_s)
        if _compact_body_len(t) > _compact_body_len(joined):
            return joined.rstrip() + "…"
        return joined

    acc: list[str] = []
    cnt = 0
    for ch in t:
        if not ch.isspace():
            if cnt >= max_compact - 1:
                acc.append("…")
                break
            cnt += 1
        acc.append(ch)
    return "".join(acc).rstrip()


def body_length_status_label(body_compact_len: int) -> str:
    """与结果列「正文长度状态」一致：0～39 内容偏短；40～59 略短；60～100 合格；101+ 正文超长。"""
    n = int(body_compact_len)
    if n <= BODY_CONTENT_SHORT_THRESHOLD:
        return "内容偏短"
    if n < BODY_RECOMMENDED_MIN_CHARS:
        return "略短"
    if n <= BODY_MAX_COMPACT_CHARS:
        return "合格"
    return "正文超长"


def sanitize_copy(text: str) -> str:
    cleaned = text
    for term in sorted(FORBIDDEN_TERMS, key=len, reverse=True):
        cleaned = cleaned.replace(term, "")
    return " ".join(cleaned.split())


def _point_name(point: dict[str, str]) -> str:
    return point.get("卖点名称", "").strip()


def _soft_persona_reference(persona: Persona) -> str:
    height_match = re.search(r"(\d{2,3})\s*cm", persona.height_weight, flags=re.IGNORECASE)
    height_desc = "常规身高"
    if height_match:
        height = int(height_match.group(1))
        if height <= 160:
            height_desc = "小个子或小骨架视角"
        elif height >= 168:
            height_desc = "偏高个子视角"
        else:
            height_desc = "中等身高视角"
    return f"{height_desc}，常穿尺码区间：{persona.size}"


def _format_persona(persona: Persona) -> dict[str, str]:
    return {
        "身材尺码参考": _soft_persona_reference(persona),
        "穿搭风格": persona.style,
        "表达语气": persona.tone,
        "避开语气": persona.avoid_tone,
        "内容视角": persona.content_angle,
        "使用原则": "只影响表达视角和关注点，不得在标题或正文暴露导购姓名、工号、门店、内部账号等身份信息。",
    }


def _sensitive_values(row: dict[str, Any], persona: Persona) -> list[str]:
    values: list[str] = []
    for value in [persona.guide_name, persona.guide_id]:
        cleaned = str(value).strip()
        if cleaned:
            values.append(cleaned)

    for field_name in SENSITIVE_FIELD_NAMES:
        value = str(row.get(field_name, "")).strip()
        if value:
            values.append(value)

    return sorted(set(values), key=len, reverse=True)


def sanitize_sensitive_copy(
    text: str, row: dict[str, Any], persona: Persona, *, preserve_breaks: bool = False
) -> str:
    cleaned = text
    for value in _sensitive_values(row, persona):
        cleaned = cleaned.replace(value, "")
    if preserve_breaks:
        lines = [" ".join(ln.split()) for ln in cleaned.splitlines()]
        return "\n".join(lines).strip()
    return " ".join(cleaned.split())


def sanitize_output_text(text: str, row: dict[str, Any], persona: Persona) -> str:
    return sanitize_sensitive_copy(sanitize_copy(text), row, persona)


def sanitize_body_output_text(text: str, row: dict[str, Any], persona: Persona) -> str:
    """正文保留分段换行，仅清理禁词与敏感信息。"""
    cleaned = text
    for term in sorted(FORBIDDEN_TERMS, key=len, reverse=True):
        cleaned = cleaned.replace(term, "")
    return sanitize_sensitive_copy(cleaned, row, persona, preserve_breaks=True)


def _strip_disallowed_emojis(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch in FORBIDDEN_EMOJI_CHARS:
            continue
        o = ord(ch)
        if ch in ALLOWED_EMOJI_CHARS:
            out.append(ch)
            continue
        if 0x1F300 <= o <= 0x1FAFF or 0x2600 <= o <= 0x26FF or 0x2700 <= o <= 0x27BF or 0x1F900 <= o <= 0x1F9FF:
            continue
        out.append(ch)
    return "".join(out)


def _remove_extra_allowed_emoji(text: str, keep: int) -> str:
    if keep <= 0:
        return "".join(c for c in text if c not in ALLOWED_EMOJI_CHARS)
    used = 0
    out: list[str] = []
    for c in text:
        if c in ALLOWED_EMOJI_CHARS:
            if used < keep:
                out.append(c)
                used += 1
            continue
        out.append(c)
    return "".join(out)


def apply_emoji_style(title: str, body: str, style_key: str) -> tuple[str, str]:
    title = _strip_disallowed_emojis(title)
    body = _strip_disallowed_emojis(body)
    if style_key == "none":
        return _remove_extra_allowed_emoji(title, 0), _remove_extra_allowed_emoji(body, 0)
    if style_key == "title_only":
        return _remove_extra_allowed_emoji(title, 1), _remove_extra_allowed_emoji(body, 0)
    if style_key in ("body_light", "section_marker"):
        return _remove_extra_allowed_emoji(title, 0), _remove_extra_allowed_emoji(body, 2)
    if style_key == "soft_xhs":
        t2 = _remove_extra_allowed_emoji(title, 1)
        b2 = _remove_extra_allowed_emoji(body, 2)
        tc = sum(1 for c in t2 if c in ALLOWED_EMOJI_CHARS)
        bc = sum(1 for c in b2 if c in ALLOWED_EMOJI_CHARS)
        while tc + bc > 3 and bc > 0:
            b2 = _remove_extra_allowed_emoji(b2, bc - 1)
            bc -= 1
        while tc + bc > 3 and tc > 0:
            t2 = _remove_extra_allowed_emoji(t2, tc - 1)
            tc -= 1
        return t2, b2
    return _remove_extra_allowed_emoji(title, 0), _remove_extra_allowed_emoji(body, 0)


def _template_body_variants(
    body_structure: str,
    *,
    scene: str,
    city: str,
    primary: dict[str, str],
    secondary: dict[str, str],
    persona_hint: str,
) -> str:
    mj = _limit((primary.get("卖点名称") or "主卖点").strip(), 12)
    fj = _limit((secondary.get("卖点名称") or "辅卖点").strip(), 10)
    uv = _limit((primary.get("用户价值") or "日常更好穿").strip(), 14)
    pd = (primary.get("卖点描述") or uv).strip()
    pd_short = _limit(pd, 22) if pd else uv
    sfv = _limit((secondary.get("用户价值") or "").strip(), 12)
    sc = (scene or "日常")[:10]

    templates: dict[str, str] = {
        "场景开头 + 卖点体验 + 搭配建议": (
            f"出门一整天更在意上身省不省心。\n\n"
            f"{mj}带来的体感偏{uv}，{pd_short}。\n\n"
            f"下装选利落版型托一下，{fj}补层次，鞋包干净不抢戏。"
        ),
        "先结论 + 三点原因 + 适合人群": (
            f"结论先说：耐看又好搭的那类。\n\n"
            f"①版型线条干净②{mj}对应{uv}③{fj}把细节补上。\n\n"
            f"更适合想日常省心、又不想穿得太随便的人。"
        ),
        "今日人设 + 单品细节 + 场景转换": (
            f"今天想走清爽人设，不靠堆单品。\n\n"
            f"细节落在{mj}：{pd_short}。\n\n"
            f"下班把下装换松一点，气质从得体切到放松。"
        ),
        "反差开头 + 上身体验 + 搭配落点": (
            f"以为普通，上身反而更精神。\n\n"
            f"{mj}的{uv}，贴肤和松量都刚好。\n\n"
            f"搭配落点：利落裤+干净鞋，{sc}穿也不突兀。"
        ),
        "情绪开头 + 面料体验 + 版型体验": (
            f"最近很爱这种不费力的干净感。\n\n"
            f"面料细腻贴肤，走动久了也不闷。\n\n"
            f"肩腰线条利落，{mj}的{uv}会更明显。"
        ),
        "清单型：喜欢的 3 个点": (
            f"喜欢的3个点：\n\n"
            f"①{mj}，{uv}。\n\n"
            f"②{fj}，{sfv or '细节更完整'}。\n\n"
            f"③穿起来不心累，{persona_hint}。"
        ),
        "问题解决型：怕闷/怕显胖/怕普通 → 这件怎么解决": (
            f"怕闷就看面料和松量。\n\n"
            f"{mj}解决{uv}，体感清爽很多。\n\n"
            f"想摆脱太普通：鞋包线条抬一下就好。"
        ),
        "试穿日记型：今天穿去哪 + 上身反馈": (
            f"今天穿去{sc}，节奏很日常。\n\n"
            f"上身反馈：{mj}最明显，{pd_short}。\n\n"
            f"愿意多穿几次，搭配也不用想太复杂。"
        ),
        "细节拆解型：领口/肩线/腰线/面料": (
            f"领口利落不拖沓，肩线干净不垮。\n\n"
            f"面料{uv}，{mj}在这块最直观。\n\n"
            f"下装保持简洁，比例更舒服。"
        ),
        "搭配公式型：上装 + 下装 + 鞋包 + 场景": (
            f"上装：突出{mj}。\n\n"
            f"下装：垂感长裤颜色别抢。\n\n"
            f"鞋包：小白鞋或乐福+小包。\n\n"
            f"场景：{sc}这样穿很稳。"
        ),
        "人群推荐型：通勤党/小个子/梨形/轻熟风": (
            f"通勤党会爱它的省心，轻熟也能穿稳。\n\n"
            f"{mj}的{uv}，梨形小个子更友好。\n\n"
            f"{persona_hint}，下装保持简洁更重要。"
        ),
        "双场景型：上班能穿，周末也能穿": (
            f"上班穿得更克制，这件能压住场。\n\n"
            f"周末换松一点下装，松弛感出来。\n\n"
            f"关键还是{mj}：{pd_short}。"
        ),
        "一句话分段型：每段一句，像备忘录": (
            f"体感：{uv}，贴肤不闷。\n\n"
            f"版型：肩腰利落，松量刚好。\n\n"
            f"搭配：下装简洁，鞋包干净。\n\n"
            f"总结：{mj}主线，{fj}补细节。"
        ),
        "轻 emoji 分段型：每段一个轻标记": (
            f"一段写氛围：干净、松弛、显精神。\n\n"
            f"一段写卖点转译：{mj}对应{uv}。\n\n"
            f"一段写穿法：别复杂，{sc}就好。"
        ),
        "风格解释型：为什么有清冷感/松弛感/韩味": (
            f"清冷感来自线条克制和颜色干净。\n\n"
            f"松弛感来自松量与垂感，不是垮。\n\n"
            f"想更韩味：下装保持直线条就好。"
        ),
        "体感优先型：舒服、透气、松量、不贴身": (
            f"舒服第一：贴肤不糙更愿意穿。\n\n"
            f"透气：走动久了也不闷。\n\n"
            f"松量不贴身但有型，{mj}的{uv}更直观。"
        ),
        "氛围优先型：颜色、风格、生活场景": (
            f"颜色耐看显干净，不抢眼。\n\n"
            f"风格克制日常不做作。\n\n"
            f"落到场景：{sc}穿它很顺，搭配别抢戏。"
        ),
        "轻测评型：优点 + 注意点 + 搭配建议": (
            f"优点：{mj}，{uv}。\n\n"
            f"注意：别搭太花容易抢戏。\n\n"
            f"搭配：纯色下装+干净鞋包。"
        ),
        "种草结尾型：适合什么日子/什么人": (
            f"核心是{mj}：{uv}。\n\n"
            f"中段把体感写清：{pd_short}。\n\n"
            f"更适合想省心通勤又想有点质感的日子。"
        ),
        "口语碎碎念型：更像导购本人随手分享": (
            f"反正我最近常穿，就图省心。\n\n"
            f"{mj}不是喊口号，{uv}能感受到。\n\n"
            f"我配简单下装，{persona_hint}。"
        ),
    }
    fallback = BODY_STRUCTURE_NAMES[0]
    key = body_structure if body_structure in templates else fallback
    return templates[key]


def _inject_template_emoji(title: str, body: str, emoji_style: str, body_structure: str) -> tuple[str, str]:
    """模板兜底：在允许集合内轻量插入，避免全空。"""
    pool = list(ALLOWED_EMOJI_CHARS)
    if not pool:
        return title, body
    if emoji_style == "title_only" and not any(c in ALLOWED_EMOJI_CHARS for c in title):
        title = _limit((title + pool[1]).strip(), 28)
    if emoji_style in ("body_light", "section_marker", "soft_xhs") and not any(
        c in ALLOWED_EMOJI_CHARS for c in body
    ):
        prefix = pool[2] + " "
        parts = [p.strip() for p in body.split("\n\n") if p.strip()]
        if parts:
            parts[0] = prefix + parts[0]
            body = "\n\n".join(parts)
    if emoji_style == "section_marker" and "\n\n" in body:
        parts = [p.strip() for p in body.split("\n\n") if p.strip()]
        if len(parts) >= 2 and pool:
            parts[1] = pool[4] + " " + parts[1]
            body = "\n\n".join(parts)
    if "轻 emoji 分段型" in body_structure and emoji_style != "none":
        if pool and pool[0] not in body:
            body = pool[0] + " " + body.lstrip()
    return title, body


def build_llm_prompt(
    row: dict[str, Any],
    persona: Persona,
    points: list[dict[str, str]],
    plan: RoutePlan,
    *,
    assigned_title_type: str,
    assigned_body_structure: str,
    assigned_emoji_style: str,
    title_diversity_hint: str = "",
    body_diversity_hint: str = "",
) -> str:
    primary = _point(points, plan.primary_point_index)
    secondary = _point(points, plan.secondary_point_index)
    type_examples = examples_for_title_type(assigned_title_type)
    body_spec = body_instruction(assigned_body_structure)
    primary_name = _point_name(primary)
    secondary_name = _point_name(secondary)
    payload = {
        "导购固定人设": _format_persona(persona),
        "城市": row.get("城市", ""),
        "款号SKU": row.get("款号", ""),
        "必买理由结构化结果": points,
        "本次主卖点": primary,
        "辅助卖点": secondary,
        "场景变量": plan.scene,
        "文案结构变量": plan.structure,
        "语气变量": plan.tone,
        "卖点路线": f"{plan.route_id}-{plan.route_name}",
        "title_structure": assigned_title_type,
        "body_structure": assigned_body_structure,
        "emoji_style": assigned_emoji_style,
        "本次指定标题类型": assigned_title_type,
        "正文结构说明": body_spec,
        "该类型参考句式": type_examples,
        "全量标题结构类型": TITLE_TYPES_ALL,
        "全量正文结构类型": BODY_STRUCTURE_NAMES,
        "禁写规则": FORBIDDEN_TERMS,
        "标题多样性提示": title_diversity_hint or "本批次多行生成，请保证标题句式彼此明显不同。",
        "正文结构避让提示": body_diversity_hint or "本批次多行生成：请勿每篇都用「城市天气→卖点→搭配」同一叙事顺序。",
    }
    banned_titles = (
        "试穿后发现综合卖点、这件商品很适合日常、高级舒适百搭时尚单品、必入爆款推荐、闭眼冲的神仙单品、"
        "以及任何包含款号/SKU/DA 工号/导购姓名/门店编号的标题。"
    )
    emoji_rules = (
        "emoji 仅允许使用以下字符（最多 3 个，且不可代替卖点陈述）："
        "🍃 🤍 ✨ 🧺 🪞 ☁️ 👟 👜 🌿。"
        "禁止使用：🔥 💥 😍 😭 ‼️ 等夸张符号。"
        f"本次 emoji_style={assigned_emoji_style}："
        "none=全文不使用 emoji；title_only=仅标题最多 1 个 emoji；"
        "body_light=正文最多 1～2 个 emoji、标题不用；section_marker=可在分段开头轻量点缀；"
        "soft_xhs=标题或正文少量使用、合计不超过 3 个且标题最多 1 个。"
    )
    return (
        LLM_XHS_INTRO_BLOCK
        + "\n\n"
        + LLM_BODY_LENGTH_RULES
        + "\n\n你是资深小红书服饰种草内容编辑。"
        "请把商品卖点转译成真实试穿感、生活场景和搭配建议。\n\n"
        "核心目标：标题和正文要像真实小红书服饰分享，真实、克制、有网感、有信息密度，不能像品牌官方广告。\n\n"
        "【结构变量强制对齐】\n"
        f"1. title_structure 必须与本次指定完全一致：{assigned_title_type}（与 JSON 字段 title_type 同一取值）。\n"
        f"2. body_structure 必须与本次指定完全一致：{assigned_body_structure}（JSON 字段 body_structure 必须与之完全一致）。\n"
        f"3. emoji_style 必须与本次指定完全一致：{assigned_emoji_style}（JSON 字段 emoji_style 必须与之完全一致）。\n"
        "4. 正文必须按「正文结构说明」组织，且必须有自然分段：优先 2～3 段，段与段之间用换行符 \\n\\n 分隔；"
        "禁止把所有内容挤成一段长文；每段 1～2 短句，口语化。\n"
        "5. 禁止通篇沿用「城市/天气/宏大场景开头 → 商品卖点体验 → 搭配建议」同一种顺序；请按本次 body_structure 指定的叙事顺序展开。\n"
        "6. 正文长度（去空白计）：建议 60～100 字，硬性不超过 100 字；超出将由系统截断/压缩，仍须保留场景、主卖点转译与上身感受或搭配建议中的核心信息。"
        "不得写成电商详情页或硬广腔。\n"
        "7. 禁止低质营销表达：必入、闭眼冲、爆款、神仙单品、绝绝子、YYDS 等。\n"
        "8. 只能使用必买理由结构化结果中已有的卖点信息，不得编造材质、奖项或功效。\n"
        "9. 人设信息只能软植入，不得生硬写身高、体重、尺码数字组合。\n\n"
        f"{emoji_rules}\n\n"
        "【标题强制规则】\n"
        f"1. 本次标题结构类型（title_structure）必须为：{assigned_title_type}（请严格按该类型的语感和角度写标题）。\n"
        "2. 可参考「该类型参考句式」的语气，但不得原样抄袭示例整句，需结合本次卖点改写。\n"
        "3. 同批次内请避免与「常规电商标题」雷同；不要所有标题都使用同一种万能公式。\n"
        "4. 标题中不得出现款号、SKU、DA 工号、导购姓名、门店编号等内部字段。\n"
        "5. 标题要像真实小红书用户分享，不像电商详情页主图标题。\n"
        f"6. 标题长度控制在 12～28 字（汉字算一字）；JSON 字段 title_type 必须严格等于：{assigned_title_type}。\n"
        "7. 标题如需 emoji，最多 1 个，且仅允许使用白名单字符；不是每条都必须有 emoji。\n"
        "8. 禁止生成以下劣质或套路标题："
        f"{banned_titles}\n\n"
        f"{title_diversity_hint}\n\n"
        f"{payload['正文结构避让提示']}\n\n"
        "导购人设使用规则：\n"
        "1. 导购人设只用于决定语气、关注点、试穿视角、尺码参考和搭配建议。\n"
        "2. 禁止在 title/body 中写导购姓名、DA 工号、导购 ID、门店编号、内部账号编号等内部管理字段。\n"
        "3. 城市、身材、常穿尺码、穿衣风格只能软植入，不能生硬罗列。\n"
        "4. 不要写“我身高 162cm，体重 48kg，穿 XS”这类句子；要写成“我这种小骨架穿也不会压个子”“上身不会很挑身材”。\n\n"
        "正文内容要求：\n"
        "1. 必须包含：1 个使用场景、1 个主卖点、1 个上身感受、1 个搭配建议、1 个适合人群或轻建议。\n"
        "2. 不要堆砌原始卖点，要转成用户能感知的语言。\n"
        "3. 卖点转译参考：匹马棉=摸起来更顺滑、质感比普通棉更细；宽松版型=不贴身、日常更松弛；撞色丝巾领=领口更精致，不像普通基础款。\n\n"
        "语气要求：\n"
        "素人真实型像试完后的反馈；导购专业型强调版型、材质、搭配建议；闺蜜推荐型像给朋友建议但不嗲；理性测评型克制说明优点和适合人群。\n\n"
        "禁写规则：不得出现价格、库存、联系方式、微信、电话、全网最低、必买、闭眼入、绝绝子、YYDS、夸张承诺、导购姓名、DA 工号、门店编号、内部账号 ID。\n\n"
        "只能输出合法 JSON，不要输出 Markdown、解释、代码块或额外文字。输出格式必须是：\n"
        "{"
        '"title":"12到28字小红书标题",'
        r'"body":"正文须\n\n分段，建议60到100字，最多100字",'
        '"content_angle":"内容角度，例如通勤试穿/材质质感/版型包容/搭配建议",'
        f'"title_type":"{assigned_title_type}",'
        f'"title_structure":"{assigned_title_type}",'
        f'"body_structure":"{assigned_body_structure}",'
        f'"emoji_style":"{assigned_emoji_style}",'
        f'"main_selling_point":{json.dumps(primary_name, ensure_ascii=False)},'
        '"used_selling_points":["主卖点","辅卖点"],'
        '"persona_usage":"说明人设如何影响语气，但不要出现姓名和工号",'
        '"xhs_quality_reason":"一句话说明为什么像小红书"'
        "}\n\n"
        "若某一字段暂无把握，也请输出键名；main_selling_point 请用本次主卖点名称的简洁说法，不得编造。\n\n"
        "输入信息：\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _extract_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    if text.startswith("{") and text.endswith("}"):
        return text

    start = text.find("{")
    if start < 0:
        raise ValueError("模型未返回 JSON 对象。")

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    raise ValueError("未能从模型响应中提取完整 JSON。")


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    json_text = _extract_json_text(raw_text)
    data = json.loads(json_text)
    if not isinstance(data, dict):
        raise ValueError("模型 JSON 顶层不是对象。")
    return data


def _get_llm_timeout() -> float:
    raw_timeout = os.getenv("LLM_TIMEOUT", "30").strip() or "30"
    try:
        return float(raw_timeout)
    except ValueError as exc:
        raise ValueError("LLM_TIMEOUT 必须是数字。") from exc


def _load_llm_config() -> dict[str, str | float | None]:
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    model = os.getenv("LLM_MODEL", "").strip()
    timeout = _get_llm_timeout()
    return {
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "timeout": timeout,
    }


def _body_char_count(text: str) -> int:
    return _compact_body_len(text)


def _contains_any(text: str, keywords: list[str]) -> bool:
    normalized = text.lower()
    return any(keyword and keyword.lower() in normalized for keyword in keywords)


def _point_keywords(point: dict[str, str]) -> list[str]:
    source = " ".join(
        [
            point.get("卖点名称", ""),
            point.get("卖点类型", ""),
            point.get("用户价值", ""),
            point.get("卖点描述", ""),
        ]
    )
    chunks = re.split(r"[，,。；;、\s/｜|]+", source)
    stop_words = {"综合卖点", "设计卖点", "材质卖点", "版型卖点", "用户价值", "描述", "适合", "日常"}
    keywords = [chunk.strip() for chunk in chunks if len(chunk.strip()) >= 2 and chunk.strip() not in stop_words]
    point_name = point.get("卖点名称", "").strip()
    if point_name:
        keywords.insert(0, point_name)
    return list(dict.fromkeys(keywords))


def _has_primary_point(text: str, primary: dict[str, str]) -> bool:
    keywords = _point_keywords(primary)
    return _contains_any(text, keywords[:8])


def _has_internal_info(text: str, row: dict[str, Any], persona: Persona) -> bool:
    if _contains_any(text, _sensitive_values(row, persona)):
        return True
    internal_patterns = [
        r"\bDA\s*[-_]?\s*\d{3,}\b",
        r"\bG\s*\d{3,}\b",
        r"导购\s*ID",
        r"导购ID",
        r"门店\s*(编号|ID|id)?\s*[A-Za-z0-9_-]{3,}",
        r"内部账号",
        r"内部门店",
    ]
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in internal_patterns)


def _has_stiff_persona_insert(text: str) -> bool:
    stiff_patterns = [
        r"我.{0,8}身高.{0,24}体重.{0,24}穿.{0,10}(码|xs|s|m|l|xl)",
        r"身高\s*\d{2,3}\s*cm.{0,20}体重\s*\d{2,3}",
        r"\d{2,3}\s*cm\s*/\s*\d{2,3}\s*kg",
        r"我常穿\s*(XS|S|M|L|XL|XXL|\d{2,3})\s*码",
    ]
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in stiff_patterns)


def evaluate_copy_quality(
    title: str,
    body: str,
    row: dict[str, Any],
    persona: Persona,
    primary: dict[str, str],
    plan: RoutePlan,
    raw_title: str | None = None,
    raw_body: str | None = None,
) -> dict[str, bool | int | str]:
    final_text = f"{title}\n{body}"
    raw_text = f"{raw_title if raw_title is not None else title}\n{raw_body if raw_body is not None else body}"
    scene_keywords = list(dict.fromkeys([plan.scene, *SCENE_KEYWORDS]))
    body_count = _body_char_count(body)
    has_forbidden = _contains_any(raw_text, FORBIDDEN_TERMS) or _contains_any(final_text, FORBIDDEN_TERMS)
    has_internal = _has_internal_info(raw_text, row, persona) or _has_internal_info(final_text, row, persona)

    return {
        "body_char_count": body_count,
        "is_content_short": body_count <= BODY_CONTENT_SHORT_THRESHOLD,
        "is_body_too_long": body_count > BODY_MAX_COMPACT_CHARS,
        "body_length_status": body_length_status_label(body_count),
        "is_selling_point_weak": not _has_primary_point(final_text, primary),
        "is_missing_scene": not _contains_any(final_text, scene_keywords),
        "is_missing_styling_suggestion": not _contains_any(final_text, STYLING_KEYWORDS),
        "has_forbidden_term": has_forbidden,
        "has_internal_info_leak": has_internal,
        "has_stiff_persona_insert": _has_stiff_persona_insert(raw_text) or _has_stiff_persona_insert(final_text),
    }


def _default_title_type(plan: RoutePlan) -> str:
    route_bias = {"A": 3, "B": 0, "C": 1, "D": 5, "E": 2}
    idx = route_bias.get(plan.route_id, 0)
    return TITLE_TYPES_ALL[idx % len(TITLE_TYPES_ALL)]


def _default_content_angle(plan: RoutePlan, primary: dict[str, str]) -> str:
    point_type = primary.get("卖点类型", "综合卖点").replace("卖点", "")
    if plan.route_id == "D":
        return "搭配建议"
    if "版型" in point_type:
        return "版型包容"
    if "材质" in point_type:
        return "材质质感"
    return f"{plan.scene}试穿"


def generate_copy_template(
    row: dict[str, Any],
    persona: Persona,
    points: list[dict[str, str]],
    plan: RoutePlan,
    generation_mode: str = "模板生成",
    generator: str = "template-v1",
    llm_success: bool | None = None,
    llm_error: str = "",
    cache_hit: bool | None = None,
    *,
    assigned_title_type: str | None = None,
    assigned_body_structure: str | None = None,
    assigned_emoji_style: str | None = None,
    title_diversity_hint: str = "",
    body_diversity_hint: str = "",
    batch_row_index: int = 0,
    title_type_repeat_index: int = 1,
) -> GeneratedCopy:
    city = str(row.get("城市", "")).strip() or persona.city or "日常"
    primary = _point(points, plan.primary_point_index)
    secondary = _point(points, plan.secondary_point_index)
    primary_name = primary["卖点名称"]
    secondary_name = secondary["卖点名称"]
    persona_hint = "我这种小骨架穿也不会压个子" if "小个子" in persona.style or persona.size in {"XS/S", "XS", "S"} else "上身不会很挑身材"

    at = assigned_title_type or _default_title_type(plan)
    bs = assigned_body_structure or BODY_STRUCTURE_NAMES[0]
    es = assigned_emoji_style or "none"
    row_key = f"{row.get('款号', '')}|{persona.guide_id}|{plan.route_id}|{primary_name}|{batch_row_index}"

    llm_prompt = build_llm_prompt(
        row,
        persona,
        points,
        plan,
        assigned_title_type=at,
        assigned_body_structure=bs,
        assigned_emoji_style=es,
        title_diversity_hint=title_diversity_hint,
        body_diversity_hint=body_diversity_hint,
    )
    title_pick = pick_template_title(at, row_key, primary_name, batch_row_index, title_type_repeat_index)
    title_raw = sanitize_output_text(title_pick, row, persona)
    title = _limit(title_raw, 28)

    body_raw = _template_body_variants(
        bs,
        scene=plan.scene,
        city=city,
        primary=primary,
        secondary=secondary,
        persona_hint=persona_hint,
    )
    body_mid = sanitize_body_output_text(body_raw, row, persona)
    title, body_mid = _inject_template_emoji(title, body_mid, es, bs)
    title, body_mid = apply_emoji_style(title, body_mid, es)
    body = _limit_body_compact(body_mid, BODY_MAX_COMPACT_CHARS)

    quality = evaluate_copy_quality(title, body, row, persona, primary, plan)

    return GeneratedCopy(
        title=title,
        body=body,
        llm_prompt=llm_prompt,
        generator=generator,
        generation_mode=generation_mode,
        llm_success=llm_success,
        llm_error=llm_error,
        used_primary_point=primary_name,
        used_secondary_point=secondary_name,
        main_selling_point=primary_name,
        style_reason=f"贴合{persona.style}与{persona.tone}",
        content_angle=_default_content_angle(plan, primary),
        title_type=at,
        title_structure=at,
        body_structure=bs,
        emoji_style=es,
        persona_usage=f"以{persona.tone}表达，关注{persona.content_angle}",
        xhs_quality_reason="用试穿场景、上身感和搭配建议组织内容",
        cache_hit=cache_hit,
        **quality,
    )


def generate_template_copy(
    row: dict[str, Any],
    persona: Persona,
    points: list[dict[str, str]],
    plan: RoutePlan,
) -> GeneratedCopy:
    """Backward-compatible alias for POC 0.1."""
    return generate_copy_template(row, persona, points, plan)


def _normalize_used_points(
    data: dict[str, Any],
    primary_name: str,
    secondary_name: str,
) -> tuple[str, str]:
    used = data.get("used_selling_points", [])
    if isinstance(used, str):
        used = [used]
    if not isinstance(used, list):
        used = []

    cleaned = [str(item).strip() for item in used if str(item).strip()]
    used_primary = cleaned[0] if cleaned else primary_name
    used_secondary = cleaned[1] if len(cleaned) > 1 else secondary_name
    return used_primary, used_secondary


def _default_llm_cache_dir() -> Path:
    return PROJECT_ROOT / "outputs" / "llm_cache"


def _generated_copy_from_llm_raw(
    row: dict[str, Any],
    persona: Persona,
    points: list[dict[str, str]],
    plan: RoutePlan,
    prompt: str,
    raw_content: str,
    *,
    cache_hit: bool,
    canonical_title_type: str | None = None,
    canonical_body_structure: str | None = None,
    canonical_emoji_style: str | None = None,
    body_max_compact: int = BODY_MAX_COMPACT_CHARS,
) -> GeneratedCopy:
    primary = _point(points, plan.primary_point_index)
    secondary = _point(points, plan.secondary_point_index)
    primary_name = _point_name(primary)
    secondary_name = _point_name(secondary)
    data = parse_llm_json(raw_content)

    raw_title = str(data.get("title", ""))
    raw_body = str(data.get("body", ""))
    title_san = sanitize_output_text(raw_title, row, persona)
    body_san = sanitize_body_output_text(raw_body, row, persona)
    p_bs = str(data.get("body_structure", "")).strip()
    body_structure = (
        p_bs if p_bs in BODY_STRUCTURE_NAMES else (canonical_body_structure or BODY_STRUCTURE_NAMES[0])
    )
    p_es = str(data.get("emoji_style", "")).strip()
    emoji_style = p_es if p_es in EMOJI_STYLE_KEYS else (canonical_emoji_style or "none")
    parsed_type = str(data.get("title_type", "")).strip() or _default_title_type(plan)
    title_type = canonical_title_type if canonical_title_type else parsed_type
    ts_raw = str(data.get("title_structure", "")).strip() or parsed_type
    title_structure = ts_raw if ts_raw in TITLE_TYPES_ALL else title_type
    title, body = apply_emoji_style(title_san, body_san, emoji_style)
    title = _limit(title, 28)
    body = _limit_body_compact(body, body_max_compact)
    if not title or not body:
        raise ValueError("模型 JSON 缺少 title 或 body。")

    used_primary, used_secondary = _normalize_used_points(data, primary_name, secondary_name)
    msp_raw = str(data.get("main_selling_point", "")).strip()
    main_sp = (
        _limit(sanitize_output_text(msp_raw, row, persona), 40)
        if msp_raw
        else used_primary
    )
    persona_usage = _limit(
        sanitize_output_text(str(data.get("persona_usage") or data.get("style_reason", "")), row, persona),
        50,
    )
    content_angle = _limit(
        sanitize_output_text(str(data.get("content_angle", "")), row, persona),
        30,
    ) or _default_content_angle(plan, primary)
    xhs_quality_reason = _limit(
        sanitize_output_text(str(data.get("xhs_quality_reason", "")), row, persona),
        60,
    )
    quality = evaluate_copy_quality(
        title=title,
        body=body,
        row=row,
        persona=persona,
        primary=primary,
        plan=plan,
        raw_title=raw_title,
        raw_body=raw_body,
    )

    return GeneratedCopy(
        title=title,
        body=body,
        llm_prompt=prompt,
        generator="llm-openai-compatible",
        generation_mode="大模型生成",
        llm_success=True,
        llm_error="",
        used_primary_point=used_primary,
        used_secondary_point=used_secondary,
        main_selling_point=main_sp,
        style_reason=persona_usage,
        content_angle=content_angle,
        title_type=title_type,
        title_structure=title_structure,
        body_structure=body_structure,
        emoji_style=emoji_style,
        persona_usage=persona_usage,
        xhs_quality_reason=xhs_quality_reason,
        raw_llm_response=raw_content,
        cache_hit=cache_hit,
        **quality,
    )


def rewrite_cache_key(
    model: str,
    old_title: str,
    old_body: str,
    dup_reason: str,
    new_title_type: str,
    scene: str,
    structure: str,
    tone: str,
) -> str:
    payload = json.dumps(
        {
            "kind": "rewrite_v1",
            "model": model,
            "old_title": old_title,
            "old_body": old_body,
            "dup_reason": dup_reason,
            "new_title_type": new_title_type,
            "scene": scene,
            "structure": structure,
            "tone": tone,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_rewrite_llm_prompt(
    row: dict[str, Any],
    persona: Persona,
    points: list[dict[str, str]],
    plan: RoutePlan,
    *,
    old_title: str,
    old_body: str,
    trigger_reason: str,
    assignment: RewriteRouteAssignment,
    rewrite_body_structure: str,
    rewrite_emoji_style: str,
) -> str:
    primary = _point(points, plan.primary_point_index)
    secondary = _point(points, plan.secondary_point_index)
    primary_name = _point_name(primary)
    ob_compact = _body_char_count(old_body)
    type_examples = examples_for_title_type(assignment.title_type)
    body_spec = body_instruction(rewrite_body_structure)
    payload = {
        "任务": "定向重写：与其它稿过于接近或质量不达标，在保留商品事实前提下整体换表达。",
        "触发原因": trigger_reason,
        "原稿禁止照搬": {"原标题": old_title, "原正文": old_body},
        "新标题类型": assignment.title_type,
        "新正文结构类型": rewrite_body_structure,
        "新正文结构说明": body_spec,
        "新 emoji 策略": rewrite_emoji_style,
        "新标题表达提示": assignment.title_expression_hint or "按新类型语气换句式和切入角。",
        "路线改写策略说明": assignment.rewrite_reason,
        "导购固定人设": _format_persona(persona),
        "城市": row.get("城市", ""),
        "必买理由结构化结果": points,
        "本次主卖点": primary,
        "辅助卖点": secondary,
        "新场景变量": plan.scene,
        "新文案结构变量": plan.structure,
        "新语气变量": plan.tone,
        "新卖点路线": f"{plan.route_id}-{plan.route_name}",
        "该类型参考句式": type_examples,
        "原正文去空白字数": ob_compact,
        "禁写规则": FORBIDDEN_TERMS,
    }
    return (
        "你是小红书服饰种草编辑，正在进行「定向重写」。请严格使用下方 JSON 中的【新】变量组合，"
        "不得回到原标题/原正文的句子结构与顺序。\n\n"
        f"{LLM_REWRITE_STYLE_ALIGN}\n\n"
        f"{LLM_BODY_LENGTH_RULES}\n\n"
        "硬规则：\n"
        f"1. 本次标题类型必须为：{assignment.title_type}（JSON 字段 title_type / title_structure 必须与之完全一致）。\n"
        f"2. 本次正文结构类型必须为：{rewrite_body_structure}（JSON 字段 body_structure 必须与之完全一致）。\n"
        f"3. 本次 emoji_style 必须为：{rewrite_emoji_style}（JSON 字段 emoji_style 必须与之完全一致）。\n"
        "4. 标题长度 12～28 字；正文去空白后建议 60～100 字，硬性不超过 100 字；若原稿超长，请压缩套话并保留场景、体感与搭配。\n"
        "5. 正文必须用 \\n\\n 分成 2～3 个自然段，短句口语化，禁止单段挤满全文。\n"
        "6. 只写结构化卖点里已有的信息，禁止虚构材质、功能、奖项或效果承诺。\n"
        "7. 标题与正文禁止出现：款号、SKU、DA 工号、导购姓名、导购 ID、门店编号、价格、库存、联系方式。\n"
        "8. 禁止劣质标题与电商腔：试穿后发现综合卖点、必入爆款、闭眼冲、神仙单品、高级舒适百搭时尚单品等。\n"
        "9. 正文须含：至少 1 个生活场景、1 个上身感受、1 条搭配建议；语气贴合「新语气变量」。\n"
        "10. emoji 仅允许：🍃 🤍 ✨ 🧺 🪞 ☁️ 👟 👜 🌿；禁止 🔥 💥 😍 😭 ‼️；全文最多 3 个，标题最多 1 个。\n"
        "11. 不得复用原稿标题句式；正文不得大段复用原稿连续短语（请换切入顺序与具体措辞）。\n\n"
        "只输出合法 JSON，格式：\n"
        "{"
        '"title":"",'
        r'"body":"须含\n\n分段，建议60到100字，最多100字",'
        '"content_angle":"",'
        f'"title_type":"{assignment.title_type}",'
        f'"title_structure":"{assignment.title_type}",'
        f'"body_structure":"{rewrite_body_structure}",'
        f'"emoji_style":"{rewrite_emoji_style}",'
        f'"main_selling_point":{json.dumps(primary_name, ensure_ascii=False)},'
        '"used_selling_points":["主卖点名","辅卖点名"],'
        '"persona_usage":"",'
        '"xhs_quality_reason":""'
        "}\n\n"
        f"结构化指令：\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def rewrite_copy_llm(
    row: dict[str, Any],
    persona: Persona,
    points: list[dict[str, str]],
    plan: RoutePlan,
    *,
    old_title: str,
    old_body: str,
    trigger_reason: str,
    assignment: RewriteRouteAssignment,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    llm_perf: LLMPerfCounters | None = None,
    rewrite_body_structure: str | None = None,
    rewrite_emoji_style: str | None = None,
) -> GeneratedCopy:
    rbs = (rewrite_body_structure or str(row.get("正文结构类型", "")) or "").strip()
    if rbs not in BODY_STRUCTURE_NAMES:
        rbs = BODY_STRUCTURE_NAMES[0]
    res = (rewrite_emoji_style or str(row.get("emoji使用方式", "")) or "none").strip()
    if res not in EMOJI_STYLE_KEYS:
        res = "none"
    prompt = build_rewrite_llm_prompt(
        row,
        persona,
        points,
        plan,
        old_title=old_title,
        old_body=old_body,
        trigger_reason=trigger_reason,
        assignment=assignment,
        rewrite_body_structure=rbs,
        rewrite_emoji_style=res,
    )
    try:
        config = _load_llm_config()
        api_key = str(config["api_key"] or "")
        model = str(config["model"] or "")
        if not api_key or not model:
            raise ValueError("未配置 LLM_API_KEY 或 LLM_MODEL，无法定向重写。")

        rw_dir = (cache_dir or _default_llm_cache_dir()) / "rewrite"
        rw_dir.mkdir(parents=True, exist_ok=True)
        key = rewrite_cache_key(
            model,
            old_title,
            old_body,
            trigger_reason,
            assignment.title_type,
            plan.scene,
            plan.structure,
            plan.tone,
        )

        if use_cache and model:
            cached = read_cached_raw(rw_dir, key)
            if cached is not None:
                try:
                    out = _generated_copy_from_llm_raw(
                        row,
                        persona,
                        points,
                        plan,
                        prompt,
                        cached,
                        cache_hit=True,
                        canonical_title_type=assignment.title_type,
                        canonical_body_structure=rbs,
                        canonical_emoji_style=res,
                        body_max_compact=BODY_MAX_COMPACT_CHARS,
                    )
                    if llm_perf is not None:
                        llm_perf.record_rewrite_cache_hit()
                    return replace(out, generator="llm-rewrite", llm_prompt=prompt)
                except Exception:
                    pass

        from openai import OpenAI

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": config["timeout"],
        }
        if config["base_url"]:
            client_kwargs["base_url"] = config["base_url"]

        client = OpenAI(**client_kwargs)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "你只输出合法 JSON，禁止输出 Markdown 或额外解释。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.8,
            )
        except Exception:
            if llm_perf is not None:
                llm_perf.record_rewrite_api_call()
            raise
        else:
            if llm_perf is not None:
                llm_perf.record_rewrite_api_call()
        raw_content = response.choices[0].message.content or ""
        out = _generated_copy_from_llm_raw(
            row,
            persona,
            points,
            plan,
            prompt,
            raw_content,
            cache_hit=False,
            canonical_title_type=assignment.title_type,
            canonical_body_structure=rbs,
            canonical_emoji_style=res,
            body_max_compact=BODY_MAX_COMPACT_CHARS,
        )
        if use_cache:
            write_cached_raw(rw_dir, key, model, raw_content)
        return replace(out, generator="llm-rewrite", llm_prompt=prompt)
    except Exception as exc:  # noqa: BLE001
        return GeneratedCopy(
            title=old_title,
            body=old_body,
            llm_prompt=prompt,
            generator="llm-rewrite-failed",
            generation_mode="大模型生成",
            llm_success=False,
            llm_error=str(exc),
            cache_hit=False,
            title_type=assignment.title_type,
            title_structure=assignment.title_type,
            body_structure=rbs,
            emoji_style=res,
            main_selling_point=_point_name(_point(points, plan.primary_point_index)),
            used_primary_point=_point_name(_point(points, plan.primary_point_index)),
            used_secondary_point=_point_name(_point(points, plan.secondary_point_index)),
            style_reason="",
            content_angle="",
            persona_usage="",
            xhs_quality_reason="",
            raw_llm_response="",
            **evaluate_copy_quality(
                old_title,
                old_body,
                row,
                persona,
                _point(points, plan.primary_point_index),
                plan,
            ),
        )


def generate_copy_llm(
    row: dict[str, Any],
    persona: Persona,
    points: list[dict[str, str]],
    plan: RoutePlan,
    *,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    llm_perf: LLMPerfCounters | None = None,
    assigned_title_type: str | None = None,
    assigned_body_structure: str | None = None,
    assigned_emoji_style: str | None = None,
    title_diversity_hint: str = "",
    body_diversity_hint: str = "",
    batch_row_index: int = 0,
    title_type_repeat_index: int = 1,
) -> GeneratedCopy:
    assigned = assigned_title_type or _default_title_type(plan)
    bs = assigned_body_structure or BODY_STRUCTURE_NAMES[0]
    es = assigned_emoji_style or "none"
    if es not in EMOJI_STYLE_KEYS:
        es = "none"
    slot_hint = (
        f"{title_diversity_hint}\n"
        f"（本行在批次中的序号：第 {batch_row_index + 1} 条；"
        f"本标题类型在本批次内第 {title_type_repeat_index} 次出现，请避免与同类型前序标题撞句。）"
    )
    prompt = build_llm_prompt(
        row,
        persona,
        points,
        plan,
        assigned_title_type=assigned,
        assigned_body_structure=bs,
        assigned_emoji_style=es,
        title_diversity_hint=slot_hint,
        body_diversity_hint=body_diversity_hint,
    )

    try:
        config = _load_llm_config()
        api_key = str(config["api_key"] or "")
        model = str(config["model"] or "")
        resolved_cache = cache_dir if cache_dir is not None else _default_llm_cache_dir()

        if use_cache and model:
            key = cache_key(model, prompt)
            cached = read_cached_raw(resolved_cache, key)
            if cached is not None:
                try:
                    result = _generated_copy_from_llm_raw(
                        row,
                        persona,
                        points,
                        plan,
                        prompt,
                        cached,
                        cache_hit=True,
                        canonical_title_type=assigned,
                        canonical_body_structure=bs,
                        canonical_emoji_style=es,
                    )
                    if llm_perf is not None:
                        llm_perf.record_gen_cache_hit()
                    return result
                except Exception:
                    pass

        if not api_key:
            raise ValueError("未配置 LLM_API_KEY，已回退模板生成。")
        if not model:
            raise ValueError("未配置 LLM_MODEL，已回退模板生成。")

        from openai import OpenAI

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": config["timeout"],
        }
        if config["base_url"]:
            client_kwargs["base_url"] = config["base_url"]

        client = OpenAI(**client_kwargs)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "你只输出合法 JSON，禁止输出 Markdown 或额外解释。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.75,
            )
        except Exception:
            if llm_perf is not None:
                llm_perf.record_gen_api_call()
            raise
        else:
            if llm_perf is not None:
                llm_perf.record_gen_api_call()
        raw_content = response.choices[0].message.content or ""
        result = _generated_copy_from_llm_raw(
            row,
            persona,
            points,
            plan,
            prompt,
            raw_content,
            cache_hit=False,
            canonical_title_type=assigned,
            canonical_body_structure=bs,
            canonical_emoji_style=es,
        )
        if use_cache:
            key = cache_key(model, prompt)
            write_cached_raw(resolved_cache, key, model, raw_content)
        return result
    except Exception as exc:  # noqa: BLE001 - one row should not break the whole batch.
        return generate_copy_template(
            row=row,
            persona=persona,
            points=points,
            plan=plan,
            generation_mode="大模型生成",
            generator="template-v1-fallback",
            llm_success=False,
            llm_error=str(exc),
            cache_hit=False,
            assigned_title_type=assigned,
            assigned_body_structure=bs,
            assigned_emoji_style=es,
            title_diversity_hint=title_diversity_hint,
            body_diversity_hint=body_diversity_hint,
            batch_row_index=batch_row_index,
            title_type_repeat_index=title_type_repeat_index,
        )


def generate_copy(
    row: dict[str, Any],
    persona: Persona,
    points: list[dict[str, str]],
    plan: RoutePlan,
    use_llm: bool = False,
    generation_mode: str = "模板生成",
    *,
    llm_use_cache: bool = True,
    llm_cache_dir: Path | None = None,
    llm_perf: LLMPerfCounters | None = None,
    assigned_title_type: str | None = None,
    assigned_body_structure: str | None = None,
    assigned_emoji_style: str | None = None,
    title_diversity_hint: str = "",
    body_diversity_hint: str = "",
    batch_row_index: int = 0,
    title_type_repeat_index: int = 1,
) -> GeneratedCopy:
    if use_llm or generation_mode == "大模型生成":
        return generate_copy_llm(
            row,
            persona,
            points,
            plan,
            use_cache=llm_use_cache,
            cache_dir=llm_cache_dir,
            llm_perf=llm_perf,
            assigned_title_type=assigned_title_type,
            assigned_body_structure=assigned_body_structure,
            assigned_emoji_style=assigned_emoji_style,
            title_diversity_hint=title_diversity_hint,
            body_diversity_hint=body_diversity_hint,
            batch_row_index=batch_row_index,
            title_type_repeat_index=title_type_repeat_index,
        )

    return generate_copy_template(
        row,
        persona,
        points,
        plan,
        assigned_title_type=assigned_title_type,
        assigned_body_structure=assigned_body_structure,
        assigned_emoji_style=assigned_emoji_style,
        title_diversity_hint=title_diversity_hint,
        body_diversity_hint=body_diversity_hint,
        batch_row_index=batch_row_index,
        title_type_repeat_index=title_type_repeat_index,
    )
