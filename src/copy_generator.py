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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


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
    style_reason: str = ""
    content_angle: str = ""
    title_type: str = ""
    persona_usage: str = ""
    xhs_quality_reason: str = ""
    body_char_count: int = 0
    is_content_short: bool = False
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
            "人设匹配理由": self.style_reason,
            "标题类型": self.title_type,
            "内容角度": self.content_angle,
            "小红书质量理由": self.xhs_quality_reason,
            "人设使用说明": self.persona_usage,
            "正文字数": self.body_char_count,
            "是否内容偏短": _yes_no(self.is_content_short),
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


def sanitize_sensitive_copy(text: str, row: dict[str, Any], persona: Persona) -> str:
    cleaned = text
    for value in _sensitive_values(row, persona):
        cleaned = cleaned.replace(value, "")
    return " ".join(cleaned.split())


def sanitize_output_text(text: str, row: dict[str, Any], persona: Persona) -> str:
    return sanitize_sensitive_copy(sanitize_copy(text), row, persona)


def build_llm_prompt(
    row: dict[str, Any],
    persona: Persona,
    points: list[dict[str, str]],
    plan: RoutePlan,
    *,
    assigned_title_type: str,
    title_diversity_hint: str = "",
) -> str:
    primary = _point(points, plan.primary_point_index)
    secondary = _point(points, plan.secondary_point_index)
    type_examples = examples_for_title_type(assigned_title_type)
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
        "本次指定标题类型": assigned_title_type,
        "该类型参考句式": type_examples,
        "全量标题类型仅作背景": TITLE_TYPES_ALL,
        "禁写规则": FORBIDDEN_TERMS,
        "标题多样性提示": title_diversity_hint or "本批次多行生成，请保证标题句式彼此明显不同。",
    }
    banned_titles = (
        "试穿后发现综合卖点、这件商品很适合日常、高级舒适百搭时尚单品、必入爆款推荐、闭眼冲的神仙单品、"
        "以及任何包含款号/SKU/DA 工号/导购姓名/门店编号的标题。"
    )
    return (
        "你是资深小红书服饰种草内容编辑，不是电商详情页文案。"
        "请把商品卖点转译成真实试穿感、生活场景和搭配建议。\n\n"
        "核心目标：标题和正文要像真实小红书服饰分享，真实、克制、有网感、有信息密度，不能像品牌官方广告。\n\n"
        "【标题强制规则】\n"
        f"1. 本次标题类型必须为：{assigned_title_type}（请严格按该类型的语感和角度写标题，不要套其它类型的习惯句式）。\n"
        "2. 必须按该类型生成标题；可参考「该类型参考句式」的语气，但不得原样抄袭示例整句，需结合本次卖点改写。\n"
        "3. 同批次内请避免与「常规电商标题」雷同；不要所有标题都使用同一种万能公式（例如不要条条都是「数字+emoji+单品词」）。\n"
        "4. 标题中不得出现款号、SKU、DA 工号、导购姓名、门店编号等内部字段。\n"
        "5. 标题要像真实小红书用户分享，不像电商详情页主图标题。\n"
        f"6. 标题长度控制在 14～26 字（汉字算一字）；JSON 字段 title_type 必须严格等于：{assigned_title_type}。\n"
        "7. 禁止生成以下劣质或套路标题："
        f"{banned_titles}\n\n"
        f"{title_diversity_hint}\n\n"
        "导购人设使用规则：\n"
        "1. 导购人设只用于决定语气、关注点、试穿视角、尺码参考和搭配建议。\n"
        "2. 禁止在 title/body 中写导购姓名、DA 工号、导购 ID、门店编号、内部账号编号等内部管理字段。\n"
        "3. 城市、身材、常穿尺码、穿衣风格只能软植入，不能生硬罗列。\n"
        "4. 不要写“我身高 162cm，体重 48kg，穿 XS”这类句子；要写成“我这种小骨架穿也不会压个子”“上身不会很挑身材”。\n\n"
        "正文要求：\n"
        "1. 目标 120-180 字，最长不超过 300 字。\n"
        "2. 必须包含：1 个使用场景、1 个主卖点、1 个上身感受、1 个搭配建议、1 个适合人群或购买建议。\n"
        "3. 建议四句结构：场景/试穿感切入；主卖点转译为用户感受；补充版型/材质/设计或搭配；适合人群/试穿建议。\n"
        "4. 不要堆砌原始卖点，要转成用户能感知的语言。\n"
        "5. 卖点转译参考：匹马棉=摸起来更顺滑、质感比普通棉更细；宽松版型=不贴身、日常更松弛；撞色丝巾领=领口更精致，不像普通基础款。\n\n"
        "语气要求：\n"
        "素人真实型像试完后的反馈；导购专业型强调版型、材质、搭配建议；闺蜜推荐型像给朋友建议但不嗲；理性测评型克制说明优点和适合人群。\n\n"
        "禁写规则：不得出现价格、库存、联系方式、微信、电话、全网最低、必买、闭眼入、绝绝子、YYDS、夸张承诺、导购姓名、DA 工号、门店编号、内部账号 ID。\n\n"
        "只能输出合法 JSON，不要输出 Markdown、解释、代码块或额外文字。输出格式必须是：\n"
        "{"
        '"title":"14到26字小红书标题",'
        '"body":"120到300字正文",'
        '"content_angle":"内容角度，例如通勤试穿/材质质感/版型包容/搭配建议",'
        f'"title_type":"{assigned_title_type}",'
        '"used_selling_points":["主卖点","辅卖点"],'
        '"persona_usage":"说明人设如何影响语气，但不要出现姓名和工号",'
        '"xhs_quality_reason":"一句话说明为什么像小红书"'
        "}\n\n"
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
    return len(re.sub(r"\s+", "", text))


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
) -> dict[str, bool | int]:
    final_text = f"{title}\n{body}"
    raw_text = f"{raw_title if raw_title is not None else title}\n{raw_body if raw_body is not None else body}"
    scene_keywords = list(dict.fromkeys([plan.scene, *SCENE_KEYWORDS]))
    body_count = _body_char_count(body)
    has_forbidden = _contains_any(raw_text, FORBIDDEN_TERMS) or _contains_any(final_text, FORBIDDEN_TERMS)
    has_internal = _has_internal_info(raw_text, row, persona) or _has_internal_info(final_text, row, persona)

    return {
        "body_char_count": body_count,
        "is_content_short": body_count < 100,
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
    title_diversity_hint: str = "",
    batch_row_index: int = 0,
    title_type_repeat_index: int = 1,
) -> GeneratedCopy:
    sku = str(row.get("款号", "")).strip() or "这件单品"
    city = str(row.get("城市", "")).strip() or persona.city or "日常"
    primary = _point(points, plan.primary_point_index)
    secondary = _point(points, plan.secondary_point_index)
    primary_name = primary["卖点名称"]
    secondary_name = secondary["卖点名称"]
    persona_hint = "我这种小骨架穿也不会压个子" if "小个子" in persona.style or persona.size in {"XS/S", "XS", "S"} else "上身不会很挑身材"

    at = assigned_title_type or _default_title_type(plan)
    row_key = f"{row.get('款号', '')}|{persona.guide_id}|{plan.route_id}|{primary_name}"

    route_bodies = {
        "A": (
            f"{sku}这一版我会先看{primary_name}：{primary['用户价值']}。"
            f"再加上{secondary_name}，整体不会只停留在好看，穿到{plan.scene}也更稳。"
            f"按{persona.style}的思路，下面配利落下装就很完整。"
        ),
        "B": (
            f"{city}最近这种{plan.scene}，我会更在意衣服是不是省心。"
            f"{sku}的{primary_name}解决的是{primary['用户价值']}，{secondary_name}又把细节补足。"
            f"不是很用力的款，但上身会显得干净有章法。"
        ),
        "C": (
            f"试穿这件{sku}，最明显的是{primary_name}。"
            f"{primary['卖点描述'] or primary['用户价值']}，配合{secondary_name}，日常穿起来更有松弛感。"
            f"{persona_hint}，适合喜欢{persona.style}的人参考。"
        ),
        "D": (
            f"这件{sku}可以走一套很省心的搭配：上半身突出{primary_name}，下装保持简洁。"
            f"{primary['用户价值']}是主线，{secondary_name}负责增加层次。"
            f"去{plan.scene}不用想太多，也能保持得体。"
        ),
        "E": (
            f"我会把{sku}的重点放在{primary_name}这个细节上。"
            f"它带来的感受是{primary['用户价值']}，不是一眼很吵的设计。"
            f"加上{secondary_name}，整件衣服更适合做衣橱里的高频款。"
        ),
    }

    llm_prompt = build_llm_prompt(
        row, persona, points, plan, assigned_title_type=at, title_diversity_hint=title_diversity_hint
    )
    title_pick = pick_template_title(at, row_key, primary_name, batch_row_index, title_type_repeat_index)
    title = _limit(sanitize_output_text(title_pick, row, persona), 26)
    body = _limit(sanitize_output_text(route_bodies.get(plan.route_id, route_bodies["A"]), row, persona), 300)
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
        style_reason=f"贴合{persona.style}与{persona.tone}",
        content_angle=_default_content_angle(plan, primary),
        title_type=at,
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
    body_max_len: int = 300,
) -> GeneratedCopy:
    primary = _point(points, plan.primary_point_index)
    secondary = _point(points, plan.secondary_point_index)
    primary_name = _point_name(primary)
    secondary_name = _point_name(secondary)
    data = parse_llm_json(raw_content)

    raw_title = str(data.get("title", ""))
    raw_body = str(data.get("body", ""))
    title = _limit(sanitize_output_text(raw_title, row, persona), 26)
    body = _limit(sanitize_output_text(raw_body, row, persona), body_max_len)
    if not title or not body:
        raise ValueError("模型 JSON 缺少 title 或 body。")

    used_primary, used_secondary = _normalize_used_points(data, primary_name, secondary_name)
    persona_usage = _limit(
        sanitize_output_text(str(data.get("persona_usage") or data.get("style_reason", "")), row, persona),
        50,
    )
    content_angle = _limit(
        sanitize_output_text(str(data.get("content_angle", "")), row, persona),
        30,
    ) or _default_content_angle(plan, primary)
    parsed_type = str(data.get("title_type", "")).strip() or _default_title_type(plan)
    title_type = canonical_title_type if canonical_title_type else parsed_type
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
        style_reason=persona_usage,
        content_angle=content_angle,
        title_type=title_type,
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
) -> str:
    primary = _point(points, plan.primary_point_index)
    secondary = _point(points, plan.secondary_point_index)
    type_examples = examples_for_title_type(assignment.title_type)
    payload = {
        "任务": "定向重写：与其它稿过于接近或质量不达标，在保留商品事实前提下整体换表达。",
        "触发原因": trigger_reason,
        "原稿禁止照搬": {"原标题": old_title, "原正文": old_body},
        "新标题类型": assignment.title_type,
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
        "禁写规则": FORBIDDEN_TERMS,
    }
    return (
        "你是小红书服饰种草编辑，正在进行「定向重写」。请严格使用下方 JSON 中的【新】变量组合，"
        "不得回到原标题/原正文的句子结构与顺序。\n\n"
        "硬规则：\n"
        f"1. 本次标题类型必须为：{assignment.title_type}（JSON 字段 title_type 必须与之完全一致）。\n"
        "2. 标题长度 14～26 字；正文长度 120～180 字（信息密度优先，避免空洞堆砌）。\n"
        "3. 只写结构化卖点里已有的信息，禁止虚构材质、功能、奖项或效果承诺。\n"
        "4. 标题与正文禁止出现：款号、SKU、DA 工号、导购姓名、门店编号、价格、库存、联系方式。\n"
        "5. 禁止劣质标题与电商腔：试穿后发现综合卖点、必入爆款、闭眼冲、神仙单品、高级舒适百搭时尚单品等。\n"
        "6. 正文须含：至少 1 个生活场景、1 个上身感受、1 条搭配建议；语气贴合「新语气变量」。\n"
        "7. 不得复用原稿标题句式；正文不得大段复用原稿连续短语（请换切入顺序与具体措辞）。\n\n"
        "只输出合法 JSON，格式：\n"
        "{"
        '"title":"",'
        '"body":"",'
        '"content_angle":"",'
        f'"title_type":"{assignment.title_type}",'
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
) -> GeneratedCopy:
    prompt = build_rewrite_llm_prompt(
        row,
        persona,
        points,
        plan,
        old_title=old_title,
        old_body=old_body,
        trigger_reason=trigger_reason,
        assignment=assignment,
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
                        body_max_len=180,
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
            body_max_len=180,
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
    title_diversity_hint: str = "",
    batch_row_index: int = 0,
    title_type_repeat_index: int = 1,
) -> GeneratedCopy:
    assigned = assigned_title_type or _default_title_type(plan)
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
        title_diversity_hint=slot_hint,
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
            title_diversity_hint=title_diversity_hint,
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
    title_diversity_hint: str = "",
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
            title_diversity_hint=title_diversity_hint,
            batch_row_index=batch_row_index,
            title_type_repeat_index=title_type_repeat_index,
        )

    return generate_copy_template(
        row,
        persona,
        points,
        plan,
        assigned_title_type=assigned_title_type,
        title_diversity_hint=title_diversity_hint,
        batch_row_index=batch_row_index,
        title_type_repeat_index=title_type_repeat_index,
    )
