from __future__ import annotations

import json
import re
from collections import OrderedDict


BRACKET_PATTERN = re.compile(r"[\[【]\s*([^\]】]+?)\s*[\]】]")

TYPE_RULES = [
    ("材质卖点", ["棉", "匹马", "羊毛", "羊绒", "真丝", "桑蚕丝", "亚麻", "面料", "材质", "纤维", "皮", "羽绒"]),
    ("版型卖点", ["版型", "廓形", "宽松", "修身", "显瘦", "高腰", "直筒", "A字", "包容", "垂坠"]),
    ("设计卖点", ["领", "袖", "腰", "撞色", "拼接", "印花", "绣", "口袋", "纽扣", "门襟", "褶", "设计"]),
    ("功能卖点", ["防晒", "保暖", "凉感", "透气", "抗皱", "弹力", "机洗", "易打理", "速干"]),
    ("场景卖点", ["通勤", "上班", "约会", "旅行", "聚会", "出差", "日常", "场景"]),
]

VALUE_RULES = [
    ("柔软", "柔软亲肤"),
    ("顺滑", "触感顺滑"),
    ("悬垂", "垂感高级"),
    ("垂坠", "垂感高级"),
    ("质感", "提升质感"),
    ("精致", "提升精致感"),
    ("正式", "适合通勤正式场景"),
    ("干练", "显得利落干练"),
    ("宽松", "包容身材"),
    ("包容", "不挑身形"),
    ("显瘦", "优化身形比例"),
    ("高腰", "拉长比例"),
    ("透气", "穿着不闷"),
    ("抗皱", "好打理"),
    ("弹力", "活动更自在"),
    ("保暖", "应对早晚温差"),
    ("防晒", "适合户外通勤"),
    ("通勤", "适合上班日常"),
    ("约会", "适合轻社交场景"),
    ("旅行", "适合出行拍照"),
]


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: OrderedDict[str, str] = OrderedDict()
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = _norm_key(cleaned)
        if key and key not in seen:
            seen[key] = cleaned
    return list(seen.values())


def clean_text(text: object) -> str:
    raw = "" if text is None else str(text)
    raw = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ")
    raw = re.sub(r"[ \t]+", " ", raw)

    cleaned_lines: list[str] = []
    for line in raw.split("\n"):
        line = line.strip(" \t-—:：")
        if not line:
            continue
        if re.fullmatch(r"\d+", line):
            continue
        cleaned_lines.append(line)

    unique_lines = _dedupe_preserve_order(cleaned_lines)
    text_joined = "；".join(unique_lines)
    sentences = re.split(r"[。.!！?？；;]+", text_joined)
    return "；".join(_dedupe_preserve_order(sentences))


def classify_selling_point(name: str, description: str) -> str:
    haystack = f"{name} {description}"
    for point_type, keywords in TYPE_RULES:
        if any(keyword.lower() in haystack.lower() for keyword in keywords):
            return point_type
    return "综合卖点"


def extract_user_value(name: str, description: str) -> str:
    haystack = f"{name} {description}"
    values: list[str] = []
    for keyword, value in VALUE_RULES:
        if keyword in haystack:
            values.append(value)

    unique_values = _dedupe_preserve_order(values)
    if unique_values:
        return "、".join(unique_values[:4])

    first_sentence = re.split(r"[。.!！?？；;]+", description.strip())[0].strip()
    if first_sentence:
        return first_sentence[:28]
    return "突出商品差异点"


def parse_selling_points(text: object) -> list[dict[str, str]]:
    raw = "" if text is None else str(text).strip()
    if not raw:
        return []

    matches = list(BRACKET_PATTERN.finditer(raw))
    points: list[dict[str, str]] = []

    if matches:
        for index, match in enumerate(matches):
            next_start = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
            name = clean_text(match.group(1))
            description = clean_text(raw[match.end() : next_start])
            if not name and not description:
                continue
            points.append(_build_point(name or "综合卖点", description))
    else:
        description = clean_text(raw)
        chunks = _dedupe_preserve_order(re.split(r"[；;|\n]+", description))
        if len(chunks) > 1:
            for chunk in chunks:
                points.append(_build_point("综合卖点", chunk))
        elif description:
            points.append(_build_point("综合卖点", description))

    deduped: OrderedDict[str, dict[str, str]] = OrderedDict()
    for point in points:
        key = _norm_key(f"{point['卖点名称']}|{point['卖点描述']}")
        if key not in deduped:
            deduped[key] = point
    return list(deduped.values())


def _build_point(name: str, description: str) -> dict[str, str]:
    point_type = classify_selling_point(name, description)
    user_value = extract_user_value(name, description)
    return {
        "卖点名称": name,
        "卖点类型": point_type,
        "用户价值": user_value,
        "卖点描述": description,
    }


def selling_points_to_json(points: list[dict[str, str]]) -> str:
    return json.dumps(points, ensure_ascii=False)


def summarize_selling_points(points: list[dict[str, str]]) -> str:
    if not points:
        return "未识别到有效卖点"
    return " / ".join(f"{p['卖点名称']}({p['卖点类型']})" for p in points)
