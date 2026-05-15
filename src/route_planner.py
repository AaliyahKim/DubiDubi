from __future__ import annotations

"""卖点路线、场景/结构/语气变量与（重写时的）路线再分配。

不负责拼接 LLM 全文；小红书笔记风格与禁写规则见 `PROMPT_STRATEGY.md` 与 `src/prompt_rules.py`。
"""

import hashlib
from dataclasses import dataclass, replace

from src.title_diversity import TITLE_TYPES_ALL


ROUTES = [
    {
        "id": "A",
        "name": "主卖点直给",
        "opening": "直接讲清楚最值得买的点",
    },
    {
        "id": "B",
        "name": "场景痛点切入",
        "opening": "从穿着场景或用户痛点开场",
    },
    {
        "id": "C",
        "name": "人设试穿体验",
        "opening": "用导购固定人设给出试穿感受",
    },
    {
        "id": "D",
        "name": "搭配解决方案",
        "opening": "先给搭配建议，再解释卖点",
    },
    {
        "id": "E",
        "name": "细节放大",
        "opening": "聚焦设计、材质或版型细节",
    },
]

SCENE_VARIABLES = [
    "通勤上班",
    "周末逛街",
    "约会聚会",
    "旅行出片",
    "早晚温差",
    "办公室空调房",
    "城市轻户外",
    "日常见客户",
]

STRUCTURE_VARIABLES = [
    "痛点开场-卖点拆解-搭配建议-轻CTA",
    "试穿感受-细节说明-适合人群-轻CTA",
    "场景描述-主卖点-辅助卖点-穿搭建议",
    "一句判断-理由三段-克制收尾",
    "搭配方案-卖点解释-风格落点-轻CTA",
]

TONE_VARIABLES = [
    "素人真实",
    "克制种草",
    "专业导购",
    "闺蜜建议",
    "轻熟审美",
    "简洁利落",
]

MODEL_COMBOS = [
    {
        "id": "C1",
        "name": "template-v1 + GPT-4.1-mini预留 + Qwen预留",
        "reason": "轻量生成、稳定兜底、中文改写",
    },
    {
        "id": "C2",
        "name": "template-v1 + Claude预留 + DeepSeek预留",
        "reason": "结构改写、语义改写、成本控制",
    },
    {
        "id": "C3",
        "name": "template-v1 + Doubao预留 + Gemini预留",
        "reason": "口语化、场景化、多候选生成",
    },
]


@dataclass(frozen=True)
class RoutePlan:
    route_id: str
    route_name: str
    route_opening: str
    variable_combo_id: str
    scene: str
    structure: str
    tone: str
    model_combo_id: str
    model_combo: str
    model_reason: str
    primary_point_index: int
    secondary_point_index: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "卖点路线ID": self.route_id,
            "卖点路线": self.route_name,
            "路线说明": self.route_opening,
            "变量组合ID": self.variable_combo_id,
            "场景变量": self.scene,
            "文案结构变量": self.structure,
            "语气变量": self.tone,
            "模型组合ID": self.model_combo_id,
            "模型组合": self.model_combo,
            "模型组合说明": self.model_reason,
            "主卖点序号": self.primary_point_index + 1,
            "辅卖点序号": self.secondary_point_index + 1,
        }


def stable_hash(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def _pick(items: list, base: int, offset: int = 0):
    return items[(base + offset) % len(items)]


def plan_route(sku: object, row_number: int, selling_point_count: int) -> RoutePlan:
    sku_text = str(sku).strip() or "UNKNOWN_SKU"
    sku_base = stable_hash(sku_text)
    base = stable_hash(f"{sku_text}|row:{row_number}")

    route = ROUTES[(sku_base + row_number - 1) % len(ROUTES)]
    model = MODEL_COMBOS[(sku_base + row_number - 1) % len(MODEL_COMBOS)]
    point_count = max(selling_point_count, 1)
    primary_index = base % point_count
    if point_count == 1:
        secondary_index = primary_index
    else:
        secondary_step = 1 + ((base // 7) % (point_count - 1))
        secondary_index = (primary_index + secondary_step) % point_count

    return RoutePlan(
        route_id=str(route["id"]),
        route_name=str(route["name"]),
        route_opening=str(route["opening"]),
        variable_combo_id=f"B{base % 30 + 1:02d}",
        scene=str(SCENE_VARIABLES[(sku_base + row_number * 2) % len(SCENE_VARIABLES)]),
        structure=str(STRUCTURE_VARIABLES[(sku_base + row_number * 3) % len(STRUCTURE_VARIABLES)]),
        tone=str(TONE_VARIABLES[(sku_base + row_number * 5) % len(TONE_VARIABLES)]),
        model_combo_id=str(model["id"]),
        model_combo=str(model["name"]),
        model_reason=str(model["reason"]),
        primary_point_index=primary_index,
        secondary_point_index=secondary_index,
    )


@dataclass(frozen=True)
class RewriteRouteAssignment:
    """定向重写时的新变量组合（不含款号/SKU/工号/姓名等业务敏感键）。"""

    title_type: str
    primary_point_index: int
    secondary_point_index: int
    scene: str
    structure: str
    tone: str
    route_id: str
    route_name: str
    route_opening: str
    rewrite_reason: str
    title_expression_hint: str


def _route_index_by_id(route_id: str) -> int:
    rid = str(route_id).strip()
    for i, r in enumerate(ROUTES):
        if str(r["id"]) == rid:
            return i
    return 0


def _index_in_list(item: str, items: list[str]) -> int | None:
    if item in items:
        return items.index(item)
    return None


def reassign_route_for_rewrite(
    plan: RoutePlan,
    duplicate_reason_tags: list[str],
    current_title_type: str,
    primary_point: dict[str, str],
    secondary_point: dict[str, str],
    selling_points: list[dict[str, str]],
    *,
    row_salt: str = "",
) -> RewriteRouteAssignment:
    """
    根据重复/质量问题调整标题类型、卖点索引、场景/结构/语气与路线，避免与原 route 完全一致。
    不得把款号、SKU、DA 工号、导购姓名作为文案变量（本函数仅返回结构与索引）。
    """
    tags = {t.strip() for t in duplicate_reason_tags if str(t).strip()}
    n = max(len(selling_points), 1)
    pi = int(plan.primary_point_index) % n
    si = int(plan.secondary_point_index) % n
    h = stable_hash(
        f"{row_salt}|{plan.route_id}|{plan.scene}|{primary_point.get('卖点名称', '')}|"
        f"{secondary_point.get('卖点名称', '')}|" + "|".join(sorted(tags))
    )

    names = TITLE_TYPES_ALL
    tt = current_title_type.strip() if current_title_type.strip() in names else names[0]
    ti = names.index(tt)

    title_hint = ""
    offset_tt = 0
    if "标题完全重复" in tags:
        offset_tt += 1
    if "标题句式相似" in tags:
        offset_tt += 2
        title_hint = (
            "必须换标题开场方式，避免与原稿首六字相同；可用感受、场景、材质或搭配角度切入，不要换汤不换药。"
        )
    if "语义相似" in tags and offset_tt == 0:
        offset_tt += 1

    new_tt = names[(ti + offset_tt + (h % 3)) % len(names)]
    if new_tt == tt and tags:
        new_tt = names[(ti + 1) % len(names)]

    scene_list = list(SCENE_VARIABLES)
    struct_list = list(STRUCTURE_VARIABLES)
    tone_list = list(TONE_VARIABLES)

    six = _index_in_list(plan.scene, scene_list)
    stix = _index_in_list(plan.structure, struct_list)
    tnix = _index_in_list(plan.tone, tone_list)
    six = six if six is not None else h % len(scene_list)
    stix = stix if stix is not None else (h // 3) % len(struct_list)
    tnix = tnix if tnix is not None else (h // 5) % len(tone_list)

    bump = 1 + (h % 2)
    if "n-gram字面重复" in tags:
        bump += 1 + (h % 2)
    if "语义相似" in tags:
        bump += 2
        if n > 1:
            pi = (pi + 1) % n
            si = (pi + 1) % n

    new_scene = scene_list[(six + bump) % len(scene_list)]
    new_struct = struct_list[(stix + bump) % len(struct_list)]
    new_tone = tone_list[(tnix + bump) % len(tone_list)]

    if "缺少场景" in tags:
        new_scene = scene_list[(six + bump + 2) % len(scene_list)]
    if "缺少搭配建议" in tags:
        new_struct = "搭配方案-卖点解释-风格落点-轻CTA"
    if "内容偏短" in tags:
        new_struct = struct_list[(stix + 2) % len(struct_list)]
        new_scene = scene_list[(six + 1) % len(scene_list)]
    if "正文超长" in tags:
        new_tone = tone_list[(tnix + 1) % len(tone_list)]
        new_struct = struct_list[(stix + 1) % len(struct_list)]
        title_hint = (title_hint + " 正文去空白须≤100字：删套话，保留场景、体感与搭配。").strip()

    if "卖点弱" in tags and n > 1:
        pi = (plan.primary_point_index + 1) % n
        si = (pi + 1) % n if n > 1 else pi

    if "内部字段泄露" in tags:
        new_tone = "素人真实"
        title_hint = (title_hint + " 严禁再次出现工号、姓名、门店编号、款号、SKU。").strip()

    if "人设植入生硬" in tags:
        new_tone = tone_list[(tnix + 3) % len(tone_list)]
        new_struct = struct_list[(stix + 3) % len(struct_list)]

    ri = _route_index_by_id(plan.route_id)
    if tags & {"n-gram字面重复", "语义相似", "人设植入生硬"}:
        ri = (ri + 1) % len(ROUTES)
    nr = ROUTES[ri]

    parts: list[str] = []
    if new_tt != tt:
        parts.append(f"标题类型改为「{new_tt}」")
    if new_scene != plan.scene:
        parts.append(f"场景改为「{new_scene}」")
    if new_struct != plan.structure:
        parts.append(f"结构改为「{new_struct}」")
    if new_tone != plan.tone:
        parts.append(f"语气改为「{new_tone}」")
    if pi != plan.primary_point_index % n or si != plan.secondary_point_index % n:
        parts.append("轮换主/辅卖点索引以拉开信息角度")
    if "卖点弱" in tags and n <= 1:
        parts.append("卖点条目有限：只做表达强化，不编造新卖点")
    if not parts:
        parts.append("微调场景与结构以降低批内雷同")
    rewrite_reason = "；".join(parts)

    return RewriteRouteAssignment(
        title_type=new_tt,
        primary_point_index=pi,
        secondary_point_index=si,
        scene=new_scene,
        structure=new_struct,
        tone=new_tone,
        route_id=str(nr["id"]),
        route_name=str(nr["name"]),
        route_opening=str(nr["opening"]),
        rewrite_reason=rewrite_reason,
        title_expression_hint=title_hint,
    )


def route_plan_with_rewrite(plan: RoutePlan, rw: RewriteRouteAssignment) -> RoutePlan:
    """将 RewriteRouteAssignment 应用到 RoutePlan（保留模型组合等元信息）。"""
    return replace(
        plan,
        route_id=rw.route_id,
        route_name=rw.route_name,
        route_opening=rw.route_opening,
        scene=rw.scene,
        structure=rw.structure,
        tone=rw.tone,
        primary_point_index=rw.primary_point_index,
        secondary_point_index=rw.secondary_point_index,
    )
