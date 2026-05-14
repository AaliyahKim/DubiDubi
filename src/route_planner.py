from __future__ import annotations

import hashlib
from dataclasses import dataclass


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
