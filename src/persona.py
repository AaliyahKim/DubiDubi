from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Persona:
    persona_id: str
    guide_id: str
    guide_name: str
    city: str
    height_weight: str
    size: str
    style: str
    tone: str
    avoid_tone: str
    content_angle: str

    def to_dict(self) -> dict[str, str]:
        return {
            "人设ID": self.persona_id,
            "导购姓名": self.guide_name,
            "DA工号": self.guide_id,
            "城市": self.city,
            "身高体重": self.height_weight,
            "尺码": self.size,
            "风格": self.style,
            "人设语气": self.tone,
            "避开语气": self.avoid_tone,
            "内容视角": self.content_angle,
        }


PERSONA_POOL = [
    {
        "height_weight": "158cm / 45kg",
        "size": "XS/S",
        "style": "小个子通勤、精致简约",
        "tone": "素人真实、克制种草",
        "avoid_tone": "夸张营销、强带货、网红腔",
        "content_angle": "小个子显比例与日常通勤",
    },
    {
        "height_weight": "162cm / 48kg",
        "size": "S",
        "style": "轻熟通勤、干练优雅",
        "tone": "专业导购、温和建议",
        "avoid_tone": "绝对化承诺、价格刺激、库存暗示",
        "content_angle": "上班到下班的多场景穿搭",
    },
    {
        "height_weight": "165cm / 52kg",
        "size": "M",
        "style": "松弛休闲、质感基础款",
        "tone": "朋友分享、真实试穿",
        "avoid_tone": "过度煽动、焦虑营销、浮夸形容",
        "content_angle": "舒适度与衣橱复穿率",
    },
    {
        "height_weight": "168cm / 55kg",
        "size": "M/L",
        "style": "高级简约、大女人风",
        "tone": "审美型表达、简洁有判断",
        "avoid_tone": "低价口吻、硬性催单、夸大身材效果",
        "content_angle": "轮廓、线条和整体气场",
    },
    {
        "height_weight": "160cm / 50kg",
        "size": "S/M",
        "style": "梨形友好、温柔通勤",
        "tone": "细节说明、亲切自然",
        "avoid_tone": "身材羞辱、夸大遮肉、功效承诺",
        "content_angle": "版型包容度与搭配安全感",
    },
    {
        "height_weight": "170cm / 58kg",
        "size": "L",
        "style": "利落中性、都市休闲",
        "tone": "直接清爽、有试穿依据",
        "avoid_tone": "网红腔、喊口号、绝对化评价",
        "content_angle": "利落线条和行动舒适度",
    },
]


def stable_hash(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def assign_persona(guide_id: object, guide_name: object = "", city: object = "") -> Persona:
    clean_id = str(guide_id).strip() or "UNKNOWN_DA"
    pool_index = stable_hash(clean_id) % len(PERSONA_POOL)
    profile = PERSONA_POOL[pool_index]

    return Persona(
        persona_id=f"P{pool_index + 1:02d}",
        guide_id=clean_id,
        guide_name=str(guide_name).strip(),
        city=str(city).strip(),
        height_weight=profile["height_weight"],
        size=profile["size"],
        style=profile["style"],
        tone=profile["tone"],
        avoid_tone=profile["avoid_tone"],
        content_angle=profile["content_angle"],
    )
