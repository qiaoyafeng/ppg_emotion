"""四象限 → 具体情绪的映射（只读展示层，不修改模型原始输出）。"""

from __future__ import annotations

from .constants import QUADRANTS, quadrant_from_binary


def quadrant_payload(index: int) -> dict:
    item = QUADRANTS[int(index)]
    return {
        "index": int(index),
        "code": item["code"],
        "name_en": item["name_en"],
        "label_zh": item["label_zh"],
        "valence": item["valence"],
        "arousal": item["arousal"],
    }


def binary_quadrant(valence_high: bool, arousal_high: bool) -> dict:
    index = quadrant_from_binary(valence_high, arousal_high)
    return quadrant_payload(index)


def mapped_emotion(index: int) -> dict:
    item = QUADRANTS[int(index)]
    return {
        "primary_zh": item["emotion_zh"],
        "primary_en": item["emotion_en"],
        "keywords_zh": list(item["keywords_zh"]),
        "description_zh": item["description_zh"],
    }
