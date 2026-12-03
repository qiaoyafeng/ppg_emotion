"""四象限与情绪映射测试（锁定上游标签顺序 0=HANV）。"""

from __future__ import annotations

from ppg_emotion.constants import (
    CODE_TO_INDEX,
    FOUR_CLASS_PROMPTS,
    QUADRANTS,
    quadrant_from_binary,
)
from ppg_emotion.mapping import binary_quadrant, mapped_emotion, quadrant_payload
from ppg_emotion.models.prompts import labels_for


def test_label_order_is_hanv_first():
    assert [QUADRANTS[i]["code"] for i in range(4)] == ["HANV", "HAPV", "LANV", "LAPV"]
    assert CODE_TO_INDEX == {"HANV": 0, "HAPV": 1, "LANV": 2, "LAPV": 3}


def test_quadrant_valence_arousal_pairs():
    expectations = {
        0: ("negative", "high"),
        1: ("positive", "high"),
        2: ("negative", "low"),
        3: ("positive", "low"),
    }
    for index, (valence, arousal) in expectations.items():
        item = QUADRANTS[index]
        assert (item["valence"], item["arousal"]) == (valence, arousal)


def test_quadrant_from_binary_roundtrip():
    for index, item in QUADRANTS.items():
        derived = quadrant_from_binary(item["valence"] == "positive", item["arousal"] == "high")
        assert derived == index


def test_prompts_align_with_labels():
    assert FOUR_CLASS_PROMPTS[0].startswith("High Arousal and Low Valence")
    assert FOUR_CLASS_PROMPTS[1].startswith("High Arousal and High Valence")
    assert FOUR_CLASS_PROMPTS[2].startswith("Low Arousal and Low Valence")
    assert FOUR_CLASS_PROMPTS[3].startswith("Low Arousal and High Valence")
    assert labels_for("four_class") == ["HANV", "HAPV", "LANV", "LAPV"]
    assert labels_for("valence") == ["high", "low"]


def test_mapped_emotion_contains_keywords():
    payload = mapped_emotion(1)
    assert "开心" in payload["primary_zh"]
    assert payload["keywords_zh"]
    assert payload["primary_en"]
    assert payload["description_zh"]
    # 对外输出只保留最终结论，不携带参考文本与注释
    assert "upstream_description_en" not in payload
    assert "note" not in payload


def test_quadrant_payload_shape():
    payload = quadrant_payload(2)
    assert payload["code"] == "LANV"
    assert payload["label_zh"] == "负效价 · 低唤醒"
    assert payload["index"] == 2


def test_binary_quadrant_mapping():
    assert binary_quadrant(valence_high=False, arousal_high=True)["code"] == "HANV"
    assert binary_quadrant(valence_high=True, arousal_high=True)["code"] == "HAPV"
    assert binary_quadrant(valence_high=False, arousal_high=False)["code"] == "LANV"
    assert binary_quadrant(valence_high=True, arousal_high=False)["code"] == "LAPV"
