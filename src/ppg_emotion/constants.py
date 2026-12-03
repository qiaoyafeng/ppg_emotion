"""常量：特征顺序、文本提示词、四象限情绪映射。

上游依据
--------
* 特征：``EEVR/Data_files/PPG_labels.csv`` 的列顺序（37 维，含 IBI 时 IBI 在最前），
  与 ``FEEL/Scripts/clsp_ppg.py`` 中 36 维列表一致（去掉 IBI）。
* 二分类提示词：``FEEL/Scripts/clsp_ppg.py`` 的 ``Arousal()`` / ``Valence()``，
  上游先用 NLTK 做 lemmatize / 去停用词 / 小写 / 去标点，清洗结果见 ``CLEANED_LABEL_PROMPTS``。
* 四分类提示词：``FEEL/Fine_tuning/finetuning_CLSP_four_class_MLP.py`` 中的 ``text_class``。
* 类别顺序：``FEEL/Scripts/MLP_four_class.py`` 的 ``create_unified_emotion_label``：
  0=HANV, 1=HAPV, 2=LANV, 3=LAPV。（注意 ``Tutorial/Data_Preparation.ipynb`` 使用了另一种
  顺序 0=LANV…，本项目不采用，见 README「标签顺序」一节。）
"""

from __future__ import annotations

APP_NAME = "ppg-emotion"
APP_VERSION = "0.1.0"

# --------------------------------------------------------------------------- #
# 特征
# --------------------------------------------------------------------------- #
#: 36 维特征（无 IBI），顺序与上游 ``clsp_ppg.py`` 的 ``fet`` 列表一致。
FEATURE_ORDER_36: list[str] = [
    "BPM",
    "PPG_Rate_Mean",
    "HRV_MedianNN",
    "HRV_Prc20NN",
    "HRV_MinNN",
    "HRV_HTI",
    "HRV_TINN",
    "HRV_LF",
    "HRV_VHF",
    "HRV_LFn",
    "HRV_HFn",
    "HRV_LnHF",
    "HRV_SD1SD2",
    "HRV_CVI",
    "HRV_PSS",
    "HRV_PAS",
    "HRV_PI",
    "HRV_C1d",
    "HRV_C1a",
    "HRV_DFA_alpha1",
    "HRV_MFDFA_alpha1_Width",
    "HRV_MFDFA_alpha1_Peak",
    "HRV_MFDFA_alpha1_Mean",
    "HRV_MFDFA_alpha1_Max",
    "HRV_MFDFA_alpha1_Delta",
    "HRV_MFDFA_alpha1_Asymmetry",
    "HRV_ApEn",
    "HRV_ShanEn",
    "HRV_FuzzyEn",
    "HRV_MSEn",
    "HRV_CMSEn",
    "HRV_RCMSEn",
    "HRV_CD",
    "HRV_HFD",
    "HRV_KFD",
    "HRV_LZC",
]

#: 37 维特征（含 IBI），与 ``finetuning_CLSP_four_class_*.py`` 的 ``feature_PPG`` 一致。
FEATURE_ORDER_37: list[str] = ["IBI"] + FEATURE_ORDER_36

FEATURE_ORDER_BY_DIM: dict[int, list[str]] = {
    36: FEATURE_ORDER_36,
    37: FEATURE_ORDER_37,
}

#: 派生特征：不在 NeuroKit2 分析结果里，由本包装层计算。
DERIVED_FEATURES = frozenset({"BPM", "IBI", "PPG_Rate_Mean"})

# --------------------------------------------------------------------------- #
# 文本提示词
# --------------------------------------------------------------------------- #
#: 四分类零样本提示词，索引必须与 ``QUADRANTS`` 的键一一对应。
FOUR_CLASS_PROMPTS: list[str] = [
    (
        "High Arousal and Low Valence: Strong physical reaction with intense "
        "negative emotions like anger, fear, frustration, anxiety, or panic."
    ),
    (
        "High Arousal and High Valence: Strong physical activation with energizing "
        "positive emotions like joy, enthusiasm, exhilaration, or amusement."
    ),
    (
        "Low Arousal and Low Valence: Low energy with subdued negative emotions like "
        "sadness, boredom, tiredness, disappointment, or hopelessness."
    ),
    (
        "Low Arousal and High Valence: Calm and relaxed with subtle positive emotions "
        "like contentment, peace, satisfaction, and mild happiness."
    ),
]

#: 二分类原始提示词（上游原文）。
RAW_LABEL_PROMPTS: dict[str, tuple[str, str]] = {
    "valence": (
        "Data of High and more valence_category",
        "Data of Low and less valence_category",
    ),
    "arousal": (
        "Data of High and more arousal_category",
        "Data of Low and less arousal_category",
    ),
}

#: 上游 NLTK 清洗后的结果；直接硬编码以避免下载 NLTK 语料。
CLEANED_LABEL_PROMPTS: dict[str, tuple[str, str]] = {
    "valence": ("data high more valencecategory", "data low less valencecategory"),
    "arousal": ("data high more arousalcategory", "data low less arousalcategory"),
}

#: 推理实际使用的二分类提示词（上游清洗后的形式）。
VALENCE_PROMPTS: tuple[str, str] = CLEANED_LABEL_PROMPTS["valence"]
AROUSAL_PROMPTS: tuple[str, str] = CLEANED_LABEL_PROMPTS["arousal"]

#: 用于 ``clean_label_text`` 的停用词表（只需覆盖提示词中出现的词）。
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "with",
        "is", "are", "was", "were", "be", "been", "has", "have", "had", "it",
        "this", "that", "at", "by", "as", "from",
    }
)


# --------------------------------------------------------------------------- #
# 四象限 ↔ 具体情绪
# --------------------------------------------------------------------------- #
#: 索引 = 四分类模型输出下标；``code`` 用于前端与 JSON。
QUADRANTS: dict[int, dict] = {
    0: {
        "code": "HANV",
        "name_en": "High Arousal / Negative Valence",
        "valence": "negative",
        "arousal": "high",
        "label_zh": "负效价 · 高唤醒",
        "emotion_zh": "紧张 / 焦虑 / 愤怒 / 恐惧",
        "emotion_en": "tension / anxiety / anger / fear",
        "keywords_zh": ["紧张", "焦虑", "愤怒", "恐惧", "挫败", "恐慌"],
        "description_zh": "交感神经激活明显、主观体验偏负性，常见于应激、紧张与敌意状态。",
    },
    1: {
        "code": "HAPV",
        "name_en": "High Arousal / Positive Valence",
        "valence": "positive",
        "arousal": "high",
        "label_zh": "正效价 · 高唤醒",
        "emotion_zh": "开心 / 兴奋 / 热情 / 愉悦",
        "emotion_en": "joy / excitement / enthusiasm / amusement",
        "keywords_zh": ["开心", "兴奋", "热情", "愉悦", "愉悦感"],
        "description_zh": "生理激活高且主观体验正向，常见于兴奋、愉悦与被唤起的状态。",
    },
    2: {
        "code": "LANV",
        "name_en": "Low Arousal / Negative Valence",
        "valence": "negative",
        "arousal": "low",
        "label_zh": "负效价 · 低唤醒",
        "emotion_zh": "悲伤 / 疲惫 / 无聊 / 失落",
        "emotion_en": "sadness / tiredness / boredom / disappointment",
        "keywords_zh": ["悲伤", "疲惫", "无聊", "失落", "沮丧"],
        "description_zh": "能量水平低且主观体验负向，常见于低落、倦怠与无力感。",
    },
    3: {
        "code": "LAPV",
        "name_en": "Low Arousal / Positive Valence",
        "valence": "positive",
        "arousal": "low",
        "label_zh": "正效价 · 低唤醒",
        "emotion_zh": "平静 / 放松 / 满足 / 舒适",
        "emotion_en": "calm / relaxed / contentment / comfort",
        "keywords_zh": ["平静", "放松", "满足", "舒适", "安宁"],
        "description_zh": "生理激活低且主观体验正向，常见于平静、放松与满足状态。",
    },
}

CODE_TO_INDEX: dict[str, int] = {q["code"]: idx for idx, q in QUADRANTS.items()}


def quadrant_from_binary(valence_high: bool, arousal_high: bool) -> int:
    """由二元 Valence / Arousal 推导四象限索引（仅用于交叉校验）。"""
    if arousal_high and not valence_high:
        return 0
    if arousal_high and valence_high:
        return 1
    if not arousal_high and not valence_high:
        return 2
    return 3


def index_to_quadrant(index: int) -> dict:
    try:
        return QUADRANTS[int(index)]
    except (KeyError, TypeError, ValueError) as exc:  # pragma: no cover - 防御性
        raise ValueError(f"invalid quadrant index: {index!r}") from exc
