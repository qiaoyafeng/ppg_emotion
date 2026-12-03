"""提示词与上游文本清洗逻辑。

上游对二分类标签串依次执行 lemmatize → 去停用词 → 小写 → 去标点。
这里用轻量实现复现同样的结果（不依赖 NLTK 语料下载），并用常量断言结果。
"""

from __future__ import annotations

import re
import string

from ..constants import (
    AROUSAL_PROMPTS,
    CLEANED_LABEL_PROMPTS,
    FOUR_CLASS_PROMPTS,
    RAW_LABEL_PROMPTS,
    STOPWORDS,
    VALENCE_PROMPTS,
)

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def clean_label_text(text: str) -> str:
    """复刻上游 ``lemmatize → stop_words → lowercase → punctuations``。

    注意：英文名词的 WordNet lemmatize 对这些短串不改变词形，所以这里省略词形还原。
    """
    words = _WORD_RE.findall(text)
    kept = [word for word in words if word.lower() not in STOPWORDS]
    lowered = " ".join(kept).lower()
    stripped = lowered.translate(_PUNCT_TABLE)
    return re.sub(r"\s+", " ", stripped).strip()


def valence_prompts() -> tuple[str, str]:
    return VALENCE_PROMPTS


def arousal_prompts() -> tuple[str, str]:
    return AROUSAL_PROMPTS


def four_class_prompts() -> list[str]:
    return list(FOUR_CLASS_PROMPTS)


def prompts_for(model_name: str) -> list[str]:
    if model_name == "four_class":
        return four_class_prompts()
    if model_name == "valence":
        return list(valence_prompts())
    if model_name == "arousal":
        return list(arousal_prompts())
    raise KeyError(f"unknown model name: {model_name}")


def labels_for(model_name: str) -> list[str]:
    if model_name == "four_class":
        return ["HANV", "HAPV", "LANV", "LAPV"]
    if model_name in {"valence", "arousal"}:
        return ["high", "low"]
    raise KeyError(f"unknown model name: {model_name}")


def verify_cleaned_constants() -> None:
    """启动自检：确保硬编码的清洗结果与 ``clean_label_text`` 一致。"""
    for name, (raw_high, raw_low) in RAW_LABEL_PROMPTS.items():
        expected_high, expected_low = CLEANED_LABEL_PROMPTS[name]
        assert clean_label_text(raw_high) == expected_high, (name, "high")
        assert clean_label_text(raw_low) == expected_low, (name, "low")
