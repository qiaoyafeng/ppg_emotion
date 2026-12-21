"""推理编排测试（合成信号、真实 torch 前向）。"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from ppg_emotion.constants import CODE_TO_INDEX, QUADRANTS
from ppg_emotion.errors import AppError, ErrorCode
from ppg_emotion.inference import AnalyzeParams
from ppg_emotion.io import LoadedSignal
from ppg_emotion.synth import synthetic_ppg
from ppg_emotion.errors import TaskCanceled


def _loaded(signal, fs=100.0, timestamps=None, metadata=None) -> LoadedSignal:
    return LoadedSignal(
        samples=np.asarray(signal, dtype=np.float64),
        timestamps=timestamps,
        metadata=metadata or {},
        channel="PPG",
        filename="synthetic.csv",
        source_format="text",
    )


def test_analyze_synthetic_multi_window(analyzer):
    signal = synthetic_ppg(fs=100, duration_sec=90)
    result = analyzer.analyze(_loaded(signal), AnalyzeParams(fs=100))

    quadrant = result["quadrant"]
    assert quadrant["code"] in CODE_TO_INDEX
    assert quadrant["index"] == CODE_TO_INDEX[quadrant["code"]]
    assert result["emotion"]["primary_zh"]
    assert result["emotion"]["keywords_zh"]

    valence = result["valence"]
    arousal = result["arousal"]
    assert valence["prob_high"] + valence["prob_low"] == pytest.approx(1.0, abs=1e-4)
    assert arousal["prob_high"] + arousal["prob_low"] == pytest.approx(1.0, abs=1e-4)
    assert valence["label_zh"] in {"正效价", "负效价"}
    assert arousal["label_zh"] in {"高唤醒", "低唤醒"}

    assert 0 < result["confidence"] <= 1
    assert isinstance(result["agreement"], bool)

    # 只输出最终结论：不暴露模型信息与详细过程数据
    for forbidden in ("models", "windows", "input", "quality", "meta", "derived", "mapped_emotion"):
        assert forbidden not in result


def test_analyze_with_timestamp_inferred_fs(analyzer):
    fs = 125.0
    signal = synthetic_ppg(fs=fs, duration_sec=90)
    timestamps = np.arange(signal.size) / fs
    result = analyzer.analyze(_loaded(signal, fs=fs, timestamps=timestamps), AnalyzeParams(fs=None))
    assert result["quadrant"]["code"] in CODE_TO_INDEX
    assert result["emotion"]["primary_zh"]


def test_analyze_auto_fs(analyzer):
    signal = synthetic_ppg(fs=100, duration_sec=120)
    result = analyzer.analyze(_loaded(signal), AnalyzeParams(fs=None))
    assert result["quadrant"]["code"] in CODE_TO_INDEX
    assert result["emotion"]["primary_zh"]


def test_analyze_too_short_raises(analyzer):
    signal = synthetic_ppg(fs=100, duration_sec=10)
    with pytest.raises(AppError) as excinfo:
        analyzer.analyze(_loaded(signal), AnalyzeParams(fs=100))
    assert excinfo.value.code == ErrorCode.TOO_SHORT


def test_analyze_single_window_falls_back_to_fixed(analyzer):
    """单个有效窗口（30s 数据）不再降级为 none，而是改用 fixed 缩放后正常推理。"""
    signal = synthetic_ppg(fs=100, duration_sec=30)
    result = analyzer.analyze(_loaded(signal), AnalyzeParams(fs=100))
    assert result["quadrant"]["code"] in CODE_TO_INDEX
    assert result["emotion"]["primary_zh"]


def test_analyze_bad_window_skipped(analyzer):
    """坏窗口（NeuroKit 提取失败）应被跳过，其余有效窗口仍可推理出结果。"""
    bad = np.ones(60 * 100)  # 60s 常数坏窗口
    good = synthetic_ppg(fs=100, duration_sec=30, heart_rate_bpm=72)
    signal = np.concatenate([bad, good])  # 90s：窗口 0-60 坏、30-90 混合、60-90 好
    result = analyzer.analyze(_loaded(signal), AnalyzeParams(fs=100))
    assert result["quadrant"]["code"] in CODE_TO_INDEX
    assert result["emotion"]["primary_zh"]


def test_analyze_all_windows_invalid_reports_reasons(analyzer):
    """全部窗口无效时报 NO_VALID_WINDOWS，并附带窗口级质量原因摘要。"""
    signal = np.ones(60 * 100)
    with pytest.raises(AppError) as excinfo:
        analyzer.analyze(_loaded(signal), AnalyzeParams(fs=100))
    assert excinfo.value.code == ErrorCode.NO_VALID_WINDOWS
    assert "quality_reasons" in excinfo.value.details


def test_analyze_cancel_event(analyzer):
    signal = synthetic_ppg(fs=100, duration_sec=90)
    event = threading.Event()
    event.set()
    with pytest.raises(TaskCanceled):
        analyzer.analyze(_loaded(signal), AnalyzeParams(fs=100), cancel_event=event)


def test_quadrant_payload_matches_reference_table():
    for index, item in QUADRANTS.items():
        assert item["code"] in CODE_TO_INDEX
        assert CODE_TO_INDEX[item["code"]] == index
