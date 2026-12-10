"""采样率解析、自动匹配与重采样测试。"""

from __future__ import annotations

import numpy as np
import pytest

from ppg_emotion.errors import AppError, ErrorCode
from ppg_emotion.sampling import (
    infer_fs_from_timestamps,
    resolve_fs,
    resample_to,
)
from ppg_emotion.synth import synthetic_ppg


def test_explicit_fs(settings):
    decision = resolve_fs(125, {}, None, np.zeros(10), settings)
    assert decision.fs_input == 125
    assert decision.fs_source == "user"
    assert decision.fs_confidence == 1.0


def test_fs_from_timestamps(settings):
    fs = 125.0
    ts = np.arange(0, 3000) / fs
    decision = resolve_fs(None, {}, ts, np.zeros(3000), settings)
    assert decision.fs_source == "timestamps"
    assert decision.fs_input == pytest.approx(fs, rel=1e-6)
    assert decision.fs_confidence > 0.9


def test_fs_from_metadata(settings):
    decision = resolve_fs(None, {"sampling_rate": 64}, None, np.zeros(10), settings)
    assert decision.fs_source == "metadata"
    assert decision.fs_input == 64


def test_explicit_fs_overrides_metadata(settings):
    decision = resolve_fs(100, {"fs": 50}, None, np.zeros(10), settings)
    assert decision.fs_source == "user"
    assert decision.fs_input == 100


def test_invalid_fs_rejected(settings):
    with pytest.raises(AppError) as excinfo:
        resolve_fs(10, {}, None, np.zeros(10), settings)
    assert excinfo.value.code == ErrorCode.BAD_FS


def test_auto_detects_2x_mismatch(settings):
    """50 Hz 的信号按 100 Hz 解释会让心率减半，自动匹配应选回 50 Hz。"""
    signal = synthetic_ppg(fs=50, duration_sec=120, heart_rate_bpm=72)
    decision = resolve_fs(None, {}, None, signal, settings)
    assert decision.fs_source == "auto"
    assert decision.fs_input == 50
    assert decision.candidates
    assert decision.candidates[0]["valid"] is True


def test_auto_falls_back_when_no_candidate(settings):
    # 极短信号无法做候选打分
    decision = resolve_fs(None, {}, None, np.random.default_rng(0).normal(size=100), settings)
    assert decision.fs_source == "default"
    assert decision.fs_input == settings.default_fs


def test_resample_ratio_and_length():
    signal = synthetic_ppg(fs=64, duration_sec=10)
    out, ratio = resample_to(signal, 64, 100)
    assert ratio == "25/16"
    assert out.size == pytest.approx(signal.size * 25 / 16, abs=2)


def test_resample_identity():
    signal = np.arange(100.0)
    out, ratio = resample_to(signal, 100, 100)
    assert ratio is None
    assert np.array_equal(out, signal)


def test_resample_upsample_keeps_range_with_dc_offset():
    """带大直流偏置的低采样率信号上采样后不应超出原始取值范围。

    真实 ADC 数据（如 25 Hz 的原始红外读数）直流偏置可达数万，
    resample_poly 默认零填充会在两端制造巨大阶跃，振铃幅值远超脉搏波，
    导致下游 NeuroKit2 峰检失败。
    """
    rng = np.random.default_rng(0)
    t = np.arange(1250) / 25.0
    signal = (
        94000.0
        + 400.0 * np.sin(2 * np.pi * 1.0 * t)
        + 1500.0 * np.sin(2 * np.pi * 0.02 * t)
        + rng.normal(0.0, 5.0, t.size)
    )
    out, ratio = resample_to(signal, 25, 100)
    assert ratio == "4/1"
    span = float(np.ptp(signal))
    assert float(out.min()) >= float(signal.min()) - 0.05 * span
    assert float(out.max()) <= float(signal.max()) + 0.05 * span


def test_infer_fs_rejects_non_monotonic(settings):
    ts = np.array([0.0, 0.1, 0.05, 0.3])
    assert infer_fs_from_timestamps(ts, settings) is None
