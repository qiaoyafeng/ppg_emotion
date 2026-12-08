"""特征提取与重采样一致性测试。"""

from __future__ import annotations

import numpy as np

from ppg_emotion.constants import FEATURE_ORDER_37
from ppg_emotion.features import extract_window_features
from ppg_emotion.sampling import resample_to
from ppg_emotion.synth import synthetic_ppg


def test_feature_vector_shape_and_quality():
    signal = synthetic_ppg(fs=100, duration_sec=60, heart_rate_bpm=72)
    features = extract_window_features(signal, 100, FEATURE_ORDER_37)
    assert features.values.shape == (37,)
    assert features.valid is True
    assert features.quality_reason is None
    assert abs(features.bpm - 72.0) <= 3.0
    assert features.n_peaks >= 50
    assert np.all(np.isfinite(features.values))
    assert set(features.raw) == set(FEATURE_ORDER_37)


def test_bpm_invariant_across_sampling_rates():
    """同一段波形在 64 Hz 与 100 Hz 采样、重采样到 100 Hz 后 BPM 应一致。"""
    at_100 = synthetic_ppg(fs=100, duration_sec=60, heart_rate_bpm=72)
    at_64 = synthetic_ppg(fs=64, duration_sec=60, heart_rate_bpm=72)
    upsampled, ratio = resample_to(at_64, 64, 100)
    assert ratio == "25/16"

    f100 = extract_window_features(at_100, 100, FEATURE_ORDER_37)
    f64 = extract_window_features(upsampled, 100, FEATURE_ORDER_37)
    assert f100.valid and f64.valid
    assert abs(f100.bpm - f64.bpm) <= 2.0


def test_zero_padding_of_non_finite_values():
    signal = synthetic_ppg(fs=100, duration_sec=60)
    signal[10] = np.nan
    signal[20] = np.inf
    features = extract_window_features(signal, 100, FEATURE_ORDER_37)
    assert np.all(np.isfinite(features.values))


def test_neurokit_failure_degrades_to_invalid_window():
    """NeuroKit2 运行时异常（如平坦/常数信号触发 DFA 报错）应降级为 invalid 窗口，而非抛错中断整个任务。"""
    signal = np.ones(6000)  # 常数信号：ppg_analyze 的 HRV/DFA 分析必然失败
    features = extract_window_features(signal, 100, FEATURE_ORDER_37)
    assert features.valid is False
    assert features.quality_reason and "NeuroKit2" in features.quality_reason
    assert features.values.shape == (37,)
    assert np.all(np.isfinite(features.values))
    assert features.bpm == 0.0
    assert features.n_peaks == 0
