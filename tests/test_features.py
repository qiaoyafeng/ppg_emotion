"""特征提取与重采样一致性测试。"""

from __future__ import annotations

import numpy as np

from ppg_emotion.constants import FEATURE_ORDER_37
from ppg_emotion.features import extract_window_features, required_peaks_for_duration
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


def test_required_peaks_scales_with_window_duration():
    assert required_peaks_for_duration(60.0) == 20
    assert required_peaks_for_duration(30.0) == 10
    assert required_peaks_for_duration(20.0) == 7
    assert required_peaks_for_duration(15.0) == 5
    assert required_peaks_for_duration(1.0) == 1


def test_short_window_with_few_peaks_is_valid():
    """30s 窗口在 36 BPM 下约 18 个峰（<20 固定阈值），按窗口时长折算（10 峰）后应通过。"""
    signal = synthetic_ppg(fs=100, duration_sec=30, heart_rate_bpm=36)
    features = extract_window_features(signal, 100, FEATURE_ORDER_37)
    assert features.valid is True
    assert features.quality_reason is None
    assert 10 <= features.n_peaks < 20
    assert abs(features.bpm - 36.0) <= 4.0


def _pulse_train(
    fs: float, duration_sec: float, heart_rate_bpm: float, *, width: float = 0.1, fund: float = 0.0
) -> np.ndarray:
    """尖峰脉搏波；极低心率（<30 BPM）需叠加基频分量，避免 NeuroKit2 0.5 Hz 高通把主频滤掉。"""
    n = int(round(fs * duration_sec))
    t = np.arange(n) / fs
    period = 60.0 / heart_rate_bpm
    signal = np.full(n, 0.6, dtype=np.float64)
    if fund:
        signal += fund * np.sin(2.0 * np.pi * t / period)
    center = 0.35 * period
    while center < duration_sec:
        signal += 0.30 * np.exp(-0.5 * ((t - center) / width) ** 2)
        center += period
    return signal


def test_low_heart_rate_between_25_and_30_bpm_is_valid():
    """心率 27 BPM 落在新的 25-220 BPM 范围内，应视作有效窗口。"""
    signal = _pulse_train(100.0, 50.0, 27.0, width=0.12, fund=0.3)
    features = extract_window_features(signal, 100, FEATURE_ORDER_37)
    assert features.valid is True
    assert features.quality_reason is None
    assert 25.0 <= features.bpm <= 30.0


def test_too_few_peaks_for_60s_window_is_invalid():
    """60s 窗口下 18 个峰低于折算门槛（20 峰），仍应判定为无效。"""
    signal = _pulse_train(100.0, 60.0, 18.0, width=0.06)
    features = extract_window_features(signal, 100, FEATURE_ORDER_37)
    assert features.valid is False
    assert features.quality_reason and "峰过少" in features.quality_reason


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
