"""特征：复刻 EEVR/FEEL 的 37 维 PPG 特征（NeuroKit2）。

上游代码只调用 ``nk.ppg_clean → nk.ppg_process → nk.ppg_analyze`` 然后按固定列名取数；
其中 ``BPM`` / ``IBI`` 在上游数据集中来自数据集自带字段，这里由本模块自行计算：
``BPM = mean(PPG_Rate)``，``IBI = 60000 / BPM``。
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from .constants import DERIVED_FEATURES, FEATURE_ORDER_37
from .errors import FeatureExtractionError

#: 单窗口有效性阈值：峰数下限按窗口时长折算（每 60 秒至少 20 个峰，
#: 30s 窗为 10、20s 窗为 7、15s 窗为 5），避免短窗口被固定阈值误杀；
#: 心率下限 25 BPM 与 30s 窗口下 NeuroKit2 DFA 所需的最少峰数（约 13 个）相匹配。
MIN_PEAKS_PER_MINUTE = 20.0
MIN_PEAKS = 20
BPM_MIN = 25.0
BPM_MAX = 220.0
#: 允许缺失的特征名数量上限（超过则视为 NeuroKit2 版本不兼容）
MAX_MISSING = 3


def required_peaks_for_duration(duration_sec: float) -> int:
    """按窗口时长折算最少峰数：每分钟 ``MIN_PEAKS_PER_MINUTE`` 个，向上取整，至少 1 个。"""
    return max(1, int(math.ceil(MIN_PEAKS_PER_MINUTE * float(duration_sec) / 60.0)))


@dataclass
class WindowFeatures:
    values: np.ndarray
    raw: dict[str, float]
    missing: list[str] = field(default_factory=list)
    bpm: float = 0.0
    n_peaks: int = 0
    valid: bool = True
    quality_reason: str | None = None


def extract_window_features(
    signal: np.ndarray, fs: float, feature_order: list[str] | None = None
) -> WindowFeatures:
    """提取一个窗口的特征向量。"""
    order = list(feature_order or FEATURE_ORDER_37)
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    if x.size < 3:
        raise FeatureExtractionError("窗口采样点太少，无法提取特征。", "")
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        import neurokit2 as nk
    except Exception as exc:  # pragma: no cover
        raise FeatureExtractionError(f"neurokit2 不可用: {exc}", "请安装 requirements.txt 中的依赖。") from exc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            cleaned = nk.ppg_clean(x, sampling_rate=fs)
            signals, info = nk.ppg_process(cleaned, sampling_rate=fs)
            peaks = np.asarray(info.get("PPG_Peaks", []), dtype=int)
            analysis = nk.ppg_analyze(signals, sampling_rate=fs)
        except Exception as exc:
            # NeuroKit2 对低质量波形（平坦/噪声/搏动过少）有多个脆弱点
            # （模板匹配 NaN、DFA scale 越界等），单个窗口失败不应中断整个任务，
            # 降级为 invalid 窗口，由上层质量门槛统一拦截。
            return WindowFeatures(
                values=np.zeros(len(order), dtype=np.float64),
                raw={},
                missing=[],
                bpm=0.0,
                n_peaks=0,
                valid=False,
                quality_reason=f"NeuroKit2 提取失败: {exc}",
            )

    row: dict[str, float] = {}
    if analysis is not None and len(analysis) > 0:
        for key, value in analysis.iloc[0].to_dict().items():
            try:
                row[str(key)] = float(value)
            except (TypeError, ValueError):
                row[str(key)] = math.nan

    bpm = _estimate_bpm(signals, peaks, fs)
    row["BPM"] = bpm
    row["IBI"] = 60000.0 / bpm if bpm > 0 else 0.0
    if not _is_finite(row.get("PPG_Rate_Mean")):
        row["PPG_Rate_Mean"] = bpm

    missing = [name for name in order if name not in row and name not in DERIVED_FEATURES]
    if len(missing) > MAX_MISSING:
        raise FeatureExtractionError(
            "NeuroKit2 特征名与期望不一致，缺少: " + ", ".join(missing[:10]),
            "请使用 requirements.txt 中锁定的 neurokit2==0.2.10。",
            details={"missing": missing},
        )

    values = np.zeros(len(order), dtype=np.float64)
    for idx, name in enumerate(order):
        value = row.get(name, 0.0)
        values[idx] = value if _is_finite(value) else 0.0

    valid = True
    reason: str | None = None
    duration_sec = x.size / float(fs)
    required_peaks = required_peaks_for_duration(duration_sec)
    if peaks.size < required_peaks:
        valid = False
        reason = f"PPG 峰过少（{peaks.size} < {required_peaks}，窗口 {duration_sec:.0f}s）"
    elif not (BPM_MIN <= bpm <= BPM_MAX):
        valid = False
        reason = f"心率超出合理范围（{bpm:.1f} BPM）"

    raw = {name: float(row.get(name, 0.0)) for name in order}
    return WindowFeatures(
        values=values,
        raw=raw,
        missing=missing,
        bpm=float(bpm),
        n_peaks=int(peaks.size),
        valid=valid,
        quality_reason=reason,
    )


def _estimate_bpm(signals, peaks: np.ndarray, fs: float) -> float:
    if "PPG_Rate" in signals:
        rate = np.asarray(signals["PPG_Rate"], dtype=np.float64)
        rate = rate[np.isfinite(rate)]
        if rate.size:
            value = float(np.median(rate))
            if value > 0:
                return value
    if peaks.size >= 2:
        intervals = np.diff(peaks) / fs
        intervals = intervals[intervals > 0]
        if intervals.size:
            return float(60.0 / np.median(intervals))
    return 0.0


def _is_finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
