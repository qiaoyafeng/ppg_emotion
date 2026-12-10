"""采样率：显式指定、时间戳/元数据推断、启发式自动匹配、重采样到标准工作率。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Mapping

import numpy as np

from .config import Settings
from .errors import ErrorCode, InputError

try:  # scipy 总是存在；放在模块级便于测试 patch
    from scipy.signal import resample_poly
except Exception:  # pragma: no cover - 理论上不会发生
    resample_poly = None  # type: ignore[assignment]

#: 常见采样率先验（自动匹配时对常见值给一点点加成）。
_FS_PRIOR: dict[float, float] = {
    50.0: 0.97,
    64.0: 0.98,
    100.0: 1.0,
    125.0: 0.98,
    128.0: 0.98,
}


@dataclass
class FsDecision:
    fs_input: float
    fs_source: str  # user | timestamps | metadata | auto | default
    fs_confidence: float
    candidates: list[dict] = field(default_factory=list)
    ambiguous: bool = False
    warnings: list[str] = field(default_factory=list)

    def as_dict(self, target_fs: float, resampled: bool, ratio: str | None) -> dict:
        return {
            "fs_input": round(self.fs_input, 6),
            "fs_source": self.fs_source,
            "fs_confidence": round(float(self.fs_confidence), 4),
            "fs_candidates": self.candidates,
            "fs_ambiguous": bool(self.ambiguous),
            "fs_warnings": list(self.warnings),
            "target_fs": target_fs,
            "resampled": bool(resampled),
            "resample_ratio": ratio,
        }


# --------------------------------------------------------------------------- #
# 公共入口
# --------------------------------------------------------------------------- #
def resolve_fs(
    requested: float | str | None,
    metadata: Mapping[str, float] | None,
    timestamps: np.ndarray | None,
    samples: np.ndarray,
    settings: Settings,
) -> FsDecision:
    """按 显式 > 时间戳 > 元数据 > 自动匹配 的顺序确定输入采样率。"""
    warnings: list[str] = []

    if isinstance(requested, str):
        text = requested.strip().lower()
        requested = None if text in {"", "auto", "detect", "none"} else float(text)
    if requested is not None:
        fs = _validate_fs(float(requested), settings)
        return FsDecision(fs_input=fs, fs_source="user", fs_confidence=1.0, warnings=warnings)

    inferred = infer_fs_from_timestamps(timestamps, settings)
    if inferred is not None:
        fs, confidence, ts_warnings = inferred
        warnings.extend(ts_warnings)
        return FsDecision(
            fs_input=fs,
            fs_source="timestamps",
            fs_confidence=confidence,
            warnings=warnings,
        )

    meta_fs = _fs_from_metadata(metadata)
    if meta_fs is not None:
        fs = _validate_fs(meta_fs, settings)
        return FsDecision(
            fs_input=fs,
            fs_source="metadata",
            fs_confidence=0.95,
            warnings=warnings + ["采样率来自文件元数据。"],
        )

    scored = detect_fs_by_plausibility(samples, settings)
    if scored:
        best = scored[0]
        margin = float(best["score"] - (scored[1]["score"] if len(scored) > 1 else 0.0))
        confidence = _auto_confidence(best["score"], margin)
        ambiguous = bool(len(scored) > 1 and margin < settings.fs_ambiguity_margin)
        if ambiguous:
            fallback = settings.default_fs if best["fs"] != settings.default_fs else best["fs"]
            warnings.append(
                f"自动采样率判定存在歧义（{best['fs']:g} Hz 与 {scored[1]['fs']:g} Hz 得分接近），"
                f"已回退到 {fallback:g} Hz；建议显式传入 fs 或上传带时间戳的文件。"
            )
            return FsDecision(
                fs_input=fallback,
                fs_source="auto",
                fs_confidence=confidence,
                candidates=scored,
                ambiguous=True,
                warnings=warnings,
            )
        warnings.append(
            f"未提供采样率，已按生理合理性自动判定为 {best['fs']:g} Hz；"
            "建议显式传入 fs 或上传带时间戳的文件以取得确定结果。"
        )
        return FsDecision(
            fs_input=best["fs"],
            fs_source="auto",
            fs_confidence=confidence,
            candidates=scored,
            ambiguous=False,
            warnings=warnings,
        )

    warnings.append(
        f"无法自动判定采样率，已回退到默认 {settings.default_fs:g} Hz；请显式传入 fs。"
    )
    return FsDecision(
        fs_input=_validate_fs(settings.default_fs, settings),
        fs_source="default",
        fs_confidence=0.0,
        warnings=warnings,
    )


def infer_fs_from_timestamps(
    timestamps: np.ndarray | None, settings: Settings
) -> tuple[float, float, list[str]] | None:
    """由时间戳推断采样率；返回 ``(fs, confidence, warnings)``。"""
    if timestamps is None:
        return None
    ts = np.asarray(timestamps, dtype=float).reshape(-1)
    if ts.size < 3 or not np.all(np.isfinite(ts)):
        return None
    diffs = np.diff(ts)
    if np.any(diffs <= 0):
        return None
    median = float(np.median(diffs))
    if median <= 0:
        return None
    jitter = float(np.std(diffs) / median)
    fs = 1.0 / median
    warnings: list[str] = []
    if fs < settings.fs_min and median < 1.0:
        # 时间戳可能以毫秒记录
        fs = 1000.0 / median
        warnings.append("时间戳疑似以毫秒为单位，已按 1/median(dt_ms)*1000 换算采样率。")
    if not (settings.fs_min <= fs <= settings.fs_max):
        return None
    confidence = max(0.0, 1.0 - jitter / 0.05) if jitter < 0.05 else 0.5
    if jitter > 0.05:
        warnings.append(f"时间戳间隔抖动较大（{jitter:.1%}），推断的采样率可能不准确。")
    return float(fs), float(confidence), warnings


def _fs_from_metadata(metadata: Mapping[str, float] | None) -> float | None:
    if not metadata:
        return None
    for key in ("fs", "sampling_rate", "samplerate", "sample_rate", "rate", "hz"):
        for meta_key, value in metadata.items():
            if meta_key.lower().replace(" ", "_") == key:
                try:
                    fs = float(value)
                except (TypeError, ValueError):
                    continue
                if fs > 0:
                    return fs
    return None


def _validate_fs(fs: float, settings: Settings) -> float:
    if not math.isfinite(fs) or fs <= 0:
        raise InputError(ErrorCode.BAD_FS, f"采样率必须为正数，当前为 {fs!r}。", "")
    if fs < settings.fs_min:
        raise InputError(
            ErrorCode.BAD_FS,
            f"采样率 {fs:g} Hz 过低（下限 {settings.fs_min:g} Hz）。",
            "PPG 峰检需要足够的时间分辨率，请重采样或用更高采样率的原始数据。",
        )
    if fs > settings.fs_max:
        raise InputError(
            ErrorCode.BAD_FS,
            f"采样率 {fs:g} Hz 过高（上限 {settings.fs_max:g} Hz）。",
            "请确认采样率单位（Hz，而非毫秒间隔）。",
        )
    return fs


# --------------------------------------------------------------------------- #
# 重采样
# --------------------------------------------------------------------------- #
def resample_to(
    samples: np.ndarray, fs_in: float, fs_out: float
) -> tuple[np.ndarray, str | None]:
    """有理数多相重采样；返回 ``(新信号, "up/down")``。"""
    if abs(fs_in - fs_out) < 1e-9:
        return np.asarray(samples, dtype=np.float64), None
    if resample_poly is None:  # pragma: no cover
        raise InputError(ErrorCode.INTERNAL_ERROR, "scipy.signal.resample_poly 不可用。", "")
    fraction = Fraction(fs_out / fs_in).limit_denominator(1000)
    up, down = fraction.numerator, fraction.denominator
    if up <= 0 or down <= 0:
        raise InputError(ErrorCode.BAD_FS, "无法换算重采样比例。", "")
    # padtype="line"：默认的零填充会把边界外填 0，对带大直流偏置的 ADC 信号
    # （如 25 Hz 原始读数，均值数万）在两端制造巨大阶跃，FIR 振铃幅值远超脉搏波，
    # 淹没下游峰检测；线性外推填充可消除该阶跃。
    out = resample_poly(np.asarray(samples, dtype=np.float64), up, down, padtype="line")
    return np.ascontiguousarray(out, dtype=np.float64), f"{up}/{down}"


# --------------------------------------------------------------------------- #
# 自动匹配（启发式）
# --------------------------------------------------------------------------- #
def detect_fs_by_plausibility(samples: np.ndarray, settings: Settings) -> list[dict]:
    """对候选采样率逐一重采样并计算生理合理性得分，返回按得分降序的列表。

    说明：仅凭单通道 PPG 无法严格反推采样率；本方法利用“误判会使心率按比例
    缩放”这一特性纠正倍率型错误，对相邻采样率（如 64 vs 100）可能无法区分。
    """
    entries: list[dict] = []
    for candidate in settings.fs_candidates:
        try:
            candidate = float(candidate)
        except (TypeError, ValueError):
            continue
        if candidate < settings.fs_min or candidate > settings.fs_max:
            continue
        try:
            probe, _ = resample_to(samples, candidate, settings.target_fs)
        except Exception:
            continue
        if probe.size < settings.target_fs * 20:
            continue
        probe = probe[: int(settings.target_fs * 60)]
        bpm, n_peaks, cv = _probe_heart_rate(probe, settings.target_fs)
        entry = {"fs": candidate, "bpm": None if bpm is None else round(bpm, 3), "score": 0.0}
        if bpm is None or n_peaks < 20 or not (35.0 <= bpm <= 200.0):
            entry["valid"] = False
            entries.append(entry)
            continue
        plausibility = math.exp(-((bpm - 72.0) ** 2) / (2 * 25.0**2))
        regularity = 1.0 / (1.0 + 2.0 * max(0.0, cv))
        prior = _FS_PRIOR.get(candidate, 0.95)
        entry.update(
            {
                "valid": True,
                "n_peaks": int(n_peaks),
                "score": float(plausibility * regularity * prior),
            }
        )
        entries.append(entry)

    valid = [entry for entry in entries if entry.get("valid")]
    valid.sort(key=lambda item: item["score"], reverse=True)
    invalid = [entry for entry in entries if not entry.get("valid")]
    return valid + invalid


def _probe_heart_rate(signal: np.ndarray, fs: float) -> tuple[float | None, int, float]:
    try:
        import neurokit2 as nk
    except Exception:  # pragma: no cover
        return None, 0, 0.0
    try:
        cleaned = nk.ppg_clean(signal, sampling_rate=fs)
        _, info = nk.ppg_process(cleaned, sampling_rate=fs)
        peaks = np.asarray(info.get("PPG_Peaks", []), dtype=int)
    except Exception:
        return None, 0, 0.0
    if peaks.size < 3:
        return None, int(peaks.size), 0.0
    intervals = np.diff(peaks) / fs
    intervals = intervals[intervals > 0]
    if intervals.size < 2:
        return None, int(peaks.size), 0.0
    mean = float(np.mean(intervals))
    if mean <= 0:
        return None, int(peaks.size), 0.0
    bpm = 60.0 / mean
    cv = float(np.std(intervals) / mean)
    return bpm, int(peaks.size), cv


def _auto_confidence(best_score: float, margin: float) -> float:
    if best_score <= 0:
        return 0.0
    return float(min(1.0, max(0.0, margin / max(1e-9, best_score * 0.15))))
