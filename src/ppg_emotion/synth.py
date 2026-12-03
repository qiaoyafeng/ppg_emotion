"""合成 PPG 信号（无真实数据时的冒烟测试/演示用）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def synthetic_ppg(
    fs: float = 100.0,
    duration_sec: float = 300.0,
    heart_rate_bpm: float = 72.0,
    seed: int = 42,
    noise: float = 0.02,
    baseline: float = 0.6,
) -> np.ndarray:
    """生成一条带呼吸性窦性心律不齐的准周期 PPG（单通道，含谐波与噪声）。"""
    if fs <= 0 or duration_sec <= 0:
        raise ValueError("fs 与 duration_sec 必须为正数")
    n = int(round(fs * duration_sec))
    t = np.arange(n, dtype=np.float64) / fs

    # 呼吸性心律不齐：心率在 0.25 Hz 上轻微波动
    instantaneous_hr = heart_rate_bpm + 3.0 * np.sin(2 * np.pi * 0.25 * t)
    phase = 2.0 * np.pi * np.cumsum(instantaneous_hr / 60.0) / fs

    pulse = (
        np.sin(phase)
        + 0.40 * np.sin(2 * phase - 0.5)
        + 0.20 * np.sin(3 * phase - 1.1)
        + 0.08 * np.sin(4 * phase - 1.6)
    )
    drift = 0.01 * np.sin(2 * np.pi * 0.05 * t)
    rng = np.random.default_rng(seed)
    return (pulse + baseline + drift + noise * rng.standard_normal(n)).astype(np.float64)


def write_csv(path: Path, signal: np.ndarray, fs: float, *, with_timestamps: bool = True) -> Path:
    """写出 ``Time,PPG`` 两列 CSV（时间戳可用于采样率推断）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.asarray(signal, dtype=np.float64)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if with_timestamps:
            handle.write("Time,PPG\n")
            for idx, value in enumerate(samples):
                handle.write(f"{idx / fs:.6f},{value:.9f}\n")
        else:
            handle.write("PPG\n")
            for value in samples:
                handle.write(f"{value:.9f}\n")
    return path
