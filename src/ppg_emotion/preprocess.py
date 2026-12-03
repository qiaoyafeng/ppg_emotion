"""分段：按窗口长度/步长切分信号，末尾不足 ``min_window_sec`` 的片段丢弃。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import ErrorCode, InputError


@dataclass(frozen=True)
class WindowSlice:
    index: int
    start_sec: float
    end_sec: float
    start_sample: int
    end_sample: int

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def make_windows(
    n_samples: int,
    fs: float,
    window_sec: float,
    hop_sec: float,
    min_window_sec: float,
) -> list[WindowSlice]:
    if fs <= 0:
        raise InputError(ErrorCode.BAD_FS, f"采样率必须为正数，当前为 {fs}。", "")
    if window_sec <= 0 or hop_sec <= 0 or min_window_sec <= 0:
        raise InputError(
            ErrorCode.TOO_SHORT,
            "窗口/步长/最短窗口必须为正数。",
            "请检查 window_sec / hop_sec / min_window_sec 参数。",
        )
    if min_window_sec > window_sec:
        raise InputError(
            ErrorCode.TOO_SHORT,
            f"最短窗口 {min_window_sec}s 大于窗口长度 {window_sec}s。",
            "请调小 min_window_sec 或调大 window_sec。",
        )

    win = int(round(window_sec * fs))
    hop = int(round(hop_sec * fs))
    min_len = int(round(min_window_sec * fs))
    if win <= 0 or hop <= 0 or min_len <= 0:
        raise InputError(ErrorCode.TOO_SHORT, "窗口对应的采样点数为 0。", "请检查时间参数与采样率。")
    if n_samples < min_len:
        raise InputError(
            ErrorCode.TOO_SHORT,
            f"信号过短：{n_samples} 个采样点（约 {n_samples / fs:.1f}s），最少需要 {min_window_sec:.0f}s。",
            "请上传更长的信号，或调小 min_window_sec。",
        )

    windows: list[WindowSlice] = []
    start = 0
    index = 0
    while start + min_len <= n_samples:
        end = min(start + win, n_samples)
        if end - start >= min_len:
            windows.append(
                WindowSlice(
                    index=index,
                    start_sec=start / fs,
                    end_sec=end / fs,
                    start_sample=start,
                    end_sample=end,
                )
            )
            index += 1
        if end >= n_samples:
            break
        start += hop

    if not windows:
        raise InputError(
            ErrorCode.TOO_SHORT,
            "按当前窗口参数无法切出有效片段。",
            "请调小 min_window_sec 或上传更长的信号。",
        )
    return windows


def slice_signal(samples: np.ndarray, window: WindowSlice) -> np.ndarray:
    chunk = samples[window.start_sample : window.end_sample]
    return np.ascontiguousarray(chunk, dtype=np.float64)
