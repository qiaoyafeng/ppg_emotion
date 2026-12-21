"""分段测试。"""

from __future__ import annotations

import pytest

from ppg_emotion.errors import AppError, ErrorCode
from ppg_emotion.preprocess import make_windows


def test_full_windows_only_when_tail_too_short():
    windows = make_windows(100 * 100, 100, 60, 30, 30)  # 100s
    assert [round(w.start_sec) for w in windows] == [0, 30, 60]
    assert [round(w.duration_sec) for w in windows] == [60, 60, 40]
    assert windows[-1].end_sample == 100 * 100


def test_exact_fit():
    windows = make_windows(100 * 90, 100, 60, 30, 30)  # 90s
    assert [round(w.start_sec) for w in windows] == [0, 30]
    assert [round(w.duration_sec) for w in windows] == [60, 60]
    assert windows[-1].end_sample == 100 * 90


def test_zero_overlap_windows():
    windows = make_windows(100 * 180, 100, 60, 60, 60)
    assert [round(w.start_sec) for w in windows] == [0, 60, 120]


def test_too_short_signal_raises():
    with pytest.raises(AppError) as excinfo:
        make_windows(100 * 10, 100, 60, 30, 30)
    assert excinfo.value.code == ErrorCode.TOO_SHORT


def test_min_window_larger_than_window_raises():
    with pytest.raises(AppError) as excinfo:
        make_windows(10000, 100, 30, 10, 60)
    assert excinfo.value.code == ErrorCode.TOO_SHORT


def test_invalid_hop_raises():
    with pytest.raises(AppError):
        make_windows(10000, 100, 60, 0, 30)


def test_default_windows_split_50s_into_multiple():
    windows = make_windows(50 * 100, 100, 30, 15, 15)
    assert [round(w.start_sec) for w in windows] == [0, 15, 30]
    assert [round(w.duration_sec) for w in windows] == [30, 30, 20]


def test_default_windows_split_45s_into_two_full_windows():
    windows = make_windows(45 * 100, 100, 30, 15, 15)
    assert [round(w.start_sec) for w in windows] == [0, 15]
    assert [round(w.duration_sec) for w in windows] == [30, 30]
