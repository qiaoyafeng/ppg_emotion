"""特征缩放测试。"""

from __future__ import annotations

import numpy as np
import pytest

from ppg_emotion.constants import FEATURE_ORDER_37
from ppg_emotion.errors import AppError, ErrorCode
from ppg_emotion.scaling import scale_matrix


def test_minmax_bounds():
    matrix = np.array([[1.0, 10.0], [3.0, 30.0]], dtype=float)
    scaled, info = scale_matrix(matrix, ["a", "b"], "minmax")
    assert info["mode"] == "minmax"
    assert np.allclose(scaled.min(axis=0), 0.0)
    assert np.allclose(scaled.max(axis=0), 1.0)


def test_minmax_constant_column():
    matrix = np.array([[5.0], [5.0]], dtype=float)
    scaled, _ = scale_matrix(matrix, ["a"], "minmax")
    assert np.allclose(scaled, 0.0)


def test_single_window_minmax_falls_back_to_fixed():
    matrix = np.array([[5.0, 20.0]])
    stats = {"a": {"min": 0.0, "max": 10.0}, "b": {"min": 10.0, "max": 30.0}}
    scaled, info = scale_matrix(matrix, ["a", "b"], "minmax", stats)
    assert info["mode"] == "fixed"
    assert info["fallback_from"] == "minmax"
    assert info["degraded"] is False
    assert np.allclose(scaled, [[0.5, 0.5]])


def test_single_window_uses_default_fixed_stats():
    matrix = np.array([[900.0, 60.0, 60.0]])  # IBI / BPM / PPG_Rate_Mean
    scaled, info = scale_matrix(matrix, FEATURE_ORDER_37[:3], "minmax")
    assert info["mode"] == "fixed"
    assert info["fallback_from"] == "minmax"
    assert info["degraded"] is False
    assert scaled.shape == (1, 3)
    assert np.all((scaled >= 0.0) & (scaled <= 1.0))


def test_fixed_scaler():
    matrix = np.array([[0.0, 5.0], [10.0, 10.0]], dtype=float)
    stats = {"a": {"min": 0.0, "max": 10.0}, "b": {"min": 5.0, "max": 10.0}}
    scaled, info = scale_matrix(matrix, ["a", "b"], "fixed", stats)
    assert np.allclose(scaled, [[0.0, 0.0], [1.0, 1.0]])
    assert info["degraded"] is False


def test_fixed_missing_feature_degrades():
    matrix = np.array([[1.0, 2.0]])
    scaled, info = scale_matrix(matrix, ["a", "b"], "fixed", {"a": {"min": 0.0, "max": 2.0}})
    assert info["degraded"] is True
    assert "b" in info["missing_features"]


def test_none_mode():
    matrix = np.array([[1.0, -2.0]])
    scaled, info = scale_matrix(matrix, ["a", "b"], "none")
    assert info["mode"] == "none"
    assert np.allclose(scaled, matrix)


def test_unknown_mode_raises():
    with pytest.raises(AppError) as excinfo:
        scale_matrix(np.zeros((2, 2)), ["a", "b"], "bogus")
    assert excinfo.value.code == ErrorCode.BAD_SCALER
