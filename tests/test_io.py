"""输入解析测试。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ppg_emotion.errors import AppError, ErrorCode
from ppg_emotion.io import load_signal


def _write(path, text: str):
    path.write_text(text, encoding="utf-8")
    return path


def test_csv_with_header_and_timestamps(tmp_path):
    path = tmp_path / "ppg.csv"
    rows = ["Time,PPG"] + [f"{i / 100:.3f},{np.sin(i / 10):.6f}" for i in range(300)]
    _write(path, "\n".join(rows))
    loaded = load_signal(path)
    assert loaded.n_samples == 300
    assert loaded.timestamps is not None
    assert loaded.channel == "PPG"
    assert loaded.source_format == "text"
    assert abs(1 / np.median(np.diff(loaded.timestamps)) - 100) < 1e-6


def test_headerless_single_column(tmp_path):
    path = tmp_path / "ppg.txt"
    _write(path, "\n".join(str(float(i % 7)) for i in range(120)))
    loaded = load_signal(path)
    assert loaded.n_samples == 120
    assert loaded.channel is None


def test_npy_roundtrip(tmp_path):
    path = tmp_path / "ppg.npy"
    np.save(path, np.arange(64, dtype=float))
    loaded = load_signal(path)
    assert loaded.n_samples == 64
    assert loaded.source_format == "numpy"


def test_json_with_fs(tmp_path):
    path = tmp_path / "ppg.json"
    path.write_text(json.dumps({"ppg": [0.1, 0.2, 0.3], "fs": 125}), encoding="utf-8")
    loaded = load_signal(path)
    assert loaded.n_samples == 3
    assert loaded.metadata["fs"] == 125


def test_multi_column_selects_named_channel(tmp_path):
    path = tmp_path / "multi.csv"
    lines = ["Time,EDA,BVP"] + [f"{i / 100},{i},{i * 2}" for i in range(50)]
    _write(path, "\n".join(lines))
    loaded = load_signal(path)
    assert loaded.channel == "BVP"
    assert loaded.samples[1] == 2.0


def test_multi_column_explicit_channel(tmp_path):
    path = tmp_path / "multi.csv"
    lines = ["Time,EDA,BVP"] + [f"{i / 100},{i},{i * 2}" for i in range(50)]
    _write(path, "\n".join(lines))
    loaded = load_signal(path, channel="EDA")
    assert loaded.channel == "EDA"
    assert loaded.samples[1] == 1.0


def test_missing_channel_raises(tmp_path):
    path = tmp_path / "multi.csv"
    _write(path, "Time,EDA\n0,1\n1,2\n")
    with pytest.raises(AppError) as excinfo:
        load_signal(path, channel="PPG")
    assert excinfo.value.code == ErrorCode.BAD_CHANNEL
    assert "可用列" in excinfo.value.hint


def test_too_many_bad_rows_raises(tmp_path):
    path = tmp_path / "bad.csv"
    _write(path, "PPG\n" + "\n".join(["oops"] * 5 + ["1", "2", "3", "4", "5"]))
    with pytest.raises(AppError) as excinfo:
        load_signal(path)
    assert excinfo.value.code == ErrorCode.INVALID_FILE


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    _write(path, "\n\n")
    with pytest.raises(AppError):
        load_signal(path)


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "ppg.pdf"
    _write(path, "x")
    with pytest.raises(AppError) as excinfo:
        load_signal(path)
    assert excinfo.value.code == ErrorCode.UNSUPPORTED_FORMAT


def test_comment_metadata(tmp_path):
    path = tmp_path / "ppg.csv"
    _write(path, "# sampling_rate=125\nPPG\n" + "\n".join(["1"] * 10))
    loaded = load_signal(path)
    assert loaded.metadata["sampling_rate"] == 125
