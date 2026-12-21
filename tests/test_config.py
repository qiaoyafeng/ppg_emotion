"""config.Settings 的 host/port 监听配置与 .env 文件加载。"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from ppg_emotion.config import Settings


def test_host_port_defaults(monkeypatch):
    monkeypatch.delenv("PPG_HOST", raising=False)
    monkeypatch.delenv("PPG_PORT", raising=False)
    settings = Settings.from_env()
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000


def test_host_port_from_env(monkeypatch):
    monkeypatch.setenv("PPG_HOST", "0.0.0.0")
    monkeypatch.setenv("PPG_PORT", "9090")
    settings = Settings.from_env()
    assert settings.host == "0.0.0.0"
    assert settings.port == 9090


def test_env_file_sets_host_port(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("PPG_PORT=8081\nPPG_HOST=0.0.0.0\n", encoding="utf-8")
    monkeypatch.delenv("PPG_PORT", raising=False)
    monkeypatch.delenv("PPG_HOST", raising=False)
    try:
        load_dotenv(env_file)
        settings = Settings.from_env()
        assert settings.port == 8081
        assert settings.host == "0.0.0.0"
    finally:
        # load_dotenv 直接写入 os.environ，monkeypatch 不追踪，需手动清理
        os.environ.pop("PPG_PORT", None)
        os.environ.pop("PPG_HOST", None)


def test_window_defaults(monkeypatch):
    for name in ("PPG_WINDOW_SEC", "PPG_HOP_SEC", "PPG_MIN_WINDOW_SEC"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings.from_env()
    assert (settings.window_sec, settings.hop_sec, settings.min_window_sec) == (30.0, 15.0, 15.0)
