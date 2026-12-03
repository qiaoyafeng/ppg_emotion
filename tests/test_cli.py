"""__main__ 命令行参数：默认值来自 Settings，显式参数可覆盖。"""

from __future__ import annotations

from pathlib import Path

from ppg_emotion.__main__ import build_parser
from ppg_emotion.config import Settings


def _settings(**overrides) -> Settings:
    base = dict(
        home=Path("/tmp"),
        data_dir=Path("/tmp/data"),
        weights_dir=Path("/tmp/weights"),
        hf_dir=Path("/tmp/hf"),
    )
    base.update(overrides)
    return Settings(**base)


def test_parser_defaults_follow_settings():
    settings = _settings(host="0.0.0.0", port=9090)
    args = build_parser(settings).parse_args([])
    assert args.host == "0.0.0.0"
    assert args.port == 9090


def test_parser_explicit_args_override_settings():
    settings = _settings(host="0.0.0.0", port=9090)
    args = build_parser(settings).parse_args(["--host", "127.0.0.1", "--port", "8080"])
    assert args.host == "127.0.0.1"
    assert args.port == 8080
