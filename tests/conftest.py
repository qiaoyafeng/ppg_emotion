"""测试夹具：生成开发权重、构造隔离的 Settings / Registry / Analyzer。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("PPG_ALLOW_DEV_WEIGHTS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from ppg_emotion.config import Settings  # noqa: E402
from ppg_emotion.devtools import build_dev_assets  # noqa: E402


@pytest.fixture(scope="session")
def dev_assets(tmp_path_factory):
    root = tmp_path_factory.mktemp("dev-assets")
    return build_dev_assets(root)


@pytest.fixture
def settings(dev_assets, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        home=dev_assets.root,
        data_dir=data_dir,
        weights_dir=dev_assets.weights_dir,
        hf_dir=dev_assets.hf_dir,
        device="cpu",
        torch_threads=1,
        allow_dev_weights=True,
        max_upload_mb=5.0,
        window_sec=60.0,
        hop_sec=30.0,
        min_window_sec=30.0,
        fs_candidates=(25, 50, 64, 100, 125),
    )


@pytest.fixture
def registry(settings):
    from ppg_emotion.models.registry import ModelRegistry

    instance = ModelRegistry(settings)
    instance.load_all()
    return instance


@pytest.fixture
def analyzer(registry, settings):
    from ppg_emotion.inference import EmotionAnalyzer

    return EmotionAnalyzer(registry, settings)
