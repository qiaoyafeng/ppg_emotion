"""模型注册表测试（结构推断、开发权重保护、错误分类）。"""

from __future__ import annotations

from dataclasses import replace

import pytest

from ppg_emotion.errors import AppError, ErrorCode
from ppg_emotion.models.registry import ModelRegistry


def test_registry_loads_dev_assets(registry):
    status = registry.status(block=True)
    assert status["ready"] is True
    assert set(status["models"]) == {"four_class", "valence", "arousal"}
    assert status["models"]["four_class"]["feature_dim"] == 37
    assert status["models"]["valence"]["feature_dim"] == 36
    assert status["models"]["arousal"]["feature_dim"] == 37
    assert len(status["models"]["four_class"]["prompts"]) == 4
    assert len(status["models"]["valence"]["prompts"]) == 2
    assert status["models"]["four_class"]["sha256"]
    assert status["models"]["four_class"]["is_dev"] is True


def test_feature_orders_follow_input_dim(registry):
    models = registry.all_models()
    assert models["four_class"].feature_order[0] == "IBI"
    assert models["valence"].feature_order[0] == "BPM"
    assert "IBI" not in models["valence"].feature_order


def test_dev_weights_blocked_without_switch(settings):
    guarded = replace(settings, allow_dev_weights=False)
    registry = ModelRegistry(guarded)
    status = registry.status(block=True)
    assert status["ready"] is False
    assert all("PPG_ALLOW_DEV_WEIGHTS" in message for message in status["errors"].values())


def test_missing_weights_reported(settings, tmp_path):
    empty = tmp_path / "empty_weights"
    empty.mkdir()
    registry = ModelRegistry(replace(settings, weights_dir=empty))
    status = registry.status(block=True)
    assert status["ready"] is False
    assert status["errors"]
    with pytest.raises(AppError) as excinfo:
        registry.get("four_class")
    assert excinfo.value.code == ErrorCode.WEIGHTS_NOT_FOUND


def test_corrupt_weights_reported(settings, tmp_path):
    broken = tmp_path / "broken_weights"
    broken.mkdir()
    for _, filename in settings.model_files:
        (broken / filename).write_bytes(b"this is not a torch state dict")
    registry = ModelRegistry(replace(settings, weights_dir=broken))
    status = registry.status(block=True)
    assert status["ready"] is False
    assert status["errors"]


def test_health_status_does_not_block_on_first_call(registry):
    status = registry.status(block=False)
    assert status["ready"] is True
    assert status["loading"] is False
