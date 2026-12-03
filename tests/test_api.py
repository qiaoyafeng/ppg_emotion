"""FastAPI 端到端测试（真实 torch 前向 + 开发权重）。"""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from ppg_emotion.api import create_app
from ppg_emotion.synth import synthetic_ppg, write_csv


@pytest.fixture
def client(settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def _poll(client: TestClient, task_id: str, timeout: float = 180.0, poll_path: str | None = None) -> dict:
    path = poll_path or f"/api/v1/tasks/{task_id}"
    deadline = time.time() + timeout
    record: dict = {}
    while time.time() < deadline:
        response = client.get(path)
        assert response.status_code == 200, response.text
        record = response.json()
        if record["status"] in {"succeeded", "failed", "canceled"}:
            return record
        time.sleep(0.25)
    raise AssertionError(f"task timeout: {record}")


def test_health_and_index(client):
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert payload["app"] == "ppg-emotion"
    # 健康检查不暴露模型信息
    assert "models" not in payload
    assert "settings" not in payload

    index = client.get("/")
    assert index.status_code == 200
    assert "PPG 情绪推理" in index.text

    static = client.get("/static/app.js")
    assert static.status_code == 200


def test_models_endpoint_removed(client):
    assert client.get("/api/v1/models").status_code == 404


def test_demo_flow(client):
    created = client.post("/api/v1/demo", data={"duration_sec": "90", "fs": "100"})
    assert created.status_code == 202, created.text
    body = created.json()
    assert body["status"] == "queued"
    task_id = body["task_id"]
    assert body["poll_url"].endswith(task_id)

    record = _poll(client, task_id)
    assert record["status"] == "succeeded", record.get("error")

    # 任务记录不暴露上传参数与内部路径
    assert "request" not in record
    assert "files" not in record

    result = record["result"]
    assert result["quadrant"]["code"] in {"HANV", "HAPV", "LANV", "LAPV"}
    assert result["emotion"]["primary_zh"]
    assert isinstance(result["agreement"], bool)
    assert 0 < result["confidence"] <= 1
    assert result["valence"]["label_zh"] in {"正效价", "负效价"}
    assert result["arousal"]["label_zh"] in {"高唤醒", "低唤醒"}

    # 只输出最终结论：不暴露模型信息与详细过程数据
    for forbidden in ("models", "windows", "input", "quality", "meta", "derived", "mapped_emotion"):
        assert forbidden not in result
    assert "model" not in json.dumps(result)

    # 结果接口与任务接口一致
    result_response = client.get(f"/api/v1/tasks/{task_id}/result")
    assert result_response.status_code == 200
    assert result_response.json()["quadrant"]["code"] == result["quadrant"]["code"]


def test_upload_csv_flow(client, tmp_path):
    signal = synthetic_ppg(fs=100, duration_sec=90)
    path = tmp_path / "my_ppg.csv"
    write_csv(path, signal, 100)

    with path.open("rb") as handle:
        created = client.post(
            "/api/v1/ppg",
            files={"file": ("my_ppg.csv", handle, "text/csv")},
            data={"fs": "100", "window_sec": "60", "hop_sec": "30", "scaler": "minmax"},
        )
    assert created.status_code == 202, created.text
    record = _poll(client, created.json()["task_id"])
    assert record["status"] == "succeeded", record.get("error")
    result = record["result"]
    assert result["quadrant"]["code"] in {"HANV", "HAPV", "LANV", "LAPV"}
    assert result["emotion"]["primary_zh"]


def test_upload_auto_fs_with_timestamps(client, tmp_path):
    fs = 64.0
    signal = synthetic_ppg(fs=fs, duration_sec=90)
    path = tmp_path / "ppg64.csv"
    write_csv(path, signal, fs)

    with path.open("rb") as handle:
        created = client.post(
            "/api/v1/ppg",
            files={"file": ("ppg64.csv", handle, "text/csv")},
            data={"fs": "auto"},
        )
    assert created.status_code == 202
    record = _poll(client, created.json()["task_id"])
    assert record["status"] == "succeeded", record.get("error")
    result = record["result"]
    assert result["quadrant"]["code"] in {"HANV", "HAPV", "LANV", "LAPV"}
    assert result["emotion"]["primary_zh"]
    assert "input" not in result


def test_bad_fs_rejected(client):
    response = client.post(
        "/api/v1/demo",
        data={"duration_sec": "90", "fs": "5"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "BAD_FS"


def test_unknown_task_returns_404(client):
    response = client.get("/api/v1/tasks/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "INVALID_FILE"


def test_result_not_ready_returns_409(client):
    created = client.post("/api/v1/demo", data={"duration_sec": "90"})
    task_id = created.json()["task_id"]
    response = client.get(f"/api/v1/tasks/{task_id}/result")
    assert response.status_code in {200, 409}
    if response.status_code == 409:
        assert response.json()["error"]["code"] == "NOT_READY"
    _poll(client, task_id)


def test_task_list(client):
    created = client.post("/api/v1/demo", data={"duration_sec": "60"})
    _poll(client, created.json()["task_id"])
    response = client.get("/api/v1/tasks?limit=5")
    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] >= 1
    assert payload["tasks"][0]["task_id"]


def test_delete_finished_task(client, settings):
    created = client.post("/api/v1/demo", data={"duration_sec": "60"})
    task_id = created.json()["task_id"]
    _poll(client, task_id)
    response = client.delete(f"/api/v1/tasks/{task_id}")
    assert response.status_code == 200
    assert response.json()["status"] == "deleted"
    assert client.get(f"/api/v1/tasks/{task_id}").status_code == 404


# --------------------------------------------------------------------------- #
# JSON 直传情绪分析接口（POST /api/v1/emotion 与 /api/v1/emotion/async）
# --------------------------------------------------------------------------- #
def _emotion_payload(signal, **overrides) -> dict:
    payload = {
        "ppg": [float(v) for v in signal],
        "sampleRate": 100,
        "timestamp": 1733200000000,
        "duration": 120,
    }
    payload.update(overrides)
    return payload


def test_emotion_sync_single_channel(client):
    signal = synthetic_ppg(fs=100, duration_sec=120)
    response = client.post("/api/v1/emotion", json=_emotion_payload(signal))
    assert response.status_code == 200, response.text
    result = response.json()
    # 只返回四分类结果与对应情绪（顶层仅两个键）
    assert set(result) == {"quadrant", "emotion"}
    assert result["quadrant"]["code"] in {"HANV", "HAPV", "LANV", "LAPV"}
    assert result["emotion"]["primary_zh"]
    for forbidden in ("confidence", "agreement", "model", "windows"):
        assert forbidden not in json.dumps(result)


def test_emotion_sync_default_duration(client):
    signal = synthetic_ppg(fs=100, duration_sec=60)
    response = client.post(
        "/api/v1/emotion",
        json={"ppg": [float(v) for v in signal], "sampleRate": 100},
    )
    assert response.status_code == 200, response.text
    assert set(response.json()) == {"quadrant", "emotion"}


def test_emotion_sync_multichannel(client):
    green = synthetic_ppg(fs=100, duration_sec=120)
    red = 0.8 * green + 0.1
    infrared = 1.2 * green - 0.05
    base = {
        "ppgData": {
            "green": [float(v) for v in green],
            "red": [float(v) for v in red],
            "infrared": [float(v) for v in infrared],
        },
        "sampleRate": 100,
        "timestamp": "2026-12-03T10:00:00Z",
        "duration": 120,
    }
    # 默认取 green
    response = client.post("/api/v1/emotion", json=base)
    assert response.status_code == 200, response.text
    by_default = response.json()
    # 显式取 green 结果一致
    explicit = client.post("/api/v1/emotion", json={**base, "channel": "green"})
    assert explicit.status_code == 200
    assert explicit.json()["quadrant"]["code"] == by_default["quadrant"]["code"]
    # 指定 infrared
    infrared_resp = client.post("/api/v1/emotion", json={**base, "channel": "infrared"})
    assert infrared_resp.status_code == 200, infrared_resp.text
    assert infrared_resp.json()["quadrant"]["code"] in {"HANV", "HAPV", "LANV", "LAPV"}


def test_emotion_duration_mismatch(client):
    signal = synthetic_ppg(fs=100, duration_sec=60)
    # 60 秒数据声称 120 秒 → 点数明显少于 sampleRate×duration
    response = client.post(
        "/api/v1/emotion", json=_emotion_payload(signal, duration=120)
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "TOO_SHORT"
    # 120 秒数据声称 60 秒 → 点数明显多于 sampleRate×duration
    long_signal = synthetic_ppg(fs=100, duration_sec=120)
    response = client.post(
        "/api/v1/emotion", json=_emotion_payload(long_signal, duration=60)
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "TOO_LONG"


def test_emotion_validation_errors(client):
    # ppg 与 ppgData 都缺失
    response = client.post("/api/v1/emotion", json={"sampleRate": 100})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "BAD_CHANNEL"
    # sampleRate 缺失 → 请求体校验失败
    response = client.post("/api/v1/emotion", json={"ppg": [0.5, 0.6, 0.7]})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "BAD_REQUEST"
    # sampleRate 非整数
    response = client.post(
        "/api/v1/emotion", json={"ppg": [0.5, 0.6], "sampleRate": 100.5}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "BAD_REQUEST"
    # duration 非整数
    response = client.post(
        "/api/v1/emotion", json={"ppg": [0.5, 0.6], "sampleRate": 100, "duration": "abc"}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "BAD_REQUEST"
    # 空数组
    response = client.post("/api/v1/emotion", json={"ppg": [], "sampleRate": 100})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_FILE"
    # channel 不存在
    signal = synthetic_ppg(fs=100, duration_sec=60)
    response = client.post(
        "/api/v1/emotion",
        json={
            "ppgData": {"green": [float(v) for v in signal]},
            "sampleRate": 100,
            "channel": "infrared",
        },
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "BAD_CHANNEL"


def test_emotion_too_many_samples(settings):
    from dataclasses import replace

    tiny = replace(settings, max_upload_mb=0.0001)  # 上限约 13 点
    app = create_app(tiny)
    with TestClient(app) as client:
        signal = synthetic_ppg(fs=100, duration_sec=2)
        response = client.post(
            "/api/v1/emotion",
            json={"ppg": [float(v) for v in signal], "sampleRate": 100, "duration": 2},
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "TOO_LARGE"


def test_emotion_async_flow(client):
    signal = synthetic_ppg(fs=100, duration_sec=120)
    created = client.post("/api/v1/emotion/async", json=_emotion_payload(signal))
    assert created.status_code == 202, created.text
    body = created.json()
    assert body["status"] == "queued"
    task_id = body["task_id"]
    assert body["poll_url"] == f"/api/v1/emotion/{task_id}"

    # 用对应的获取接口轮询任务状态与结果
    record = _poll(client, task_id, poll_path=f"/api/v1/emotion/{task_id}")
    assert record["status"] == "succeeded", record.get("error")
    # 任务记录不暴露上传参数与内部路径
    assert "request" not in record
    assert "files" not in record
    result = record["result"]
    assert set(result) == {"quadrant", "emotion"}
    assert result["quadrant"]["code"] in {"HANV", "HAPV", "LANV", "LAPV"}
    assert result["emotion"]["primary_zh"]


def test_emotion_get_task_not_found(client):
    response = client.get("/api/v1/emotion/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "INVALID_FILE"
