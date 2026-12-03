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


def _poll(client: TestClient, task_id: str, timeout: float = 180.0) -> dict:
    deadline = time.time() + timeout
    record: dict = {}
    while time.time() < deadline:
        response = client.get(f"/api/v1/tasks/{task_id}")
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
