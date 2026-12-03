"""API 响应模型（仅约束顶层结构，``result`` 内部保持可扩展）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Progress(BaseModel):
    stage: str = "queued"
    current: int = 0
    total: int = 0


class TaskCreated(BaseModel):
    task_id: str
    status: str
    created_at: str
    poll_url: str


class TaskRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    progress: Progress = Field(default_factory=Progress)
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class TaskList(BaseModel):
    tasks: list[TaskRecord]
    total: int


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    uptime_sec: float
    models: dict[str, Any]
    queue: dict[str, Any]


class ErrorBody(BaseModel):
    code: str
    message: str
    hint: str = ""


class ErrorResponse(BaseModel):
    status: str = "failed"
    error: ErrorBody


class EmotionAnalyzeRequest(BaseModel):
    """JSON 直传 PPG 数据的情绪分析请求体。

    ``ppg``（单通道数组）与 ``ppgData``（多通道对象）二选一；
    采样率完全由 ``sampleRate`` 决定，``duration`` 用于交叉校验采样点数。
    """

    ppg: list[float] | None = None
    ppgData: dict[str, list[float]] | None = None
    sampleRate: int
    timestamp: int | str | None = None
    duration: int = 60
    channel: str | None = None
