"""FastAPI 应用：上传 → 立即返回 task_id → 后台推理 → 轮询结果。"""

from __future__ import annotations

import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .constants import APP_NAME, APP_VERSION
from .errors import AppError, ErrorCode, InputError, TooLargeError
from .inference import AnalyzeParams, EmotionAnalyzer
from .io import SUPPORTED_EXTENSIONS, load_signal
from .jobs import JobRunner, JobStore, utc_now
from .models.registry import ModelRegistry
from .synth import synthetic_ppg, write_csv

WEB_DIR = Path(__file__).parent / "web"
SCALERS = {"none", "minmax", "fixed"}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.ensure_dirs()

    registry = ModelRegistry(settings)
    analyzer = EmotionAnalyzer(registry, settings)
    store = JobStore(settings.jobs_dir, retention_days=settings.retention_days, max_jobs=settings.max_jobs)
    runner = JobRunner(store, settings.max_workers)
    started_at = time.monotonic()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store.cleanup()
        threading.Thread(target=registry.load_all, name="model-preload", daemon=True).start()
        try:
            yield
        finally:
            runner.shutdown()

    app = FastAPI(
        title=APP_NAME,
        version=APP_VERSION,
        description="上传单通道 PPG 信号，返回四象限分类与 Valence / Arousal 预测。",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.analyzer = analyzer
    app.state.store = store
    app.state.runner = runner

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # ------------------------------------------------------------------ #
    @app.exception_handler(AppError)
    async def _handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.http_status,
            content={"status": "failed", "error": exc.to_dict()},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
        return JSONResponse(
            status_code=500,
            content={
                "status": "failed",
                "error": {
                    "code": ErrorCode.INTERNAL_ERROR,
                    "message": "服务器内部错误。",
                    "hint": "请查看服务日志。",
                },
            },
        )

    # ------------------------------------------------------------------ #
    @app.post("/api/v1/ppg", status_code=202)
    async def create_task(
        file: UploadFile = File(..., description="PPG 文件（csv/txt/npy/npz/json）"),
        fs: str | None = Form(None, description="采样率，数字或 auto"),
        target_fs: float | None = Form(None),
        resample: bool | None = Form(None),
        window_sec: float | None = Form(None),
        hop_sec: float | None = Form(None),
        min_window_sec: float | None = Form(None),
        scaler: str | None = Form(None),
        channel: str | None = Form(None),
    ) -> JSONResponse:
        params = _parse_params(
            settings,
            fs=fs,
            target_fs=target_fs,
            resample=resample,
            window_sec=window_sec,
            hop_sec=hop_sec,
            min_window_sec=min_window_sec,
            scaler=scaler,
            channel=channel,
        )
        task_id = store.new_id()
        filename = _safe_filename(file.filename or "upload.csv")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise InputError(
                ErrorCode.UNSUPPORTED_FORMAT,
                f"不支持的文件类型: {suffix or '(无扩展名)'}",
                f"支持的扩展名: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            )
        dest_dir = settings.uploads_dir / task_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / filename
        size = await _save_upload(file, dest, int(settings.max_upload_mb * 1024 * 1024))
        request_meta = {
            "filename": filename,
            "size_bytes": size,
            "fs": params.fs if params.fs is not None else "auto",
            "target_fs": params.target_fs,
            "resample": params.resample,
            "window_sec": params.window_sec,
            "hop_sec": params.hop_sec,
            "min_window_sec": params.min_window_sec,
            "scaler": params.scaler,
            "channel": params.channel,
        }
        store.create(
            task_id,
            request=request_meta,
            files={"input": str(dest), "filename": filename},
        )
        runner.submit(task_id, _job_for(dest, params, analyzer))
        return JSONResponse(
            status_code=202,
            content={
                "task_id": task_id,
                "status": "queued",
                "created_at": utc_now(),
                "poll_url": f"/api/v1/tasks/{task_id}",
            },
        )

    @app.post("/api/v1/demo", status_code=202)
    async def create_demo_task(
        fs: float = Form(100.0),
        duration_sec: float = Form(300.0),
        heart_rate_bpm: float = Form(72.0),
        scaler: str | None = Form(None),
    ) -> JSONResponse:
        if not (25 <= fs <= 2000):
            raise InputError(ErrorCode.BAD_FS, f"演示采样率 {fs} 不合法。", "")
        if not (30 <= duration_sec <= 1800):
            raise InputError(ErrorCode.TOO_SHORT, f"演示时长 {duration_sec}s 不合法。", "范围 30-1800 秒。")
        params = _parse_params(settings, fs=str(fs), scaler=scaler)
        task_id = store.new_id()
        dest_dir = settings.uploads_dir / task_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "synthetic_ppg.csv"
        signal = synthetic_ppg(fs=fs, duration_sec=duration_sec, heart_rate_bpm=heart_rate_bpm)
        write_csv(dest, signal, fs)
        store.create(
            task_id,
            request={
                "demo": True,
                "filename": dest.name,
                "fs": fs,
                "duration_sec": duration_sec,
                "heart_rate_bpm": heart_rate_bpm,
                "scaler": params.scaler,
            },
            files={"input": str(dest), "filename": dest.name},
        )
        runner.submit(task_id, _job_for(dest, params, analyzer))
        return JSONResponse(
            status_code=202,
            content={
                "task_id": task_id,
                "status": "queued",
                "created_at": utc_now(),
                "poll_url": f"/api/v1/tasks/{task_id}",
            },
        )

    @app.get("/api/v1/tasks/{task_id}")
    async def get_task(task_id: str) -> Any:
        record = store.get(task_id)
        if record is None:
            return JSONResponse(
                status_code=404,
                content={
                    "status": "failed",
                    "error": {"code": ErrorCode.INVALID_FILE, "message": f"任务不存在: {task_id}", "hint": ""},
                },
            )
        return _public_record(record)

    @app.get("/api/v1/tasks/{task_id}/result", status_code=200)
    async def get_task_result(task_id: str) -> Any:
        record = store.get(task_id)
        if record is None:
            return JSONResponse(
                status_code=404,
                content={
                    "status": "failed",
                    "error": {"code": ErrorCode.INVALID_FILE, "message": f"任务不存在: {task_id}", "hint": ""},
                },
            )
        if record["status"] in {"queued", "running"}:
            return JSONResponse(
                status_code=409,
                content={
                    "status": record["status"],
                    "error": {
                        "code": "NOT_READY",
                        "message": "任务尚未完成。",
                        "hint": "请轮询 /api/v1/tasks/{id} 直到 status=succeeded。",
                    },
                },
            )
        if record["status"] != "succeeded" or record.get("result") is None:
            return JSONResponse(
                status_code=409,
                content={"status": record["status"], "error": record.get("error") or {}},
            )
        return record["result"]

    @app.get("/api/v1/tasks")
    async def list_tasks(limit: int = 20) -> Any:
        limit = max(1, min(200, int(limit)))
        tasks = [_public_record(item) for item in store.list_recent(limit)]
        return {"tasks": tasks, "total": len(tasks)}

    @app.delete("/api/v1/tasks/{task_id}")
    async def delete_task(task_id: str) -> Any:
        record = store.get(task_id)
        if record is None:
            return JSONResponse(
                status_code=404,
                content={
                    "status": "failed",
                    "error": {"code": ErrorCode.INVALID_FILE, "message": f"任务不存在: {task_id}", "hint": ""},
                },
            )
        if record["status"] in {"queued", "running"}:
            runner.cancel(task_id)
            return JSONResponse(
                status_code=202,
                content={"task_id": task_id, "status": "canceling", "message": "已请求取消。"},
            )
        store.delete(task_id)
        _remove_task_files(settings, record)
        return {"task_id": task_id, "status": "deleted"}

    # ------------------------------------------------------------------ #
    @app.get("/api/v1/health")
    async def health() -> Any:
        return {
            "status": "ok",
            "app": APP_NAME,
            "version": APP_VERSION,
            "uptime_sec": round(time.monotonic() - started_at, 1),
            "queue": runner.stats(),
        }

    @app.get("/api/v1/version")
    async def version() -> Any:
        return {"app": APP_NAME, "version": APP_VERSION}

    # ------------------------------------------------------------------ #
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def index() -> Any:
            return FileResponse(str(WEB_DIR / "index.html"))

        @app.get("/favicon.ico", include_in_schema=False)
        async def favicon() -> Any:
            icon = WEB_DIR / "favicon.svg"
            if icon.exists():
                return FileResponse(str(icon))
            return JSONResponse(status_code=204, content=None)

    return app


# --------------------------------------------------------------------------- #
# 辅助函数
# --------------------------------------------------------------------------- #
def _public_record(record: dict[str, Any]) -> dict[str, Any]:
    """对外可见的任务记录：去掉上传参数与内部文件路径。"""
    public = dict(record)
    public.pop("request", None)
    public.pop("files", None)
    return public


def _job_for(path: Path, params: AnalyzeParams, analyzer: EmotionAnalyzer):
    def job(cancel_event: threading.Event, progress) -> dict[str, Any]:
        loaded = load_signal(path, channel=params.channel)
        return analyzer.analyze(loaded, params, progress=progress, cancel_event=cancel_event)

    return job


async def _save_upload(upload: UploadFile, dest: Path, max_bytes: int) -> int:
    size = 0
    try:
        with dest.open("wb") as handle:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise TooLargeError(
                        f"文件超过 {max_bytes / 1024 / 1024:.0f} MB 限制。",
                        "请裁剪信号或调大 PPG_MAX_UPLOAD_MB。",
                    )
                handle.write(chunk)
    finally:
        await upload.close()
    if size == 0:
        dest.unlink(missing_ok=True)
        raise InputError(ErrorCode.INVALID_FILE, "上传的文件为空。", "")
    return size


def _safe_filename(name: str) -> str:
    name = Path(name).name.strip()
    name = re.sub(r"[^\w.\-]", "_", name, flags=re.UNICODE)
    name = name.lstrip(".")
    return name or "upload.csv"


def _remove_task_files(settings: Settings, record: dict[str, Any]) -> None:
    task_id = record.get("task_id")
    if not task_id:
        return
    directory = settings.uploads_dir / task_id
    try:
        for child in directory.glob("*"):
            child.unlink(missing_ok=True)
        directory.rmdir()
    except OSError:
        pass


def _parse_params(
    settings: Settings,
    *,
    fs: str | float | None = None,
    target_fs: float | None = None,
    resample: bool | None = None,
    window_sec: float | None = None,
    hop_sec: float | None = None,
    min_window_sec: float | None = None,
    scaler: str | None = None,
    channel: str | int | None = None,
) -> AnalyzeParams:
    fs_value: float | str | None = None
    if isinstance(fs, (int, float)):
        fs_value = float(fs)
    elif isinstance(fs, str) and fs.strip().lower() not in {"", "auto", "detect", "none"}:
        try:
            fs_value = float(fs)
        except ValueError as exc:
            raise InputError(
                ErrorCode.BAD_FS,
                f"无法解析采样率: {fs!r}",
                "请传入数字（如 100）或 auto。",
            ) from exc

    if fs_value is not None and not (settings.fs_min <= fs_value <= settings.fs_max):
        raise InputError(
            ErrorCode.BAD_FS,
            f"采样率 {fs_value:g} Hz 超出范围 [{settings.fs_min:g}, {settings.fs_max:g}]。",
            "请确认采样率单位是 Hz。",
        )

    if target_fs is not None and target_fs <= 0:
        raise InputError(ErrorCode.BAD_FS, f"target_fs 必须为正数，当前 {target_fs}。", "")

    for name, value in (
        ("window_sec", window_sec),
        ("hop_sec", hop_sec),
        ("min_window_sec", min_window_sec),
    ):
        if value is not None and value <= 0:
            raise InputError(ErrorCode.TOO_SHORT, f"{name} 必须为正数，当前 {value}。", "")

    effective_window = window_sec if window_sec is not None else settings.window_sec
    effective_min = min_window_sec if min_window_sec is not None else settings.min_window_sec
    if effective_min > effective_window:
        raise InputError(
            ErrorCode.TOO_SHORT,
            f"min_window_sec（{effective_min}s）不能大于 window_sec（{effective_window}s）。",
            "",
        )

    scaler_value = (scaler or settings.default_scaler).lower()
    if scaler_value not in SCALERS:
        raise InputError(
            ErrorCode.BAD_SCALER,
            f"未知 scaler: {scaler_value}",
            f"可选: {', '.join(sorted(SCALERS))}",
        )

    channel_value: str | int | None = None
    if isinstance(channel, int):
        channel_value = channel
    elif isinstance(channel, str) and channel.strip():
        channel_value = int(channel) if channel.strip().isdigit() else channel.strip()

    return AnalyzeParams(
        fs=fs_value,
        target_fs=target_fs,
        resample=resample,
        window_sec=window_sec,
        hop_sec=hop_sec,
        min_window_sec=min_window_sec,
        scaler=scaler_value,
        channel=channel_value,
    )
