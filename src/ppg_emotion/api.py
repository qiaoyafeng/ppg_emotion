"""FastAPI 应用：上传 → 立即返回 task_id → 后台推理 → 轮询结果。"""

from __future__ import annotations

import json
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .constants import APP_NAME, APP_VERSION
from .errors import AppError, ErrorCode, InputError, TooLargeError
from .inference import AnalyzeParams, EmotionAnalyzer
from .io import SUPPORTED_EXTENSIONS, LoadedSignal, load_signal
from .jobs import JobRunner, JobStore, utc_now
from .models.registry import ModelRegistry
from .schemas import EmotionAnalyzeRequest
from .synth import synthetic_ppg, write_csv

WEB_DIR = Path(__file__).parent / "web"
SCALERS = {"none", "minmax", "fixed"}

#: JSON 直传多通道对象支持的通道键与自动选择优先级。
PPG_CHANNEL_KEYS = ("green", "red", "infrared")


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

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "status": "failed",
                "error": {
                    "code": "BAD_REQUEST",
                    "message": "请求体不合法。",
                    "hint": _validation_hint(exc),
                },
            },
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

    # ------------------------------------------------------------------ #
    # JSON 直传 PPG 数据的情绪分析（同步 + 异步）
    # ------------------------------------------------------------------ #
    @app.post("/api/v1/emotion")
    def analyze_emotion(req: EmotionAnalyzeRequest) -> Any:
        """同步情绪分析：请求体直传 PPG 数组，返回四分类结果与对应情绪。"""
        loaded, params = _build_loaded_from_request(req, settings)
        result = analyzer.analyze(loaded, params)
        return {"quadrant": result["quadrant"], "emotion": result["emotion"]}

    @app.post("/api/v1/emotion/async", status_code=202)
    def create_emotion_task(req: EmotionAnalyzeRequest) -> JSONResponse:
        """异步情绪分析：202 返回 task_id，轮询 /api/v1/emotion/{id} 取结果。"""
        loaded, params = _build_loaded_from_request(req, settings)
        task_id = store.new_id()
        dest_dir = settings.uploads_dir / task_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "signal.json"
        dest.write_text(
            json.dumps(
                {"ppg": [float(v) for v in loaded.samples], "fs": float(req.sampleRate)},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        store.create(
            task_id,
            request={
                "source": "json",
                "sampleRate": req.sampleRate,
                "timestamp": req.timestamp,
                "duration": req.duration,
                "channel": loaded.channel,
            },
            files={"input": str(dest), "filename": "signal.json"},
        )
        runner.submit(task_id, _job_for_emotion(dest, params, analyzer))
        return JSONResponse(
            status_code=202,
            content={
                "task_id": task_id,
                "status": "queued",
                "created_at": utc_now(),
                "poll_url": f"/api/v1/emotion/{task_id}",
            },
        )

    @app.get("/api/v1/emotion/{task_id}")
    async def get_emotion_task(task_id: str) -> Any:
        """获取 JSON 直传异步任务的状态与结果（未完成时返回当前状态，可轮询）。"""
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


def _job_for_emotion(path: Path, params: AnalyzeParams, analyzer: EmotionAnalyzer):
    """与 ``_job_for`` 相同，但只返回四分类结果与对应情绪。"""

    def job(cancel_event: threading.Event, progress) -> dict[str, Any]:
        loaded = load_signal(path, channel=None)
        result = analyzer.analyze(loaded, params, progress=progress, cancel_event=cancel_event)
        return {"quadrant": result["quadrant"], "emotion": result["emotion"]}

    return job


def _build_loaded_from_request(
    req: EmotionAnalyzeRequest, settings: Settings
) -> tuple[LoadedSignal, AnalyzeParams]:
    """把 JSON 请求体解析为信号 + 参数；采样率完全由 ``sampleRate`` 决定。"""
    raw, channel = _select_ppg_array(req)
    try:
        values = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise InputError(
            ErrorCode.INVALID_FILE, "ppg 数据包含非数值元素。", "请提交纯数值数组。"
        ) from exc

    n_raw = int(values.size)
    if n_raw < 2:
        raise InputError(ErrorCode.INVALID_FILE, "ppg 采样点不足。", "至少需要 2 个采样点。")

    max_samples = int(settings.max_upload_mb * 1024 * 1024 // 8)
    if n_raw > max_samples:
        raise TooLargeError(
            f"采样点数（{n_raw}）超过上限（约 {max_samples}）。",
            "请裁剪信号或调大 PPG_MAX_UPLOAD_MB。",
        )

    expected = float(req.sampleRate) * float(req.duration)
    if expected > 0 and abs(n_raw - expected) / expected > 0.05:
        if n_raw > expected:
            raise InputError(
                ErrorCode.TOO_LONG,
                f"采样点数（{n_raw}）明显多于 sampleRate×duration（{expected:.0f}）。",
                "请确认 duration 与采样率是否正确。",
            )
        raise InputError(
            ErrorCode.TOO_SHORT,
            f"采样点数（{n_raw}）明显少于 sampleRate×duration（{expected:.0f}）。",
            "请确认 duration 与采样率是否正确。",
        )

    finite = np.isfinite(values)
    n_finite = int(finite.sum())
    if n_finite < 2:
        raise InputError(ErrorCode.INVALID_FILE, "ppg 数据没有可用的数值。", "")
    if (n_raw - n_finite) / n_raw > 0.10:
        raise InputError(
            ErrorCode.INVALID_FILE,
            f"超过 10% 的采样点无法解析（{n_raw - n_finite}/{n_raw}）。",
            "请检查 ppg 数组内容。",
        )

    samples = np.ascontiguousarray(values[finite], dtype=np.float64)
    loaded = LoadedSignal(
        samples=samples,
        timestamps=None,
        metadata={"fs": float(req.sampleRate)},
        channel=channel,
        filename="inline.json",
        source_format="json",
        n_rows_raw=n_raw,
        n_rows_dropped=n_raw - n_finite,
        warnings=[],
    )
    params = _parse_params(settings, fs=float(req.sampleRate))
    return loaded, params


def _select_ppg_array(req: EmotionAnalyzeRequest) -> tuple[list[float], str | None]:
    """从请求体选出单通道数组：``ppg`` 优先，否则按 channel/默认规则选 ``ppgData``。"""
    if req.ppg is not None:
        return req.ppg, None
    if not req.ppgData:
        raise InputError(
            ErrorCode.BAD_CHANNEL,
            "请求体缺少 PPG 数据。",
            '请提供 "ppg" 数组或 "ppgData" 对象。',
        )
    requested = (req.channel or "").strip().lower()
    if requested:
        if requested not in PPG_CHANNEL_KEYS:
            raise InputError(
                ErrorCode.BAD_CHANNEL,
                f"不支持的通道: {requested}。",
                f"可选: {', '.join(PPG_CHANNEL_KEYS)}。",
            )
        if requested in req.ppgData:
            return req.ppgData[requested], requested
        raise InputError(
            ErrorCode.BAD_CHANNEL,
            f"ppgData 中没有通道 {requested}。",
            f"可用通道: {', '.join(sorted(req.ppgData))}。",
        )
    for key in PPG_CHANNEL_KEYS:
        if key in req.ppgData:
            return req.ppgData[key], key
    raise InputError(
        ErrorCode.BAD_CHANNEL,
        "ppgData 中没有可用的通道。",
        f"可用通道键: {', '.join(PPG_CHANNEL_KEYS)}。",
    )


def _validation_hint(exc: RequestValidationError) -> str:
    try:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(part) for part in first.get("loc", []) if part != "body")
        message = str(first.get("msg", ""))
        if loc:
            return f"字段 {loc} 不合法：{message}"
        return message or "请检查请求体字段。"
    except Exception:  # noqa: BLE001
        return "请检查请求体字段。"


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
