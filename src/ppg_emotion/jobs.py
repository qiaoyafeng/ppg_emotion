"""任务存储（内存 + JSON 落盘）与线程池执行器。"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from .errors import AppError, ErrorCode, TaskCanceled

JobCallable = Callable[[threading.Event, Callable[[str, int, int], None]], dict[str, Any]]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


class JobStore:
    """线程安全的任务表；每个任务一个 JSON 文件，进程重启后可恢复。"""

    def __init__(self, root: Path, *, retention_days: int = 7, max_jobs: int = 200) -> None:
        self.root = Path(root)
        self.retention_days = retention_days
        self.max_jobs = max_jobs
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._last_persist: dict[str, float] = {}
        self.root.mkdir(parents=True, exist_ok=True)
        self._load()

    # ------------------------------------------------------------------ #
    def new_id(self) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        return f"ppge_{stamp}_{uuid.uuid4().hex}"

    def _path(self, task_id: str) -> Path:
        return self.root / f"{task_id}.json"

    def _load(self) -> None:
        for path in sorted(self.root.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            task_id = record.get("task_id") or path.stem
            if record.get("status") in {"queued", "running"}:
                record["status"] = "failed"
                record["error"] = {
                    "code": ErrorCode.INTERNAL_ERROR,
                    "message": "服务重启导致任务中断，请重新提交。",
                    "hint": "",
                }
                record["finished_at"] = utc_now()
                try:
                    self._write(task_id, record)
                except OSError:
                    pass
            self._jobs[task_id] = record

    def _write(self, task_id: str, record: dict[str, Any]) -> None:
        path = self._path(task_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _persist(self, task_id: str, force: bool = True) -> None:
        record = self._jobs.get(task_id)
        if record is None:
            return
        now = time.monotonic()
        if not force and now - self._last_persist.get(task_id, 0.0) < 0.5:
            return
        self._last_persist[task_id] = now
        try:
            self._write(task_id, record)
        except OSError:
            pass

    # ------------------------------------------------------------------ #
    def create(
        self,
        task_id: str,
        *,
        request: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            record: dict[str, Any] = {
                "task_id": task_id,
                "status": "queued",
                "created_at": utc_now(),
                "started_at": None,
                "finished_at": None,
                "progress": {"stage": "queued", "current": 0, "total": 0},
                "request": request or {},
                "files": files or {},
                "result": None,
                "error": None,
            }
            if extra:
                record.update(extra)
            self._jobs[task_id] = record
            self._persist(task_id)
            return json.loads(json.dumps(record))

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._jobs.get(task_id)
            return None if record is None else json.loads(json.dumps(record))

    def set_running(self, task_id: str) -> None:
        with self._lock:
            record = self._jobs.get(task_id)
            if record is None:
                return
            record["status"] = "running"
            record["started_at"] = utc_now()
            record["progress"] = {"stage": "prepare", "current": 0, "total": 1}
            self._persist(task_id)

    def set_progress(self, task_id: str, stage: str, current: int, total: int) -> None:
        with self._lock:
            record = self._jobs.get(task_id)
            if record is None or record["status"] != "running":
                return
            record["progress"] = {"stage": stage, "current": int(current), "total": int(total)}
            self._persist(task_id, force=False)

    def complete(self, task_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            record = self._jobs.get(task_id)
            if record is None:
                return
            record["status"] = "succeeded"
            record["result"] = result
            record["finished_at"] = utc_now()
            record["progress"] = {"stage": "done", "current": 1, "total": 1}
            self._persist(task_id)

    def fail(
        self,
        task_id: str,
        code: str,
        message: str,
        hint: str = "",
        *,
        status: str = "failed",
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            record = self._jobs.get(task_id)
            if record is None:
                return
            record["status"] = status
            error: dict[str, Any] = {"code": code, "message": message, "hint": hint}
            if details:
                error["details"] = details
            record["error"] = error
            record["finished_at"] = utc_now()
            self._persist(task_id)

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            record = self._jobs.get(task_id)
            if record is None:
                return False
            if record["status"] == "queued":
                self.fail(task_id, ErrorCode.CANCELED, "任务已取消。", status="canceled")
                return True
            return record["status"] == "running"

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            records = list(self._jobs.values())
        records.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return [json.loads(json.dumps(item)) for item in records[:limit]]

    def delete(self, task_id: str) -> bool:
        with self._lock:
            record = self._jobs.pop(task_id, None)
            self._last_persist.pop(task_id, None)
            if record is None:
                return False
            try:
                self._path(task_id).unlink(missing_ok=True)
            except OSError:
                pass
            return True

    def cleanup(self, retention_days: int | None = None, max_jobs: int | None = None) -> int:
        retention = self.retention_days if retention_days is None else retention_days
        limit = self.max_jobs if max_jobs is None else max_jobs
        cutoff = datetime.now(timezone.utc) - timedelta(days=max(0, retention))
        removed = 0
        with self._lock:
            stale: list[str] = []
            for task_id, record in self._jobs.items():
                if record.get("status") in {"queued", "running"}:
                    continue
                created = _parse_time(record.get("created_at"))
                if created is not None and created < cutoff:
                    stale.append(task_id)
            for task_id in stale:
                self.delete(task_id)
                removed += 1
            finished = [
                task_id
                for task_id, record in self._jobs.items()
                if record.get("status") not in {"queued", "running"}
            ]
            if len(finished) > limit:
                finished.sort(key=lambda tid: self._jobs[tid].get("created_at") or "")
                for task_id in finished[: len(finished) - limit]:
                    self.delete(task_id)
                    removed += 1
        return removed


class JobRunner:
    """单线程（可配）执行器：串行执行推理，支持取消与进度上报。"""

    def __init__(self, store: JobStore, max_workers: int = 1) -> None:
        self.store = store
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)), thread_name_prefix="ppg-job"
        )
        self._lock = threading.Lock()
        self._events: dict[str, threading.Event] = {}
        self._started_at = time.monotonic()
        self._completed = 0

    def submit(self, task_id: str, job: JobCallable) -> None:
        event = threading.Event()
        with self._lock:
            self._events[task_id] = event
        self._executor.submit(self._run, task_id, job, event)

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            event = self._events.get(task_id)
        if event is None:
            return self.store.cancel(task_id)
        event.set()
        return True

    def _run(self, task_id: str, job: JobCallable, event: threading.Event) -> None:
        try:
            if event.is_set():
                self.store.fail(task_id, ErrorCode.CANCELED, "任务已取消。", status="canceled")
                return
            self.store.set_running(task_id)

            def progress(stage: str, current: int, total: int) -> None:
                if event.is_set():
                    return
                self.store.set_progress(task_id, stage, current, total)

            result = job(event, progress)
            if event.is_set():
                self.store.fail(task_id, ErrorCode.CANCELED, "任务已取消。", status="canceled")
                return
            self.store.complete(task_id, result)
        except TaskCanceled:
            self.store.fail(task_id, ErrorCode.CANCELED, "任务已取消。", status="canceled")
        except AppError as exc:
            self.store.fail(task_id, exc.code, exc.message, exc.hint, details=exc.details)
        except Exception as exc:  # noqa: BLE001 - 兜底，避免线程静默退出
            self.store.fail(
                task_id,
                ErrorCode.INTERNAL_ERROR,
                "服务器内部错误。",
                "请查看服务日志。",
            )
        finally:
            with self._lock:
                self._events.pop(task_id, None)
                self._completed += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            active = len(self._events)
        return {
            "active": active,
            "completed": self._completed,
            "uptime_sec": round(time.monotonic() - self._started_at, 1),
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
