"""任务存储与执行器测试。"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ppg_emotion.jobs import JobRunner, JobStore


def _store(tmp_path) -> JobStore:
    return JobStore(Path(tmp_path) / "jobs")


def test_new_id_contains_type_and_timestamp(tmp_path):
    store = _store(tmp_path)
    task_id = store.new_id()
    assert re.fullmatch(r"ppge_\d{8}T\d{6}_[0-9a-f]{32}", task_id)


def test_store_roundtrip(tmp_path):
    store = _store(tmp_path)
    task_id = store.new_id()
    store.create(task_id, request={"filename": "a.csv"})
    record = store.get(task_id)
    assert record["status"] == "queued"
    assert record["request"]["filename"] == "a.csv"

    store.set_running(task_id)
    store.complete(task_id, {"ok": True})
    record = store.get(task_id)
    assert record["status"] == "succeeded"
    assert record["result"] == {"ok": True}
    assert record["finished_at"]


def test_store_persists_across_instances(tmp_path):
    store = _store(tmp_path)
    task_id = store.new_id()
    store.create(task_id)
    store.set_running(task_id)
    store.complete(task_id, {"value": 42})

    reloaded = JobStore(Path(tmp_path) / "jobs")
    assert reloaded.get(task_id)["result"] == {"value": 42}


def test_running_job_marked_failed_after_restart(tmp_path):
    store = _store(tmp_path)
    task_id = store.new_id()
    store.create(task_id)
    store.set_running(task_id)

    reloaded = JobStore(Path(tmp_path) / "jobs")
    record = reloaded.get(task_id)
    assert record["status"] == "failed"
    assert record["error"]["code"] == "INTERNAL_ERROR"


def test_progress_updates(tmp_path):
    store = _store(tmp_path)
    task_id = store.new_id()
    store.create(task_id)
    store.set_running(task_id)
    store.set_progress(task_id, "features", 2, 9)
    assert store.get(task_id)["progress"] == {"stage": "features", "current": 2, "total": 9}


def test_cleanup_by_age_and_count(tmp_path):
    store = _store(tmp_path)
    old = store.new_id()
    store.create(old)
    store.complete(old, {})
    record = store._jobs[old]
    record["created_at"] = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat(timespec="seconds")
    store._persist(old)

    assert store.cleanup(retention_days=7, max_jobs=200) >= 1
    assert store.get(old) is None

    for _ in range(5):
        task_id = store.new_id()
        store.create(task_id)
        store.complete(task_id, {})
    removed = store.cleanup(retention_days=7, max_jobs=2)
    assert removed >= 3
    assert len(store.list_recent(100)) <= 2


def test_delete_removes_file(tmp_path):
    store = _store(tmp_path)
    task_id = store.new_id()
    store.create(task_id)
    assert (Path(tmp_path) / "jobs" / f"{task_id}.json").exists()
    assert store.delete(task_id) is True
    assert store.get(task_id) is None
    assert not (Path(tmp_path) / "jobs" / f"{task_id}.json").exists()


def test_runner_completes_job(tmp_path):
    store = _store(tmp_path)
    runner = JobRunner(store, max_workers=1)
    task_id = store.new_id()
    store.create(task_id)

    runner.submit(task_id, lambda cancel, progress: {"done": True})
    _wait_for(store, task_id)
    record = store.get(task_id)
    assert record["status"] == "succeeded"
    assert record["result"] == {"done": True}
    runner.shutdown()


def test_runner_marks_failure(tmp_path):
    from ppg_emotion.errors import InputError

    store = _store(tmp_path)
    runner = JobRunner(store, max_workers=1)
    task_id = store.new_id()
    store.create(task_id)

    def job(cancel, progress):
        raise InputError("TOO_SHORT", "太短了", "再长一点")

    runner.submit(task_id, job)
    _wait_for(store, task_id)
    record = store.get(task_id)
    assert record["status"] == "failed"
    assert record["error"]["code"] == "TOO_SHORT"
    runner.shutdown()


def test_runner_cancel_running(tmp_path):
    from ppg_emotion.errors import TaskCanceled

    store = _store(tmp_path)
    runner = JobRunner(store, max_workers=1)
    task_id = store.new_id()
    store.create(task_id)

    def job(cancel, progress):
        for _ in range(2000):
            if cancel.is_set():
                raise TaskCanceled("canceled by test")
            progress("features", 1, 2)
            time.sleep(0.005)
        return {"should": "not finish"}

    runner.submit(task_id, job)
    time.sleep(0.05)
    runner.cancel(task_id)
    _wait_for(store, task_id)
    record = store.get(task_id)
    assert record["status"] == "canceled"
    runner.shutdown()


def _wait_for(store: JobStore, task_id: str, timeout: float = 10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        record = store.get(task_id)
        if record and record["status"] in {"succeeded", "failed", "canceled"}:
            return record
        time.sleep(0.02)
    raise AssertionError("job did not finish in time")
