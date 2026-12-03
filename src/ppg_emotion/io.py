"""输入解析：CSV / TXT / NPY / NPZ / JSON → 单通道浮点序列 + 可选时间戳/元数据。"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .errors import ErrorCode, InputError, TooLargeError

SUPPORTED_EXTENSIONS = {".csv", ".txt", ".dat", ".tsv", ".npy", ".npz", ".json"}

TIME_NAME_RE = re.compile(r"^(time|timestamp|timestamps|t|sec|secs|seconds|ms|millis|datetime)$", re.I)
SIGNAL_NAME_RE = re.compile(r"(ppg|bvp|ir|infrared|pleth|pulse|value|signal)", re.I)
COMMENT_RE = re.compile(
    r"^(?:#|//|;|%)\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*(-?[0-9]+(?:\.[0-9]+)?)"
)
FS_KEYS = ("fs", "sampling_rate", "samplerate", "sample_rate", "rate", "hz")


@dataclass
class LoadedSignal:
    samples: np.ndarray
    timestamps: np.ndarray | None
    metadata: dict[str, float]
    channel: str | None
    filename: str
    source_format: str
    n_rows_raw: int = 0
    n_rows_dropped: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return int(self.samples.size)


@dataclass
class _Table:
    names: list[str]
    data: np.ndarray  # (n_rows, n_cols) float64，无法解析的单元为 NaN
    header: bool
    delimiter: str | None
    metadata: dict[str, float]
    warnings: list[str]


# --------------------------------------------------------------------------- #
# 公共入口
# --------------------------------------------------------------------------- #
def load_signal(
    path: Path,
    *,
    channel: str | int | None = None,
    max_bytes: int | None = None,
) -> LoadedSignal:
    path = Path(path)
    if not path.exists():
        raise InputError(ErrorCode.INVALID_FILE, f"文件不存在: {path}", "请重新上传。")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise InputError(
            ErrorCode.UNSUPPORTED_FORMAT,
            f"不支持的文件类型: {suffix or '(无扩展名)'}",
            f"支持的扩展名: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )
    if max_bytes is not None and path.stat().st_size > max_bytes:
        raise TooLargeError("文件超过大小限制。", "可先裁剪信号或调大 PPG_MAX_UPLOAD_MB。")

    if suffix in {".npy", ".npz"}:
        return _load_numpy(path, channel)
    if suffix == ".json":
        return _load_json(path, channel)
    return _load_text(path, channel)


# --------------------------------------------------------------------------- #
# 文本表格
# --------------------------------------------------------------------------- #
def _load_text(path: Path, channel: str | int | None) -> LoadedSignal:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    table = _parse_text_table(text)
    return _table_to_signal(table, channel, path, source_format="text")


def _parse_text_table(text: str) -> _Table:
    metadata: dict[str, float] = {}
    body: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = COMMENT_RE.match(stripped)
        if match and not body:
            metadata[match.group(1).lower()] = float(match.group(2))
            continue
        if stripped.startswith(("#", "//", ";", "%")):
            continue
        body.append(line)
    if not body:
        raise InputError(ErrorCode.INVALID_FILE, "文件没有任何数据行。", "请确认上传的是 PPG 数值序列。")

    delimiter = _detect_delimiter(body)
    if delimiter is None:
        rows = [line.split() for line in body]
    else:
        rows = list(csv.reader(body, delimiter=delimiter))
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        raise InputError(ErrorCode.INVALID_FILE, "文件没有任何数据行。", "请确认上传的是 PPG 数值序列。")

    warnings: list[str] = []
    width = max(len(row) for row in rows)
    if any(len(row) != width for row in rows):
        warnings.append("表格各行列数不一致，短行已用空值补齐。")
        rows = [row + [""] * (width - len(row)) for row in rows]

    header = _looks_like_header(rows[0])
    if header:
        names = [cell.strip() or f"col{idx}" for idx, cell in enumerate(rows[0])]
        data_rows = rows[1:]
    else:
        names = [f"col{idx}" for idx in range(width)]
        data_rows = rows
    if not data_rows:
        raise InputError(ErrorCode.INVALID_FILE, "文件只有表头，没有数据。", "")

    data = _rows_to_array(data_rows)
    return _Table(
        names=names,
        data=data,
        header=header,
        delimiter=delimiter,
        metadata=metadata,
        warnings=warnings,
    )


def _detect_delimiter(body: list[str]) -> str | None:
    sample = "\n".join(body[:20])
    counts = {",": sample.count(","), ";": sample.count(";"), "\t": sample.count("\t"), "|": sample.count("|")}
    best = max(counts, key=lambda key: counts[key])
    return best if counts[best] > 0 else None


def _looks_like_header(row: list[str]) -> bool:
    cells = [cell.strip() for cell in row]
    if not any(cells):
        return False
    numeric = 0
    for cell in cells:
        if not cell:
            continue
        try:
            float(cell)
            numeric += 1
        except ValueError:
            return True
    return numeric == 0


def _rows_to_array(rows: list[list[str]]) -> np.ndarray:
    try:
        return np.array(rows, dtype=np.float64)
    except (TypeError, ValueError):
        pass
    data = np.full((len(rows), max(len(row) for row in rows)), np.nan, dtype=np.float64)
    for row_idx, row in enumerate(rows):
        for col_idx, cell in enumerate(row):
            cell = cell.strip()
            if not cell:
                continue
            try:
                data[row_idx, col_idx] = float(cell)
            except ValueError:
                continue
    return data


# --------------------------------------------------------------------------- #
# NPY / NPZ / JSON
# --------------------------------------------------------------------------- #
def _load_numpy(path: Path, channel: str | int | None) -> LoadedSignal:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.keys())
            if not keys:
                raise InputError(ErrorCode.INVALID_FILE, "npz 文件中没有数组。", "")
            key = next((k for k in keys if SIGNAL_NAME_RE.search(k)), keys[0])
            array = archive[key]
            metadata: dict[str, float] = {}
            for candidate in FS_KEYS:
                if candidate in keys:
                    metadata[candidate] = float(np.asarray(archive[candidate]).reshape(-1)[0])
    else:
        array = np.load(path, allow_pickle=False)
        metadata = {}
    samples = _array_to_1d(array)
    return LoadedSignal(
        samples=samples,
        timestamps=None,
        metadata=metadata,
        channel=None,
        filename=path.name,
        source_format="numpy",
        n_rows_raw=int(array.size),
        n_rows_dropped=0,
        warnings=[],
    )


def _load_json(path: Path, channel: str | int | None) -> LoadedSignal:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(ErrorCode.INVALID_FILE, f"JSON 解析失败: {exc}", "") from exc
    if not isinstance(payload, dict):
        raise InputError(ErrorCode.INVALID_FILE, "JSON 顶层必须是对象。", '形如 {"ppg": [...], "fs": 100}')
    key = next(
        (k for k in ("ppg", "signal", "signals", "data", "values", "samples") if k in payload),
        None,
    )
    if key is None:
        raise InputError(
            ErrorCode.INVALID_FILE,
            "JSON 中没有找到 PPG 数组。",
            '可用键: ppg / signal / data / values / samples',
        )
    array = np.asarray(payload[key], dtype=float)
    samples = _array_to_1d(array)
    metadata: dict[str, float] = {}
    for candidate in FS_KEYS:
        if candidate in payload:
            try:
                metadata[candidate] = float(payload[candidate])
            except (TypeError, ValueError):
                pass
    timestamps = None
    ts_key = next((k for k in ("timestamps", "time", "t") if k in payload), None)
    if ts_key is not None:
        try:
            timestamps = np.asarray(payload[ts_key], dtype=float)
        except (TypeError, ValueError):
            timestamps = None
    return LoadedSignal(
        samples=samples,
        timestamps=timestamps,
        metadata=metadata,
        channel=None,
        filename=path.name,
        source_format="json",
        n_rows_raw=int(array.size),
        n_rows_dropped=0,
        warnings=[],
    )


def _array_to_1d(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.dtype == object:
        raise InputError(ErrorCode.INVALID_FILE, "数组包含非数值对象。", "请上传纯数值序列。")
    if array.ndim == 0:
        raise InputError(ErrorCode.INVALID_FILE, "数组维度为 0，无法作为 PPG 序列。", "")
    if array.ndim > 1:
        if array.shape[-1] == 1:
            array = array.reshape(-1)
        elif array.shape[0] == 1:
            array = array.reshape(-1)
        else:
            # 多维数组：取第一列，其余列忽略（本服务只处理单通道 PPG）。
            array = array.reshape(array.shape[0], -1)[:, 0]
    array = np.asarray(array, dtype=np.float64).reshape(-1)
    return array


# --------------------------------------------------------------------------- #
# 表格 → 信号
# --------------------------------------------------------------------------- #
def _table_to_signal(
    table: _Table, channel: str | int | None, path: Path, source_format: str
) -> LoadedSignal:
    data = table.data
    if data.size == 0:
        raise InputError(ErrorCode.INVALID_FILE, "文件没有可解析的数值。", "")
    n_rows = data.shape[0]
    n_cols = data.shape[1]
    names = table.names
    warnings = list(table.warnings)

    numeric_cols = [idx for idx in range(n_cols) if np.isfinite(data[:, idx]).any()]
    if not numeric_cols:
        raise InputError(ErrorCode.INVALID_FILE, "没有找到数值列。", "请确认文件内容为采样数值。")

    time_idx, timestamps = _detect_time_column(data, names, numeric_cols)
    value_idx = _select_channel(data, names, numeric_cols, channel, time_idx)
    values = data[:, value_idx]
    finite_mask = np.isfinite(values)
    dropped = int(n_rows - finite_mask.sum())
    if finite_mask.sum() < 2:
        raise InputError(ErrorCode.INVALID_FILE, "有效采样点少于 2 个。", "")
    if dropped / max(1, n_rows) > 0.10:
        raise InputError(
            ErrorCode.INVALID_FILE,
            f"超过 10% 的采样点无法解析（{dropped}/{n_rows}）。",
            "请检查文件格式；或指定 --channel 选择正确的列。",
        )
    if dropped:
        warnings.append(f"已忽略 {dropped} 个无法解析的采样点。")

    samples = values[finite_mask]
    if timestamps is not None:
        timestamps = timestamps[finite_mask]

    file_meta = {k: v for k, v in table.metadata.items()}
    channel_name = names[value_idx] if value_idx < len(names) else None
    if not table.header:
        channel_name = None
    return LoadedSignal(
        samples=np.ascontiguousarray(samples, dtype=np.float64),
        timestamps=timestamps,
        metadata=file_meta,
        channel=channel_name,
        filename=path.name,
        source_format=source_format,
        n_rows_raw=n_rows,
        n_rows_dropped=dropped,
        warnings=warnings,
    )


def _detect_time_column(
    data: np.ndarray, names: list[str], numeric_cols: list[int]
) -> tuple[int | None, np.ndarray | None]:
    for idx in numeric_cols:
        name = names[idx].strip().lower() if idx < len(names) else ""
        if TIME_NAME_RE.match(name):
            column = data[:, idx]
            finite = np.isfinite(column)
            if finite.sum() >= 3:
                candidate = column[finite]
                diffs = np.diff(candidate)
                if np.all(diffs > 0):
                    return idx, column
    if len(numeric_cols) >= 2:
        first = numeric_cols[0]
        column = data[:, first]
        finite = np.isfinite(column)
        if finite.sum() >= 3:
            candidate = column[finite]
            diffs = np.diff(candidate)
            if np.all(diffs > 0):
                median = float(np.median(diffs))
                if median > 0 and float(np.std(diffs)) / median < 0.05:
                    return first, column
    return None, None


def _select_channel(
    data: np.ndarray,
    names: list[str],
    numeric_cols: list[int],
    channel: str | int | None,
    time_idx: int | None,
) -> int:
    if isinstance(channel, int):
        if 0 <= channel < data.shape[1]:
            return channel
        raise InputError(
            ErrorCode.BAD_CHANNEL,
            f"channel 下标 {channel} 超出范围 0..{data.shape[1] - 1}。",
            _channel_hint(names, numeric_cols, time_idx),
        )
    if isinstance(channel, str) and channel.strip():
        target = channel.strip().lower()
        for idx, name in enumerate(names):
            if name.strip().lower() == target:
                return idx
        raise InputError(
            ErrorCode.BAD_CHANNEL,
            f"没有名为 {channel!r} 的列。",
            _channel_hint(names, numeric_cols, time_idx),
        )

    candidates = [idx for idx in numeric_cols if idx != time_idx]
    if not candidates:
        raise InputError(ErrorCode.BAD_CHANNEL, "除时间列外没有可用的数值列。", "")
    if len(candidates) == 1:
        return candidates[0]
    for idx in candidates:
        name = names[idx] if idx < len(names) else ""
        if SIGNAL_NAME_RE.search(name):
            return idx
    return candidates[0]


def _channel_hint(names: list[str], numeric_cols: list[int], time_idx: int | None) -> str:
    options = [
        f"{idx}:{names[idx]}"
        for idx in numeric_cols
        if idx != time_idx and idx < len(names)
    ]
    if not options:
        return "文件中没有可用的数值列。"
    return "可用列 -> " + ", ".join(options)
