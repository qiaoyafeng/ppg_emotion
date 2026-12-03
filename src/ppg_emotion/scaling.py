"""特征缩放。

上游训练/评估前对特征表做了 MinMax 缩放（``EEVR/Data_files/PPG_labels.csv`` 全为 [0,1]），
但单次记录没有数据集级统计量，因此提供三种模式：

``none``    不缩放（原始物理量纲）
``minmax``  用本次记录所有有效窗口逐特征拟合 MinMax（默认；仅 1 个窗口时退化为 none）
``fixed``   读取 JSON 中给定的逐特征 min/max（适合离线标定后的部署）
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .errors import ErrorCode, InputError


def load_fixed_stats(path: Path) -> dict[str, dict[str, float]]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(ErrorCode.INVALID_FILE, f"fixed scaler 文件读取失败: {exc}", "") from exc
    stats = payload.get("features", payload) if isinstance(payload, dict) else {}
    result: dict[str, dict[str, float]] = {}
    for name, item in stats.items():
        if isinstance(item, dict) and "min" in item and "max" in item:
            try:
                result[str(name)] = {"min": float(item["min"]), "max": float(item["max"])}
            except (TypeError, ValueError):
                continue
    return result


def scale_matrix(
    matrix: np.ndarray,
    feature_names: list[str],
    mode: str,
    fixed_stats: dict[str, dict[str, float]] | None = None,
) -> tuple[np.ndarray, dict]:
    """缩放 ``[n_windows, n_features]`` 矩阵。

    返回 ``(scaled, info)``，``info`` 会写入结果 meta，保证可追溯。
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise InputError(ErrorCode.INVALID_FILE, "特征矩阵维度错误。", "")
    mode = (mode or "none").lower()
    info: dict = {"mode": mode, "degraded": False, "reason": None}

    if mode == "none":
        info["reason"] = "未缩放"
        info["min"] = [None] * matrix.shape[1]
        info["max"] = [None] * matrix.shape[1]
        return matrix.copy(), info

    if mode == "minmax":
        if matrix.shape[0] < 2:
            info.update({"mode": "none", "degraded": True, "reason": "只有一个有效窗口，无法拟合 MinMax"})
            return matrix.copy(), info
        mins = np.min(matrix, axis=0)
        maxs = np.max(matrix, axis=0)
        span = maxs - mins
        span[span == 0] = 1.0
        scaled = (matrix - mins) / span
        info["min"] = [float(v) for v in mins]
        info["max"] = [float(v) for v in maxs]
        return np.clip(scaled, 0.0, 1.0), info

    if mode == "fixed":
        if not fixed_stats:
            info.update({"mode": "none", "degraded": True, "reason": "未提供 fixed scaler 统计量"})
            return matrix.copy(), info
        mins = np.zeros(matrix.shape[1], dtype=np.float64)
        maxs = np.ones(matrix.shape[1], dtype=np.float64)
        missing: list[str] = []
        for idx, name in enumerate(feature_names):
            item = fixed_stats.get(name)
            if item is None:
                missing.append(name)
                continue
            mins[idx] = item["min"]
            maxs[idx] = item["max"]
        span = maxs - mins
        span[span == 0] = 1.0
        scaled = (matrix - mins) / span
        info["min"] = [float(v) for v in mins]
        info["max"] = [float(v) for v in maxs]
        if missing:
            info["degraded"] = True
            info["reason"] = f"{len(missing)} 个特征缺少 fixed 统计量，使用 [0,1] 兜底"
            info["missing_features"] = missing
        return np.clip(scaled, 0.0, 1.0), info

    raise InputError(
        ErrorCode.BAD_SCALER,
        f"未知的 scaler 模式: {mode}",
        "可选: none / minmax / fixed",
    )
