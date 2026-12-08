"""推理编排：解析 → 采样率 → 重采样 → 分段 → 特征 → 缩放 → 三模型 → 聚合 → 映射。"""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .config import Settings
from .constants import FEATURE_ORDER_37
from .errors import ErrorCode, InputError, TaskCanceled, WeightsError
from .features import extract_window_features
from .io import LoadedSignal
from .mapping import binary_quadrant, mapped_emotion, quadrant_payload
from .models.registry import LoadedModel, ModelRegistry
from .preprocess import make_windows, slice_signal
from .sampling import resolve_fs, resample_to
from .scaling import load_fixed_stats, scale_matrix

ProgressCallback = Callable[[str, int, int], None]


@dataclass
class AnalyzeParams:
    fs: float | str | None = None
    target_fs: float | None = None
    resample: bool | None = None
    window_sec: float | None = None
    hop_sec: float | None = None
    min_window_sec: float | None = None
    scaler: str | None = None
    channel: str | int | None = None


class EmotionAnalyzer:
    """把一段 PPG 变成结构化的情绪推理结果。"""

    def __init__(self, registry: ModelRegistry, settings: Settings) -> None:
        self.registry = registry
        self.settings = settings
        self._infer_lock = threading.Lock()
        self._fixed_stats = (
            load_fixed_stats(settings.fixed_scaler_path) if settings.fixed_scaler_path else None
        )

    # ------------------------------------------------------------------ #
    def analyze(
        self,
        loaded: LoadedSignal,
        params: AnalyzeParams | None = None,
        *,
        progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        params = params or AnalyzeParams()
        _report(progress, "prepare", 0, 1)
        _check_cancel(cancel_event)

        # 1) 采样率决策 -------------------------------------------------- #
        fs_decision = resolve_fs(
            params.fs,
            loaded.metadata,
            loaded.timestamps,
            loaded.samples,
            self.settings,
        )
        target_fs = float(params.target_fs or self.settings.target_fs)
        do_resample = self.settings.resample if params.resample is None else bool(params.resample)
        signal = loaded.samples
        ratio: str | None = None
        if do_resample and abs(fs_decision.fs_input - target_fs) > 1e-9:
            signal, ratio = resample_to(signal, fs_decision.fs_input, target_fs)
        effective_fs = target_fs if (do_resample and ratio) else fs_decision.fs_input

        duration = signal.size / effective_fs
        if duration > self.settings.max_duration_sec:
            raise InputError(
                ErrorCode.TOO_LONG,
                f"信号时长 {duration:.1f}s 超过上限 {self.settings.max_duration_sec:.0f}s。",
                "请裁剪信号，或调大 PPG_MAX_DURATION_SEC。",
            )

        # 2) 分段 -------------------------------------------------------- #
        window_sec = float(params.window_sec or self.settings.window_sec)
        hop_sec = float(params.hop_sec or self.settings.hop_sec)
        min_window_sec = float(params.min_window_sec or self.settings.min_window_sec)
        windows = make_windows(signal.size, effective_fs, window_sec, hop_sec, min_window_sec)
        _report(progress, "windows", 1, 1)

        # 3) 特征 -------------------------------------------------------- #
        feature_rows: list[np.ndarray] = []
        window_meta: list[dict[str, Any]] = []
        for idx, window in enumerate(windows):
            _check_cancel(cancel_event)
            features = extract_window_features(
                slice_signal(signal, window), effective_fs, FEATURE_ORDER_37
            )
            feature_rows.append(features.values)
            window_meta.append(
                {
                    "index": window.index,
                    "start_sec": round(window.start_sec, 3),
                    "end_sec": round(window.end_sec, 3),
                    "duration_sec": round(window.duration_sec, 3),
                    "valid": bool(features.valid),
                    "quality_reason": features.quality_reason,
                    "bpm": round(float(features.bpm), 3),
                    "n_peaks": int(features.n_peaks),
                }
            )
            _report(progress, "features", idx + 1, len(windows))

        matrix = np.vstack(feature_rows)
        valid_mask = np.array([item["valid"] for item in window_meta], dtype=bool)
        valid_indices = np.flatnonzero(valid_mask)
        if valid_indices.size == 0:
            reasons = Counter(
                item["quality_reason"] or "未记录原因" for item in window_meta
            )
            raise InputError(
                ErrorCode.NO_VALID_WINDOWS,
                "没有任何窗口通过质量检查，无法推理。",
                "请确认信号为 PPG、采样率正确、且信号中有足够清晰的心跳；"
                "窗口级原因见 details.quality_reasons。",
                details={"window_count": len(window_meta), "quality_reasons": dict(reasons)},
            )

        # 4) 缩放 -------------------------------------------------------- #
        scaler_mode = (params.scaler or self.settings.default_scaler).lower()
        scaled, scaler_info = scale_matrix(
            matrix[valid_indices], FEATURE_ORDER_37, scaler_mode, self._fixed_stats
        )

        # 5) 三个模型前向 ------------------------------------------------ #
        models = self.registry.all_models()
        missing = [name for name in ("four_class", "valence", "arousal") if name not in models]
        if missing:
            raise WeightsError(
                ErrorCode.WEIGHTS_NOT_FOUND,
                "推理服务未就绪，请稍后重试。",
                "",
            )

        model_outputs: dict[str, dict[str, Any]] = {}
        with self._infer_lock:
            for name in ("four_class", "valence", "arousal"):
                loaded_model = models[name]
                indices = [FEATURE_ORDER_37.index(feature) for feature in loaded_model.feature_order]
                tensor = _to_tensor(scaled[:, indices], loaded_model.device)
                logits, probs = self._forward(loaded_model, tensor)
                _check_cancel(cancel_event)
                model_outputs[name] = _aggregate_model(name, logits, probs, loaded_model.labels)
        _report(progress, "inference", 1, 1)

        # 6) 结果组装（只输出最终结论） ---------------------------------- #
        four_index = int(model_outputs["four_class"]["class_index"])
        valence_high = bool(model_outputs["valence"]["prob_high"] > 0.5)
        arousal_high = bool(model_outputs["arousal"]["prob_high"] > 0.5)
        agreement = binary_quadrant(valence_high, arousal_high)["index"] == four_index

        result: dict[str, Any] = {
            "emotion": mapped_emotion(four_index),
            "quadrant": quadrant_payload(four_index),
            "valence": {
                "label": "positive" if valence_high else "negative",
                "label_zh": "正效价" if valence_high else "负效价",
                "prob_high": model_outputs["valence"]["prob_high"],
                "prob_low": model_outputs["valence"]["prob_low"],
            },
            "arousal": {
                "label": "high" if arousal_high else "low",
                "label_zh": "高唤醒" if arousal_high else "低唤醒",
                "prob_high": model_outputs["arousal"]["prob_high"],
                "prob_low": model_outputs["arousal"]["prob_low"],
            },
            "confidence": model_outputs["four_class"]["confidence"],
            "agreement": agreement,
        }
        _report(progress, "done", 1, 1)
        return result

    # ------------------------------------------------------------------ #
    def _forward(
        self, loaded_model: LoadedModel, features
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        text_embeddings = loaded_model.text_embeddings.to(loaded_model.device)
        with torch.inference_mode():
            logits = loaded_model.model.similarity(features, text_embeddings)
            probs = torch.softmax(logits, dim=1)
        return (
            logits.detach().to("cpu", dtype=torch.float32).numpy(),
            probs.detach().to("cpu", dtype=torch.float32).numpy(),
        )


def _to_tensor(array: np.ndarray, device):
    import torch

    return torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32, device=device)


def _aggregate_model(
    name: str, logits: np.ndarray, probs: np.ndarray, labels: list[str]
) -> dict[str, Any]:
    mean_probs = probs.mean(axis=0)
    mean_logits = logits.mean(axis=0)
    class_index = int(np.argmax(mean_probs))
    payload: dict[str, Any] = {
        "class_index": class_index,
        "label": labels[class_index],
        "confidence": round(float(mean_probs[class_index]), 6),
        "logits": [round(float(v), 6) for v in mean_logits],
        "probabilities": [round(float(v), 6) for v in mean_probs],
        "labels": list(labels),
    }
    if name in {"valence", "arousal"}:
        # 提示词顺序为 [high, low]
        payload["prob_high"] = round(float(mean_probs[0]), 6)
        payload["prob_low"] = round(float(mean_probs[1]), 6)
        payload["probabilities"] = {
            "high": payload["prob_high"],
            "low": payload["prob_low"],
        }
    else:
        payload["probabilities"] = {
            labels[idx]: round(float(mean_probs[idx]), 6) for idx in range(len(labels))
        }
    return payload


def _report(callback: ProgressCallback | None, stage: str, current: int, total: int) -> None:
    if callback is None:
        return
    try:
        callback(stage, current, total)
    except Exception:  # noqa: BLE001 - 进度回调不能影响推理
        pass


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise TaskCanceled("任务已取消")
