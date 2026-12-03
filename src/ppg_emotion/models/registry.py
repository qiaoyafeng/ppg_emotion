"""模型注册表：发现权重、推断结构、加载、缓存。"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from ..config import Settings
from ..constants import FEATURE_ORDER_BY_DIM
from ..errors import ErrorCode, WeightsError
from .clsp import CLSPModel, build_text_config
from .prompts import labels_for, prompts_for

#: DistilBERT-base 使用 12 个注意力头（6 层）。
DEFAULT_N_HEADS = 12
_MODEL_ORDER = ("four_class", "valence", "arousal")
_TEXT_PREFIX = "text_encoder."


@dataclass
class ModelSpec:
    name: str
    path: Path
    input_dim: int
    output_dim: int
    text_hidden: int
    text_layers: int
    text_heads: int
    text_ffn: int
    vocab_size: int
    max_position: int
    projection_dim: int
    feature_order: list[str]
    sha256: str | None = None
    is_dev: bool = False


@dataclass
class LoadedModel:
    spec: ModelSpec
    model: CLSPModel
    tokenizer: Any
    text_embeddings: torch.Tensor
    labels: list[str]
    device: torch.device
    warnings: list[str] = field(default_factory=list)

    @property
    def feature_dim(self) -> int:
        return self.spec.input_dim

    @property
    def feature_order(self) -> list[str]:
        return self.spec.feature_order

    def describe(self) -> dict:
        return {
            "name": self.spec.name,
            "model_file": self.spec.path.name,
            "feature_dim": self.spec.input_dim,
            "output_dim": self.spec.output_dim,
            "text_hidden": self.spec.text_hidden,
            "text_layers": self.spec.text_layers,
            "text_heads": self.spec.text_heads,
            "projection_dim": self.spec.projection_dim,
            "device": str(self.device.type),
            "prompts": list(prompts_for(self.spec.name)),
            "labels": list(self.labels),
            "is_dev": self.spec.is_dev,
            "sha256": self.spec.sha256,
        }


# --------------------------------------------------------------------------- #
# 权重读取
# --------------------------------------------------------------------------- #
def _load_state_dict(path: Path, allow_unsafe: bool) -> dict[str, torch.Tensor]:
    if not path.exists():
        raise WeightsError(
            ErrorCode.WEIGHTS_NOT_FOUND,
            "未找到权重文件。",
            "请准备预训练权重后重试。",
        )
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - 兼容旧格式检查点
        if not allow_unsafe:
            raise WeightsError(
                ErrorCode.WEIGHTS_INVALID,
                f"权重反序列化失败: {exc}",
                "如确认文件可信，可设置 PPG_ALLOW_UNSAFE_LOAD=1 后重试。",
            ) from exc
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc2:  # noqa: BLE001
            raise WeightsError(
                ErrorCode.WEIGHTS_INVALID, "权重读取失败。", "请重新准备权重文件。"
            ) from exc2

    for wrapper in ("state_dict", "model"):
        if isinstance(payload, dict) and isinstance(payload.get(wrapper), dict):
            payload = payload[wrapper]
            break
    if not isinstance(payload, dict):
        raise WeightsError(ErrorCode.WEIGHTS_INVALID, "权重文件不是 state_dict。", "")

    normalized: dict[str, torch.Tensor] = {}
    for key, value in payload.items():
        if not isinstance(value, torch.Tensor):
            continue
        name = str(key)
        if name.startswith("module."):
            name = name[len("module.") :]
        if name.startswith("encoder."):
            name = "ppg_encoder." + name[len("encoder.") :]
        elif name.startswith("signal_encoder."):
            name = "ppg_encoder." + name[len("signal_encoder.") :]
        normalized[name] = value
    if not normalized:
        raise WeightsError(ErrorCode.WEIGHTS_INVALID, "权重文件里没有张量。", "")
    return normalized


def _has_text_encoder(state: dict[str, torch.Tensor]) -> bool:
    return any(key.startswith(_TEXT_PREFIX) for key in state)


def _infer_spec(name: str, path: Path, state: dict[str, torch.Tensor], *, is_dev: bool) -> ModelSpec:
    head = "ppg_encoder.layer1.0.weight"
    if head not in state:
        raise WeightsError(
            ErrorCode.WEIGHTS_INVALID,
            "权重文件缺少必要的 PPG 编码器层。",
            "请确认放置的是正确的权重文件。",
        )
    input_dim = int(state[head].shape[1])
    if input_dim not in FEATURE_ORDER_BY_DIM:
        raise WeightsError(
            ErrorCode.WEIGHTS_INVALID,
            "权重文件的特征维度不受支持。",
            "请确认使用的是 PPG 权重文件。",
        )
    output_dim = 1
    if "ppg_encoder.output_layer.weight" in state:
        output_dim = int(state["ppg_encoder.output_layer.weight"].shape[0])

    word_key = "text_encoder.model.embeddings.word_embeddings.weight"
    if word_key not in state:
        raise WeightsError(
            ErrorCode.WEIGHTS_INVALID,
            "权重文件缺少文本编码器权重。",
            "请确认使用的是完整检查点。",
        )
    position_key = "text_encoder.model.embeddings.position_embeddings.weight"
    if position_key not in state:
        raise WeightsError(
            ErrorCode.WEIGHTS_INVALID,
            "权重文件缺少位置编码权重。",
            "权重可能来自不同结构的文本编码器。",
        )
    vocab_size, text_hidden = (int(v) for v in state[word_key].shape)
    max_position = int(state[position_key].shape[0])

    layer_ids: set[int] = set()
    for key in state:
        if key.startswith("text_encoder.model.transformer.layer."):
            parts = key.split(".")
            if len(parts) > 4:
                try:
                    layer_ids.add(int(parts[4]))
                except ValueError:
                    continue
    text_layers = max(layer_ids) + 1 if layer_ids else 6

    ffn_key = "text_encoder.model.transformer.layer.0.ffn.lin1.weight"
    text_ffn = int(state[ffn_key].shape[0]) if ffn_key in state else text_hidden * 4

    projection_dim = 100
    projection_key = "text_projection.projection.weight"
    if projection_key in state:
        projection_dim = int(state[projection_key].shape[0])

    return ModelSpec(
        name=name,
        path=path,
        input_dim=input_dim,
        output_dim=output_dim,
        text_hidden=text_hidden,
        text_layers=text_layers,
        text_heads=DEFAULT_N_HEADS,
        text_ffn=text_ffn,
        vocab_size=vocab_size,
        max_position=max_position,
        projection_dim=projection_dim,
        feature_order=list(FEATURE_ORDER_BY_DIM[input_dim]),
        is_dev=is_dev,
    )


def _read_n_heads(hf_dir: Path) -> int:
    config_path = Path(hf_dir) / "config.json"
    if not config_path.exists():
        return DEFAULT_N_HEADS
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        heads = int(payload.get("n_heads", DEFAULT_N_HEADS))
        return heads if heads > 0 else DEFAULT_N_HEADS
    except (OSError, ValueError, json.JSONDecodeError):
        return DEFAULT_N_HEADS


def _load_tokenizer(hf_dir: Path) -> Any:
    candidates: list[tuple[str, bool]] = []
    if Path(hf_dir).exists():
        candidates.append((str(hf_dir), True))
    candidates.append(("distilbert-base-uncased", False))
    errors: list[str] = []
    for candidate, local_only in candidates:
        try:
            return AutoTokenizer.from_pretrained(candidate, local_files_only=local_only)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{candidate}: {exc}")
    raise WeightsError(
        ErrorCode.WEIGHTS_NOT_FOUND,
        "无法加载 DistilBERT tokenizer。",
        "请运行 python scripts/fetch_hf_assets.py 预置离线 tokenizer，或配置 PPG_HF_DIR。",
        details={"errors": errors},
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_model(spec: ModelSpec) -> CLSPModel:
    config = build_text_config(
        vocab_size=spec.vocab_size,
        max_position_embeddings=spec.max_position,
        dim=spec.text_hidden,
        n_layers=spec.text_layers,
        n_heads=spec.text_heads,
        hidden_dim=spec.text_ffn,
    )
    return CLSPModel(
        input_dim=spec.input_dim,
        text_config=config,
        output_dim=spec.output_dim,
        projection_dim=spec.projection_dim,
    )


def _resolve_device(device: str) -> torch.device:
    requested = (device or "cpu").lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _looks_like_dev(weights_dir: Path) -> bool:
    weights_dir = Path(weights_dir)
    return (weights_dir / "DEV_WEIGHTS").exists() or weights_dir.name in {"weights_dev", "dev_weights"}


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #
class ModelRegistry:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._models: dict[str, LoadedModel] = {}
        self._errors: dict[str, str] = {}
        self._warnings: list[str] = []
        self._lock = threading.Lock()
        self._loaded = False
        self._tokenizer_error: str | None = None
        self._device = _resolve_device(settings.device)

    # -- 状态 ----------------------------------------------------------- #
    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def ready(self) -> bool:
        self.load_all()
        return all(name in self._models for name in _MODEL_ORDER)

    def get(self, name: str) -> LoadedModel:
        self.load_all()
        if name not in self._models:
            raise WeightsError(
                ErrorCode.WEIGHTS_NOT_FOUND,
                "推理服务未就绪，请稍后重试。",
                "",
            )
        return self._models[name]

    def all_models(self) -> dict[str, LoadedModel]:
        self.load_all()
        return dict(self._models)

    def status(self, block: bool = False) -> dict:
        """返回模型状态。``block=False`` 时若正在加载则立即返回 ``loading``。"""
        if not self._loaded:
            if block:
                self.load_all()
            elif self._lock.acquire(blocking=False):
                try:
                    if not self._loaded:
                        self._load_locked()
                finally:
                    self._lock.release()
        if not self._loaded:
            return {
                "ready": False,
                "loading": True,
                "device": str(self._device.type),
                "weights_dir": str(self.settings.weights_dir),
                "allow_dev_weights": self.settings.allow_dev_weights,
                "models": {},
                "errors": {},
                "warnings": ["模型正在后台加载"],
                "tokenizer_error": None,
            }
        return {
            "ready": all(name in self._models for name in _MODEL_ORDER),
            "loading": False,
            "device": str(self._device.type),
            "weights_dir": str(self.settings.weights_dir),
            "allow_dev_weights": self.settings.allow_dev_weights,
            "models": {name: self._models[name].describe() for name in self._models},
            "errors": dict(self._errors),
            "warnings": list(self._warnings),
            "tokenizer_error": self._tokenizer_error,
        }

    # -- 加载 ----------------------------------------------------------- #
    def load_all(self, force: bool = False) -> None:
        with self._lock:
            if self._loaded and not force:
                return
            self._load_locked()

    def _load_locked(self) -> None:
        try:
            self._load_impl()
        finally:
            # 只有真正加载结束（成功或逐模型失败）后才标记完成，
            # 否则 /health 会在加载过程中误报 ready=False / loading=False。
            self._loaded = True

    def _load_impl(self) -> None:
        self._models.clear()
        self._errors.clear()
        self._warnings.clear()
        self._tokenizer_error = None
        self._device = _resolve_device(self.settings.device)

        if _looks_like_dev(self.settings.weights_dir) and not self.settings.allow_dev_weights:
            reason = (
                "检测到开发权重目录，但未设置 PPG_ALLOW_DEV_WEIGHTS=1；"
                "随机初始化权重不会产生有意义的结果。"
            )
            for name in _MODEL_ORDER:
                self._errors[name] = reason
            return

        if self.settings.torch_threads > 0:
            torch.set_num_threads(self.settings.torch_threads)

        tokenizer: Any = None
        try:
            tokenizer = _load_tokenizer(self.settings.hf_dir)
        except WeightsError as exc:
            self._tokenizer_error = exc.message

        states: dict[str, dict[str, torch.Tensor]] = {}
        paths: dict[str, Path] = {}
        for name in _MODEL_ORDER:
            filename = self.settings.model_file_map.get(name)
            if not filename:
                self._errors[name] = "配置中缺少权重文件名"
                continue
            path = Path(self.settings.weights_dir) / filename
            paths[name] = path
            try:
                states[name] = _load_state_dict(path, self.settings.allow_unsafe_load)
            except WeightsError as exc:
                self._errors[name] = exc.message
            except Exception as exc:  # noqa: BLE001
                self._errors[name] = f"{type(exc).__name__}: {exc}"

        if tokenizer is None:
            for name in _MODEL_ORDER:
                self._errors.setdefault(name, self._tokenizer_error or "tokenizer 未就绪")
            return

        # 文本编码器只保留一份即可：优先 valence，其次其它。
        text_source = next(
            (name for name in ("valence", "four_class", "arousal") if _has_text_encoder(states.get(name, {}))),
            None,
        )
        text_state = (
            {key: value for key, value in states[text_source].items() if key.startswith(_TEXT_PREFIX)}
            if text_source
            else {}
        )

        for name in _MODEL_ORDER:
            state = states.get(name)
            path = paths.get(name)
            if state is None or path is None:
                continue
            try:
                warnings: list[str] = []
                if not _has_text_encoder(state) and text_state:
                    state = {**state, **text_state}
                    warnings.append("该检查点缺少文本编码器，已从其它检查点补齐。")
                self._load_single(name, path, state, tokenizer, warnings)
            except WeightsError as exc:
                self._errors[name] = exc.message
            except Exception as exc:  # noqa: BLE001
                self._errors[name] = f"{type(exc).__name__}: {exc}"

    def _load_single(
        self,
        name: str,
        path: Path,
        state: dict[str, torch.Tensor],
        tokenizer: Any,
        warnings: list[str],
    ) -> None:
        is_dev = _looks_like_dev(self.settings.weights_dir)
        spec = _infer_spec(name, path, state, is_dev=is_dev)
        spec.text_heads = _read_n_heads(self.settings.hf_dir)
        model = _build_model(spec)
        expected = model.state_dict()
        filtered = {key: value for key, value in state.items() if key in expected}
        critical_missing = [
            key
            for key in expected
            if key not in filtered
            and key.startswith(("ppg_encoder.", "text_encoder.", "text_projection."))
        ]
        if critical_missing:
            raise WeightsError(
                ErrorCode.WEIGHTS_INVALID,
                "权重文件缺少关键张量。",
                "请确认使用的是完整的 PPG 零样本权重文件。",
            )
        try:
            # 过滤掉训练期额外参数（如 logit_scale），其余严格按形状加载。
            model.load_state_dict(filtered, strict=False)
        except RuntimeError as exc:
            raise WeightsError(
                ErrorCode.WEIGHTS_INVALID,
                "权重文件结构不匹配。",
                "请确认使用的是 PPG 零样本权重文件。",
            ) from exc
        model.to(self._device)
        model.eval()
        try:
            spec.sha256 = _sha256(path)
        except OSError:
            spec.sha256 = None

        prompts = prompts_for(name)
        text_embeddings = model.encode_prompts(tokenizer, prompts, self._device)
        self._models[name] = LoadedModel(
            spec=spec,
            model=model,
            tokenizer=tokenizer,
            text_embeddings=text_embeddings,
            labels=labels_for(name),
            device=self._device,
            warnings=warnings,
        )
        self._warnings.extend(f"{name}: {item}" for item in warnings)
