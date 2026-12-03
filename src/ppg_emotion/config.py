"""运行配置：全部可用 ``PPG_*`` 环境变量覆盖。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_str(name, "1" if default else "0").lower()
    return raw in {"1", "true", "yes", "on"}


def _env_float_list(name: str, default: tuple[float, ...]) -> tuple[float, ...]:
    raw = os.environ.get(name)
    if not raw:
        return default
    values: list[float] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(float(part))
        except ValueError:
            continue
    return tuple(values) or default


def _env_str_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def default_project_root() -> Path:
    """项目根目录：优先 ``PPG_HOME``，否则按 ``src`` 布局上溯两层。"""
    override = os.environ.get("PPG_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    home: Path
    data_dir: Path
    weights_dir: Path
    hf_dir: Path

    # 运行环境
    device: str = "cpu"
    torch_threads: int = 4
    max_workers: int = 1
    cors_origins: tuple[str, ...] = ()

    # 服务监听
    host: str = "127.0.0.1"
    port: int = 8000

    # 输入限制
    max_upload_mb: float = 50.0
    max_duration_sec: float = 1800.0

    # 采样率
    default_fs: float = 100.0
    target_fs: float = 100.0
    resample: bool = True
    fs_min: float = 25.0
    fs_max: float = 2000.0
    fs_candidates: tuple[float, ...] = (25, 50, 64, 100, 125, 128, 200, 250, 256, 500, 1000)
    fs_ambiguity_margin: float = 0.05

    # 分段
    window_sec: float = 60.0
    hop_sec: float = 30.0
    min_window_sec: float = 30.0

    # 特征缩放
    default_scaler: str = "minmax"
    fixed_scaler_path: Path | None = None

    # 权重安全开关
    allow_dev_weights: bool = False
    allow_unsafe_load: bool = False

    # 任务保留
    retention_days: int = 7
    max_jobs: int = 200

    # 模型文件名
    model_files: tuple[tuple[str, str], ...] = field(
        default=(
            ("four_class", "best_ppg_four_class_model.pt"),
            ("valence", "best_ppg_valence_category_42.pt"),
            ("arousal", "best_ppg_arousal_category_42.pt"),
        )
    )

    @classmethod
    def from_env(cls) -> "Settings":
        home = default_project_root()
        data_dir = Path(_env_str("PPG_DATA_DIR", str(home / "data"))).expanduser()
        weights_dir = Path(_env_str("PPG_WEIGHTS_DIR", str(home / "models" / "weights"))).expanduser()
        hf_dir = Path(
            _env_str("PPG_HF_DIR", str(home / "models" / "hf" / "distilbert-base-uncased"))
        ).expanduser()
        fixed = os.environ.get("PPG_FIXED_SCALER_PATH")
        merged: dict[str, str] = {
            "four_class": "best_ppg_four_class_model.pt",
            "valence": "best_ppg_valence_category_42.pt",
            "arousal": "best_ppg_arousal_category_42.pt",
        }
        for entry in _env_str_list("PPG_MODEL_FILES", ()):
            if ":" in entry:
                name, filename = entry.split(":", 1)
                merged[name.strip()] = filename.strip()

        return cls(
            home=home,
            data_dir=data_dir,
            weights_dir=weights_dir,
            hf_dir=hf_dir,
            device=_env_str("PPG_DEVICE", "cpu").lower(),
            torch_threads=_env_int("PPG_TORCH_THREADS", 4),
            max_workers=max(1, _env_int("PPG_MAX_WORKERS", 1)),
            cors_origins=_env_str_list("PPG_CORS_ORIGINS", ()),
            host=_env_str("PPG_HOST", "127.0.0.1"),
            port=_env_int("PPG_PORT", 8000),
            max_upload_mb=_env_float("PPG_MAX_UPLOAD_MB", 50.0),
            max_duration_sec=_env_float("PPG_MAX_DURATION_SEC", 1800.0),
            default_fs=_env_float("PPG_DEFAULT_FS", 100.0),
            target_fs=_env_float("PPG_TARGET_FS", 100.0),
            resample=_env_bool("PPG_RESAMPLE", True),
            fs_min=_env_float("PPG_FS_MIN", 25.0),
            fs_max=_env_float("PPG_FS_MAX", 2000.0),
            fs_candidates=_env_float_list(
                "PPG_FS_CANDIDATES", (25, 50, 64, 100, 125, 128, 200, 250, 256, 500, 1000)
            ),
            fs_ambiguity_margin=_env_float("PPG_FS_AMBIGUITY_MARGIN", 0.05),
            window_sec=_env_float("PPG_WINDOW_SEC", 60.0),
            hop_sec=_env_float("PPG_HOP_SEC", 30.0),
            min_window_sec=_env_float("PPG_MIN_WINDOW_SEC", 30.0),
            default_scaler=_env_str("PPG_DEFAULT_SCALER", "minmax").lower(),
            fixed_scaler_path=Path(fixed).expanduser() if fixed else None,
            allow_dev_weights=_env_bool("PPG_ALLOW_DEV_WEIGHTS", False),
            allow_unsafe_load=_env_bool("PPG_ALLOW_UNSAFE_LOAD", False),
            retention_days=_env_int("PPG_TASK_RETENTION_DAYS", 7),
            max_jobs=_env_int("PPG_MAX_JOBS", 200),
            model_files=tuple(merged.items()),
        )

    # ------------------------------------------------------------------ #
    @property
    def model_file_map(self) -> dict[str, str]:
        return dict(self.model_files)

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def synthetic_dir(self) -> Path:
        return self.data_dir / "synthetic"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.uploads_dir, self.jobs_dir, self.synthetic_dir):
            path.mkdir(parents=True, exist_ok=True)

    def describe(self) -> dict:
        return {
            "home": str(self.home),
            "data_dir": str(self.data_dir),
            "weights_dir": str(self.weights_dir),
            "hf_dir": str(self.hf_dir),
            "device": self.device,
            "target_fs": self.target_fs,
            "resample": self.resample,
            "window_sec": self.window_sec,
            "hop_sec": self.hop_sec,
            "min_window_sec": self.min_window_sec,
            "default_scaler": self.default_scaler,
            "allow_dev_weights": self.allow_dev_weights,
            "model_files": self.model_file_map,
        }
