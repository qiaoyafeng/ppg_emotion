"""PPG 情绪推理服务：上传单通道 PPG，返回四象限与 Valence / Arousal 预测。"""

from __future__ import annotations

from .constants import APP_NAME, APP_VERSION

__version__ = APP_VERSION

__all__ = ["APP_NAME", "APP_VERSION", "__version__"]
