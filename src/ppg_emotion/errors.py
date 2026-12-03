"""统一错误类型与错误码。

API 层只依赖 ``AppError``，把它转换成 ``{"status": "failed", "error": {...}}``。
"""

from __future__ import annotations

from typing import Any


class ErrorCode:
    INVALID_FILE = "INVALID_FILE"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    TOO_SHORT = "TOO_SHORT"
    TOO_LONG = "TOO_LONG"
    TOO_LARGE = "TOO_LARGE"
    BAD_FS = "BAD_FS"
    BAD_CHANNEL = "BAD_CHANNEL"
    BAD_SCALER = "BAD_SCALER"
    NO_VALID_WINDOWS = "NO_VALID_WINDOWS"
    FEATURE_EXTRACTION_FAILED = "FEATURE_EXTRACTION_FAILED"
    WEIGHTS_NOT_FOUND = "WEIGHTS_NOT_FOUND"
    WEIGHTS_INVALID = "WEIGHTS_INVALID"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    CANCELED = "CANCELED"


class AppError(Exception):
    """带错误码、提示与 HTTP 状态的业务异常。"""

    def __init__(
        self,
        code: str,
        message: str,
        hint: str = "",
        http_status: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.http_status = http_status
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
        }
        if self.details:
            payload["details"] = self.details
        return payload


class InputError(AppError):
    def __init__(self, code: str, message: str, hint: str = "", details: dict[str, Any] | None = None):
        super().__init__(code, message, hint, http_status=422, details=details)


class TooLargeError(AppError):
    def __init__(self, message: str, hint: str = "", details: dict[str, Any] | None = None):
        super().__init__(ErrorCode.TOO_LARGE, message, hint, http_status=413, details=details)


class WeightsError(AppError):
    def __init__(self, code: str, message: str, hint: str = "", details: dict[str, Any] | None = None):
        super().__init__(code, message, hint, http_status=503, details=details)


class FeatureExtractionError(AppError):
    def __init__(self, message: str, hint: str = "", details: dict[str, Any] | None = None):
        super().__init__(ErrorCode.FEATURE_EXTRACTION_FAILED, message, hint, http_status=422, details=details)


class TaskCanceled(Exception):
    """任务被用户取消（非错误，最终状态为 canceled）。"""
