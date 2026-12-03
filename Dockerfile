# syntax=docker/dockerfile:1
# ---------- builder：用 uv 按 uv.lock 安装依赖 ----------
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app
# 先拷贝清单文件，最大化依赖层缓存（--no-install-project：src 尚未拷入，跳过项目构建）
# 注意：README 不放这里——文档变更不应触发依赖层重建
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 再拷贝源码与 README（editable 安装指向 /app/src，构建时 readme 字段需存在）
COPY src ./src
COPY README.md ./
RUN uv sync --frozen --no-dev

# ---------- runtime：只保留 venv 与源码 ----------
FROM python:3.11-slim AS runtime

# CUDA 版 torch import 需要 libgomp1
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 非 root 用户（uid 与 builder 中的用户无耦合）
RUN useradd --create-home --uid 10001 appuser

COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appuser /app/src /app/src

# 数据目录属主交给 appuser，named volume 首挂载时继承
RUN mkdir -p /data && chown appuser:appuser /data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER appuser
EXPOSE 8000

# 端口与监听地址由环境变量 PPG_PORT / PPG_HOST 决定（compose 传入 0.0.0.0，默认 8000）；保持单 worker（内存任务表约束）
CMD ["python", "-m", "ppg_emotion"]
