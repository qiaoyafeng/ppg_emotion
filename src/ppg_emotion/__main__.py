"""``python -m ppg_emotion``：启动 HTTP 服务。"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from .config import Settings, default_project_root
from .constants import APP_NAME, APP_VERSION


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ppg-emotion",
        description=f"{APP_NAME} {APP_VERSION} — PPG 情绪推理服务",
    )
    parser.add_argument(
        "--host",
        default=settings.host,
        help="监听地址（默认 %(default)s，可用 PPG_HOST 或根目录 .env 覆盖）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.port,
        help="监听端口（默认 %(default)s，可用 PPG_PORT 或根目录 .env 覆盖）",
    )
    parser.add_argument("--reload", action="store_true", help="开发模式自动重载")
    parser.add_argument("--log-level", default="info", help="日志级别")
    return parser


def main(argv: list[str] | None = None) -> int:
    # 通用 FastAPI/.env 配置：加载项目根目录 .env（不覆盖已存在的环境变量）
    load_dotenv(default_project_root() / ".env")
    settings = Settings.from_env()
    args = build_parser(settings).parse_args(argv)

    try:
        import uvicorn
    except ImportError:  # pragma: no cover
        print("缺少 uvicorn，请先执行: uv pip install -r requirements.txt", file=sys.stderr)
        return 1

    print(f"{APP_NAME} {APP_VERSION} -> http://{args.host}:{args.port}")
    print("注意：任务表在进程内存中，请保持单 worker 运行（uvicorn --workers 1）。")
    uvicorn.run(
        "ppg_emotion.api:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
        workers=1,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
