"""下载 DistilBERT 的 tokenizer / config 到本地，推理时即可完全离线。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

ALLOW_PATTERNS = [
    "config.json",
    "vocab.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 distilbert-base-uncased 的 tokenizer 资产")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "models" / "hf" / "distilbert-base-uncased"),
        help="输出目录",
    )
    parser.add_argument("--repo", default="distilbert-base-uncased")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("缺少 huggingface_hub，请先安装依赖。", file=sys.stderr)
        return 1

    try:
        snapshot_download(
            repo_id=args.repo,
            local_dir=str(out),
            allow_patterns=ALLOW_PATTERNS,
            local_dir_use_symlinks=False,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"下载失败: {exc}", file=sys.stderr)
        print("可手动把 distilbert-base-uncased 的 vocab.txt / tokenizer_config.json 等放入: ", out, file=sys.stderr)
        return 1

    files = sorted(path.name for path in out.iterdir() if path.is_file())
    print(f"已下载到 {out}")
    print("文件:", ", ".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
