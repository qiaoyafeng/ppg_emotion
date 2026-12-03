"""生成开发用的小型 CLSP 权重（随机初始化，仅用于测试管线）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ppg_emotion.devtools import build_dev_assets  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="生成开发用小权重与 tokenizer")
    parser.add_argument("--root", default=str(PROJECT_ROOT), help="输出根目录")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    assets = build_dev_assets(Path(args.root), seed=args.seed)
    print(f"weights_dir = {assets.weights_dir}")
    print(f"hf_dir      = {assets.hf_dir}")
    for name, dim in assets.model_dims.items():
        print(f"  {name}: input_dim={dim}")
    print()
    print("启动开发模式：")
    print("  set PPG_ALLOW_DEV_WEIGHTS=1")
    print(f"  set PPG_WEIGHTS_DIR={assets.weights_dir}")
    print(f"  set PPG_HF_DIR={assets.hf_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
