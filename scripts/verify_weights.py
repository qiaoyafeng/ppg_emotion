"""校验三个官方权重：文件存在性、键名、特征维度、SHA256。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ppg_emotion.config import Settings  # noqa: E402
from ppg_emotion.models.registry import (  # noqa: E402
    _infer_spec,
    _load_state_dict,
    _sha256,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="校验 PPG 情绪模型权重")
    parser.add_argument("--weights-dir", default=None)
    args = parser.parse_args()

    settings = Settings.from_env()
    weights_dir = Path(args.weights_dir).expanduser() if args.weights_dir else settings.weights_dir
    print(f"权重目录: {weights_dir}")
    ok = True
    for name, filename in settings.model_files:
        path = weights_dir / filename
        print(f"\n[{name}] {path}")
        if not path.exists():
            print("  !! 文件不存在")
            ok = False
            continue
        try:
            state = _load_state_dict(path, settings.allow_unsafe_load)
            spec = _infer_spec(name, path, state, is_dev=False)
        except Exception as exc:  # noqa: BLE001
            print(f"  !! 解析失败: {type(exc).__name__}: {exc}")
            ok = False
            continue
        print(f"  size      : {path.stat().st_size / 1024 / 1024:.1f} MB")
        print(f"  sha256    : {_sha256(path)}")
        print(f"  input_dim : {spec.input_dim}  (feature order: {'IBI 在前' if spec.input_dim == 37 else '无 IBI'})")
        print(f"  output_dim: {spec.output_dim}")
        print(f"  text      : hidden={spec.text_hidden} layers={spec.text_layers} vocab={spec.vocab_size}")
        print(f"  projection: {spec.projection_dim}")
    print("\n结论:", "全部通过" if ok else "存在问题，请检查上方输出")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
