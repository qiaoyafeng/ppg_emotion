"""生成 JSON 直传情绪分析接口（POST /api/v1/emotion）的样例请求体。

输出到 data/samples/，幂等可重跑；生成的 JSON 可直接作为请求体：
    curl -X POST http://127.0.0.1:8000/api/v1/emotion \
         -H "Content-Type: application/json" \
         -d @data/samples/sample_single_60s.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ppg_emotion.synth import synthetic_ppg  # noqa: E402

#: 起始时间戳示例：Unix 毫秒与 ISO 8601 字符串各一个。
TIMESTAMP_MS = 1733200000000
TIMESTAMP_ISO = "2026-12-03T10:00:00Z"


def _list(signal: np.ndarray) -> list[float]:
    return [round(float(value), 9) for value in signal]


def build_samples(out_dir: Path, seed: int = 42) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples: dict[str, dict] = {}

    # 1) 单通道 60 秒（duration 与默认值一致，可缺省 duration 字段验证默认校验）
    single_60s = synthetic_ppg(fs=100, duration_sec=60, seed=seed)
    samples["sample_single_60s.json"] = {
        "ppg": _list(single_60s),
        "sampleRate": 100,
        "timestamp": TIMESTAMP_MS,
        "duration": 60,
    }

    # 2) 单通道 120 秒，ISO 8601 时间戳
    single_120s = synthetic_ppg(fs=100, duration_sec=120, seed=seed + 1)
    samples["sample_single_120s.json"] = {
        "ppg": _list(single_120s),
        "sampleRate": 100,
        "timestamp": TIMESTAMP_ISO,
        "duration": 120,
    }

    # 3) 多通道 60 秒：green 为合成信号，red / infrared 为幅度与噪声变体
    green = synthetic_ppg(fs=100, duration_sec=60, seed=seed)
    rng = np.random.default_rng(seed)
    red = 0.8 * green + 0.1 + 0.01 * rng.standard_normal(green.size)
    infrared = 1.2 * green - 0.05 + 0.01 * rng.standard_normal(green.size)
    samples["sample_multichannel_60s.json"] = {
        "ppgData": {
            "green": _list(green),
            "red": _list(red),
            "infrared": _list(infrared),
        },
        "sampleRate": 100,
        "timestamp": TIMESTAMP_MS,
        "duration": 60,
    }

    # 4) 单通道 64 Hz 60 秒：验证非 100 Hz 输入的重采样链路
    single_64hz = synthetic_ppg(fs=64, duration_sec=60, seed=seed + 2)
    samples["sample_single_64hz.json"] = {
        "ppg": _list(single_64hz),
        "sampleRate": 64,
        "timestamp": TIMESTAMP_MS,
        "duration": 60,
    }

    written: list[Path] = []
    for name, payload in samples.items():
        path = out_dir / name
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="生成情绪分析接口的样例请求体")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "samples"), help="输出目录")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    written = build_samples(Path(args.out), seed=args.seed)
    for path in written:
        print(f"{path}  ({path.stat().st_size / 1024:.0f} KB)")
    print()
    print("用法示例：")
    print(f"  curl -X POST http://127.0.0.1:8000/api/v1/emotion \\")
    print('       -H "Content-Type: application/json" \\')
    print(f"       -d @{written[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
