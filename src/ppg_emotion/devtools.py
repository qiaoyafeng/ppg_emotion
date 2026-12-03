"""开发/测试用的小型 CLSP 权重与 tokenizer。

生成与真实 checkpoint **完全同结构**、但维度极小的权重，用于：
* 单元测试与端到端冒烟（无需下载 265MB 官方权重）；
* 结构自检（输入维度 36/37、文本编码器键名、投影头）。

真实推理必须使用 ``Pragya/EEVR`` 的官方 .pt；开发权重默认为随机初始化，
注册表要求 ``PPG_ALLOW_DEV_WEIGHTS=1`` 才会加载。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import DistilBertTokenizerFast

from .constants import FOUR_CLASS_PROMPTS, RAW_LABEL_PROMPTS
from .models.clsp import CLSPModel, build_text_config

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
EXTRA_WORDS = [
    "high", "low", "more", "less", "data", "valence", "arousal", "valencecategory",
    "arousalcategory", "category", "emotion", "physical", "reaction", "intense",
    "negative", "positive", "anger", "fear", "frustration", "anxiety", "panic",
    "activation", "energizing", "joy", "enthusiasm", "exhilaration", "amusement",
    "energy", "subdued", "sadness", "boredom", "tiredness", "disappointment",
    "hopelessness", "calm", "relaxed", "subtle", "contentment", "peace",
    "satisfaction", "mild", "happiness", "and", "with", "like", "or",
]


@dataclass
class DevAssets:
    root: Path
    weights_dir: Path
    hf_dir: Path
    model_dims: dict[str, int] = field(default_factory=dict)


def _vocab_tokens() -> list[str]:
    words: list[str] = []
    for prompt in FOUR_CLASS_PROMPTS:
        words.extend(prompt.lower().replace(":", " ").replace(",", " ").split())
    for pair in RAW_LABEL_PROMPTS.values():
        for prompt in pair:
            words.extend(prompt.lower().replace("_", " ").split())
    words.extend(EXTRA_WORDS)
    seen: set[str] = set()
    tokens: list[str] = list(SPECIAL_TOKENS)
    for word in words:
        token = "".join(ch for ch in word if ch.isalnum())
        if not token or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    for idx in range(len(tokens), 1000):
        tokens.append(f"tok{idx}")
    return tokens[:1000]


def _tiny_text_config():
    return build_text_config(
        vocab_size=1000,
        max_position_embeddings=64,
        dim=64,
        n_layers=2,
        n_heads=4,
        hidden_dim=256,
    )


def build_dev_assets(root: Path, *, seed: int = 0) -> DevAssets:
    root = Path(root)
    weights_dir = root / "models" / "weights_dev"
    hf_dir = root / "models" / "hf_dev" / "distilbert-base-uncased"
    weights_dir.mkdir(parents=True, exist_ok=True)
    hf_dir.mkdir(parents=True, exist_ok=True)

    # tokenizer
    vocab_path = hf_dir / "vocab.txt"
    vocab_path.write_text("\n".join(_vocab_tokens()) + "\n", encoding="utf-8")
    tokenizer = DistilBertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)
    tokenizer.save_pretrained(str(hf_dir))
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "distilbert",
                "n_heads": 4,
                "vocab_size": 1000,
                "dim": 64,
                "n_layers": 2,
                "max_position_embeddings": 64,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 刻意混用 36 / 37 维，覆盖两条特征顺序分支
    dims = {"four_class": 37, "valence": 36, "arousal": 37}
    filenames = {
        "four_class": "best_ppg_four_class_model.pt",
        "valence": "best_ppg_valence_category_42.pt",
        "arousal": "best_ppg_arousal_category_42.pt",
    }
    for name, input_dim in dims.items():
        torch.manual_seed(seed + input_dim)
        model = CLSPModel(input_dim=input_dim, text_config=_tiny_text_config())
        model.eval()
        torch.save(model.state_dict(), weights_dir / filenames[name])

    (weights_dir / "DEV_WEIGHTS").write_text(
        "random-initialized development weights; NOT official checkpoints\n",
        encoding="utf-8",
    )
    (weights_dir / "README.md").write_text(
        "# 开发权重（随机初始化）\n\n"
        "由 `scripts/make_dev_weights.py` 生成，仅用于测试管线。\n"
        "真实推理请把官方 .pt 放入 `models/weights/`。\n",
        encoding="utf-8",
    )
    return DevAssets(root=root, weights_dir=weights_dir, hf_dir=hf_dir, model_dims=dims)
