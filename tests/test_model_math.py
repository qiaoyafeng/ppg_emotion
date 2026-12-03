"""与上游 CLSP 实现的数学等价性测试（无需官方权重）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))

from ppg_emotion.devtools import _tiny_text_config  # noqa: E402
from ppg_emotion.models.clsp import CLSPModel  # noqa: E402
from reference_clsp import RefCLIPModel  # noqa: E402


@pytest.fixture
def tokenizer(dev_assets):
    return AutoTokenizer.from_pretrained(str(dev_assets.hf_dir), local_files_only=True)


def test_outputs_match_upstream_reference(dev_assets, tokenizer):
    torch.manual_seed(0)
    ours = CLSPModel(input_dim=37, text_config=_tiny_text_config())
    ref = RefCLIPModel(mlp_input_dim=37, mlp_output_dim=1, text_config=_tiny_text_config())
    ref.load_state_dict(ours.state_dict())
    ours.eval()
    ref.eval()

    prompts = ["data high more valencecategory", "data low less valencecategory"]
    features = torch.randn(5, 37)

    with torch.no_grad():
        text_ours = ours.encode_prompts(tokenizer, prompts, torch.device("cpu"))
        logits_ours = ours.similarity(features, text_ours)
        logits_ref = ref(features, prompts, tokenizer)

    assert text_ours.shape == (2, 100)
    assert torch.allclose(logits_ours, logits_ref, atol=1e-6)

    with torch.no_grad():
        ppg_ours = ours.ppg_embed(features)
        ppg_ref = ref.ppg_encoder.get_hidden_embedding(features)
    assert torch.allclose(ppg_ours, ppg_ref, atol=1e-6)


def test_prompt_encoding_is_deterministic(dev_assets, tokenizer):
    torch.manual_seed(1)
    model = CLSPModel(input_dim=36, text_config=_tiny_text_config())
    model.eval()
    prompts = ["hello world", "ppg signal"]
    with torch.no_grad():
        first = model.encode_prompts(tokenizer, prompts, torch.device("cpu"))
        second = model.encode_prompts(tokenizer, prompts, torch.device("cpu"))
    assert torch.equal(first, second)


def test_similarity_shape():
    torch.manual_seed(2)
    model = CLSPModel(input_dim=37, text_config=_tiny_text_config())
    model.eval()
    features = torch.randn(3, 37)
    text = torch.randn(4, 100)
    with torch.no_grad():
        logits = model.similarity(features, text)
    assert logits.shape == (3, 4)
