"""EEVR/FEEL CLSP 模型的等价重写。

上游结构（``FEEL/Scripts/clsp_ppg.py``）
--------------------------------------
``CLIPModel`` 由三部分组成::

    ppg_encoder      CustomMLP(input_dim → 50 → 100)
    text_encoder     DistilBERT(base, uncased)
    text_projection  ProjectionHead(768 → 100)

零样本推理：``ppg_embed = ppg_encoder.get_hidden_embedding(features)``，
``text_embed = text_projection(mean_pool(DistilBERT(text)))``，
然后对 ``ppg_embed @ text_embed.T`` 取 argmax。

与上游保持一致的细节
--------------------
* ``text_encoder`` 的均值池化**不使用 attention mask**（batch=1 时两者等价，
  本实现逐个提示词编码，避免 padding 影响）。
* ``text_projection`` 不做 L2 归一化（``Scripts/model.py`` 中那份做了，但推理代码用的是
  ``clsp_ppg.py`` 版本）。
* ``ppg_encoder.output_layer`` 不参与推理，但保留以兼容 checkpoint 的 ``state_dict``。
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn
from transformers import DistilBertConfig, DistilBertModel


class CustomMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 1) -> None:
        super().__init__()
        hidden_dims = [50, 100]
        self.layer1 = nn.Sequential(nn.Linear(input_dim, hidden_dims[0]), nn.ReLU(inplace=True))
        self.layer2 = nn.Sequential(nn.Linear(hidden_dims[0], hidden_dims[1]), nn.ReLU(inplace=True))
        self.output_layer = nn.Linear(hidden_dims[1], output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 推理只用隐层表示；训练时的 output_layer 不参与。
        return self.get_hidden_embedding(x)

    def get_hidden_embedding(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        return self.layer2(x)


class ProjectionHead(nn.Module):
    def __init__(self, embedding_dim: int = 768, projection_dim: int = 100, dropout: float = 0.1) -> None:
        super().__init__()
        self.projection = nn.Linear(embedding_dim, projection_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(projection_dim)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        projected = self.projection(batch)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        return self.layer_norm(x)


class TextEncoder(nn.Module):
    def __init__(self, config: DistilBertConfig) -> None:
        super().__init__()
        self.model = DistilBertModel(config)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        output = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # 上游：sentence_embeddings = torch.mean(last_hidden_state, dim=1)
        return output.last_hidden_state.mean(dim=1)


class CLSPModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        text_config: DistilBertConfig,
        *,
        output_dim: int = 1,
        projection_dim: int = 100,
    ) -> None:
        super().__init__()
        self.ppg_encoder = CustomMLP(input_dim, output_dim)
        self.text_encoder = TextEncoder(text_config)
        self.text_projection = ProjectionHead(
            embedding_dim=text_config.dim, projection_dim=projection_dim
        )
        self.input_dim = input_dim
        self.projection_dim = projection_dim

    # ------------------------------------------------------------------ #
    def ppg_embed(self, features: torch.Tensor) -> torch.Tensor:
        return self.ppg_encoder.get_hidden_embedding(features)

    def text_embed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.text_projection(self.text_encoder(input_ids, attention_mask))

    def similarity(self, ppg_features: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        """``[n_windows, 100] @ [n_prompts, 100].T -> [n_windows, n_prompts]``"""
        return self.ppg_embed(ppg_features) @ text_embeddings.transpose(0, 1)

    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def encode_prompts(self, tokenizer, prompts: Sequence[str], device: torch.device) -> torch.Tensor:
        """逐个编码提示词（与上游 batch=1 行为一致），返回 ``[n_prompts, 100]``（CPU）。"""
        embeddings: list[torch.Tensor] = []
        max_len = getattr(self.text_encoder.model.config, "max_position_embeddings", 128)
        for prompt in prompts:
            encoded = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=min(int(max_len), 128),
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            embedding = self.text_embed(input_ids, attention_mask)
            embeddings.append(embedding[0].detach().to("cpu", dtype=torch.float32))
        return torch.stack(embeddings, dim=0)


def build_text_config(
    *,
    vocab_size: int,
    max_position_embeddings: int,
    dim: int,
    n_layers: int,
    n_heads: int,
    hidden_dim: int,
) -> DistilBertConfig:
    return DistilBertConfig(
        vocab_size=int(vocab_size),
        max_position_embeddings=int(max_position_embeddings),
        dim=int(dim),
        n_layers=int(n_layers),
        n_heads=int(n_heads),
        hidden_dim=int(hidden_dim),
        dropout=0.1,
        attention_dropout=0.1,
        activation="gelu",
        sinusoidal_pos_embds=False,
    )


def state_dict_of(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value for key, value in model.state_dict().items()}


def iter_tensor_shapes(state_dict: dict[str, torch.Tensor]) -> Iterable[tuple[str, tuple[int, ...]]]:
    for key, value in state_dict.items():
        shape = tuple(value.shape) if hasattr(value, "shape") else ()
        yield key, shape
