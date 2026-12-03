"""上游 CLSP 实现的逐行复刻（仅把 device 固定为 CPU），用于数学等价性测试。

源：``FEEL/Scripts/clsp_ppg.py`` 的 ``CustomMLP`` / ``ProjectionHead`` / ``Text_Encoder`` /
``CLIPModel``。这里保留上游“list 批处理 + 逐个 tokenizer 编码 + mean pooling”的写法，
以便与我们重构后的张量实现逐元素对比。
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import DistilBertConfig, DistilBertModel


class RefCustomMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        hidden_dims = [50, 100]
        self.layer1 = nn.Sequential(nn.Linear(input_dim, hidden_dims[0]), nn.ReLU(inplace=True))
        self.layer2 = nn.Sequential(nn.Linear(hidden_dims[0], hidden_dims[1]), nn.ReLU(inplace=True))
        self.output_layer = nn.Linear(hidden_dims[1], output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.output_layer(x)
        return x

    def get_hidden_embedding(self, x):
        x = self.layer1(x)
        return self.layer2(x)


class RefProjectionHead(nn.Module):
    def __init__(self, embedding_dim, projection_dim=100, dropout=0.1):
        super().__init__()
        self.projection = nn.Linear(embedding_dim, projection_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(projection_dim)

    def forward(self, batch):
        text_embeddings = []
        for i in range(len(batch)):
            x = batch[i]
            projected = self.projection(x)
            x = self.gelu(projected)
            x = self.fc(x)
            x = self.dropout(x)
            x = x + projected
            x = self.layer_norm(x)
            text_embeddings.append(x)
        return text_embeddings


class RefTextEncoder(nn.Module):
    def __init__(self, config: DistilBertConfig):
        super().__init__()
        self.model = DistilBertModel(config)

    def text_tokens(self, batch, tokenizer):
        text_embeddings = []
        for i in range(len(batch)):
            texts = batch[i]
            encoded_input = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
            with torch.no_grad():
                model_output = self.model(**encoded_input)
            embeddings = model_output.last_hidden_state
            text_embeddings.append(torch.mean(embeddings, dim=1))
        return text_embeddings


class RefCLIPModel(nn.Module):
    def __init__(self, mlp_input_dim, mlp_output_dim, text_config):
        super().__init__()
        self.text_encoder = RefTextEncoder(text_config)
        self.ppg_encoder = RefCustomMLP(mlp_input_dim, mlp_output_dim)
        self.text_projection = RefProjectionHead(embedding_dim=text_config.dim, projection_dim=100)

    def forward(self, ppg_features, texts, tokenizer):
        ppg_embeddings = self.ppg_encoder.get_hidden_embedding(ppg_features)
        text_embeddings = self.text_encoder.text_tokens(texts, tokenizer)
        text_embeddings = self.text_projection(text_embeddings)
        text_embeddings = torch.stack(text_embeddings).squeeze(1)
        return torch.matmul(ppg_embeddings, text_embeddings.T)
