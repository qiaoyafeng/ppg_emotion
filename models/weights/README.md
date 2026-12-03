# 权重放置说明

把官方预训练权重（HuggingFace [`Pragya/EEVR`](https://huggingface.co/Pragya/EEVR)，gated，需申请）放到本目录：

```
models/weights/
├─ best_ppg_four_class_model.pt
├─ best_ppg_valence_category_42.pt
└─ best_ppg_arousal_category_42.pt
```

然后校验：

```powershell
.\.venv\Scripts\python.exe scripts\verify_weights.py
```

预期输出（示例）：

```
[four_class] models\weights\best_ppg_four_class_model.pt
  size      : 253.6 MB
  sha256    : ...
  input_dim : 37  (feature order: IBI 在前)
  output_dim: 1
  text      : hidden=768 layers=6 vocab=30522
  projection: 100
```

## 说明

- 这三个 checkpoint 是 **CLSP** 结构：PPG 特征编码器（MLP）+ DistilBERT 文本编码器 + 投影头。
  文件约 265 MB，其中绝大部分是 DistilBERT 权重；因此推理只需要额外准备 tokenizer：
  `python scripts/fetch_hf_assets.py`。
- `input_dim` 为 36 或 37 均受支持：37 维使用 `IBI` 在首位的顺序，36 维使用无 IBI 的顺序。
  若为 36 维，说明该 checkpoint 的训练特征表不含 IBI。
- 若权重来自 EDA / Combined 模型（特征维度不同），会报 `WEIGHTS_INVALID` 并提示。
- 不要放 `weights_dev/` 里的随机初始化权重：本目录需要真实权重。
