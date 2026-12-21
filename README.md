# PPG 情绪推理服务

上传一段**原始单通道 PPG**（默认 100 Hz，任意采样率均可），服务异步推理并返回：

| 输出 | 权重文件 | 说明 |
|---|---|---|
| **四象限分类** | `best_ppg_four_class_model.pt` | HANV / HAPV / LANV / LAPV，4 类概率 |
| **Valence（效价）** | `best_ppg_valence_category_42.pt` | 正 / 负效价概率 |
| **Arousal（唤醒）** | `best_ppg_arousal_category_42.pt` | 高 / 低唤醒概率 |
| **具体情绪** | 由四象限标签语义映射 | 例如 HAPV → 开心 / 兴奋 / 热情 / 愉悦 |

推理给出四象限分类与 Valence / Arousal 预测；接口与页面只展示最终情绪结论，不暴露模型与过程细节。

> ⚠️ 本项目不是医疗或心理诊断工具，结果仅供研究与演示。

---

## 1. 快速开始

### 1.1 环境

需要 [uv](https://docs.astral.sh/uv/)（Python 版本由 `.python-version` 固定为 3.11）。Linux 下已验证：

```bash
uv sync
```

`uv sync` 会按 `.python-version` 创建 `.venv`（Python 3.11），依据 `uv.lock` 精确安装
运行时依赖与 `dev` 依赖组（pytest、httpx），并以可编辑模式安装本项目。
`uv.lock` 建议提交到版本库，保证环境可复现；日常运行统一用 `uv run ...`，无需手动激活虚拟环境。

不使用 uv 也可以（pip ≥ 25.1 才能读取 dependency-groups）：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e . --group dev
```

主要依赖：`torch==2.3.0`（CPU 版）、`transformers==4.49.0`、
`neurokit2==0.2.10`、`numpy==1.26.4`。如需 GPU，请按 PyTorch 官方指引安装对应 CUDA 版 torch，并设置 `PPG_DEVICE=cuda`。

### 1.2 准备权重（必须）

预训练权重在 HuggingFace 仓库 [`Pragya/EEVR`](https://huggingface.co/Pragya/EEVR)（**gated**，需申请并接受条款）。
把三个文件放进 `models/weights/`：

```
models/weights/
├─ best_ppg_four_class_model.pt
├─ best_ppg_valence_category_42.pt
└─ best_ppg_arousal_category_42.pt
```

校验：

```bash
uv run python scripts/verify_weights.py
```

脚本会打印每个权重的 SHA256、特征维度（36/37）、文本编码器结构与投影维度。

### 1.3 准备离线 tokenizer（必须，一次性）

checkpoint 内已包含 DistilBERT 权重，推理只需要 tokenizer 词表：

```bash
uv run python scripts/fetch_hf_assets.py
```

下载到 `models/hf/distilbert-base-uncased/`（约 2 MB）。之后设置 `HF_HUB_OFFLINE=1` 也不影响推理。

### 1.4 启动

```bash
uv run python -m ppg_emotion
```

默认监听 `127.0.0.1:8000`，由根目录 `.env` 的 `PPG_HOST` / `PPG_PORT` 决定（模板见 `.env.example`）；命令行 `--host` / `--port` 显式传参优先级更高。

- 页面：<http://127.0.0.1:8000/>
- API 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/api/v1/health>

> 任务表在进程内，**必须单 worker 运行**（`python -m ppg_emotion` 已固定 `--workers 1`）。

### 1.5 内置样例

`data/synthetic/` 下有两份合成数据可直接上传验证：

- `sample_100hz.csv`：5 分钟、100 Hz、72 BPM；
- `sample_64hz.csv`：3 分钟、64 Hz、带时间戳（用于验证采样率自动识别 + 重采样）。

### 1.6 没有预训练权重时先跑通链路

```bash
uv run python scripts/make_dev_weights.py
export PPG_ALLOW_DEV_WEIGHTS=1
export PPG_WEIGHTS_DIR="$PWD/models/weights_dev"
export PPG_HF_DIR="$PWD/models/hf_dev/distilbert-base-uncased"
uv run python -m ppg_emotion --port 8000
```

开发权重是**随机初始化**的，只用于验证上传/排队/推理/展示全链路，输出没有情绪含义。
不设置 `PPG_ALLOW_DEV_WEIGHTS=1` 时注册表会拒绝加载开发权重。

---

## 2. 输入格式

| 格式 | 说明 |
|---|---|
| CSV / TXT | 可带表头；单列数值即可；**推荐** `Time,PPG` 两列以便自动识别采样率 |
| NPY / NPZ | 一维数组；npz 中优先取 `ppg` / `signal` 等键，`fs` 键可作元数据 |
| JSON | `{"ppg": [...], "fs": 100, "timestamps": [...]}` |

- 多列文件可用 `channel` 指定列名或列号；不指定时优先匹配 `ppg|bvp|ir|pleth|pulse|value|signal`，否则取第一个数值列。
- 可选元数据：CSV 首行注释 `# fs=125`、`# sampling_rate=125`，或 JSON 的 `fs` 字段。
- 超过 10% 的采样点无法解析会直接拒绝；上传上限默认 50 MB，时长上限默认 30 分钟。

---

## 3. 采样率：显式输入、自动识别与自动匹配

服务**支持任意采样率输入**，并在提特征前统一重采样到 100 Hz 标准工作率。

### 3.1 采样率来源优先级

1. **显式传入**：表单/查询参数 `fs=100`（最高优先级）。
2. **时间戳推断**：文件中存在时间列（列名 `time/timestamp/t/sec/...`，或首个数值列严格递增且间隔稳定）→ `fs = 1 / median(dt)`。也兼容毫秒时间戳。
3. **文件元数据**：`# fs=125` 注释或 JSON `fs` 字段。
4. **自动匹配**（`fs=auto` 且以上信息都缺失）：对候选集
   `25, 50, 64, 100, 125, 128, 200, 250, 256, 500, 1000` 逐个重采样到 100 Hz 并做峰检，
   按“心率生理合理性 + 峰间期规律性 + 常见采样率先验”打分，取最高分。

> 自动匹配只能纠正**倍率型**错误（例如把 50 Hz 当 100 Hz 会导致心率减半）。
> 对 64 / 100 这类相邻采样率，仅凭单通道波形无法严格区分；出现歧义时会回退到 100 Hz，
> 并在结果里标记 `fs_ambiguous: true`、给出候选表与警告。
> **最佳实践：上传带时间戳的 CSV，或显式传 `fs`。**

### 3.2 重采样

`scipy.signal.resample_poly` 有理数多相重采样，例如 64 → 100 Hz 的比例为 `25/16`。
重采样后所有特征都在 100 Hz 下计算，因此 BPM / HRV 与输入采样率无关（测试用例覆盖）。
采样率决策与重采样的细节仅在服务内部使用，不写入接口结果。

---

## 4. 推理管线

```
解析文件 → 采样率决策 → 重采样到 100 Hz → 30s 窗 / 15s 步长
        → NeuroKit2 37 维特征 → 特征缩放 → 三个零样本模型
        → 概率聚合 → 四象限映射情绪
```

### 4.1 特征（37 维）

特征流程：`nk.ppg_clean → nk.ppg_process → nk.ppg_analyze`，向量顺序为
`BPM, IBI, PPG_Rate_Mean, HRV_*`（37 维）。
若 checkpoint 的 PPG 编码器输入为 36 维，则自动切换为“无 IBI”的顺序（`IBI` 在前是 37 维版本）。

**窗口质量门槛**：每个窗口独立检查，要求峰数 ≥ 按窗口时长折算的下限（每 60 秒至少 20 个峰，
30 s 窗 ≥10、20 s 窗 ≥7、15 s 窗 ≥5）且心率在 25–220 BPM 之间，否则标记为无效窗口并在聚合前剔除；
全部窗口无效时返回 `NO_VALID_WINDOWS`。NeuroKit2 运行时异常（平坦/噪声/搏动过少）同样降级为无效窗口。
需注意 ≤30 s 窗口无法稳定估计频域 HRV，`HRV_LF` / `HRV_LFn` 会以 0 填充（45 s 以上窗口才有非零值）。

### 4.2 模型（零样本相似度）

模型结构：`PPG 特征 → MLP(→100)` 与 `文本提示 → DistilBERT → 投影(→100)` 做点积。
- **Valence**：提示词 `data high more valencecategory` / `data low less valencecategory`
- **Arousal**：提示词 `data high more arousalcategory` / `data low less arousalcategory`
- **四分类**：四段象限提示词（HANV/HAPV/LANV/LAPV）

二分类提示词是 NLTK 清洗（lemmatize/去停用词/小写/去标点）后的固定字符串，已硬编码并加断言，
不依赖 NLTK 语料下载。

### 4.3 四象限与情绪映射

| 索引 | 代码 | 效价 / 唤醒 | 具体情绪（中文） | 英文描述关键词 |
|---|---|---|---|---|
| 0 | HANV | 负效价 · 高唤醒 | 紧张 / 焦虑 / 愤怒 / 恐惧 | anger, fear, frustration, anxiety, panic |
| 1 | HAPV | 正效价 · 高唤醒 | 开心 / 兴奋 / 热情 / 愉悦 | joy, enthusiasm, exhilaration, amusement |
| 2 | LANV | 负效价 · 低唤醒 | 悲伤 / 疲惫 / 无聊 / 失落 | sadness, boredom, tiredness, disappointment, hopelessness |
| 3 | LAPV | 正效价 · 低唤醒 | 平静 / 放松 / 满足 / 舒适 | contentment, peace, satisfaction |

**标签顺序说明**：公开资料中存在两种四分类编号（`0=HANV,1=HAPV,2=LANV,3=LAPV` 与
`0=LANV…`），本项目统一采用前者，并在 `constants.py`、README 与 `tests/test_mapping.py` 三处锁定。

### 4.4 交叉校验

最终结果中的 `quadrant` 来自四分类输出，同时用 Valence / Arousal 两个二元结果推导象限做交叉校验，
`agreement` 表示两者是否一致；不一致时以四分类结果为主。

### 4.5 特征缩放

预训练权重对应的输入特征为数据集级 MinMax 归一化后的 `[0,1]` 值。
单次记录没有数据集统计量，因此提供：

- `minmax`（默认）：用本次记录所有**有效窗口**逐特征拟合 MinMax；
- `none`：不缩放；
- `fixed`：使用逐特征 min/max 统计量（默认读取包内标定的 `fixed_scaler.json`，可用 `PPG_FIXED_SCALER_PATH` 指向的 JSON 覆盖，格式 `{"features": {"BPM": {"min":..,"max":..}}}`）。

只有一个有效窗口时 `minmax` 不再退化为 `none`，而是自动改用 `fixed` 的逐特征统计量缩放，
避免原始物理量纲特征直接进入模型导致输出饱和。缩放模式与统计量仅在服务内部使用，不写入接口结果。

---

## 5. API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/ppg` | multipart 上传，**立即**返回 `task_id`（202） |
| POST | `/api/v1/demo` | 用内置合成 100 Hz 信号创建任务 |
| POST | `/api/v1/emotion` | JSON 直传 PPG 数据，**同步**返回四分类结果与情绪 |
| POST | `/api/v1/emotion/async` | JSON 直传 PPG 数据，**异步**（202 + 轮询） |
| GET | `/api/v1/emotion/{id}` | 获取 JSON 直传异步任务的状态与结果 |
| GET | `/api/v1/tasks/{id}` | 任务状态 + 进度 + 结果 |
| GET | `/api/v1/tasks/{id}/result` | 仅结果（未完成 409，不存在 404） |
| GET | `/api/v1/tasks?limit=20` | 最近任务 |
| DELETE | `/api/v1/tasks/{id}` | 取消 / 删除任务与上传文件 |
| GET | `/api/v1/health` | 服务健康状态与任务队列 |
| GET | `/`、`/static/*` | 静态页面 |

### 5.1 上传参数（form 字段，均可选）

| 字段 | 默认 | 说明 |
|---|---|---|
| `file` | — | 必填，PPG 文件 |
| `fs` | `auto` | 采样率（Hz）或 `auto` |
| `target_fs` | `100` | 重采样目标频率 |
| `resample` | `true` | 是否重采样 |
| `window_sec` | `30` | 窗口长度 |
| `hop_sec` | `15` | 窗口步长 |
| `min_window_sec` | `15` | 末尾最短窗口 |
| `scaler` | `minmax` | `minmax` / `none` / `fixed` |
| `channel` | 自动 | 列名或列号 |

### 5.2 示例

```bash
curl -F "file=@ppg.csv" -F "fs=auto" http://127.0.0.1:8000/api/v1/ppg
# {"task_id":"ppge_...","status":"queued","poll_url":"/api/v1/tasks/ppge_..."}

curl http://127.0.0.1:8000/api/v1/tasks/ppge_...
```

任务完成后的结构（节选，只包含最终结论，不含模型与过程细节）：

```json
{
  "task_id": "ppge_20261202T101500_ab12cd34ef56ab784d9dad58fff0454e",
  "status": "succeeded",
  "result": {
    "emotion": {"primary_zh": "开心 / 兴奋 / 热情 / 愉悦", "primary_en": "joy, enthusiasm, ..."},
    "quadrant": {"code": "HAPV", "label_zh": "正效价 · 高唤醒"},
    "valence": {"label": "positive", "label_zh": "正效价", "prob_high": 0.62, "prob_low": 0.38},
    "arousal": {"label": "high", "label_zh": "高唤醒", "prob_high": 0.55, "prob_low": 0.45},
    "confidence": 0.60,
    "agreement": true
  }
}
```

`/api/v1/tasks/{id}/result` 直接返回上述 `result` 对象。

### 5.3 错误码

`INVALID_FILE, UNSUPPORTED_FORMAT, TOO_SHORT, TOO_LONG, TOO_LARGE, BAD_FS, BAD_CHANNEL,
BAD_SCALER, NO_VALID_WINDOWS, FEATURE_EXTRACTION_FAILED, WEIGHTS_NOT_FOUND, WEIGHTS_INVALID,
INTERNAL_ERROR, CANCELED, BAD_REQUEST`

### 5.4 JSON 直传接口（`/api/v1/emotion` 与 `/api/v1/emotion/async`）

不用文件上传，直接在请求体里提交 PPG 数值数组。同步接口返回最终结果，异步接口返回 `task_id` 后轮询。

请求体字段：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `ppg` | number[] | 二选一 | 单通道 PPG 数组 |
| `ppgData` | object | 二选一 | 多通道对象，键为 `green` / `red` / `infrared` |
| `sampleRate` | int | 是 | PPG 采样率（Hz），完全决定采样率，不做自动识别 |
| `timestamp` | int / string | 否 | 单个起始时间戳（Unix 毫秒或 ISO 8601），仅作记录 |
| `duration` | int | 否 | 信号时长（秒），**默认 60**；用于交叉校验采样点数（容差 5%） |
| `channel` | string | 否 | 多通道时选一条：`green` / `red` / `infrared`；默认 `green`，无 green 时按 green → red → infrared 取第一条存在的 |

- 窗口与重采样/缩放参数不通过该接口暴露，服务端使用默认配置（重采样到 100 Hz、minmax 缩放）。
- 采样点数上限由 `PPG_MAX_UPLOAD_MB` 决定（每点按 8 字节估算）。

单通道请求示例：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/emotion \
     -H "Content-Type: application/json" \
     -d '{"ppg": [0.6, 0.61, 0.59], "sampleRate": 100, "timestamp": 1733200000000, "duration": 60}'
```

多通道请求示例（默认取 green）：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/emotion/async \
     -H "Content-Type: application/json" \
     -d @data/samples/sample_multichannel_60s.json
# {"task_id":"ppge_...","status":"queued","poll_url":"/api/v1/emotion/ppge_..."}

curl http://127.0.0.1:8000/api/v1/emotion/ppge_...
```

异步任务完成后，`GET /api/v1/emotion/{task_id}` 返回任务记录（`status` + `result`），`result` 结构与同步接口一致（仅 `quadrant` + `emotion`）；未完成时返回当前状态（`queued` / `running`），不存在返回 404。

同步接口响应（只包含最终结论）：

```json
{
  "quadrant": {"index": 1, "code": "HAPV", "name_en": "...", "label_zh": "正效价 · 高唤醒", "valence": "positive", "arousal": "high"},
  "emotion": {"primary_zh": "开心 / 兴奋 / 热情 / 愉悦", "primary_en": "joy, ...", "keywords_zh": [...], "description_zh": "..."}
}
```

可直接 POST 的样例数据在 `data/samples/`（`uv run python scripts/make_api_samples.py` 重新生成）：

| 文件 | 说明 |
|---|---|
| `sample_single_60s.json` | 单通道 100 Hz × 60 秒 |
| `sample_single_120s.json` | 单通道 100 Hz × 120 秒（ISO 时间戳） |
| `sample_multichannel_60s.json` | green / red / infrared 三通道 × 60 秒 |
| `sample_single_64hz.json` | 单通道 64 Hz × 60 秒（验证重采样） |

完整的对接文档见 [docs/emotion-api.md](docs/emotion-api.md)。

---

## 6. 配置

全部通过 `PPG_*` 环境变量覆盖（见 `src/ppg_emotion/config.py`）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `PPG_WEIGHTS_DIR` | `models/weights` | 权重目录 |
| `PPG_HF_DIR` | `models/hf/distilbert-base-uncased` | tokenizer/config |
| `PPG_DATA_DIR` | `data` | 上传与任务数据 |
| `PPG_DEVICE` | `cpu` | `cpu` / `cuda` / `auto` |
| `PPG_TORCH_THREADS` | `4` | torch 线程数 |
| `PPG_MAX_WORKERS` | `1` | 推理线程数（串行执行） |
| `PPG_MAX_UPLOAD_MB` | `50` | 上传大小上限 |
| `PPG_MAX_DURATION_SEC` | `1800` | 信号时长上限 |
| `PPG_DEFAULT_FS` | `100` | 采样率歧义时的回退值 |
| `PPG_TARGET_FS` | `100` | 重采样目标频率 |
| `PPG_RESAMPLE` | `1` | 是否默认重采样 |
| `PPG_FS_MIN` / `PPG_FS_MAX` | `25` / `2000` | 允许的采样率范围 |
| `PPG_FS_CANDIDATES` | `25,50,64,100,125,128,200,250,256,500,1000` | 自动匹配候选 |
| `PPG_FS_AMBIGUITY_MARGIN` | `0.05` | 歧义阈值 |
| `PPG_WINDOW_SEC` / `PPG_HOP_SEC` / `PPG_MIN_WINDOW_SEC` | `30` / `15` / `15` | 分段 |
| `PPG_DEFAULT_SCALER` | `minmax` | 特征缩放 |
| `PPG_FIXED_SCALER_PATH` | 包内 `fixed_scaler.json` | 覆盖 `fixed` 模式的统计量 JSON |
| `PPG_ALLOW_DEV_WEIGHTS` | `0` | 允许加载随机初始化的开发权重 |
| `PPG_ALLOW_UNSAFE_LOAD` | `0` | 允许 `weights_only=False` 反序列化 |
| `PPG_TASK_RETENTION_DAYS` / `PPG_MAX_JOBS` | `7` / `200` | 任务保留 |

---

## 7. 测试

```bash
uv run pytest -q
```

覆盖：文件解析、采样率推断/自动匹配/重采样、分段、37 维特征、缩放、四象限映射、
**与参考实现逐元素数学等价**、权重注册与错误分类、推理编排、任务队列持久化/取消、FastAPI 端到端。

测试全部离线运行（使用 `scripts/make_dev_weights.py` 生成的小型同结构权重），不需要预训练权重。

---

## 8. 已知限制

- **四分类零样本属于合理重建**：未发现公开的四分类零样本推理脚本；本项目采用四象限提示词 +
  点积相似度机制，并同时给出 V/A 推导象限作为交叉校验。
- **采样率自动识别是启发式**：单通道波形无法严格反推采样率，近邻采样率会歧义回退。
- **特征缩放无法完全复原训练时的数据集级 MinMax**：默认用本次记录的窗口拟合（单窗口时回退到内置 `fixed` 标定），可通过 `fixed` 替换。
- **心率/HRV 特征对运动伪影敏感**：质量差的窗口会被标记 invalid 并排除出聚合。
- **短窗口缺少频域特征**：默认 30 s 窗口下 `HRV_LF` / `HRV_LFn` 恒为 0，模型实际依赖时域/非线性特征；
  需要频域特征时应提交更长数据并增大 `PPG_WINDOW_SEC`（≥45 s）。
- **零样本概率未做校准**：四分类四段提示词语义高度相近、点积 logits 无温度/偏置校准，
  各类概率整体偏平，置信度不具备校准概率含义，稀有象限（如 LANV）占比偏低时应结合带标注数据再评估。
- 未做多用户隔离、鉴权与限流；面向本地/内网演示，请勿直接暴露公网。

## 9. 目录结构

```
src/ppg_emotion/
├─ api.py            FastAPI 路由与静态页面
├─ inference.py      推理编排与聚合
├─ io.py             输入解析
├─ sampling.py       采样率决策 / 自动匹配 / 重采样
├─ preprocess.py     分段
├─ features.py       NeuroKit2 37 维特征
├─ scaling.py        特征缩放
├─ fixed_scaler.json 内置 fixed 缩放标定
├─ mapping.py        四象限 → 情绪
├─ jobs.py           任务存储 + 线程池
├─ schemas.py        Pydantic 响应模型
├─ devtools.py       开发权重生成
├─ models/           clsp.py / prompts.py / registry.py
└─ web/              index.html / app.js / styles.css
scripts/             make_dev_weights / fetch_hf_assets / verify_weights
tests/               pytest
```

## 10. Docker Compose 部署

前置条件：Docker 与 Docker Compose v2；GPU 推理需 NVIDIA 驱动与 nvidia-container-toolkit。

```bash
docker compose up -d --build
```

启动后服务监听 `http://127.0.0.1:8000`，健康检查：

```bash
docker compose ps          # STATUS 应为 healthy
curl http://127.0.0.1:8000/api/v1/health
```

配置说明（本地 `python -m ppg_emotion` 与 Compose 共用根目录 `.env`，模板见 `.env.example`）：

| 项目 | 说明 |
|---|---|
| 模型挂载 | 宿主机 `models/` 只读挂载到容器 `/models`；默认使用正式权重（`weights/` + `hf/`），需自行准备 gated 权重 |
| 数据卷 | named volume `ppg-data` 挂到 `/data`，任务表与上传文件在容器重建后保留 |
| 端口 | 由 `.env` 的 `PPG_PORT` 决定（默认 8000），宿主机映射与容器内端口一致；临时覆盖可 `PPG_PORT=8080 docker compose up -d` |
| 开发权重联调 | 取消 compose 中 dev 环境变量注释（`PPG_ALLOW_DEV_WEIGHTS=1` + `weights_dev`/`hf_dev` 路径），开箱即用验证链路 |
| GPU | `PPG_DEVICE=cuda` 并取消 `gpus: all` 注释 |

停止与清理：

```bash
docker compose down            # 停止并移除容器（保留数据卷）
docker compose down -v         # 连同任务数据一并删除
```

## 11. 参考

本项目为独立搭建的新服务，以下列出实现过程中参考的工作（模型结构、特征方案与提示词）：

- FEEL: *Quantifying Heterogeneity in Physiological Signals for Generalizable Emotion Recognition*（NeurIPS 2025 D&B）— <https://github.com/alchemy18/FEEL>
- EEVR: *A Dataset of Paired Physiological Signals and Textual Descriptions for Joint Emotion Representation Learning*（NeurIPS 2024 D&B）— <https://github.com/alchemy18/EEVR>

预训练权重来自 HuggingFace 仓库 [`Pragya/EEVR`](https://huggingface.co/Pragya/EEVR)。
