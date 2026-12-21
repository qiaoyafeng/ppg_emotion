# 情绪分析接口对接文档（JSON 直传 PPG 数据）

本组接口用于直接提交 PPG（光电容积脉搏波）数值数据并获取情绪分析结果，无需文件上传。
推理给出四分类（quadrant）结果与对应的具体情绪；接口只返回最终结论，不暴露模型与过程细节。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/emotion` | 同步分析：直接返回四分类结果与情绪 |
| POST | `/api/v1/emotion/async` | 异步分析：202 返回 `task_id`，轮询获取结果 |
| GET | `/api/v1/emotion/{task_id}` | 获取异步任务的状态与结果 |

> 结果仅供研究与演示，不构成医疗或心理诊断。

---

## 1. 通用约定

- 基础地址：`http://<host>:<port>`（默认 `http://127.0.0.1:8000`）
- 请求体格式：`Content-Type: application/json`，UTF-8 编码
- 时间戳：任务记录中的时间为 ISO 8601 UTC（如 `2026-12-03T06:11:07+00:00`）
- 无鉴权；任务表在进程内存中，服务为单 worker 运行

### 1.1 错误响应格式

业务错误与非 2xx 响应统一为：

```json
{
  "status": "failed",
  "error": {
    "code": "BAD_CHANNEL",
    "message": "错误概述（中文）",
    "hint": "处理建议（中文）"
  }
}
```

### 1.2 请求体字段

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `ppg` | number[] | 二选一 | 单通道 PPG 数值数组 |
| `ppgData` | object | 二选一 | 多通道对象，键为 `green` / `red` / `infrared`，值为数值数组 |
| `sampleRate` | int | 是 | PPG 采样率（Hz），完全决定采样率，不做自动识别 |
| `timestamp` | int / string | 否 | 单个起始时间戳（Unix 毫秒数字或 ISO 8601 字符串），仅作记录，不参与推理 |
| `duration` | int | 否 | 信号时长（秒），**默认 60**；用于交叉校验采样点数，容差 5% |
| `channel` | string | 否 | 多通道时选择一条：`green` / `red` / `infrared`；默认 `green`，无 `green` 时按 green → red → infrared 取第一条存在的 |

校验规则：

- `ppg` 与 `ppgData` 必须提供其一，否则报 `BAD_CHANNEL`。
- `sampleRate` 必须为正整数，否则报 `BAD_REQUEST`（422）。
- `duration` 必须为整数（默认 60）。实际采样点数与 `sampleRate × duration` 偏差超过 5% 时报
  `TOO_LONG`（点数偏多）或 `TOO_SHORT`（点数偏少）。
- 采样点数上限由服务配置 `PPG_MAX_UPLOAD_MB` 决定（每点按 8 字节估算，默认 50 MB 约 655 万点），
  超限报 `TOO_LARGE`（HTTP 413）。
- 数组中出现少量无法解析/非有限值时会被丢弃；超过 10% 时报 `INVALID_FILE`。
- 窗口切分、重采样（统一到 100 Hz）与特征缩放使用服务端默认配置，不通过请求参数暴露。

---

## 2. POST /api/v1/emotion（同步）

提交数据后阻塞等待推理完成（通常 5~60 秒，取决于数据长度），直接返回最终结果。

### 2.1 请求示例

单通道：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/emotion \
     -H "Content-Type: application/json" \
     -d '{
       "ppg": [0.6, 0.61, 0.59, 0.62],
       "sampleRate": 100,
       "timestamp": 1733200000000,
       "duration": 60
     }'
```

多通道（默认取 `green`，可用 `channel` 指定）：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/emotion \
     -H "Content-Type: application/json" \
     -d @data/samples/sample_multichannel_60s.json
```

### 2.2 成功响应（HTTP 200）

只包含四分类结果与对应情绪两个顶层字段：

```json
{
  "quadrant": {
    "index": 0,
    "code": "HANV",
    "name_en": "High Arousal / Negative Valence",
    "label_zh": "负效价 · 高唤醒",
    "valence": "negative",
    "arousal": "high"
  },
  "emotion": {
    "primary_zh": "紧张 / 焦虑 / 愤怒 / 恐惧",
    "primary_en": "tension / anxiety / anger / fear",
    "keywords_zh": ["紧张", "焦虑", "愤怒", "恐惧", "挫败", "恐慌"],
    "description_zh": "交感神经激活明显、主观体验偏负性，常见于应激、紧张与敌意状态。"
  }
}
```

### 2.3 字段说明

#### quadrant（四分类结果）

| 字段 | 类型 | 说明 |
|---|---|---|
| `index` | int | 象限索引 0~3 |
| `code` | string | 象限代码，见下表 |
| `name_en` | string | 英文名 |
| `label_zh` | string | 中文标签 |
| `valence` | string | 效价方向：`positive` / `negative` |
| `arousal` | string | 唤醒水平：`high` / `low` |

| index | code | label_zh | 对应情绪（primary_zh） |
|---|---|---|---|
| 0 | HANV | 负效价 · 高唤醒 | 紧张 / 焦虑 / 愤怒 / 恐惧 |
| 1 | HAPV | 正效价 · 高唤醒 | 开心 / 兴奋 / 热情 / 愉悦 |
| 2 | LANV | 负效价 · 低唤醒 | 悲伤 / 疲惫 / 无聊 / 失落 |
| 3 | LAPV | 正效价 · 低唤醒 | 平静 / 放松 / 满足 / 舒适 |

#### emotion（对应情绪）

| 字段 | 类型 | 说明 |
|---|---|---|
| `primary_zh` | string | 主要情绪（中文，`/` 分隔多个候选词） |
| `primary_en` | string | 主要情绪（英文） |
| `keywords_zh` | string[] | 关键词列表 |
| `description_zh` | string | 中文描述 |

---

## 3. POST /api/v1/emotion/async（异步）

提交数据后立即返回任务 ID，推理在后台执行，客户端轮询 `GET /api/v1/emotion/{task_id}` 获取结果。

### 3.1 请求示例

```bash
curl -X POST http://127.0.0.1:8000/api/v1/emotion/async \
     -H "Content-Type: application/json" \
     -d @data/samples/sample_single_60s.json
```

请求体与同步接口完全相同（见 §1.2）。

### 3.2 响应（HTTP 202）

```json
{
  "task_id": "ppge_20261203T062428_2d9dad58fff0454e912e40d8fe1b60db",
  "status": "queued",
  "created_at": "2026-12-03T06:24:28+00:00",
  "poll_url": "/api/v1/emotion/ppge_20261203T062428_2d9dad58fff0454e912e40d8fe1b60db"
}
```

| 字段 | 说明 |
|---|---|
| `task_id` | 任务唯一标识（`ppge_` 任务类型前缀 + UTC 时间戳 + 32 位十六进制随机后缀），同时用于轮询路径 |
| `status` | 创建时固定为 `queued` |
| `created_at` | 任务创建时间（ISO 8601 UTC） |
| `poll_url` | 轮询地址 |

---

## 4. GET /api/v1/emotion/{task_id}（获取任务）

获取异步任务的状态与结果；任务未完成时返回当前状态，可据此轮询。

### 4.1 请求

```bash
curl http://127.0.0.1:8000/api/v1/emotion/ppge_20261203T062428_2d9dad58fff0454e912e40d8fe1b60db
```

### 4.2 响应

任务进行中（`status` 为 `queued` / `running`，`result` 与 `error` 为 `null`）：

```json
{
  "task_id": "ppge_20261203T062428_2d9dad58fff0454e912e40d8fe1b60db",
  "status": "running",
  "created_at": "2026-12-03T06:24:28+00:00",
  "started_at": "2026-12-03T06:24:28+00:00",
  "finished_at": null,
  "progress": {"stage": "features", "current": 1, "total": 1},
  "result": null,
  "error": null
}
```

任务成功（`status` 为 `succeeded`，`result` 结构与同步接口一致）：

```json
{
  "task_id": "ppge_20261203T062428_2d9dad58fff0454e912e40d8fe1b60db",
  "status": "succeeded",
  "created_at": "2026-12-03T06:24:28+00:00",
  "started_at": "2026-12-03T06:24:28+00:00",
  "finished_at": "2026-12-03T06:24:41+00:00",
  "progress": {"stage": "done", "current": 1, "total": 1},
  "result": {
    "quadrant": {"index": 0, "code": "HANV", "name_en": "...", "label_zh": "负效价 · 高唤醒", "valence": "negative", "arousal": "high"},
    "emotion": {"primary_zh": "紧张 / 焦虑 / 愤怒 / 恐惧", "primary_en": "...", "keywords_zh": [...], "description_zh": "..."}
  },
  "error": null
}
```

任务失败（`status` 为 `failed`，`error` 结构同 §1.1）：

```json
{
  "task_id": "ppge_...",
  "status": "failed",
  "created_at": "...",
  "started_at": "...",
  "finished_at": "...",
  "progress": {"stage": "failed", "current": 0, "total": 1},
  "result": null,
  "error": {"code": "NO_VALID_WINDOWS", "message": "...", "hint": "..."}
}
```

任务不存在（HTTP 404）：

```json
{"status": "failed", "error": {"code": "INVALID_FILE", "message": "任务不存在: ppge_...", "hint": ""}}
```

### 4.3 任务记录字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `task_id` | string | 任务 ID |
| `status` | string | `queued` / `running` / `succeeded` / `failed` / `canceled` |
| `created_at` / `started_at` / `finished_at` | string / null | 创建 / 开始 / 结束时间（ISO 8601 UTC） |
| `progress` | object | `stage`（阶段名）+ `current` / `total`（进度计数） |
| `result` | object / null | 最终结果（仅 `succeeded` 时非空，结构见 §2.2） |
| `error` | object / null | 错误信息（仅 `failed` 时非空，结构见 §1.1） |

---

## 5. 错误码

| code | HTTP | 触发场景 |
|---|---|---|
| `BAD_REQUEST` | 422 | 请求体不合法（如 `sampleRate` 缺失或非整数） |
| `BAD_CHANNEL` | 422 | 未提供 `ppg` / `ppgData`；`channel` 不存在或不被支持 |
| `INVALID_FILE` | 422 | 数组非数值、有效采样点不足、无法解析的点超过 10% |
| `TOO_SHORT` | 422 | 采样点数明显少于 `sampleRate × duration` |
| `TOO_LONG` | 422 | 采样点数明显多于 `sampleRate × duration` |
| `TOO_LARGE` | 413 | 采样点数超过服务上限 |
| `BAD_FS` | 422 | `sampleRate` 超出允许范围 |
| `NO_VALID_WINDOWS` | 422 | 信号质量检查未通过，无法推理 |
| `FEATURE_EXTRACTION_FAILED` | 422 | 特征提取失败 |
| `WEIGHTS_NOT_FOUND` / `WEIGHTS_INVALID` | 503 | 服务未就绪（权重缺失或损坏） |
| `INTERNAL_ERROR` | 500 | 服务器内部错误 |
| `CANCELED` | — | 任务被取消（仅出现在任务记录中） |

---

## 6. 调用流程示例

### 6.1 同步调用

```bash
curl -X POST http://127.0.0.1:8000/api/v1/emotion \
     -H "Content-Type: application/json" \
     -d @data/samples/sample_single_60s.json
```

响应即最终结果（§2.2），无需后续请求。

### 6.2 异步调用 + 轮询

```bash
# 1) 提交任务
curl -X POST http://127.0.0.1:8000/api/v1/emotion/async \
     -H "Content-Type: application/json" \
     -d @data/samples/sample_multichannel_60s.json
# -> {"task_id":"ppge_...","status":"queued","poll_url":"/api/v1/emotion/ppge_..."}

# 2) 轮询任务状态，直到 status 为 succeeded / failed / canceled
curl http://127.0.0.1:8000/api/v1/emotion/ppge_...
```

轮询建议间隔 1~2 秒；短数据（1 分钟）通常在数十秒内完成。

---

## 7. 样例数据

`data/samples/` 下提供可直接作为请求体的样例（重新生成：`uv run python scripts/make_api_samples.py`）：

| 文件 | 说明 |
|---|---|
| `sample_single_60s.json` | 单通道 100 Hz × 60 秒（Unix 毫秒时间戳） |
| `sample_single_120s.json` | 单通道 100 Hz × 120 秒（ISO 8601 时间戳） |
| `sample_multichannel_60s.json` | green / red / infrared 三通道 × 60 秒 |
| `sample_single_64hz.json` | 单通道 64 Hz × 60 秒（验证重采样） |

---

## 8. 注意事项

- **数据长度**：最短可分析时长由服务端窗口配置决定（默认窗口 30 s、步长 15 s、末尾最短 15 s），
  建议提交 50 秒以上数据以便切出多个有效窗口；单次提交请勿超过采样点上限。
- **采样率**：`sampleRate` 必须真实反映数组采样率，错误值会导致推理结果不可靠；
  任意采样率（25~2000 Hz 内）都会被统一重采样到 100 Hz 工作率。
- **多通道**：服务只用一条通道推理（默认 `green`）；红/绿/红外均可，请保证所选通道为有效脉搏波。
- **窗口质量门槛**：单窗口需满足峰数下限（按窗口时长折算，每 60 秒至少 20 个峰）且心率在 25–220 BPM 之间，
  平坦/噪声/搏动过少的窗口会被跳过；全部窗口均未通过时返回 `NO_VALID_WINDOWS`（422）。
- **同步接口超时**：同步推理耗时与数据长度正相关，客户端应设置较长超时（建议 ≥ 120 秒）；
  对稳定性要求高的场景推荐使用异步接口。
- **任务持久性**：任务表保存在服务进程内，重启后未完成任务标记为 `failed`；
  已完成任务的保留时间由服务端配置决定。
- **并发**：推理串行执行（单 worker），多客户端并发提交的任务会排队。
