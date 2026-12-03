"use strict";

const $ = (selector) => document.querySelector(selector);

const STAGE_LABELS = {
  queued: "排队中",
  prepare: "准备输入",
  windows: "切分窗口",
  features: "提取 PPG 特征",
  inference: "推理",
  done: "完成",
};

const state = { file: null, taskId: null, timer: null, deadline: 0 };

document.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  checkHealth();
});

function bindEvents() {
  const dropzone = $("#dropzone");
  const input = $("#file-input");

  dropzone.addEventListener("click", () => input.click());
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") input.click();
  });
  input.addEventListener("change", () => setFile(input.files?.[0] || null));

  ["dragenter", "dragover"].forEach((name) =>
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((name) =>
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) setFile(file);
  });

  $("#submit").addEventListener("click", submit);
  $("#demo").addEventListener("click", runDemo);
  $("#reset").addEventListener("click", resetAll);
}

async function checkHealth() {
  const badge = $("#service-badge");
  try {
    const response = await fetch("/api/v1/health");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (data.status === "ok") {
      badge.textContent = "服务就绪";
      badge.className = "badge badge-ok";
    } else {
      badge.textContent = "服务异常";
      badge.className = "badge badge-warn";
    }
  } catch (error) {
    badge.textContent = "无法连接服务";
    badge.className = "badge badge-warn";
  }
}

function setFile(file) {
  state.file = file;
  $("#file-name").textContent = file ? `已选择：${file.name}（${(file.size / 1024).toFixed(1)} KB）` : "";
  $("#submit").disabled = !file;
}

function paramsForm() {
  const form = new FormData();
  const fs = ($("#fs").value || "auto").trim();
  form.append("fs", fs || "auto");
  form.append("target_fs", $("#target-fs").value || "100");
  form.append("resample", $("#resample").checked ? "true" : "false");
  form.append("window_sec", $("#window-sec").value || "60");
  form.append("hop_sec", $("#hop-sec").value || "30");
  form.append("scaler", $("#scaler").value);
  const channel = $("#channel").value.trim();
  if (channel) form.append("channel", channel);
  return form;
}

async function submit() {
  if (!state.file) return;
  resetTask();
  const form = paramsForm();
  form.append("file", state.file, state.file.name);
  $("#submit").disabled = true;
  try {
    const response = await fetch("/api/v1/ppg", { method: "POST", body: form });
    await handleCreateResponse(response);
  } catch (error) {
    showError({ code: "NETWORK_ERROR", message: String(error), hint: "请检查服务是否运行。" });
  } finally {
    $("#submit").disabled = !state.file;
  }
}

async function runDemo() {
  resetTask();
  const form = new FormData();
  form.append("fs", "100");
  form.append("duration_sec", "300");
  form.append("heart_rate_bpm", "72");
  form.append("scaler", $("#scaler").value);
  try {
    const response = await fetch("/api/v1/demo", { method: "POST", body: form });
    await handleCreateResponse(response);
  } catch (error) {
    showError({ code: "NETWORK_ERROR", message: String(error), hint: "请检查服务是否运行。" });
  }
}

async function handleCreateResponse(response) {
  const data = await response.json().catch(() => null);
  if (!response.ok || !data || !data.task_id) {
    const error = (data && data.error) || { code: `HTTP_${response.status}`, message: "请求失败", hint: "" };
    showError(error);
    return;
  }
  state.taskId = data.task_id;
  $("#task-id").textContent = data.task_id;
  $("#task-panel").classList.remove("hidden");
  setStatus("queued");
  state.deadline = Date.now() + 5 * 60 * 1000;
  poll();
}

function poll() {
  clearTimeout(state.timer);
  if (!state.taskId) return;
  if (Date.now() > state.deadline) {
    showError({ code: "TIMEOUT", message: "等待结果超时（5 分钟）。", hint: "请稍后在任务列表中查看。" });
    return;
  }
  state.timer = setTimeout(async () => {
    try {
      const response = await fetch(`/api/v1/tasks/${state.taskId}`);
      const record = await response.json();
      if (!response.ok) {
        showError(record.error || { code: `HTTP_${response.status}`, message: "查询任务失败" });
        return;
      }
      setStatus(record.status, record.progress);
      if (record.status === "succeeded") {
        renderResult(record.result);
        return;
      }
      if (record.status === "failed" || record.status === "canceled") {
        showError(record.error || { code: record.status.toUpperCase(), message: "任务失败", hint: "" });
        return;
      }
      poll();
    } catch (error) {
      showError({ code: "NETWORK_ERROR", message: String(error), hint: "轮询中断。" });
    }
  }, 1000);
}

function setStatus(status, progress) {
  const badge = $("#task-status");
  const labels = { queued: "排队中", running: "推理中", succeeded: "已完成", failed: "失败", canceled: "已取消" };
  badge.textContent = labels[status] || status;
  badge.className = "badge " + (status === "succeeded" ? "badge-ok" : status === "failed" ? "badge-warn" : "badge-wait");
  if (progress) {
    const stage = STAGE_LABELS[progress.stage] || progress.stage || "";
    const total = Math.max(1, progress.total || 1);
    const percent = Math.min(100, Math.round(((progress.current || 0) / total) * 100));
    $("#progress-bar").style.width = `${status === "succeeded" ? 100 : percent}%`;
    $("#progress-text").textContent = `${stage} ${progress.current || 0}/${progress.total || 0}`;
  }
}

function renderResult(result) {
  if (!result) return;
  $("#result-panel").classList.remove("hidden");
  $("#error-panel").classList.add("hidden");

  const emotion = result.emotion || {};
  $("#emotion-zh").textContent = emotion.primary_zh || "—";
  $("#emotion-en").textContent = emotion.primary_en || "";
  $("#emotion-desc").textContent = emotion.description_zh || "";
  if (typeof result.confidence === "number") {
    $("#confidence").textContent = `置信度 ${(result.confidence * 100).toFixed(1)}%`;
  }
  const keywords = $("#keywords");
  keywords.innerHTML = "";
  (emotion.keywords_zh || []).forEach((word) => {
    const span = document.createElement("span");
    span.textContent = word;
    keywords.appendChild(span);
  });

  const quadrant = result.quadrant || {};
  $("#quadrant-badge").textContent = `${quadrant.code || "—"} · ${quadrant.label_zh || ""}`;
  const agreement = Boolean(result.agreement);
  $("#agreement-badge").classList.toggle("hidden", !agreement);
  $("#disagreement-badge").classList.toggle("hidden", agreement);

  document.querySelectorAll(".qcell").forEach((cell) => {
    cell.classList.toggle("active", cell.dataset.code === quadrant.code);
  });

  const valence = result.valence || {};
  const arousal = result.arousal || {};
  $("#valence-label").textContent = valence.label_zh || "—";
  $("#arousal-label").textContent = arousal.label_zh || "—";
  const vProb = Number(valence.prob_high ?? 0);
  const aProb = Number(arousal.prob_high ?? 0);
  $("#valence-bar").style.width = `${(vProb * 100).toFixed(1)}%`;
  $("#arousal-bar").style.width = `${(aProb * 100).toFixed(1)}%`;
  $("#valence-prob").textContent = `${(vProb * 100).toFixed(1)}%`;
  $("#arousal-prob").textContent = `${(aProb * 100).toFixed(1)}%`;
}

function showError(error) {
  $("#error-panel").classList.remove("hidden");
  $("#error-message").textContent = (error && error.message) || "未知错误";
  $("#error-hint").textContent = (error && error.hint) || "";
  $("#error-code").textContent = (error && error.code) || "";
  $("#task-status").textContent = "失败";
  $("#task-status").className = "badge badge-warn";
  clearTimeout(state.timer);
}

function resetTask() {
  clearTimeout(state.timer);
  state.taskId = null;
  $("#task-panel").classList.add("hidden");
  $("#result-panel").classList.add("hidden");
  $("#error-panel").classList.add("hidden");
  $("#progress-bar").style.width = "0%";
  $("#progress-text").textContent = "—";
  $("#task-id").textContent = "—";
}

function resetAll() {
  resetTask();
  setFile(null);
  $("#file-input").value = "";
}
