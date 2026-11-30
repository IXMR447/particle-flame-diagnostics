/* 颗粒-火焰耦合诊断平台 · 前端（无构建步骤，直接由 server.py 托管） */

const ADVANCED_GROUPS = new Set(["flow", "preprocess", "output1", "coupling"]);
const IMG_EXTS = new Set([".png", ".jpg", ".jpeg", ".bmp", ".gif"]);
const VIDEO_EXTS = new Set([".mp4", ".avi", ".webm"]);
const TEXT_EXTS = new Set([".csv", ".txt", ".json"]);
const LAYER_NAMES = ["combined", "particles", "flames", "diagnostics"];
const SEQUENCE_MIN = 6;

const state = {
  schema: null,
  values: {},
  dataset: null,
  datasetPath: null,
  workspaces: [],
  currentWorkspace: localStorage.getItem("flameWorkspace") || null,
  allJobs: [],
  models: { yolo: [], sam: [] },
  presets: [],
  jobs: [],
  currentJob: null,
  compareJobA: null,
  compareJobB: null,
  evalJob: null,
  openGroups: new Set(["run", "flame"]),
  logOffset: 0,
  timer: null,
  uploadKind: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok || data.ok === false) {
    throw new Error(data.error || `HTTP ${response.status}`);
  }
  return data;
}

function toast(message, isError = false) {
  const node = $("#toast");
  node.textContent = message;
  node.className = "toast show" + (isError ? " error" : "");
  clearTimeout(node._timer);
  node._timer = setTimeout(() => (node.className = "toast"), 3200);
}

function fmtDuration(seconds) {
  if (seconds == null) return "";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  return `${Math.floor(s / 60)}m${String(s % 60).padStart(2, "0")}s`;
}

function renderBreadcrumb(labelEl, path, onNavigate) {
  labelEl.innerHTML = "";
  const root = document.createElement("span");
  root.className = "crumb";
  root.textContent = "/";
  root.onclick = () => onNavigate("");
  labelEl.appendChild(root);

  const parts = path.split("/").filter(Boolean);
  let acc = "";
  parts.forEach((part, index) => {
    acc = acc ? `${acc}/${part}` : part;
    const target = acc;
    const sep = document.createElement("span");
    sep.className = "crumb-sep";
    sep.textContent = " / ";
    labelEl.appendChild(sep);

    const seg = document.createElement("span");
    seg.className = "crumb" + (index === parts.length - 1 ? " current" : "");
    seg.textContent = part;
    seg.onclick = () => onNavigate(target);
    labelEl.appendChild(seg);
  });
}

function fmtSize(bytes) {
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1048576) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1048576).toFixed(1)} MB`;
}

/* ------------------------------------------------------------------ 启动 */

async function boot() {
  try {
    const data = await api("/api/state");
    state.schema = data.schema;
    state.values = { ...data.schema.defaults };
    state.models = data.models;
    state.presets = data.presets;
    state.workspaces = data.workspaces || [];

    renderDatasets(data.datasets);
    renderModels();
    renderParams();
    renderPresets();
    updateRunHint();
    await refreshJobs();
  } catch (error) {
    toast(error.message, true);
  }
  pollEnv();
}

/* ------------------------------------------------------------------ 数据集 */

function renderDatasets(datasets) {
  state.datasets = datasets;
  const list = $("#datasetList");
  list.innerHTML = "";
  $("#datasetCount").textContent = datasets.length ? `${datasets.length} 组` : "";
  if (!datasets.length) {
    state.dataset = null;
    state.datasetPath = null;
    state.currentWorkspace = null;
    localStorage.removeItem("flameWorkspace");
    list.innerHTML = `<p class="hint">尚无实验工作空间，请先导入一组实验数据。</p>`;
    return;
  }
  let selectedIndex = datasets.findIndex((ds) => ds.workspace_id === state.currentWorkspace);
  if (selectedIndex < 0) selectedIndex = 0;
  datasets.forEach((ds, index) => {
    const item = document.createElement("div");
    item.className = "list-item" + (index === selectedIndex ? " active" : "");
    const thumb = ds.has_thumb ? `<img class="thumb" loading="lazy" src="/workspace-thumb/${encodeURIComponent(ds.workspace_id)}" alt="">` : `<span class="thumb"></span>`;
    item.innerHTML = `${thumb}<span class="info"><span class="name">${escapeHtml(ds.display_name || ds.name)}</span><span class="frames">${ds.frames} 帧 · 实验输入</span></span>`;
    item.onclick = () => {
      $$("#datasetList .list-item").forEach((n) => n.classList.remove("active"));
      item.classList.add("active");
      state.dataset = ds.name;
      state.datasetPath = ds.path;
      state.currentWorkspace = ds.workspace_id;
      localStorage.setItem("flameWorkspace", ds.workspace_id);
      updateRunHint();
      refreshJobs().catch((error) => toast(error.message, true));
      if (window.refreshWorkspace) window.refreshWorkspace();
    };
    list.appendChild(item);
    const image = item.querySelector("img");
    if (image) image.onerror = () => { image.style.visibility = "hidden"; };
    if (index === selectedIndex) {
      state.dataset = ds.name;
      state.datasetPath = ds.path;
      state.currentWorkspace = ds.workspace_id;
      localStorage.setItem("flameWorkspace", ds.workspace_id);
    }
  });
}

window.selectWorkspace = async (workspaceId) => {
  const dataset = (state.datasets || []).find((item) => item.workspace_id === workspaceId);
  if (!dataset) return;
  state.currentWorkspace = workspaceId;
  state.dataset = dataset.name;
  state.datasetPath = dataset.path;
  localStorage.setItem("flameWorkspace", workspaceId);
  renderDatasets(state.datasets);
  await refreshJobs();
  updateRunHint();
  if (window.refreshWorkspace) window.refreshWorkspace();
};

/* ------------------------------------------------------------------ 权重 */

function renderModels() {
  const fill = (select, items) => {
    const previous = select.value;
    select.innerHTML = `<option value="">— 未选择 —</option>`;
    items.forEach((m) => {
      const option = document.createElement("option");
      option.value = m.path;
      option.textContent = `${m.name} · ${m.size_mb}MB`;
      select.appendChild(option);
    });
    if (previous && items.some((m) => m.path === previous)) select.value = previous;
  };
  fill($("#weightsYolo"), state.models.yolo);
  fill($("#weightsSam"), state.models.sam);
  fill($("#weightsFlame"), state.models.flame || []);
  if (!state.values.weights_flame && state.models.flame?.length === 1) state.values.weights_flame = state.models.flame[0].path;
  if (!state.values.weights_yolo && state.models.yolo?.length === 1) state.values.weights_yolo = state.models.yolo[0].path;
  if (state.values.weights_flame) $("#weightsFlame").value = state.values.weights_flame;
  if (state.values.weights_yolo) $("#weightsYolo").value = state.values.weights_yolo;
  if (state.values.weights_sam) $("#weightsSam").value = state.values.weights_sam;
  updateRunHint();
}

$$("[data-upload]").forEach((button) => {
  button.onclick = () => {
    state.uploadKind = button.dataset.upload;
    $("#fileInput").click();
  };
});

$("#fileInput").onchange = async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    toast(`上传 ${file.name}…`);
    const data = await api(`/api/models/${encodeURIComponent(file.name)}`, { method: "PUT", body: file });
    state.models = data.models;
    const key = state.uploadKind === "sam" ? "sam" : state.uploadKind === "flame" ? "flame" : "yolo";
    const match = state.models[key].find((m) => m.name === file.name);
    renderModels();
    if (match) {
      $({sam:"#weightsSam",flame:"#weightsFlame",yolo:"#weightsYolo"}[key]).value = match.path;
      state.values[{sam:"weights_sam",flame:"weights_flame",yolo:"weights_yolo"}[key]] = match.path;
    }
    toast(`已上传 ${file.name}`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    event.target.value = "";
  }
};

$("#weightsYolo").onchange = (e) => {
  state.values.weights_yolo = e.target.value;
  updateRunHint();
};
$("#weightsSam").onchange = (e) => {
  state.values.weights_sam = e.target.value;
  updateRunHint();
};
$("#weightsFlame").onchange = (e) => {
  state.values.weights_flame = e.target.value;
  updateRunHint();
};

/* ------------------------------------------------------------------ 参数 */

function renderParams() {
  const container = $("#paramGroups");
  container.innerHTML = "";
  const showAdvanced = $("#advancedToggle").checked;

  state.schema.groups.forEach((group) => {
    const isAdvanced = ADVANCED_GROUPS.has(group.id);
    if (isAdvanced && !showAdvanced) return;

    const details = document.createElement("details");
    details.className = "group";
    details.dataset.groupId = group.id;
    details.open = state.openGroups.has(group.id);
    details.ontoggle = () => {
      if (suppressGroupTracking) return;
      if (details.open) state.openGroups.add(group.id);
      else state.openGroups.delete(group.id);
    };

    const summary = document.createElement("summary");
    summary.innerHTML = `<h3>${group.title}</h3>` +
      (isAdvanced ? `<span class="count">高级</span>` : "");
    details.appendChild(summary);

    if (group.desc) {
      const desc = document.createElement("div");
      desc.className = "group-desc";
      desc.textContent = group.desc;
      details.appendChild(desc);
    }

    const grid = document.createElement("div");
    grid.className = "grid";
    group.params.forEach((param) => grid.appendChild(buildParam(param)));
    details.appendChild(grid);
    container.appendChild(details);
  });

  applyParamSearch($("#paramSearch").value);
}

let suppressGroupTracking = false;

function applyParamSearch(query) {
  const needle = query.trim().toLowerCase();
  let totalHits = 0;
  suppressGroupTracking = true;
  $$("#paramGroups .group").forEach((details) => {
    let groupHits = 0;
    details.querySelectorAll(".param").forEach((el) => {
      const match = !needle || el.dataset.search.includes(needle);
      el.classList.toggle("hit", Boolean(needle) && match);
      el.style.display = match ? "" : "none";
      if (match) groupHits += 1;
    });
    totalHits += groupHits;
    details.style.display = groupHits ? "" : "none";
    details.open = needle ? groupHits > 0 : state.openGroups.has(details.dataset.groupId);
  });
  // <details> 的 toggle 事件是异步排队触发的，这里晚一拍再放开追踪，
  // 否则上面这些"代码强制展开/折叠"会被误当成用户手动操作记进 openGroups。
  setTimeout(() => { suppressGroupTracking = false; }, 0);
  $("#paramSearchCount").textContent = needle ? `匹配 ${totalHits} 项` : "";
}

$("#paramSearch").oninput = () => applyParamSearch($("#paramSearch").value);

function isDirty(key) {
  const def = state.schema.defaults[key];
  return String(state.values[key]) !== String(def);
}

function paramKeyList() {
  return state.schema.groups.flatMap((g) => g.params.map((p) => p.key));
}

function refreshDirtyBadge(wrap, key) {
  const badge = wrap.querySelector(".param-dirty");
  if (!badge) return;
  const dirty = isDirty(key);
  badge.hidden = !dirty;
  badge.title = dirty ? `默认值 ${state.schema.defaults[key]}，点击复位` : "";
  const counter = $("#paramDirtyCount");
  if (counter) {
    const total = paramKeyList().filter(isDirty).length;
    counter.textContent = total ? `已修改 ${total} 项` : "";
    counter.hidden = total === 0;
  }
}

function buildParam(param) {
  const wrap = document.createElement("div");
  wrap.className = "param" + (param.kind === "bool" ? " bool" : "");
  wrap.dataset.search = [param.label, param.key, param.unit, param.help].filter(Boolean).join(" ").toLowerCase();

  const head = document.createElement("div");
  head.className = "param-head";
  const label = document.createElement("label");
  label.textContent = param.label;
  head.appendChild(label);
  if (param.unit) {
    const unit = document.createElement("span");
    unit.className = "unit";
    unit.textContent = param.unit;
    head.appendChild(unit);
  }

  const badge = document.createElement("button");
  badge.type = "button";
  badge.className = "param-dirty";
  badge.hidden = true;
  badge.textContent = "已改";
  badge.onclick = () => {
    state.values[param.key] = state.schema.defaults[param.key];
    renderParams();
    toast(`已复位「${param.label}」`);
  };
  head.appendChild(badge);
  wrap.appendChild(head);

  let input;
  const value = state.values[param.key];

  if (param.kind === "bool") {
    input = document.createElement("input");
    input.type = "checkbox";
    input.checked = Boolean(value);
    input.onchange = () => {
      state.values[param.key] = input.checked;
      refreshDirtyBadge(wrap, param.key);
    };
    const holder = document.createElement("label");
    holder.style.display = "flex";
    holder.style.alignItems = "center";
    holder.style.gap = "8px";
    holder.style.fontSize = "12.5px";
    holder.style.color = "var(--ink-2)";
    holder.appendChild(input);
    holder.appendChild(document.createTextNode(input.checked ? "启用" : "关闭"));
    input.addEventListener("change", () => (holder.lastChild.textContent = input.checked ? "启用" : "关闭"));
    wrap.appendChild(holder);
  } else if (param.kind === "choice") {
    input = document.createElement("select");
    param.choices.forEach((choice) => {
      const option = document.createElement("option");
      option.value = choice;
      option.textContent = choice;
      input.appendChild(option);
    });
    input.value = value;
    input.onchange = () => {
      state.values[param.key] = input.value;
      refreshDirtyBadge(wrap, param.key);
    };
    wrap.appendChild(input);
  } else {
    input = document.createElement("input");
    input.type = param.kind === "text" ? "text" : "number";
    if (param.kind !== "text") {
      if (param.min != null) input.min = param.min;
      if (param.max != null) input.max = param.max;
      input.step = param.step || "any";
    }
    input.value = value;
    input.oninput = () => {
      state.values[param.key] = param.kind === "text" ? input.value : Number(input.value);
      refreshDirtyBadge(wrap, param.key);
    };
    wrap.appendChild(input);
  }

  input.id = `param-${param.key}`;
  label.htmlFor = input.id;
  if (param.help) {
    const help = document.createElement("div");
    help.className = "help";
    help.textContent = param.help;
    wrap.appendChild(help);
  }
  refreshDirtyBadge(wrap, param.key);
  return wrap;
}

$("#advancedToggle").onchange = renderParams;

$("#resetBtn").onclick = () => {
  state.values = { ...state.schema.defaults };
  state.values.weights_yolo = $("#weightsYolo").value;
  state.values.weights_sam = $("#weightsSam").value;
  state.values.weights_flame = $("#weightsFlame").value;
  renderParams();
  toast("已恢复默认参数");
};

/* ------------------------------------------------------------------ 预设 */

function renderPresets() {
  const holder = $("#presetList");
  holder.innerHTML = "";
  state.presets.forEach((preset) => {
    const button = document.createElement("button");
    button.textContent = preset.name;
    button.title = preset.builtin ? "内置预设" : "自定义预设（点击应用，右键删除）";
    button.onclick = () => {
      Object.assign(state.values, preset.values);
      renderParams();
      toast(`已应用预设：${preset.name}`);
    };
    button.oncontextmenu = async (event) => {
      if (preset.builtin) return;
      event.preventDefault();
      if (!confirm(`删除预设「${preset.name}」？`)) return;
      await fetch(`/api/presets/${encodeURIComponent(preset.name)}`, { method: "DELETE" }).catch(() => {});
      toast("已删除（重启后生效）");
    };
    holder.appendChild(button);
  });
}

$("#savePreset").onclick = async () => {
  const name = prompt("预设名称", "我的参数");
  if (!name) return;
  try {
    const data = await api(`/api/presets/${encodeURIComponent(name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.values),
    });
    state.presets = data.presets;
    renderPresets();
    toast(`已保存预设：${name}`);
  } catch (error) {
    toast(error.message, true);
  }
};

/* ------------------------------------------------------------------ 运行 */

function selectedStages() {
  const stages = $$(".stages input:checked").map((input) => input.value);
  return stages.includes("2") ? ["1", "2"] : stages;
}

function updateRunHint() {
  const hint = $("#runHint");
  const stages = selectedStages();
  const missing = [];
  if (stages.includes("1") && !$("#weightsYolo").value) missing.push("YOLO 权重");
  if (stages.includes("2") && !$("#weightsFlame").value) missing.push("火焰分割权重");
  hint.textContent = missing.length ? `还需要：${missing.join("、")}` : stages.includes("2") ? "按顺序执行：颗粒追踪 → 火焰分割（本次重新生成颗粒结果）" : "";
}

$$(".stages input").forEach((input) => (input.onchange = updateRunHint));

$("#runBtn").onclick = async () => {
  if (!state.dataset) return toast("请先选择工作空间", true);
  const stages = selectedStages();
  if (!stages.length) return toast("至少选择一个阶段", true);

  const params = { ...state.values };
  params.weights_yolo = $("#weightsYolo").value;
  params.weights_sam = $("#weightsSam").value;
  params.weights_flame = $("#weightsFlame").value;

  $("#runBtn").disabled = true;
  $("#runBtn").textContent = "提交中…";
  try {
    const data = await api("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset: state.dataset, workspace_id: state.currentWorkspace, stages, params }),
    });
    toast(`任务已创建：${data.job.id}`);
    switchTab("jobs");
    await refreshJobs();
    selectJob(data.job.id);
    startPolling();
  } catch (error) {
    toast(error.message, true);
  } finally {
    $("#runBtn").disabled = false;
    $("#runBtn").textContent = "开始诊断";
  }
};

/* ------------------------------------------------------------------ 任务 */

async function refreshJobs() {
  const data = await api("/api/jobs");
  state.allJobs = data.jobs;
  state.jobs = state.currentWorkspace
    ? data.jobs.filter((job) => job.workspace_id === state.currentWorkspace)
    : [];
  renderJobs();
  const running = state.jobs.filter((j) => j.status === "running" || j.status === "queued");
  const badge = $("#jobBadge");
  badge.hidden = running.length === 0;
  badge.textContent = running.length;
  syncJobSelectors();
  if (window.refreshWorkspace) window.refreshWorkspace();
}

/* ---- 结果页 / 对比页 的任务下拉框 ---- */

function jobOptionLabel(job) {
  return `${job.name} · ${statusText(job)} · ${job.id.slice(-6)}`;
}

function fillJobSelect(select, keepValue) {
  select.innerHTML = state.jobs.map((j) => `<option value="${j.id}">${escapeHtml(jobOptionLabel(j))}</option>`).join("");
  if (keepValue && state.jobs.some((j) => j.id === keepValue)) select.value = keepValue;
  return select.value || null;
}

function syncJobSelectors() {
  const picked = fillJobSelect($("#resultsJobSelect"), state.currentJob);
  if (!state.currentJob && picked) state.currentJob = picked;

  fillJobSelect($("#compareJobA"), state.compareJobA);
  fillJobSelect($("#compareJobB"), state.compareJobB);
  if (!state.compareJobA && state.jobs[0]) {
    state.compareJobA = state.jobs[0].id;
    $("#compareJobA").value = state.compareJobA;
  }
  if (!state.compareJobB && state.jobs[1]) {
    state.compareJobB = state.jobs[1].id;
    $("#compareJobB").value = state.compareJobB;
  }

  const pickedEval = fillJobSelect($("#evalJobSelect"), state.evalJob);
  if (!state.evalJob && pickedEval) {
    state.evalJob = pickedEval;
    if ($("#tab-eval")?.classList.contains("active")) loadEvaluation(false);
  }
}

$("#resultsJobSelect").onchange = (event) => {
  state.currentJob = event.target.value || null;
  resultsBrowser.navigate("");
  const job = state.jobs.find((j) => j.id === state.currentJob);
  if (job) renderJobHeader(job);
};

function ensureCompareLoaded() {
  if (state.compareJobA && compareBrowserA.jobId !== state.compareJobA) compareBrowserA.navigate("");
  if (state.compareJobB && compareBrowserB.jobId !== state.compareJobB) compareBrowserB.navigate("");
}

$("#compareJobA").onchange = (event) => {
  state.compareJobA = event.target.value || null;
  ensureCompareLoaded();
  renderCompareSummary();
  renderParamDiff();
};
$("#compareJobB").onchange = (event) => {
  state.compareJobB = event.target.value || null;
  ensureCompareLoaded();
  renderCompareSummary();
  renderParamDiff();
};

/* ---- 参数差异表 ---- */

function paramLabel(key) {
  for (const group of state.schema.groups) {
    const found = group.params.find((p) => p.key === key);
    if (found) return found.label;
  }
  if (key === "weights_yolo") return "YOLO 权重";
  if (key === "weights_sam") return "SAM 权重";
  return key;
}

function fmtParamValue(key, value) {
  if (key === "weights_yolo" || key === "weights_sam") {
    if (!value) return "—";
    const parts = String(value).split(/[\\/]/);
    return parts[parts.length - 1];
  }
  if (typeof value === "boolean") return value ? "启用" : "关闭";
  return value === "" || value == null ? "—" : String(value);
}

function renderParamDiff() {
  const holder = $("#paramDiff");
  const jobA = state.jobs.find((j) => j.id === state.compareJobA);
  const jobB = state.jobs.find((j) => j.id === state.compareJobB);
  if (!jobA || !jobB) {
    holder.innerHTML = `<p class="empty-diff">选择两个任务后显示参数差异</p>`;
    return;
  }
  const keys = new Set([...Object.keys(jobA.params || {}), ...Object.keys(jobB.params || {})]);
  const rows = [];
  keys.forEach((key) => {
    const va = (jobA.params || {})[key];
    const vb = (jobB.params || {})[key];
    if (JSON.stringify(va) === JSON.stringify(vb)) return;
    rows.push({ key, va, vb });
  });
  if (!rows.length) {
    holder.innerHTML = `<p class="empty-diff">两个任务的参数完全一致（只有数据集或运行时间不同）</p>`;
    return;
  }
  rows.sort((a, b) => paramLabel(a.key).localeCompare(paramLabel(b.key), "zh"));
  const body = rows.map((r) => `
    <tr>
      <td>${escapeHtml(paramLabel(r.key))}</td>
      <td class="changed">${escapeHtml(fmtParamValue(r.key, r.va))}</td>
      <td class="changed">${escapeHtml(fmtParamValue(r.key, r.vb))}</td>
    </tr>`).join("");
  holder.innerHTML = `
    <table>
      <thead><tr><th>参数（共 ${rows.length} 项不同）</th><th>A · ${escapeHtml(jobA.name)}</th><th>B · ${escapeHtml(jobB.name)}</th></tr></thead>
      <tbody>${body}</tbody>
    </table>`;
}

function summaryLine(job) {
  if (!job) return "";
  const summary = job.summary || {};
  const bits = [];
  const s1 = summary["1"], s2 = summary["2"], s3 = summary["3"];
  if (s1) bits.push(`检测 ${s1.detections} / 轨迹 ${s1.tracks}`);
  if (s2) bits.push(`有火焰行 ${s2.rows_with_flame}/${s2.correspondence_rows} · 最大火焰 ${s2.max_flame_area}px²`);
  if (s3 && s3.states) bits.push(Object.entries(s3.states).map(([k, v]) => `${k} ${v}`).join("、"));
  return bits.length ? bits.join(" · ") : "暂无统计（任务可能还未跑完对应阶段）";
}

function renderCompareSummary() {
  const jobA = state.jobs.find((j) => j.id === state.compareJobA);
  const jobB = state.jobs.find((j) => j.id === state.compareJobB);
  $("#compareSummary").innerHTML =
    `<div><strong>A</strong> ${escapeHtml(summaryLine(jobA))}</div>` +
    `<div><strong>B</strong> ${escapeHtml(summaryLine(jobB))}</div>`;
}

$("#lockFrames").onchange = () => {
  if ($("#lockFrames").checked && compareBrowserA.seqImages.length) {
    compareBrowserB.setFrame(compareBrowserA.seqIndex);
  }
};

/* ------------------------------------------------------------------ 评估 */

function statTile(value, label, cls = "") {
  return `<div class="stat-tile"><div class="value ${cls}">${value}</div><div class="label">${label}</div></div>`;
}

function qualityBar(counts, total, key, label) {
  const n = counts[key] || 0;
  const pct = total ? (n / total) * 100 : 0;
  return `<div class="bar-row">
    <span>${label}</span>
    <div class="bar-track"><div class="bar-fill ${key}" style="width:${pct.toFixed(1)}%"></div></div>
    <span>${n}</span>
  </div>`;
}

function sparklineSvg(series, highlightPair) {
  const width = 640;
  const height = 70;
  const pad = 4;
  const values = series.map((item) => item.area);
  const max = Math.max(1, ...values);
  const stepX = series.length > 1 ? (width - 2 * pad) / (series.length - 1) : 0;
  const yOf = (value) => height - pad - (value / max) * (height - 2 * pad);
  const points = values.map((value, index) => `${(pad + index * stepX).toFixed(1)},${yOf(value).toFixed(1)}`).join(" ");
  let highlight = "";
  if (highlightPair) {
    const [i, j] = highlightPair;
    if (values[i] != null && values[j] != null) {
      const x1 = pad + i * stepX, y1 = yOf(values[i]);
      const x2 = pad + j * stepX, y2 = yOf(values[j]);
      highlight = `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#b42318" stroke-width="2.5"/>`;
    }
  }
  return `<svg class="sparkline" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
    <polyline points="${points}" fill="none" stroke="#0f766e" stroke-width="1.6"/>
    ${highlight}
  </svg>`;
}

function renderEvaluation(data) {
  const holder = $("#evalContent");
  const parts = [];
  const s1 = data.stage1;
  const s2 = data.stage2;
  const gt = data.gt;

  // 1. 数据完整性审计
  if (!s2 || !s2.available) {
    parts.push(`<div class="eval-card"><h3>数据完整性审计</h3>
      <div class="eval-empty">该任务还没有 02 · 火焰分割的输出，无法审计。</div></div>`);
  } else {
    const ok = s2.missing_count === 0;
    parts.push(`
      <div class="eval-card">
        <h3>数据完整性审计</h3>
        <div class="card-note">核对"每帧都处理过"和"每帧都有记录"是不是同一件事——技术说明书里点过名的坑（组1 的 correspondence.csv 曾只覆盖 24/25 帧）。</div>
        <div class="stat-grid">
          ${statTile(s2.input_frames, "输入帧数")}
          ${statTile(s2.flame_mask_files, "火焰掩膜文件数")}
          ${statTile(s2.correspondence_frames, s2.record_kind === "flame_frames" ? "火焰记录覆盖帧数" : "对应表覆盖帧数")}
          ${statTile(s2.missing_count, "缺失帧数", ok ? "" : "bad")}
        </div>
        ${ok ? "" : `<div class="warn-banner">有 ${s2.missing_count} 帧没有写入逐帧记录：${escapeHtml(s2.missing_frames.slice(0, 10).join("、"))}${s2.missing_frames.length > 10 ? " …" : ""}</div>`}
        ${s2.sequence_contiguous === false ? '<p class="jump-note">输入为非连续抽样；仅在原始帧号相邻时计算面积变化。</p>' : ''}
        ${s2.training_overlap ? '<p class="jump-note">这批图片参与过训练，只验证运行与输出完整性，不代表独立测试准确率。</p>' : ''}
      </div>`);
  }

  // 2. 轨迹质量分布
  if (!s1 || !s1.available) {
    parts.push(`<div class="eval-card"><h3>轨迹质量分布</h3>
      <div class="eval-empty">该任务还没有 01 · 颗粒追踪的输出。</div></div>`);
  } else {
    const counts = s1.quality_counts || {};
    const total = s1.track_count || 0;
    const interpRatio = s1.total_rows ? ((s1.interpolated_rows / s1.total_rows) * 100).toFixed(1) : "0.0";
    parts.push(`
      <div class="eval-card">
        <h3>轨迹质量分布</h3>
        <div class="card-note">按 track_id 去重统计；quality 的判定规则见 add_track_quality_columns：真实点数 / 拟合残差 / 速度上限。</div>
        <div class="stat-grid">
          ${statTile(total, "轨迹总数")}
          ${statTile(s1.real_rows, "真实检测行数")}
          ${statTile(s1.interpolated_rows, "插值补帧行数")}
          ${statTile(`${interpRatio}%`, "插值占比", interpRatio > 30 ? "warn" : "")}
        </div>
        <div class="bar-list" style="margin-top:10px">
          ${qualityBar(counts, total, "ok", "正常 ok")}
          ${qualityBar(counts, total, "short", "过短 short")}
          ${qualityBar(counts, total, "high_residual", "拟合残差过大")}
          ${qualityBar(counts, total, "high_speed", "速度异常")}
          ${qualityBar(counts, total, "unknown", "未知")}
        </div>
      </div>`);
  }

  // 3. 火焰稳定性（时间波动率，无需 GT）
  if (!s2 || !s2.available || !s2.area_series.length) {
    parts.push(`<div class="eval-card"><h3>火焰稳定性（时间波动率）</h3>
      <div class="eval-empty">没有可用的火焰掩膜序列。</div></div>`);
  } else {
    let highlightPair = null;
    if (s2.area_max_jump) {
      const i = s2.area_series.findIndex((x) => x.frame === s2.area_max_jump.from);
      if (i >= 0) highlightPair = [i, i + 1];
    }
    parts.push(`
      <div class="eval-card">
        <h3>火焰稳定性（时间波动率）</h3>
        <div class="card-note">逐帧火焰总面积；中位相对跳变越低说明光流传播/扩张限幅越有效。红线标出单帧最大跳变。</div>
        <div class="stat-grid">
          ${statTile(s2.mean_area, "平均面积 (px²)")}
          ${statTile(s2.max_area, "峰值面积 (px²)")}
          ${statTile(s2.area_jitter_median, "面积跳变中位数", s2.area_jitter_median > 0.5 ? "warn" : "")}
        </div>
        <div class="sparkline-wrap">${sparklineSvg(s2.area_series, highlightPair)}</div>
        ${s2.area_max_jump ? `<div class="jump-note">最大跳变：${escapeHtml(s2.area_max_jump.from)} → ${escapeHtml(s2.area_max_jump.to)}，相对变化 ${(s2.area_max_jump.ratio * 100).toFixed(0)}%</div>` : ""}
      </div>`);
  }

  // 4. 精度评估（需要人工标注 GT）
  if (!gt || !gt.available) {
    parts.push(`
      <div class="eval-card">
        <h3>精度评估（IoU / Dice）</h3>
        <div class="eval-empty">
          当前数据集没有放人工标注，无法报告精度——技术说明书也明确写了"不能把运行完成等同于分割正确"，这里如实留空，不编数字。<br><br>
          需要的格式：在数据集目录下建 <code>gt/</code> 文件夹，放 <code>&lt;帧名&gt;_mask.png</code>（0/255 二值图，与原图同尺寸）。<br>
          项目自带 <code>02_火焰分割与对应/src/annotate_flame.py</code> 可以手工标注生成这些文件；标注完成后点右上角"重新计算"即可看到结果。
        </div>
      </div>`);
  } else if (!gt.summary) {
    parts.push(`
      <div class="eval-card">
        <h3>精度评估（IoU / Dice）</h3>
        <div class="eval-empty">数据集提供了 ${gt.gt_frame_count} 张标注，但本任务处理的帧里没有标注帧（可能设置了帧数上限）。</div>
      </div>`);
  } else {
    const summary = gt.summary;
    const splitNames = { train: "训练集", val: "验证集" };
    const splitSummary = gt.split_summary || {};
    const warn = gt.used_gt_as_input_warning
      ? `<div class="warn-banner">该任务用 GT 辅助了 SAM 推理（use_gt_as_input），下面的数字不能当独立评分用。</div>`
      : "";
    const splitNote = Object.keys(splitSummary).length
      ? `<div class="warn-banner">这些标注就是训练该模型用的数据：训练集帧参与了权重更新，验证集帧用于挑选最佳轮次。两者都不是独立测试集，验证集数字只是相对更接近泛化表现。</div>
         <div class="stat-grid">
           ${Object.entries(splitSummary).map(([key, s]) =>
             statTile(`${s.mean_iou} / ${s.mean_dice}`, `${splitNames[key] || key} IoU / Dice（${s.count} 帧）`, key === "val" && s.mean_iou < 0.5 ? "warn" : "")).join("")}
         </div>`
      : "";
    const rows = gt.rows.map((r) => `
      <tr>
        <td>${escapeHtml(r.frame)}</td>
        ${Object.keys(splitSummary).length ? `<td>${escapeHtml(splitNames[r.split] || "—")}</td>` : ""}
        <td class="${r.iou < 0.3 ? "low" : ""}">${r.iou.toFixed(3)}</td>
        <td class="${r.dice < 0.3 ? "low" : ""}">${r.dice.toFixed(3)}</td>
        <td>${(r.fp_rate * 100).toFixed(1)}%</td>
        <td>${r.pred_area}</td>
        <td>${r.gt_area}</td>
      </tr>`).join("");
    parts.push(`
      <div class="eval-card">
        <h3>精度评估（IoU / Dice）</h3>
        <div class="card-note">标注帧 ${gt.gt_frame_count} 张，参与评分 ${summary.count} 张，其中 ${gt.matched_count} 张有对应预测掩膜。</div>
        ${warn}
        <div class="stat-grid">
          ${statTile(summary.mean_iou, "平均 IoU", summary.mean_iou < 0.5 ? "bad" : "")}
          ${statTile(summary.mean_dice, "平均 Dice", summary.mean_dice < 0.5 ? "bad" : "")}
          ${statTile(`${(summary.mean_fp_rate * 100).toFixed(1)}%`, "平均误检率")}
          ${statTile(summary.empty_pred_count, "空预测帧数")}
        </div>
        ${splitNote}
        <div class="eval-table-wrap">
          <table>
            <thead><tr><th>帧</th>${Object.keys(splitSummary).length ? "<th>划分</th>" : ""}<th>IoU</th><th>Dice</th><th>误检率</th><th>预测面积</th><th>标注面积</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>`);
  }

  // 5. 与数据提供方交付掩码的一致性（验证平台复现）
  const ref = data.reference;
  if (ref && ref.available) {
    parts.push(`
      <div class="eval-card">
        <h3>与交付结果一致性</h3>
        <div class="card-note">数据包附带了提供方用同一模型生成的火焰掩码，这一项只检验复现，不代表分割正确。提供方脚本把含 letterbox 填充的 448×640 掩码直接拉伸到原图尺寸，存在竖直方向的轻微错位；平台使用原分辨率对齐掩码，因此一致性约 0.88 属正常，小面积火焰帧差异最明显。</div>
        <div class="stat-grid">
          ${statTile(ref.frame_count, "对比帧数")}
          ${statTile(ref.mean_iou, "平均一致性 IoU", ref.mean_iou < 0.8 ? "warn" : "")}
          ${statTile(ref.min_iou, "最低一致性 IoU", ref.min_iou < 0.6 ? "warn" : "")}
        </div>
        <div class="jump-note">差异最大的帧：${ref.worst.map((r) => `${escapeHtml(r.frame)}（${r.iou.toFixed(3)}）`).join("、")}</div>
      </div>`);
  }

  holder.innerHTML = parts.join("");
}

async function loadEvaluation(force) {
  const jobId = $("#evalJobSelect").value;
  state.evalJob = jobId || null;
  if (!jobId) {
    $("#evalContent").innerHTML = `<div class="eval-empty">还没有任务可评估</div>`;
    return;
  }
  $("#evalHint").textContent = "计算中…";
  try {
    const data = await api(`/api/jobs/${jobId}/evaluate${force ? "?force=1" : ""}`);
    renderEvaluation(data);
  } catch (error) {
    $("#evalContent").innerHTML = `<div class="eval-empty">评估失败：${escapeHtml(error.message)}</div>`;
  } finally {
    $("#evalHint").textContent = "";
  }
}

$("#evalJobSelect").onchange = () => loadEvaluation(false);
$("#evalRefresh").onclick = () => loadEvaluation(true);

function renderJobs() {
  const list = $("#jobList");
  list.innerHTML = "";
  if (!state.jobs.length) {
    list.innerHTML = `<p class="hint">还没有任务</p>`;
    return;
  }
  state.jobs.forEach((job) => {
    const item = document.createElement("div");
    item.className = "job-item" + (state.currentJob === job.id ? " active" : "");
    const elapsed = job.started ? (job.ended || Date.now() / 1000) - job.started : 0;
    item.innerHTML = `
      <div class="name">${job.name}</div>
      <div class="sub">
        <span class="dot ${job.status}"></span>
        <span>${statusText(job)}</span>
        <span>·</span>
        <span>${fmtDuration(elapsed)}</span>
      </div>`;
    item.onclick = () => selectJob(job.id);
    list.appendChild(item);
  });
}

function statusText(job) {
  const map = { queued: "排队", running: `运行中 ${job.stage_current ? executionStageLabel(job.stage_current) : ""}`, done: "完成", failed: "失败", cancelled: "已停止" };
  return map[job.status] || job.status;
}

async function selectJob(id) {
  state.currentJob = id;
  state.logOffset = 0;
  $("#logView").textContent = "";
  renderJobs();
  if ($("#resultsJobSelect").querySelector(`option[value="${id}"]`)) {
    $("#resultsJobSelect").value = id;
  }
  const job = state.jobs.find((j) => j.id === id);
  if (job) renderJobHeader(job);
  await pullLog();
  await resultsBrowser.navigate("");
}

function stageStatus(job, stageId) {
  const stages = job.stages || [];
  const index = stages.indexOf(stageId);
  if (index < 0) return "skipped";
  if (job.status === "done") return "done";
  if (job.status === "failed") {
    const current = job.stage_current || stages[0];
    const currentIndex = stages.indexOf(current);
    if (index < currentIndex) return "done";
    if (index === currentIndex) return "failed";
    return "skipped";
  }
  if (job.status === "cancelled") {
    const current = job.stage_current || stages[0];
    const currentIndex = stages.indexOf(current);
    if (index < currentIndex) return "done";
    if (index === currentIndex) return "failed";
    return "skipped";
  }
  if (job.stage_current === stageId) return "running";
  if (job.status === "queued") return "skipped";
  const currentIndex = stages.indexOf(job.stage_current || stages[0]);
  return index < currentIndex ? "done" : "skipped";
}

function renderStageTrack(job) {
  $("#stageTrack").innerHTML = (job.stages || []).map((id) => {
    const status = stageStatus(job, id);
    return `<span class="stage-chip ${status}">${executionStageLabel(id)}</span>`;
  }).join("");
}

function renderStageStats(job) {
  const summary = job.summary || {};
  const cards = [];
  const s1 = summary["1"];
  if (s1) {
    cards.push(`<div class="stage-stat"><div class="title">${executionStageLabel("1")}</div><dl>
      <dt>处理帧数</dt><dd>${s1.frames}</dd>
      <dt>检测实例</dt><dd>${s1.detections}</dd>
      <dt>有效轨迹</dt><dd>${s1.tracks}</dd>
      <dt>断帧重连</dt><dd>${s1.links}</dd>
      <dt>微爆候选</dt><dd>${s1.microexplosion_candidates ?? "未分析"}</dd>
    </dl></div>`);
  }
  const s2 = summary["2"];
  if (s2) {
    cards.push(`<div class="stage-stat"><div class="title">${executionStageLabel("2")}</div><dl>
      <dt>火焰实例</dt><dd>${s2.detections ?? s2.correspondence_rows ?? "—"}</dd>
      <dt>火焰轨迹</dt><dd>${s2.tracks ?? "—"}</dd>
      <dt>覆盖帧数</dt><dd>${s2.frames}</dd>
      <dt>最大火焰面积</dt><dd>${s2.max_flame_area} px²</dd>
    </dl></div>`);
  }
  const s3 = summary["3"];
  if (s3 && s3.states) {
    const rows = Object.entries(s3.states)
      .map(([name, count]) => `<dt>${escapeHtml(name)}</dt><dd>${count} 帧</dd>`).join("");
    cards.push(`<div class="stage-stat"><div class="title">${executionStageLabel("3")}</div><dl>${rows}</dl></div>`);
  }
  $("#stageStats").innerHTML = cards.join("");
}

function renderJobHeader(job) {
  $("#jobTitle").textContent = `${job.name || job.dataset} · ${job.stages.map(executionStageLabel).join(" → ")}`;
  $("#jobMeta").textContent = `运行任务 ${job.id} · ${statusText(job)}` + (job.error ? ` · ${job.error}` : "");
  $("#cancelBtn").disabled = !(job.status === "running" || job.status === "queued");
  $("#deleteBtn").disabled = job.status === "running";
  $("#reuseBtn").disabled = !job.params;
  setProgress(computeProgress(job));
  renderStageTrack(job);
  renderStageStats(job);
}

function computeProgress(job) {
  const stages = job.stages || [];
  if (!stages.length) return 0;
  if (job.status === "done") return 100;
  const index = job.stage_current ? Math.max(0, stages.indexOf(job.stage_current)) : 0;
  let fraction = 0;
  const match = /^(\d+)\/(\d+)$/.exec(job.stage_line || "");
  if (match) fraction = Number(match[1]) / Math.max(1, Number(match[2]));
  const completed = job.status === "done" ? stages.length : index;
  return Math.min(99, ((completed + fraction) / stages.length) * 100);
}

function setProgress(percent) {
  $("#progressBar").style.width = `${percent.toFixed(1)}%`;
}

async function pullLog() {
  if (!state.currentJob) return;
  try {
    const data = await api(`/api/jobs/${state.currentJob}/log?offset=${state.logOffset}`);
    if (data.text) {
      const view = $("#logView");
      const stick = view.scrollTop + view.clientHeight >= view.scrollHeight - 40;
      view.textContent += data.text;
      if (stick) view.scrollTop = view.scrollHeight;
    }
    state.logOffset = data.offset;
    const job = data.job;
    const index = state.jobs.findIndex((j) => j.id === job.id);
    if (index >= 0) state.jobs[index] = job;
    renderJobHeader(job);
    renderJobs();
    if ((job.status === "done" || job.status === "failed" || job.status === "cancelled") && state.timer) {
      stopPolling();
      toast(job.status === "done" ? "诊断完成" : `任务${statusText(job)}`, job.status !== "done");
      resultsBrowser.navigate(resultsBrowser.path || "");
      switchTab("results");
    }
  } catch (error) {
    stopPolling();
  }
}

function startPolling() {
  stopPolling();
  state.timer = setInterval(() => {
    refreshJobs().catch(() => {});
    pullLog().catch(() => {});
  }, 1200);
  pullLog();
}

function stopPolling() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
}

$("#reuseBtn").onclick = () => {
  const job = state.jobs.find((j) => j.id === state.currentJob);
  if (!job || !job.params) return;
  Object.assign(state.values, job.params);
  if (job.params.weights_yolo) {
    state.values.weights_yolo = job.params.weights_yolo;
    if ([...$("#weightsYolo").options].some((o) => o.value === job.params.weights_yolo)) {
      $("#weightsYolo").value = job.params.weights_yolo;
    }
  }
  if (job.params.weights_sam) {
    state.values.weights_sam = job.params.weights_sam;
    if ([...$("#weightsSam").options].some((o) => o.value === job.params.weights_sam)) {
      $("#weightsSam").value = job.params.weights_sam;
    }
  }
  renderParams();
  switchTab("params");
  updateRunHint();
  toast(`已载入任务 #${job.id.slice(-6)} 的参数，改完可直接再跑`);
};

$("#copyLogBtn").onclick = async () => {
  const text = $("#logView").textContent || "";
  if (!text) return toast("日志为空", true);
  try {
    await navigator.clipboard.writeText(text);
    toast("日志已复制");
  } catch (_) {
    const area = document.createElement("textarea");
    area.value = text;
    document.body.appendChild(area);
    area.select();
    document.execCommand("copy");
    area.remove();
    toast("日志已复制");
  }
};

$("#cancelBtn").onclick = async () => {
  if (!state.currentJob) return;
  await api(`/api/jobs/${state.currentJob}/cancel`, { method: "POST" }).catch((e) => toast(e.message, true));
  toast("已发送停止信号");
};

$("#deleteBtn").onclick = async () => {
  if (!state.currentJob) return;
  if (!confirm("删除这个任务及其输出目录？")) return;
  await fetch(`/api/jobs/${state.currentJob}`, { method: "DELETE" });
  state.currentJob = null;
  $("#logView").textContent = "";
  $("#jobTitle").textContent = "尚未选择任务";
  $("#jobMeta").textContent = "";
  await refreshJobs();
  await resultsBrowser.navigate("");
};

/* ------------------------------------------------------------------ 结果：通用文件浏览器 */

function stemOf(name) {
  const idx = name.lastIndexOf(".");
  return idx >= 0 ? name.slice(0, idx) : name;
}

/**
 * 创建一个独立的文件浏览器实例：目录列表 + 预览 + 序列滑块 + 图层切换。
 * getJobId 延迟求值，这样结果页/对比页左右两侧可以各自绑定不同的任务。
 */
function createBrowser(getJobId, dom, options = {}) {
  const self = {
    jobId: null,
    path: "",
    entries: [],
    seqImages: [],
    seqIndex: 0,
    layers: null,
    activeLayer: null,
    playTimer: null,
    onFrameChange: null,
  };

  function stopPlay() {
    if (self.playTimer) {
      clearInterval(self.playTimer);
      self.playTimer = null;
    }
  }

  function renderList() {
    renderBreadcrumb(dom.pathLabel, self.path, (target) => self.navigate(target));
    dom.fileList.innerHTML = "";
    if (!self.entries.length) {
      dom.fileList.innerHTML = `<p class="hint">空目录</p>`;
      return;
    }
    self.entries.forEach((entry) => {
      const item = document.createElement("div");
      item.className = "file-item";
      item.innerHTML = `<span>${entry.is_dir ? "📁 " : ""}${entry.name}</span>` +
        `<span class="size">${entry.is_dir ? "" : fmtSize(entry.size)}</span>`;
      item.onclick = () => {
        if (entry.is_dir) self.navigate(entry.path);
        else self.previewEntry(entry);
      };
      dom.fileList.appendChild(item);
    });
  }

  function buildSequence() {
    self.seqImages = self.entries.filter((e) => !e.is_dir && IMG_EXTS.has(e.ext));
    if (self.seqImages.length < SEQUENCE_MIN) self.seqImages = [];
  }

  async function detectLayers() {
    self.layers = null;
    self.activeLayer = null;
    const parts = self.path.split("/").filter(Boolean);
    const last = parts[parts.length - 1];
    if (!LAYER_NAMES.includes(last)) return;
    const parentPath = parts.slice(0, -1).join("/");
    try {
      const data = await api(`/api/jobs/${self.jobId}/artifacts?path=${encodeURIComponent(parentPath)}`);
      const found = {};
      data.entries.forEach((e) => {
        if (e.is_dir && LAYER_NAMES.includes(e.name)) found[e.name] = e.path;
      });
      if (Object.keys(found).length > 1) {
        self.layers = found;
        self.activeLayer = last;
      }
    } catch (_) { /* 侧栏图层只是增强功能，取不到就算了 */ }
  }

  function showFrame(index, notify = true) {
    if (!self.seqImages.length) return;
    self.seqIndex = Math.max(0, Math.min(index, self.seqImages.length - 1));
    const entry = self.seqImages[self.seqIndex];
    const img = dom.preview.querySelector("img.seq-img");
    if (img) img.src = `/files/${self.jobId}/${entry.path}`;
    const label = dom.preview.querySelector(".frame-label");
    if (label) label.textContent = `${self.seqIndex + 1}/${self.seqImages.length} · ${entry.name}`;
    const slider = dom.preview.querySelector(".seq-slider");
    if (slider) slider.value = String(self.seqIndex);
    if (notify && self.onFrameChange) self.onFrameChange(self.seqIndex, stemOf(entry.name));
  }

  function renderSequenceViewer() {
    const wrap = document.createElement("div");
    wrap.className = "seq-viewer";

    if (self.layers) {
      const tabs = document.createElement("div");
      tabs.className = "seq-layers";
      Object.keys(self.layers).forEach((name) => {
        const btn = document.createElement("button");
        btn.textContent = name;
        btn.className = name === self.activeLayer ? "active" : "";
        btn.onclick = () => self.navigate(self.layers[name]);
        tabs.appendChild(btn);
      });
      wrap.appendChild(tabs);
    }

    const entry = self.seqImages[self.seqIndex];
    const img = document.createElement("img");
    img.className = "seq-img";
    img.src = `/files/${self.jobId}/${entry.path}`;
    wrap.appendChild(img);

    const controls = document.createElement("div");
    controls.className = "seq-controls";
    const prevBtn = document.createElement("button");
    prevBtn.textContent = "‹";
    const playBtn = document.createElement("button");
    playBtn.textContent = "▶";
    const nextBtn = document.createElement("button");
    nextBtn.textContent = "›";
    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "seq-slider";
    slider.min = "0";
    slider.max = String(self.seqImages.length - 1);
    slider.value = String(self.seqIndex);
    const label = document.createElement("span");
    label.className = "frame-label";

    prevBtn.onclick = () => showFrame(self.seqIndex - 1);
    nextBtn.onclick = () => showFrame(self.seqIndex + 1);
    slider.oninput = () => showFrame(Number(slider.value));
    playBtn.onclick = () => {
      if (self.playTimer) {
        stopPlay();
        playBtn.classList.remove("playing");
        playBtn.textContent = "▶";
      } else {
        playBtn.classList.add("playing");
        playBtn.textContent = "❚❚";
        self.playTimer = setInterval(() => {
          const next = self.seqIndex + 1 >= self.seqImages.length ? 0 : self.seqIndex + 1;
          showFrame(next);
        }, 160);
      }
    };

    controls.append(prevBtn, playBtn, nextBtn, slider, label);
    wrap.appendChild(controls);

    if (options.keyHint) {
      const hint = document.createElement("span");
      hint.className = "seq-hint";
      hint.textContent = "← → 切帧 · 空格 播放/暂停";
      wrap.appendChild(hint);
    }

    dom.preview.innerHTML = "";
    dom.preview.appendChild(wrap);
    showFrame(self.seqIndex, false);
  }

  self.navigate = async function (path) {
    stopPlay();
    self.jobId = getJobId();
    if (!self.jobId) {
      self.path = "";
      self.entries = [];
      self.seqImages = [];
      dom.fileList.innerHTML = `<p class="hint">请先选择任务</p>`;
      dom.pathLabel.textContent = "";
      dom.preview.innerHTML = `<div class="preview-empty">请先选择任务</div>`;
      return;
    }
    self.path = path;
    try {
      const data = await api(`/api/jobs/${self.jobId}/artifacts?path=${encodeURIComponent(path)}`);
      self.entries = data.entries;
      renderList();
      buildSequence();
      await detectLayers();
      if (self.seqImages.length) {
        self.seqIndex = Math.min(self.seqIndex, self.seqImages.length - 1);
        renderSequenceViewer();
      } else if (!self.entries.some((e) => !e.is_dir)) {
        dom.preview.innerHTML = `<div class="preview-empty">选择一个文件预览</div>`;
      }
    } catch (error) {
      toast(error.message, true);
    }
  };

  self.upDir = function () {
    const parts = self.path.split("/").filter(Boolean);
    parts.pop();
    self.navigate(parts.join("/"));
  };

  self.setFrame = function (index) {
    if (self.seqImages.length) showFrame(index, false);
  };

  self.previewEntry = async function (entry) {
    stopPlay();
    const url = `/files/${self.jobId}/${entry.path}`;
    const ext = entry.ext;
    if (IMG_EXTS.has(ext)) {
      dom.preview.innerHTML = `<img src="${url}" alt="${entry.name}">`;
    } else if (VIDEO_EXTS.has(ext)) {
      dom.preview.innerHTML = `<video src="${url}" controls autoplay muted loop></video>`;
    } else if (TEXT_EXTS.has(ext)) {
      const response = await fetch(url);
      const text = await response.text();
      dom.preview.innerHTML = ext === ".csv"
        ? renderCsv(text)
        : `<pre class="log" style="height:auto;max-height:560px;width:100%">${escapeHtml(text.slice(0, 20000))}</pre>`;
    } else {
      dom.preview.innerHTML = `<a class="primary" style="text-decoration:none;padding:9px 14px" href="${url}" download>下载 ${entry.name}</a>`;
    }
  };

  return self;
}

const resultsBrowser = createBrowser(() => state.currentJob, {
  fileList: $("#fileList"),
  pathLabel: $("#currentPath"),
  preview: $("#preview"),
}, { keyHint: true });
$("#upDir").onclick = () => resultsBrowser.upDir();

window.selectStageProject = async (workspaceId, jobId) => {
  await window.selectWorkspace(workspaceId);
  if (state.jobs.some((job) => job.id === jobId)) await selectJob(jobId);
};

document.addEventListener("keydown", (event) => {
  const tag = (event.target.tagName || "").toLowerCase();
  if (["input", "textarea", "select"].includes(tag) || event.target.isContentEditable) return;
  if (!$("#tab-results").classList.contains("active")) return;
  const controls = document.querySelector("#preview .seq-controls");
  if (!controls) return;
  const buttons = controls.querySelectorAll("button");
  if (event.key === "ArrowLeft") {
    buttons[0]?.click();
    event.preventDefault();
  } else if (event.key === "ArrowRight") {
    buttons[2]?.click();
    event.preventDefault();
  } else if (event.key === " ") {
    buttons[1]?.click();
    event.preventDefault();
  }
});

function sideDom(side) {
  const root = document.querySelector(`.compare-side[data-side="${side}"]`);
  return {
    fileList: root.querySelector(".file-list"),
    pathLabel: root.querySelector(".path"),
    upDirBtn: root.querySelector(".up-dir"),
    preview: root.querySelector(".preview-pane"),
  };
}

const domA = sideDom("a");
const domB = sideDom("b");
const compareBrowserA = createBrowser(() => state.compareJobA, domA);
const compareBrowserB = createBrowser(() => state.compareJobB, domB);
domA.upDirBtn.onclick = () => compareBrowserA.upDir();
domB.upDirBtn.onclick = () => compareBrowserB.upDir();
compareBrowserA.onFrameChange = (index) => {
  if ($("#lockFrames").checked) compareBrowserB.setFrame(index);
};
compareBrowserB.onFrameChange = (index) => {
  if ($("#lockFrames").checked) compareBrowserA.setFrame(index);
};

function renderCsv(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.length).slice(0, 300);
  if (!lines.length) return `<div class="preview-empty">空文件</div>`;
  const rows = lines.map((line) => line.split(","));
  const head = rows[0].map((cell) => `<th>${escapeHtml(cell)}</th>`).join("");
  const body = rows.slice(1).map((row) =>
    `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`).join("");
  return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ------------------------------------------------------------------ 环境 */

async function pollEnv() {
  const pill = $("#envPill");
  pill.textContent = "环境检测中…";
  pill.className = "pill";
  try {
    const data = await api("/api/env");
    const env = data.env;
    const missing = Object.entries(env.packages || {}).filter(([, v]) => !v).map(([k]) => k);
    if (env.error) {
      pill.className = "pill bad";
      pill.textContent = "环境异常";
      pill.title = env.error;
    } else if (missing.length) {
      pill.className = "pill bad";
      pill.textContent = `缺少 ${missing.length} 个依赖`;
      pill.title = "未安装：" + missing.join(", ");
    } else {
      pill.className = "pill ok";
      pill.textContent = `Python ${env.python} · 依赖就绪`;
      pill.title = Object.entries(env.packages).map(([k, v]) => `${k} ${v}`).join("\n");
    }
  } catch (error) {
    pill.className = "pill bad";
    pill.textContent = "环境检测失败";
    pill.title = error.message;
  }
}

$("#envPill").onclick = async () => {
  $("#envPill").textContent = "重新检测…";
  $("#envPill").className = "pill";
  await fetch("/api/env?force=1").catch(() => {});
  pollEnv();
};

/* ------------------------------------------------------------------ 标签 */

function switchTab(name) {
  $$(".tabs > button[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  if (window.syncWorkspaceRoute) window.syncWorkspaceRoute(name);
}

$$(".tabs > button[data-tab]").forEach((button) => {
  button.onclick = () => {
    switchTab(button.dataset.tab);
    if (button.dataset.tab === "results") {
      if (!state.currentJob && state.jobs[0]) {
        state.currentJob = state.jobs[0].id;
        $("#resultsJobSelect").value = state.currentJob;
      }
      if (resultsBrowser.jobId !== state.currentJob) resultsBrowser.navigate("");
    }
    if (button.dataset.tab === "compare") {
      syncJobSelectors();
      ensureCompareLoaded();
      renderCompareSummary();
      renderParamDiff();
    }
    if (button.dataset.tab === "eval") {
      syncJobSelectors();
      loadEvaluation(false);
    }
  };
});

/* ------------------------------------------------------------------ 主循环 */

boot();
setInterval(() => {
  if (state.jobs.some((j) => j.status === "running" || j.status === "queued") && !state.timer) startPolling();
}, 4000);
