/* Page-level workspace, built on the original task and parameter contracts. */
const ROUTES = {
  home: ["主页", "", "金属颗粒与气相燃烧智能分析", "从高速燃烧影像出发，连接双目标分割、跨帧测量与事件证据核验。"],
  workspaces: ["工作空间管理", "EXPERIMENT PROJECTS", "每组实验，都有独立的诊断档案。", "统一管理原始输入、颗粒与火焰分析输出、运行记录与人工核验。"],
  import: ["新建工作空间", "WORKFLOW / INPUT", "每一次分析，从可靠的数据开始。", "导入本次实验的高速图像序列，并创建独立工作空间。"],
  stage1: ["颗粒分析", "WORKFLOW / PARTICLE", "颗粒特征与微爆候选分析", "测量尺寸、圆度与速度，关联颗粒身份，筛查母颗粒消失后的局部新生颗粒。"],
  stage2: ["火焰分析", "", "火焰分割与追踪", "专用 YOLO 分割模型提取火焰，ByteTrack 关联连续帧；火焰 F ID 与颗粒 P ID 独立。"],
  stage3: ["历史耦合分析（未启用）", "", "历史耦合分析（未启用）", "当前未验证粒火一一对应，使用颗粒追踪和火焰分割流程。"],
  results: ["数据分析结果", "ANALYSIS / RESULTS", "让分析结果可见，也可追溯。", "浏览产物与帧序列，在实验对比中检查每一处变化。"],
  eval: ["质量评估", "ANALYSIS / QUALITY", "从运行完成，到结果可信。", "检查数据完整性、轨迹质量与火焰稳定性；有标注时提供独立精度评估。"],
  compare: ["实验对比", "ANALYSIS / COMPARE", "在同一帧中，找到差异。", "同步浏览两次任务，核对参数变化与实际结果。"],
  jobs: ["任务与日志", "WORKFLOW / TASKS", "每一个阶段，都留下记录。", "查看执行进度、配置和日志，复现你的分析过程。"],
  media: ["结果视频", "ANALYSIS / VIDEO", "逐帧分析，自动汇成一段影像。", "按任务展示颗粒轮廓、轨迹和微爆候选，或火焰轮廓与独立 F ID；当前未建立粒火 ID 对应关系。"],
  ai: ["智能证据分析", "", "从结构化证据，回到具体帧。", "核查微爆候选与火焰面积变化；结合对象 ID、测量结果和前后帧，由 DeepSeek 辅助解释，人工确认结论。"],
  review: ["纠错与人工核验", "HUMAN IN THE LOOP", "让每一次纠错，都成为可追溯的反馈。", "保留原始预测，记录人工判断与修改建议。"],
};
const STAGE_GROUPS = {
  stage1: ["run", "model1", "track", "output1", "micro"],
  stage2: ["run", "flame_yolo", "output1"],
  stage3: ["run", "coupling"],
};
let activeRoute = "home";
let shellEvents = [];
let shellMatches = [];
let selectedEvent = null;
let analysisJobId = null;
let selectedVideos = [];
let mergePoll = null;

function setNavExpanded(button, expanded, animate = false) {
  const panel = document.getElementById(button.dataset.navFold);
  if (!panel) return;
  const startHeight = panel.hidden ? 0 : panel.getBoundingClientRect().height;
  const startOpacity = panel.hidden ? 0 : Number(getComputedStyle(panel).opacity);
  panel._foldAnimation?.cancel();
  panel._foldAnimation = null;
  button.setAttribute("aria-expanded", String(expanded));
  button.setAttribute("aria-label", `${expanded ? "收起" : "展开"}${button.dataset.navTitle}`);
  panel.inert = !expanded;
  panel.setAttribute("aria-hidden", String(!expanded));
  if (!animate || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    panel.hidden = !expanded;
    panel.style.removeProperty("overflow");
    return;
  }
  panel.hidden = false;
  const endHeight = expanded ? panel.scrollHeight : 0;
  panel.style.overflow = "hidden";
  const animation = panel.animate([
    {height: `${startHeight}px`, opacity: startOpacity},
    {height: `${endHeight}px`, opacity: expanded ? 1 : 0},
  ], {duration: 240, easing: "cubic-bezier(.22,1,.36,1)", fill: "both"});
  panel._foldAnimation = animation;
  animation.finished.then(() => {
    if (panel._foldAnimation !== animation) return;
    panel.hidden = !expanded;
    animation.cancel();
    panel._foldAnimation = null;
    panel.style.removeProperty("overflow");
  }).catch(() => {});
}
$$("[data-nav-fold]").forEach(button => {
  let expanded = false;
  try { expanded = localStorage.getItem(`navExpanded:${button.dataset.navFold}`) === "true"; } catch (_) {}
  setNavExpanded(button, expanded);
  button.onclick = () => {
    const expanded = button.getAttribute("aria-expanded") !== "true";
    setNavExpanded(button, expanded, true);
    try { localStorage.setItem(`navExpanded:${button.dataset.navFold}`, String(expanded)); } catch (_) {}
  };
});

function isStage(route) { return Boolean(STAGE_GROUPS[route]); }
function applyStageFilter() {
  if (!isStage(activeRoute)) return;
  const workspace = (state.datasets || []).find(item => item.workspace_id === state.currentWorkspace);
  const sparse = workspace?.sequence_kind === "annotated_sparse_subset";
  const micro = $("#param-micro_enabled");
  if (micro) {
    micro.disabled = sparse;
    micro.checked = sparse ? false : Boolean(state.values.micro_enabled);
  }
  $$("#paramGroups .group").forEach(group => {
    if (!STAGE_GROUPS[activeRoute].includes(group.dataset.groupId)) group.hidden = true;
    else group.hidden = false;
  });
}
new MutationObserver(applyStageFilter).observe($("#paramGroups"), {childList: true});

function applyRouteChrome(route) {
  const info = ROUTES[route] || ROUTES.home;
  activeRoute = route;
  $("#workflowOverview").hidden = !["home", "stage1", "stage2", "ai", "review"].includes(route);
  $("#workflowOverview").innerHTML = `<span class="workflow-preparation">准备：导入数据</span>` + WORKFLOW_STEPS.map(step =>
    `<button data-route="${step.route}" class="workflow-overview-step ${step.route === route ? "current" : ""}" ${step.route === route ? 'aria-current="step"' : ""}><span class="workflow-number">${step.number}</span>${step.title}</button>`).join("");
  document.body.classList.toggle("workflow-view", isStage(route));
  $("#routeCrumb").textContent = workflowLabel(route) || info[0];
  $("#pageEyebrow").textContent = info[1];
  $("#pageTitle").textContent = workflowLabel(route) || info[2];
  $$(".workflow-card[data-route]").forEach(card => {
    const label = workflowLabel(card.dataset.route);
    if (label) card.querySelector("h3").textContent = label;
  });
  $("#pageDescription").textContent = info[3];
  document.title = `${workflowLabel(route) || info[0]} · 焰析`;
  $$(".app-nav [data-route], .app-nav [data-workflow-route]").forEach(button => {
    const target = button.dataset.route || button.dataset.workflowRoute;
    const match = target === route || (["jobs", "eval", "compare"].includes(route) && target === "results");
    button.classList.toggle("active", match);
    if (match) button.setAttribute("aria-current", "page"); else button.removeAttribute("aria-current");
  });
  const resultSection = ["results", "jobs", "eval", "compare"].includes(route);
  $(".results-subnav").hidden = !resultSection;
  $$(".results-subnav button").forEach(b => b.classList.toggle("active", b.dataset.route === route));
  $("#stageContext").hidden = !isStage(route);
  if (isStage(route)) {
    $("#stageKicker").textContent = info[1];
    $("#stageContextTitle").textContent = workflowLabel(route);
    $("#stageContextDescription").textContent = route === "stage1"
      ? "01 颗粒追踪：输出实例轮廓、颗粒特征与身份轨迹；完成后进入 02 火焰分割。物理单位依赖标定。"
      : "02 火焰分割：先重新执行 01 颗粒追踪，再提取火焰轮廓；完成后进入 03 证据分析。P ID 与 F ID 独立，不表示粒火绑定。";
    const workspace = (state.datasets || []).find(item => item.workspace_id === state.currentWorkspace);
    $("#stageWorkspaceChip").textContent = workspace ? workspace.display_name : "未选择工作空间";
    if (workspace?.sequence_kind === "annotated_sparse_subset") {
      $("#stageContextDescription").textContent += " 当前输入为非连续抽样：保留逐帧特征，缺帧处重置追踪，停用微爆及时间速度推断。";
    }
    applyStageFilter();
  }
  history.replaceState(null, "", `#${route}`);
}

window.syncWorkspaceRoute = function(name) {
  const route = name === "params" ? (isStage(activeRoute) ? activeRoute : "stage1") : name;
  if (ROUTES[route]) applyRouteChrome(route);
};

function navigateWorkspace(route) {
  if (route === "stage3") route = "stage1";
  if (!ROUTES[route]) route = "home";
  activeRoute = route;
  if (isStage(route)) {
    $$(".stages input").forEach(input => input.checked = input.value === "1" || (route === "stage2" && input.value === "2"));
    updateRunHint();
    state.openGroups = new Set(STAGE_GROUPS[route]);
    // Coupling has no basic parameters in the legacy form; reveal its actual controls.
    $("#advancedToggle").checked = route === "stage3";
    if (state.schema) renderParams();
  }
  switchTab(isStage(route) ? "params" : route);
  applyRouteChrome(route);
  document.body.classList.remove("nav-open");
  if (["results", "eval", "compare", "jobs"].includes(route)) {
    const legacyButton = $(`.tabs > button[data-tab="${route}"]`);
    if (legacyButton) legacyButton.click();
  }
  if (route === "media") loadMedia();
  if (route === "review") loadReviewRecords();
  window.scrollTo({top: 0, behavior: "instant"});
}

document.addEventListener("click", event => {
  const button = event.target.closest("[data-route]");
  if (button) { event.preventDefault(); navigateWorkspace(button.dataset.route); }
});
document.addEventListener("click", async event => {
  const button = event.target.closest("[data-stage-project]");
  if (!button) return;
  event.preventDefault();
  await window.selectStageProject(button.dataset.workspaceId, button.dataset.jobId);
  const target = button.dataset.stageProject;
  navigateWorkspace(["ai", "review"].includes(target) ? target : `stage${target}`);
  window.refreshWorkspace();
});
$("#menuToggle").onclick = () => document.body.classList.toggle("nav-open");
document.addEventListener("keydown", event => { if (event.key === "Escape") document.body.classList.remove("nav-open"); });
document.addEventListener("click", event => {
  if (!event.target.closest(".app-nav, #menuToggle")) document.body.classList.remove("nav-open");
});
window.addEventListener("hashchange", () => navigateWorkspace(location.hash.slice(1)));

window.refreshWorkspace = function() {
  const datasets = state.datasets || [];
  const frameCount = datasets.reduce((sum, ds) => sum + ds.frames, 0);
  const finished = state.jobs.filter(j => j.status === "done").length;
  const stats = [["folder", datasets.length, "实验工作空间", "个", "原始输入与结果独立保存"], ["particle", frameCount.toLocaleString(), "实验输入影像", "帧", "样本用途以数据来源为准"], ["chart", finished, "当前空间已完成", "次", `共 ${state.jobs.length} 次分析任务`], ["ai", "2", "已接入视觉模型", "类", "颗粒分割与火焰分割"]];
  $("#homeStats").innerHTML = stats.map(([icon,value,label,unit,note]) => `<div class="overview-stat"><span class="stat-icon"><img src="icons/${icon}.svg" alt=""></span><div><div class="stat-label">${label}</div><div class="stat-number">${value}<span class="stat-suffix">${unit}</span></div><div class="stat-note">${note}</div></div></div>`).join("");
  const chosen = datasets.find(ds => ds.workspace_id === state.currentWorkspace) || datasets[0];
  if (isStage(activeRoute)) applyRouteChrome(activeRoute);
  $("#heroImage").hidden = !chosen;
  $("#heroNoImage").hidden = Boolean(chosen);
  if (chosen) { $("#heroImage").src = `/workspace-thumb/${encodeURIComponent(chosen.workspace_id)}`; $("#heroDataset").textContent = `${chosen.display_name} / ${chosen.frames} 帧`; }
  $("#recentJobs").innerHTML = state.jobs.length ? state.jobs.slice(0, 4).map(job => `<div class="recent-job"><button data-job-open="${escapeHtml(job.id)}">${escapeHtml(job.name)}<small>${new Date(job.created * 1000).toLocaleString("zh-CN")} · 当前工作空间</small></button><span class="job-status">${escapeHtml(statusText(job))}</span></div>`).join("") : `<div class="empty-state"><img src="icons/folder.svg" alt=""><h3>还没有分析任务</h3><p>从当前工作空间开始，建立第一条分析记录。</p><button class="text-button" data-route="stage1">进入工作流 →</button></div>`;
  $$("[data-job-open]").forEach(b => b.onclick = () => {navigateWorkspace("jobs"); selectJob(b.dataset.jobOpen);});
  [1, 2, 3, "ai", "review"].forEach(stage => {
    const holder = $(`#stageProjects${stage}`);
    const latestByWorkspace = new Map();
    (state.allJobs || []).forEach(job => {
      if (!job.workspace_id || (!["ai", "review"].includes(stage) && !(job.stages || []).includes(String(stage))) || latestByWorkspace.has(job.workspace_id)) return;
      latestByWorkspace.set(job.workspace_id, job);
    });
    const projects = (stage === 3 ? [] : datasets).map(workspace => {
      const job = latestByWorkspace.get(workspace.workspace_id);
      const route = ["ai", "review"].includes(stage) ? stage : `stage${stage}`;
      const active = activeRoute === route && state.currentWorkspace === workspace.workspace_id;
      return `<button class="nav-stage-project ${job?.status || "empty"} ${active ? "active" : ""}" data-stage-project="${stage}" data-workspace-id="${escapeHtml(workspace.workspace_id)}" data-job-id="${escapeHtml(job?.id || "")}" title="${job ? escapeHtml(statusText(job)) : "未运行；点击进入此工作流"}">
        <span class="nav-project-mark"></span><span class="nav-project-name">${escapeHtml(workspace.display_name || job?.name || workspace.name)}</span><small>${workspace.frames}</small>
      </button>`;
    }).filter(Boolean);
    holder.innerHTML = projects.length ? projects.join("") : '<span class="nav-project-empty">暂无阶段项目</span>';
  });
  const workspaceCard = (ds, compact = false) => {
    const jobs = (state.allJobs || []).filter(job => job.workspace_id === ds.workspace_id);
    const stages = [1, 2].map(stage => {
      const job = jobs.find(item => (item.stages || []).includes(String(stage)));
      return `<span class="workspace-stage ${job ? job.status : "empty"}">${executionStageLabel(stage)} · ${job ? escapeHtml(statusText(job)) : "未运行"}</span>`;
    }).join("");
    const created = state.workspaces.find(item => item.id === ds.workspace_id)?.created || 0;
    return `<article class="workspace-card ${state.currentWorkspace === ds.workspace_id ? "selected" : ""} ${compact ? "compact" : ""}">
      <img src="/workspace-thumb/${encodeURIComponent(ds.workspace_id)}" alt="${escapeHtml(ds.display_name)} 实验影像" loading="lazy">
      <div class="workspace-card-body"><div class="workspace-card-title"><div><span class="eyebrow">EXPERIMENT WORKSPACE</span><h3>${escapeHtml(ds.display_name)}</h3></div><span class="soft-chip">${ds.frames} 帧</span></div>
      <p>创建于 ${new Date(created * 1000).toLocaleString("zh-CN")} · ${jobs.length} 次运行</p><div class="workspace-stages">${stages}</div>
      <div class="workspace-actions"><button class="primary" data-workspace-select="${escapeHtml(ds.workspace_id)}">${state.currentWorkspace === ds.workspace_id ? "当前工作空间" : "切换到此空间"}</button><button class="text-button" data-workspace-open="${escapeHtml(ds.workspace_id)}">进入颗粒分析 →</button></div></div>
    </article>`;
  };
  const empty = `<div class="empty-state"><img src="icons/folder.svg" alt=""><h3>还没有实验工作空间</h3><p>导入一组本次实验影像后，系统会创建独立输入和分析结果目录。</p><button class="primary" data-route="import">新建工作空间</button></div>`;
  $("#workspaceGrid").innerHTML = datasets.length ? datasets.map(ds => workspaceCard(ds)).join("") : empty;
  $("#datasetGallery").innerHTML = datasets.length ? datasets.map(ds => workspaceCard(ds, true)).join("") : empty;
  $$("[data-workspace-select]").forEach(button => button.onclick = async () => {
    await window.selectWorkspace(button.dataset.workspaceSelect);
    toast("已切换工作空间");
  });
  $$("[data-workspace-open]").forEach(button => button.onclick = async () => {
    await window.selectWorkspace(button.dataset.workspaceOpen);
    navigateWorkspace("stage1");
  });
  ["mediaJob", "aiJob", "reviewJob"].forEach(id => {
    const select = $(`#${id}`);
    const keep = select.value;
    select.innerHTML = '<option value="">请选择分析任务</option>' + state.jobs.map(job => `<option value="${escapeHtml(job.id)}">${escapeHtml(jobOptionLabel(job))}</option>`).join("");
    if (state.jobs.some(j => j.id === keep)) select.value = keep;
    else if (state.currentJob) select.value = state.currentJob;
    else if (state.jobs[0]) select.value = state.jobs[0].id;
  });
  if (analysisJobId && $("#aiJob").value !== analysisJobId) clearAnalysis();
};

async function reloadDatasets() {
  const data = await api("/api/state");
  state.workspaces = data.workspaces || [];
  renderDatasets(data.datasets);
  await refreshJobs();
  window.refreshWorkspace();
}
$("#reloadDatasets").onclick = () => reloadDatasets().catch(error => toast(error.message, true));
let importing = false;
async function importDataset(file) {
  if (importing || !file) return;
  if (!file.name.toLowerCase().endsWith(".zip")) return toast("请选择 ZIP 图像数据包", true);
  if (file.size > 256 * 1024 * 1024) return toast("ZIP 数据包不能超过 256 MB", true);
  const workspaceName = $("#workspaceName").value.trim();
  if (!workspaceName) {
    $("#datasetUpload").value = "";
    return toast("请先填写工作空间名称", true);
  }
  importing = true; $("#datasetUpload").disabled = true;
  $("#importStatus").textContent = `正在导入 ${file.name}…`;
  try {
    const data = await api(`/api/datasets/import?workspace=${encodeURIComponent(workspaceName)}`, {method: "POST", body: file});
    await reloadDatasets();
    await window.selectWorkspace(data.workspace.id);
    $("#workspaceName").value = "";
    $("#importStatus").textContent = `已创建工作空间“${data.workspace.name}”，导入 ${data.frames} 帧实验影像。`;
    toast(`工作空间已创建 · ${data.frames} 帧`);
  } catch(error) { $("#importStatus").textContent = `导入失败：${error.message}`; toast(error.message, true); }
  finally { importing = false; $("#datasetUpload").disabled = false; $("#datasetUpload").value = ""; }
}
$("#datasetUpload").onchange = event => importDataset(event.target.files[0]);
["dragover", "dragleave", "drop"].forEach(type => $("#dropZone").addEventListener(type, event => {
  event.preventDefault(); $("#dropZone").classList.toggle("drag-over", type === "dragover");
  if (type === "drop") importDataset(event.dataTransfer.files[0]);
}));

function clearAnalysis() {
  shellEvents = []; shellMatches = []; selectedEvent = null; analysisJobId = null;
  $("#eventCount").textContent = "等待分析";
  $("#eventList").innerHTML = '<div class="empty-state">点击“筛查观测事件”读取当前任务产物。</div>';
  $("#eventMatches").innerHTML = '<p class="muted">微爆候选将列出母 ID、新生子 ID 和关键帧窗口。</p>';
  $("#observationSummary").textContent = "等待任务数据，不生成实验结论。";
  $("#exportObservations").disabled = true;
  $("#eventDetail").innerHTML = '<p class="muted">选择事件以查看证据并提交人工核验。</p>';
  if (window.loadDeepSeekReport) window.loadDeepSeekReport();
}
$("#aiJob").onchange = clearAnalysis;
$("#analyzeJob").onclick = async () => {
  const jobId = $("#aiJob").value;
  if (!jobId) return toast("请先选择分析任务", true);
  clearAnalysis();
  const button = $("#analyzeJob"); button.disabled = true; button.textContent = "筛查中…";
  try {
    const data = await api(`/api/jobs/${encodeURIComponent(jobId)}/insights`);
    if ($("#aiJob").value !== jobId) return;
    analysisJobId = jobId; shellEvents = data.events; selectedEvent = null;
    shellMatches = data.matches || [];
    $("#eventCount").textContent = `${data.events.length} 条候选线索`;
    const counts = kind => data.events.filter(event => event.kind === kind).length;
    const info = data.analysis;
    const summaryParts = [];
    if (!info || info.particle_available) summaryParts.push(`颗粒测量：微爆候选 ${counts("颗粒微爆候选")} 处；出现 ${counts("颗粒出现线索")} 处、消失 ${counts("颗粒消失线索")} 处、速度变化 ${counts("颗粒速度变化")} 处。`);
    if (info?.flame_available) summaryParts.push(`火焰测量：${info.flame_frames} 帧记录，面积变化候选 ${counts("火焰面积变化")} 处。`);
    if (info && !info.particle_available) summaryParts.push("本任务没有颗粒测量结果，不能判断颗粒微爆或逐颗粒生命周期。");
    if (info?.particle_association === false) summaryParts.push("F ID 为独立火焰身份，未建立粒火绑定，不能计算逐颗粒耦合关系。");
    summaryParts.push(info?.sequence_contiguous === false ? "输入为非连续抽样，不将展示顺序换算为实验时间。" : (data.fps ? `时间按任务设置 ${data.fps} fps 换算，以输入首帧为 0；请确认其为采集帧率。` : "未设置有效采集帧率，仅显示帧序号。"));
    if (info?.training_overlap) summaryParts.push("输入包含训练相关样本，仅作运行验证。");
    summaryParts.push("候选需逐帧核验，不等同于已确认的物理事件。");
    $("#observationSummary").textContent = summaryParts.join(" ");
    $("#eventMatches").innerHTML = (data.matches || []).length ? data.matches.map(match => `<div class="match-row"><button class="text-button" data-evidence-open="${escapeHtml(match.particle_id)}">${escapeHtml(match.particle)}</button><span>→</span><button class="text-button" data-evidence-open="${escapeHtml(match.flame_id)}">${escapeHtml(match.flame)}</button><small>火焰相对颗粒 ${match.delta_frames > 0 ? "+" : ""}${match.delta_frames} 帧${match.delta_ms !== null ? ` / ${match.delta_ms} ms` : ""}</small></div>`).join("") : '<p class="muted">暂无可匹配事件。只有具备可靠帧序号、时间距离 ≤ 3 帧的两类线索才会配对；无匹配不代表不存在关联。</p>';
    $$("[data-evidence-open]").forEach(button => button.onclick = () => selectInsight(button.dataset.evidenceOpen));
    $("#exportObservations").disabled = !data.events.length;
    renderEvents();
    if (data.events[0]) selectInsight(data.events[0].id);
    else $("#eventDetail").innerHTML = `<p class="muted">${escapeHtml(data.message)}</p>`;
  } catch(error) { toast(error.message, true); $("#eventList").innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`; }
  finally { button.disabled = false; button.textContent = "筛查观测事件"; }
};

$("#exportObservations").onclick = () => {
  const report = {task: analysisJobId, summary: $("#observationSummary").textContent, matches: shellMatches, events: shellEvents};
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type: "application/json;charset=utf-8"}));
  const link = document.createElement("a"); link.href = url; link.download = `observation-${analysisJobId}.json`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

function renderEvents() {
  $("#eventList").innerHTML = shellEvents.length ? shellEvents.map(event => `<button class="event-item ${selectedEvent === event.id ? "selected" : ""}" data-event="${escapeHtml(event.id)}"><span class="event-kind">${escapeHtml(event.kind)}</span><strong>${escapeHtml(event.title)}</strong><p>${escapeHtml(event.summary)}</p><span class="event-meta"><span>帧 ${escapeHtml(event.frame)}</span><span>${escapeHtml(event.review_status || "待核验")}</span></span></button>`).join("") : '<div class="empty-state">未发现符合当前规则的候选事件，或尚无对应产物。未列出不代表结果已通过精度验证。</div>';
  $$("[data-event]").forEach(button => button.onclick = () => selectInsight(button.dataset.event));
}

function selectInsight(id) {
  const event = shellEvents.find(item => item.id === id); if (!event) return;
  selectedEvent = id; renderEvents();
  const jobId = analysisJobId;
  $("#eventDetail").innerHTML = `<span class="soft-chip">${escapeHtml(event.kind)} · 帧 ${escapeHtml(event.frame)}</span><h3>${escapeHtml(event.title)}</h3><ul>${event.evidence.map(text => `<li>${escapeHtml(text)}</li>`).join("")}</ul><div class="evidence-source">来源：${escapeHtml(event.source)}<br>任务：${escapeHtml(jobId)}</div><p>${escapeHtml(event.suggestion)}</p>${event.preview ? `<a class="text-button" href="/files/${encodeURIComponent(jobId)}/${event.preview.split('/').map(encodeURIComponent).join('/')}" target="_blank" rel="noopener">查看对应帧图像 ↗</a>` : '<p class="muted">未找到对应帧图像，可在结果页浏览原始产物。</p>'}<form class="review-form" id="reviewForm"><label>核验判断<select id="reviewDecision" required><option value="pending">待进一步确认</option><option value="confirmed">确认异常</option><option value="false_positive">判为误报</option></select></label><label>纠错意见<textarea id="reviewNote" maxlength="2000" placeholder="请填写原始图像中的观察证据，以及建议修改的内容。" required></textarea></label><button class="primary" type="submit">保存人工核验</button><span class="hint">保存至当前任务，不改写算法预测或原始图像。</span></form>`;
  $("#reviewForm").onsubmit = async formEvent => {
    formEvent.preventDefault();
    const button = $("#reviewForm button"); button.disabled = true;
    try {
      const response = await api(`/api/jobs/${encodeURIComponent(jobId)}/reviews`, {method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({event_id:id, decision:$("#reviewDecision").value, note:$("#reviewNote").value})});
      event.review_status = response.review.label; renderEvents();
      toast("核验记录已保存，可在“纠错与人工核验”查看");
    } catch(error) {toast(error.message, true);} finally {button.disabled = false;}
  };
  const windowPanel = document.createElement("section");
  windowPanel.className = "observation-window";
  const fileUrl = path => `/files/${encodeURIComponent(jobId)}/${path.split('/').map(encodeURIComponent).join('/')}`;
  windowPanel.innerHTML = `<h3>关键时间段回看</h3><p class="muted">${escapeHtml(event.window_label || "暂无时间窗口")} · ${event.time_ms !== null && event.time_ms !== undefined ? `${event.time_ms} ms（任务帧率换算）` : "时间待标定"}</p><div class="evidence-strip">${(event.window || []).map(frame => `<figure class="${frame.key ? "key-frame" : ""}">${frame.preview ? `<a href="${fileUrl(frame.preview)}" target="_blank" rel="noopener"><img src="${fileUrl(frame.preview)}" alt="${escapeHtml(frame.frame)} 诊断叠加图" loading="lazy"></a>` : '<div class="missing-frame">无叠加图</div>'}<figcaption>${frame.key ? "关键帧 · " : ""}${escapeHtml(frame.frame)}<br>序号 ${frame.index}</figcaption></figure>`).join("") || '<p class="muted">缺少帧索引，请在结果页手动核对相邻影像。</p>'}</div><p class="hint">回看图像为算法诊断叠加图或分割结果，请结合原始影像核验。</p>`;
  $("#eventDetail").insertBefore(windowPanel, $("#reviewForm"));
}

async function loadReviewRecords() {
  const jobId = $("#reviewJob").value;
  if (!jobId) { $("#reviewList").innerHTML = '<div class="empty-state">暂无任务。先运行分析，再筛查候选事件并提交核验。</div>'; return; }
  try {
    const data = await api(`/api/jobs/${encodeURIComponent(jobId)}/reviews`);
    if ($("#reviewJob").value !== jobId) return;
    $("#reviewList").innerHTML = data.reviews.length ? data.reviews.slice().reverse().map(record => `<article class="review-record"><strong>${escapeHtml(record.label)} · ${escapeHtml(record.title)}</strong><p>${escapeHtml(record.note)}</p><small>帧 ${escapeHtml(record.frame)} · ${new Date(record.created * 1000).toLocaleString("zh-CN")} · ${escapeHtml(record.source)}</small></article>`).join("") : '<div class="empty-state">此任务尚无核验记录。请从 AI 辅助分析中的候选事件开始。</div>';
  } catch(error) {toast(error.message, true);}
}
$("#loadReviews").onclick = loadReviewRecords;
$("#reviewJob").onchange = loadReviewRecords;

async function loadMedia() {
  clearTimeout(mergePoll); selectedVideos = [];
  $("#mergeVideos").disabled = true; $("#mergedPreview").hidden = true; $("#mergedDownload").hidden = true; $("#mergeStatus").textContent = "";
  const jobId = $("#mediaJob").value;
  if (!jobId) { $("#mediaFiles").innerHTML = '<div class="empty-state">暂无任务视频，先完成一次分析。</div>'; return; }
  try {
    const data = await api(`/api/jobs/${encodeURIComponent(jobId)}/media`);
    if ($("#mediaJob").value !== jobId) return;
    const urlFor = path => `/files/${encodeURIComponent(jobId)}/${path.split('/').map(encodeURIComponent).join('/')}`;
    const showVideo = path => {
      $("#mergedPreview").src = urlFor(path); $("#mergedPreview").hidden = false;
      $("#mergedDownload").href = urlFor(path); $("#mergedDownload").hidden = false;
    };
    const groups = [["overview", "数据集总览"], ["tracks", "逐颗粒短片（可选输出）"], ["merged", "手动拼接结果"], ["legacy", "历史视频（建议下载查看）"]];
    $("#mediaFiles").innerHTML = data.files.length ? groups.map(([category, title]) => {
      const files = data.files.filter(file => file.category === category);
      if (!files.length) return "";
      return `<details class="media-category" ${category === "overview" ? "open" : ""}><summary>${title} · ${files.length} 段</summary>${files.map(file => `<div class="media-file" data-media-name="${escapeHtml(file.path.toLowerCase())}"><label><input type="checkbox" data-video="${escapeHtml(file.path)}"><span>${escapeHtml(file.title)}</span><small>${fmtSize(file.size)}</small><span class="media-order" hidden></span></label>${file.browser_playable ? `<button class="text-button" data-media-preview="${escapeHtml(file.path)}">播放</button>` : '<small>旧格式</small>'}<a href="${urlFor(file.path)}" download>下载</a></div>`).join("")}</details>`;
    }).join("") : '<div class="empty-state">分析结束后将自动生成结果总览视频。</div>';
    $$("[data-media-preview]").forEach(button => button.onclick = () => showVideo(button.dataset.mediaPreview));
    $("#mediaSearch").value = "";
    $("#mediaSearch").oninput = event => $$("[data-media-name]").forEach(row => {row.hidden = !row.dataset.mediaName.includes(event.target.value.toLowerCase());});
    const overview = data.overview;
    if (overview && data.files.some(file => file.path === overview.path)) {
      showVideo(overview.path);
      $("#overviewVideoStatus").textContent = `${overview.frames} 帧 · ` +
        (overview.particle_contours ? `颗粒轮廓、轨迹与ID · 微爆候选 ${overview.microexplosion_candidates} 处。` : "本任务为独立火焰分析，无颗粒检测结果。") +
        (overview.flame_track_ids ? "已叠加火焰轮廓与独立F ID，未建立粒火对应。" : overview.flame_status === "available" ? "已叠加火焰结果。" : "本任务未进行火焰分割。") +
        (overview.sequence_contiguous === false ? "当前为非连续抽样帧展示，缺帧处断开追踪。" : "") +
        (overview.training_overlap ? "输入包含训练标注样本，仅作运行验证。" : "");
    } else {
      $("#overviewVideoStatus").textContent = "此历史任务尚无自动总览；下次分析将默认生成，可下载查看已有视频。";
    }
    $("#mergedPreview").onerror = () => {$("#overviewVideoStatus").textContent = "当前浏览器无法解码此视频，请下载查看或重新生成WebM总览。";};
    $$("[data-video]").forEach(input => input.onchange = () => {
      if (input.checked) selectedVideos.push(input.dataset.video); else selectedVideos = selectedVideos.filter(path => path !== input.dataset.video);
      $$("[data-video]").forEach(node => {
        const order = selectedVideos.indexOf(node.dataset.video);
        const badge = node.closest("label").querySelector(".media-order"); badge.hidden = order < 0; badge.textContent = `${order + 1}`;
      });
      $("#mergeVideos").disabled = selectedVideos.length < 2 || selectedVideos.length > 8;
      $("#mergeStatus").textContent = `已选择 ${selectedVideos.length} 段，按勾选顺序合并（2–8 段）。`;
    });
  } catch(error) {toast(error.message, true);}
}
$("#refreshMedia").onclick = loadMedia;
$("#mediaJob").onchange = loadMedia;
$("#mergeVideos").onclick = async () => {
  const jobId = $("#mediaJob").value;
  $("#mergeVideos").disabled = true;
  try {
    const data = await api(`/api/jobs/${encodeURIComponent(jobId)}/merge`, {method: "POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({paths:selectedVideos, fps:Number($("#mergeFps").value)})});
    async function pollMerge() {
      try {
        const result = await api(`/api/jobs/${encodeURIComponent(jobId)}/merge?merge_id=${encodeURIComponent(data.merge_id)}`);
        if ($("#mediaJob").value !== jobId || activeRoute !== "media") return;
        $("#mergeStatus").textContent = result.message;
        if (result.status === "running") mergePoll = setTimeout(pollMerge, 1500);
        else {
          $("#mergeVideos").disabled = selectedVideos.length < 2 || selectedVideos.length > 8;
          if (result.status === "done") {
            const url = `/files/${encodeURIComponent(jobId)}/${result.path}`;
            $("#mergedPreview").src = url; $("#mergedPreview").hidden = false;
            $("#mergedDownload").href = url; $("#mergedDownload").hidden = false;
          }
        }
      } catch(error) {$("#mergeStatus").textContent = error.message; $("#mergeVideos").disabled = false;}
    }
    $("#mergeStatus").textContent = "视频合并中，正在统一尺寸和帧率…";
    pollMerge();
  } catch(error) {$("#mergeStatus").textContent = error.message; $("#mergeVideos").disabled = false;}
};

// The browser never receives a provider key. Analysis requests go through the local backend.
const deepSeekPanel = document.createElement("section");
deepSeekPanel.className = "surface deepseek-panel";
deepSeekPanel.innerHTML = `<div class="section-heading"><h2>DeepSeek 证据分析</h2><span id="deepSeekStatus" class="soft-chip">检查连接配置…</span></div><p class="muted">将当前任务的对象 ID、帧号、颗粒或火焰测量结果和人工核验备注提交给 DeepSeek；不发送原图或视频。可就具体帧、颗粒或事件提问，模型给出解释与核查建议，原始检测结果保留。</p><label class="workspace-name-field">本次问题（可选）<textarea id="deepSeekQuestion" maxlength="2000" rows="2" placeholder="例如：哪些证据支持这次微爆候选？还应排除哪些误报原因？"></textarea></label><button id="runDeepSeek" class="primary" disabled>使用 Flash 分析当前任务</button><span id="deepSeekProgress" class="hint" role="status"></span><div id="deepSeekReport" class="deepseek-report"></div>`;
$("#tab-ai .analysis-toolbar").insertAdjacentElement("afterend", deepSeekPanel);
deepSeekPanel.querySelector("h2").innerHTML = '<img class="deepseek-brand" src="icons/deepseek-logo.svg" alt="DeepSeek"><span>证据分析</span>';
let deepSeekConfigured = false;
async function showDeepSeekStatus() {
  try {
    const result = await api("/api/llm/status");
    deepSeekConfigured = result.configured;
    $("#deepSeekStatus").textContent = result.configured ? `已配置 · ${result.model}` : "尚未配置";
    $("#runDeepSeek").disabled = !result.configured;
    const badge = $("#tab-ai .analysis-toolbar .soft-chip");
    if (badge) badge.textContent = result.configured ? `规则筛查 + ${result.model}` : "规则辅助观测";
  } catch (error) { $("#deepSeekStatus").textContent = error.message; }
}
function renderDeepSeekReport(report) {
  const target = $("#deepSeekReport");
  if (!report) {
    target.innerHTML = '<p class="report-empty">尚无分析报告。选择任务后，点击“使用 Flash 分析当前任务”生成。</p>';
    return;
  }
  const safe = ReportFormat.escape;
  const date = Number.isFinite(Number(report.created)) ? new Date(Number(report.created)*1000).toLocaleString("zh-CN", {hour12:false}) : "时间未记录";
  const jobId = $("#aiJob").value;
  const eventCount = Array.isArray(report.event_ids) ? report.event_ids.length : null;
  target.innerHTML = `<article class="analysis-report" aria-label="实验影像证据分析报告">
    <header class="report-header"><div><span class="report-kicker">结构化证据解读</span><h2>实验影像证据分析报告</h2></div><button class="ghost report-copy" type="button">复制报告</button></header>
    <dl class="report-meta"><div><dt>分析模型</dt><dd>${safe(report.model || "未记录")}</dd></div><div><dt>生成时间</dt><dd>${safe(date)}</dd></div><div><dt>分析任务</dt><dd>${safe(jobId || "未记录")}</dd></div>${eventCount !== null ? `<div><dt>输入候选</dt><dd>${eventCount} 条（非确认事件数）</dd></div>` : ""}</dl>
    ${report.question ? `<section class="report-question"><h3>本次分析问题</h3><p>${safe(report.question)}</p></section>` : ""}
    <div class="report-body">${ReportFormat.render(report.text)}</div>
    ${report.finish_reason === "length" ? '<p class="report-incomplete" role="status">报告达到输出长度上限，结尾可能不完整，请缩小问题范围后重新分析。</p>' : ""}
    <footer class="report-footer">依据结构化测量与核验记录生成，未直接读取原始图像或视频。报告用于辅助核查，物理结论需人工确认。</footer>
  </article>`;
  target.querySelector(".report-copy").onclick = async event => {
    const button = event.currentTarget;
    try {
      await navigator.clipboard.writeText(`实验影像证据分析报告\n分析模型：${report.model || "未记录"}\n生成时间：${date}\n分析任务：${jobId}\n${report.question ? `\n本次分析问题：${report.question}\n` : ""}\n${report.text}${report.finish_reason === "length" ? "\n\n报告达到长度上限，可能不完整。" : ""}`);
      button.textContent = "已复制";
      setTimeout(() => { if (button.isConnected) button.textContent = "复制报告"; }, 2000);
    } catch { toast("复制失败，请选中报告正文复制。", true); }
  };
}
window.loadDeepSeekReport = async () => {
  const jobId = $("#aiJob").value;
  $("#deepSeekProgress").textContent = "";
  renderDeepSeekReport(null);
  if (!jobId) return;
  try {
    const result = await api(`/api/jobs/${encodeURIComponent(jobId)}/llm`);
    if ($("#aiJob").value === jobId) renderDeepSeekReport(result.report);
  } catch (error) { $("#deepSeekProgress").textContent = error.message; }
};
$("#runDeepSeek").onclick = async () => {
  const jobId = $("#aiJob").value;
  if (!jobId) return toast("请先选择分析任务", true);
  const button = $("#runDeepSeek");
  button.disabled = true;
  $("#deepSeekProgress").textContent = "Flash 正在分析真实任务证据…";
  try {
    const result = await api(`/api/jobs/${encodeURIComponent(jobId)}/llm`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({question: $("#deepSeekQuestion").value})});
    if ($("#aiJob").value !== jobId) return;
    renderDeepSeekReport(result.report);
    $("#deepSeekProgress").textContent = result.cached ? "已读取相同证据与问题的报告，未重复调用模型。" : "分析完成，报告已保存。";
  } catch (error) { $("#deepSeekProgress").textContent = error.message; }
  finally { button.disabled = !deepSeekConfigured; }
};
showDeepSeekStatus();

navigateWorkspace(location.hash.slice(1) || "home");
window.refreshWorkspace();
