/* User-facing flow numbers are separate from execution-stage IDs and task IDs. */
const WORKFLOW_STEPS = [
  {route: "stage1", number: "01", title: "颗粒追踪"},
  {route: "stage2", number: "02", title: "火焰分割"},
  {route: "ai", number: "03", title: "证据分析"},
  {route: "review", number: "04", title: "人工核验"},
];
function workflowLabel(route) {
  const step = WORKFLOW_STEPS.find(item => item.route === route);
  return step ? `${step.number} · ${step.title}` : "";
}
function executionStageLabel(id) {
  return workflowLabel(`stage${id}`) || (String(id) === "3" ? "历史耦合分析（未启用）" : "未知执行阶段");
}
