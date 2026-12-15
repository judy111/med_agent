"use strict";

const state = {
  recordMarkdown: "",
  extraction: null,
  validation: null,
  mode: null,
  editing: false,
  reviewItems: [],
  sessions: [],
  sessionDetail: null,
  activeSessionId: null,
};

const $ = (selector) => document.querySelector(selector);
const API_KEY_STORAGE = "med-agent-api-key";

function apiKey() {
  return localStorage.getItem(API_KEY_STORAGE) || "";
}

function authHeaders(headers = {}) {
  const key = apiKey();
  if (key) headers["X-API-Key"] = key;
  return headers;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[char]));
}

function inlineMarkdown(value) {
  let html = escapeHtml(value);
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\[(\d+)\]/g, '<span class="cite">[$1]</span>');
  return html;
}

function isTableSeparator(cells) {
  return cells.length > 0 && cells.every((cell) => /^:?-{2,}:?$/.test(cell.trim()));
}

function renderTable(lines) {
  const rows = lines.map((line) =>
    line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim())
  );
  if (!rows.length) return "";
  const header = rows[0];
  const body = rows.slice(1).filter((row) => !isTableSeparator(row));
  const headHtml = `<thead><tr>${header.map((cell) => `<th>${inlineMarkdown(cell)}</th>`).join("")}</tr></thead>`;
  const bodyHtml = body.length
    ? `<tbody>${body.map((row) => `<tr>${row.map((cell) => `<td>${inlineMarkdown(cell)}</td>`).join("")}</tr>`).join("")}</tbody>`
    : "";
  return `<table class="md-table">${headHtml}${bodyHtml}</table>`;
}

function isBlockStart(line) {
  return (
    /^#{1,3}\s+/.test(line) ||
    line.startsWith("> ") ||
    /^[-*]\s+/.test(line) ||
    line.startsWith("|") ||
    line === "---"
  );
}

function renderMarkdown(markdown) {
  const lines = String(markdown || "").replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let index = 0;
  while (index < lines.length) {
    const line = lines[index];
    const trimmed = line.trim();
    if (!trimmed) {
      index += 1;
      continue;
    }
    if (trimmed.startsWith("|")) {
      const tableLines = [];
      while (index < lines.length && lines[index].trim().startsWith("|")) {
        tableLines.push(lines[index]);
        index += 1;
      }
      html.push(renderTable(tableLines));
      continue;
    }
    if (/^###\s+/.test(trimmed)) {
      html.push(`<h3>${inlineMarkdown(trimmed.replace(/^###\s+/, ""))}</h3>`);
      index += 1;
      continue;
    }
    if (/^##\s+/.test(trimmed)) {
      html.push(`<h2>${inlineMarkdown(trimmed.replace(/^##\s+/, ""))}</h2>`);
      index += 1;
      continue;
    }
    if (/^#\s+/.test(trimmed)) {
      html.push(`<h1>${inlineMarkdown(trimmed.replace(/^#\s+/, ""))}</h1>`);
      index += 1;
      continue;
    }
    if (trimmed === "---") {
      html.push("<hr>");
      index += 1;
      continue;
    }
    if (trimmed.startsWith("> ")) {
      const quote = [];
      while (index < lines.length && lines[index].trim().startsWith("> ")) {
        quote.push(lines[index].trim().slice(2));
        index += 1;
      }
      html.push(`<blockquote>${quote.map(inlineMarkdown).join("<br>")}</blockquote>`);
      continue;
    }
    if (/^[-*]\s+/.test(trimmed)) {
      const items = [];
      while (index < lines.length && /^[-*]\s+/.test(lines[index].trim())) {
        items.push(lines[index].trim().replace(/^[-*]\s+/, ""));
        index += 1;
      }
      html.push(`<ul>${items.map((item) => `<li>${inlineMarkdown(item)}</li>`).join("")}</ul>`);
      continue;
    }
    const paragraph = [];
    while (
      index < lines.length &&
      lines[index].trim() &&
      (paragraph.length === 0 || !isBlockStart(lines[index].trim()))
    ) {
      paragraph.push(lines[index].trim());
      index += 1;
    }
    html.push(`<p>${paragraph.map(inlineMarkdown).join("<br>")}</p>`);
  }
  return html.join("\n");
}

async function fetchJSON(url, options = {}) {
  const headers = authHeaders({ ...(options.headers || {}) });
  if (options.body) headers["Content-Type"] = "application/json";
  const response = await fetch(url, { ...options, headers });
  if (!response.ok) {
    let detail = `请求失败（${response.status}）`;
    try {
      const data = await response.json();
      if (data.detail) detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch (_) {
      // ignore
    }
    throw new Error(detail);
  }
  return response.json();
}

let toastTimer = null;
function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
  }, 3200);
}

function safeUrl(url) {
  if (!url) return null;
  try {
    const parsed = new URL(url, window.location.origin);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
  } catch (_) {
    return null;
  }
}

function applyMode(mode) {
  state.mode = mode;
  const badge = $("#modeBadge");
  const note = $("#modeNote");
  if (!mode) {
    badge.textContent = "服务未连接";
    badge.className = "mode-badge mock";
    note.textContent = "";
    return;
  }
  badge.textContent = `${mode.provider_label || mode.provider} · ${mode.model || ""}`;
  badge.className = `mode-badge ${mode.mock ? "mock" : "real"}`;
  if (mode.mock) {
    note.textContent = mode.mock_reason || "离线演示模式，抽取质量有限";
  } else if (mode.provider === "deepseek") {
    note.textContent = "开发测试：请仅使用合成/脱敏数据";
  } else {
    note.textContent = "医院内网模型 · 数据不出院";
  }
}

async function loadHealth() {
  try {
    const data = await fetchJSON("/api/health");
    applyMode(data.llm);
  } catch (error) {
    applyMode(null);
    showToast(error.message);
  }
}

function setLoading(container, text) {
  container.innerHTML = `<div class="loading-state"><div class="spinner"></div><span>${escapeHtml(text)}</span></div>`;
}

function renderError(container, message) {
  container.innerHTML = `<div class="error-banner">${escapeHtml(message)}</div>`;
}

function updateCharCount() {
  const value = $("#dialogueInput").value || "";
  $("#charCount").textContent = `${value.length} 字`;
}

async function loadSampleDialogue() {
  try {
    const data = await fetchJSON("/api/samples/dialogue");
    $("#dialogueInput").value = data.dialogue;
    if (!$("#patientIdInput").value.trim()) {
      $("#patientIdInput").value = "P-DEMO-001";
    }
    if ($("#ragPatientIdInput") && !$("#ragPatientIdInput").value.trim()) {
      $("#ragPatientIdInput").value = $("#patientIdInput").value;
    }
    updateCharCount();
    showToast("已载入示例对话与演示患者 ID");
  } catch (error) {
    showToast(error.message);
  }
}

function verdictInfo(verdict) {
  if (verdict === "fail") return { cls: "fail", text: "需修改" };
  if (verdict === "needs_review") return { cls: "review", text: "建议审核" };
  return { cls: "pass", text: "校验通过" };
}

const actionLabels = {
  keep: "保留",
  re_extract: "定向重抽",
  human_review: "人工复核",
  remove: "删除",
};

const conflictCategoryLabels = {
  allergy: "过敏",
  diagnosis: "诊断",
  medication: "用药",
  surgery: "手术",
};

const fieldSegmentLabels = {
  patient: "患者信息",
  chief_complaint: "主诉",
  present_illness: "现病史",
  past_history: "既往史",
  personal_history: "个人史",
  family_history: "家族史",
  physical_exam: "体格检查",
  auxiliary_exams: "辅助检查",
  record: "病历正文",
  text: "内容",
  duration: "病程",
  summary: "摘要",
  onset: "起病情况",
  symptoms: "症状",
  aggravating_factors: "加重因素",
  relieving_factors: "缓解因素",
  associated_symptoms: "伴随症状",
  treatment_history: "治疗经过",
  conditions: "疾病史",
  present: "是否患病",
  medications: "用药史",
  name: "名称",
  dose: "剂量",
  frequency: "频次",
  route: "给药途径",
  surgeries: "手术史",
  surgery_notes: "手术说明",
  allergies: "过敏史",
  allergy_notes: "过敏说明",
  smoking: "吸烟史",
  alcohol: "饮酒史",
  other: "其他",
  items: "条目",
  relation: "关系",
  condition: "疾病",
  findings: "体征",
  value: "数值",
  notes: "备注",
  result: "结果",
  section: "段落",
  evidence: "原文依据",
  confidence: "置信度",
};

const fieldPathLabels = {
  "chief_complaint.duration": "病程",
  "past_history.medications.duration": "用药时长",
  "record.medications": "药物扫描",
};

function fieldLabel(field) {
  if (!field) return "";
  const segments = String(field).split(".");
  if (segments[0] === "record" && segments[1] === "section") {
    return `病历正文 › 段落「${segments.slice(2).join(".")}」`;
  }
  const labels = [];
  let prefix = "";
  for (const segment of segments) {
    const key = segment.replace(/\[\d+\]$/, "");
    const path = prefix ? `${prefix}.${key}` : key;
    labels.push(fieldPathLabels[path] || fieldSegmentLabels[key] || key);
    prefix = path;
  }
  return labels.join(" › ");
}

function renderFieldRef(field) {
  if (!field) return "";
  return `<span class="field-ref" title="字段路径：${escapeHtml(field)}">
    <span class="field-zh">${escapeHtml(fieldLabel(field))}</span>
    <code class="field-name">${escapeHtml(field)}</code>
  </span>`;
}

function renderFieldText(text, fields) {
  if (!text) return "";
  const known = [...new Set((fields || []).filter(Boolean))].sort(
    (a, b) => b.length - a.length
  );
  let html = escapeHtml(text);
  for (const field of known) {
    const safe = escapeHtml(field);
    if (!html.includes(safe)) continue;
    html = html.split(safe).join(
      `<span class="inline-field" title="字段路径：${safe}">` +
        `${escapeHtml(fieldLabel(field))}<code class="field-name">${safe}</code></span>`
    );
  }
  return html;
}

function renderIssues(issues, diffs) {
  if (!issues || !issues.length) {
    return `<div class="no-issues">规则、工具与 LLM 校验均未发现问题。仍请医生完成最终审核。</div>`;
  }
  return `<div class="issue-list">${issues.map((issue) => {
    const severity = escapeHtml(issue.severity || "info");
    const type = issue.type ? `<span class="tag">${escapeHtml(issue.type)}</span>` : "";
    const diff = (diffs || []).find(
      (item) => item.field === issue.field && item.type === issue.type
    );
    const action = diff
      ? `<span class="tag action ${escapeHtml(diff.suggested_action)}">${escapeHtml(actionLabels[diff.suggested_action] || diff.suggested_action)}</span>`
      : "";
    const highRisk = diff && diff.high_risk ? `<span class="tag warn">高风险字段</span>` : "";
    const sourceLabel = { rule: "规则", tool: "工具", llm: "LLM" }[issue.source] || issue.source;
    const sourceTag = issue.source
      ? `<span class="tag source ${escapeHtml(issue.source)}" title="问题来源：${escapeHtml(sourceLabel)}">${escapeHtml(sourceLabel)}</span>`
      : "";
    const disputeState = issue.dispute_verified
      ? "反证已复核"
      : issue.dispute_quote_traceable
        ? "反证可回溯"
        : "反证未通过";
    const disputeTag = issue.disputed
      ? `<span class="tag dispute ${issue.dispute_verified ? "verified" : ""}">LLM 异议 · ${disputeState}</span>`
      : "";
    const disputeHeading = issue.dispute_verified
      ? "（反证已通过原文回溯与确定性复核）"
      : issue.dispute_quote_traceable
        ? "（反证可回溯，规则类型不支持自动复核）"
        : "（反证未通过原文回溯）";
    const severityShift =
      issue.disputed && issue.original_severity && issue.original_severity !== issue.severity
        ? `<span class="muted">严重度 ${escapeHtml(issue.original_severity)} → ${escapeHtml(issue.severity)}</span>`
        : "";
    const disputeDetail = issue.disputed
      ? `<div class="dispute">
          <strong>LLM 异议${disputeHeading}：</strong>
          ${escapeHtml(issue.dispute_reason || "未提供理由")}
          ${issue.dispute_quote ? `<div class="quote"><strong>反证原文：</strong>${escapeHtml(issue.dispute_quote)}</div>` : ""}
          ${severityShift}
        </div>`
      : "";
    const quote = issue.source_quote
      ? `<div class="quote"><strong>原文：</strong>${escapeHtml(issue.source_quote)}</div>`
      : "";
    const suggestion = issue.suggestion
      ? `<div class="suggestion"><strong>建议：</strong>${escapeHtml(issue.suggestion)}</div>`
      : "";
    return `<div class="issue ${severity}">
      <div class="issue-head">
        <span class="sev ${severity}">${severity.toUpperCase()}</span>
        ${renderFieldRef(issue.field)}
        ${type}
        ${sourceTag}
        ${action}
        ${highRisk}
        ${disputeTag}
      </div>
      <p>${escapeHtml(issue.message || "")}</p>
      ${disputeDetail}
      ${suggestion}
      ${quote}
    </div>`;
  }).join("")}</div>`;
}

function renderTrace(trace) {
  if (!trace || !trace.length) return "";
  return `<details class="trace-details">
    <summary>查看处理轨迹（${trace.length} 个节点）</summary>
    <pre>${escapeHtml(JSON.stringify(trace, null, 2))}</pre>
  </details>`;
}

function currentMarkdown() {
  const editor = $("#draftEditor");
  if (editor && !editor.hidden) return editor.value;
  return state.recordMarkdown;
}

function renderToolResults(data) {
  const mappings = data.term_mappings || [];
  const interactions = data.drug_interaction_findings || [];
  const events = data.tool_events || [];
  const mappingHtml = mappings.length
    ? mappings.map((item) => `
        <div class="tool-row">
          <span class="field-path">${escapeHtml(item.term)}</span>
          <span class="tool-arrow">→</span>
          <span>${escapeHtml(item.standard_name || "待人工编码")}</span>
          <span class="tag">${escapeHtml(item.code || "—")}</span>
          <span class="tag ${item.status === "needs_manual_coding" ? "warn" : ""}">
            ${item.status === "mapped" ? "已映射" : "待人工编码"}
          </span>
        </div>`).join("")
    : `<p class="muted">没有阳性诊断需要 ICD-10 编码，或工具未返回结果。</p>`;
  const interactionHtml = interactions.length
    ? interactions.map((item) => `
        <div class="interaction-card ${escapeHtml(item.severity)}">
          <div class="issue-head">
            <span class="sev ${escapeHtml(item.severity)}">${escapeHtml(item.severity).toUpperCase()}</span>
            <strong>${escapeHtml((item.drugs || []).join(" + "))}</strong>
          </div>
          <p>${escapeHtml(item.mechanism || "")}</p>
          <div class="suggestion"><strong>建议：</strong>${escapeHtml(item.recommendation || "")}</div>
          <div class="muted">${escapeHtml(item.source || "")}</div>
        </div>`).join("")
    : `<p class="muted">已检查本地相互作用表，未发现表中列出的组合。</p>`;
  const eventHtml = events.length
    ? `<div class="tool-events">${events.map((event) => `
        <span class="tag ${event.status === "ok" ? "" : "warn"}">
          ${escapeHtml(event.tool)}: ${escapeHtml(event.status)}
          ${event.latency_ms ? ` · ${Number(event.latency_ms).toFixed(1)}ms` : ""}
        </span>`).join("")}</div>`
    : "";
  return `
    <div class="tool-section">
      <h3>ICD-10 编码建议 <span class="muted">（需病案编码员确认）</span></h3>
      ${mappingHtml}
    </div>
    <div class="tool-section">
      <h3>药物相互作用</h3>
      ${interactionHtml}
    </div>
    <div class="tool-section">
      <h3>工具调用轨迹</h3>
      ${eventHtml || '<p class="muted">本次没有工具调用记录。</p>'}
    </div>
  `;
}

function renderEMRResult(data) {
  state.recordMarkdown = data.record_markdown || "";
  state.extraction = data.extraction;
  state.validation = data.validation;
  state.editing = false;

  const validation = data.validation || {};
  const summary = validation.summary || {};
  const humanReview = Boolean(data.human_review_required);
  const verdict = humanReview
    ? { cls: "review", text: "待人工复核" }
    : verdictInfo(validation.verdict);
  const mode = data.mode || {};
  const llmChecked = validation.llm_checked ? "LLM 语义校验已启用" : "LLM 语义校验未启用";
  const mockTag = mode.mock ? `<span class="tag warn">离线演示模式</span>` : "";
  const confidenceValues = Object.values(data.confidence || {});
  const lowConfidence = confidenceValues.filter((value) => Number(value) < 0.55).length;
  const mappings = data.term_mappings || [];
  const manualCodes = mappings.filter((item) => item.status === "needs_manual_coding").length;
  const memoryWrite = data.memory_write || {};
  const memoryConflicts = memoryWrite.conflicts || [];
  const memoryRecalled = data.memory_recalled || {};
  const memoryRecallLabel = [
    memoryRecalled.diagnoses?.length ? `诊断${memoryRecalled.diagnoses.length}` : "",
    memoryRecalled.allergies?.length ? `过敏${memoryRecalled.allergies.length}` : "",
    memoryRecalled.medications?.length ? `用药${memoryRecalled.medications.length}` : "",
  ].filter(Boolean).join(" / ");
  const branchLabels = { pass: "通过", re_extract: "定向重抽", human_review: "人工复核" };
  const branch = data.branch || validation.recommended_action || "unknown";
  const reviewBanner = humanReview
    ? `<div class="review-banner">
        <div>
          <strong>已转人工复核队列</strong>
          <p>${renderFieldText(
            data.review_reason || "高风险字段需要人工确认",
            [
              ...(validation.high_risk_fields || []),
              ...(validation.diffs || []).map((diff) => diff.field),
            ]
          )}</p>
        </div>
        <div class="toolbar" style="margin:0">
          ${data.review_item_id ? `<span class="tag">#${escapeHtml(data.review_item_id)}</span>` : ""}
          <button id="goReviewBtn" class="btn ghost small" type="button">查看复核队列</button>
        </div>
      </div>`
    : "";
  const conflictBanner = memoryConflicts.length
    ? `<div class="review-banner">
        <div>
          <strong>检测到 ${memoryConflicts.length} 条患者记忆冲突</strong>
          <p>既往记忆与本次记录不一致，需要医生裁决后才能更新患者记忆。</p>
        </div>
        <div class="toolbar" style="margin:0">
          <button id="goConflictsBtn" class="btn ghost small" type="button">查看记忆冲突</button>
        </div>
      </div>`
    : "";

  const container = $("#emrResult");
  container.innerHTML = `
    <div class="result-head">
      <div>
        <span class="verdict ${verdict.cls}">${verdict.text}</span>
        <h2 class="result-title">${humanReview ? "病历已转人工复核" : "病历草稿已生成"}</h2>
        <div class="result-meta">${escapeHtml(data.model_label || mode.model || "")} · ${escapeHtml(llmChecked)}</div>
      </div>
      <div class="toolbar" style="margin:0">
        <button id="exportBtn" class="btn primary small" type="button">${humanReview ? "导出草稿 DOCX" : "导出 DOCX"}</button>
      </div>
    </div>
    ${reviewBanner}
    ${conflictBanner}
    <div class="mode-strip">
      ${mockTag}
      <span class="tag ${humanReview ? "warn" : ""}">编排：${escapeHtml(branchLabels[branch] || branch)}</span>
      <span class="tag">${data.finalized ? "已定稿" : "未定稿"}</span>
      <span class="tag">问题 ${validation.issues ? validation.issues.length : 0} 条</span>
      ${lowConfidence ? `<span class="tag warn">低置信度字段 ${lowConfidence}</span>` : ""}
      ${mappings.length ? `<span class="tag">ICD 映射 ${mappings.length - manualCodes}/${mappings.length}</span>` : ""}
      ${manualCodes ? `<span class="tag warn">待人工编码 ${manualCodes}</span>` : ""}
      ${memoryRecallLabel ? `<span class="tag">记忆召回 ${escapeHtml(memoryRecallLabel)}</span>` : ""}
      ${memoryWrite.written ? `<span class="tag">患者记忆已写回</span>` : ""}
      <span class="tag">${escapeHtml(llmChecked)}</span>
      ${data.prompt_version ? `<span class="tag">${escapeHtml(data.prompt_version)}</span>` : ""}
      ${data.thread_id ? `<span class="tag">trace ${escapeHtml(data.thread_id.slice(0, 8))}</span>` : ""}
    </div>
    <div class="summary-grid">
      <div class="stat critical"><strong>${summary.critical || 0}</strong><span>严重</span></div>
      <div class="stat major"><strong>${summary.major || 0}</strong><span>重要</span></div>
      <div class="stat minor"><strong>${summary.minor || 0}</strong><span>一般</span></div>
      <div class="stat info"><strong>${summary.info || 0}</strong><span>提示</span></div>
    </div>
    <div class="result-tabs">
      <button class="result-tab active" data-pane="draft" type="button">病历草稿</button>
      <button class="result-tab" data-pane="json" type="button">抽取 JSON</button>
      <button class="result-tab" data-pane="validation" type="button">校验/差异报告</button>
      <button class="result-tab" data-pane="tools" type="button">工具结果</button>
    </div>
    <div id="pane-draft" class="result-pane active">
      ${humanReview ? '<div class="insufficient">该病历未通过自动校验，已进入人工复核队列；当前导出仅为草稿。</div>' : ""}
      <div class="toolbar">
        <button id="editDraftBtn" class="btn ghost small" type="button">编辑病历</button>
      </div>
      <div id="draftView" class="md-body">${renderMarkdown(state.recordMarkdown)}</div>
      <textarea id="draftEditor" class="draft-editor" hidden></textarea>
    </div>
    <div id="pane-json" class="result-pane">
      <pre>${escapeHtml(JSON.stringify(data.extraction, null, 2))}</pre>
    </div>
    <div id="pane-validation" class="result-pane">
      ${renderIssues(validation.issues, validation.diffs)}
      ${renderTrace(data.trace)}
    </div>
    <div id="pane-tools" class="result-pane">
      ${renderToolResults(data)}
    </div>
  `;

  container.querySelectorAll(".result-tab").forEach((button) => {
    button.addEventListener("click", () => {
      container.querySelectorAll(".result-tab").forEach((item) => item.classList.remove("active"));
      container.querySelectorAll(".result-pane").forEach((item) => item.classList.remove("active"));
      button.classList.add("active");
      const pane = container.querySelector(`#pane-${button.dataset.pane}`);
      if (pane) pane.classList.add("active");
    });
  });

  const editButton = $("#editDraftBtn");
  const editor = $("#draftEditor");
  const view = $("#draftView");
  editButton.addEventListener("click", () => {
    if (!state.editing) {
      state.editing = true;
      editor.value = state.recordMarkdown;
      editor.hidden = false;
      view.hidden = true;
      editButton.textContent = "完成编辑";
    } else {
      state.editing = false;
      state.recordMarkdown = editor.value;
      editor.hidden = true;
      view.hidden = false;
      view.innerHTML = renderMarkdown(state.recordMarkdown);
      editButton.textContent = "编辑病历";
      showToast("病历草稿已更新，导出时使用当前编辑内容");
    }
  });

  $("#exportBtn").addEventListener("click", exportDocx);
  const goReviewBtn = $("#goReviewBtn");
  if (goReviewBtn) {
    goReviewBtn.addEventListener("click", () => {
      switchTab("review");
      loadReviewQueue();
    });
  }
  const goConflictsBtn = $("#goConflictsBtn");
  if (goConflictsBtn) {
    goConflictsBtn.addEventListener("click", () => {
      $("#conflictPatientIdInput").value = $("#patientIdInput").value.trim();
      switchTab("conflicts");
    });
  }
  if (humanReview) loadReviewQueue();
}

async function generateEMR() {
  const dialogue = $("#dialogueInput").value.trim();
  if (!dialogue) {
    showToast("请先粘贴医患对话");
    return;
  }
  const button = $("#generateBtn");
  button.disabled = true;
  button.textContent = "生成中…";
  setLoading($("#emrResult"), "正在抽取 → 校验 → 按差异报告决定重抽或人工复核…");
  try {
    const payload = {
      dialogue,
      patient_id: $("#patientIdInput").value.trim() || null,
    };
    if (state.activeSessionId) payload.session_id = state.activeSessionId;
    const data = await fetchJSON("/api/emr/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    applyMode(data.mode);
    renderEMRResult(data);
    if (data.session_id) {
      state.activeSessionId = data.session_status === "active" ? data.session_id : null;
      history.replaceState(null, "", `?session_id=${encodeURIComponent(data.session_id)}`);
    }
    const conflicts = data.memory_write?.conflicts || [];
    if (conflicts.length) {
      showToast(`检测到 ${conflicts.length} 条记忆冲突，请查看“记忆冲突”`);
    } else if (data.human_review_required) {
      showToast("已转人工复核队列，请查看“复核队列”");
    } else {
      showToast("病历草稿已生成，请核对校验报告");
    }
    await loadSessions();
    if (data.session_id) await selectSession(data.session_id);
  } catch (error) {
    renderError($("#emrResult"), error.message);
    showToast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "生成病历";
  }
}

async function exportDocx() {
  const markdown = currentMarkdown();
  if (!markdown.trim()) {
    showToast("没有可导出的病历内容");
    return;
  }
  const button = $("#exportBtn");
  const original = button.textContent;
  button.disabled = true;
  button.textContent = "导出中…";
  try {
    const response = await fetch("/api/emr/export", {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ record_markdown: markdown, filename: "emr_draft.docx" }),
    });
    if (!response.ok) {
      let detail = `导出失败（${response.status}）`;
      try {
        const data = await response.json();
        if (data.detail) detail = data.detail;
      } catch (_) {
        // ignore
      }
      throw new Error(detail);
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "心血管内科门诊病历_草稿.docx";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
    showToast("已导出 DOCX，请医生审核后归档");
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = original;
  }
}

function guidelineLabel(item) {
  const yearSuffix =
    item.year && !String(item.guideline || "").includes(String(item.year))
      ? `（${item.year}）`
      : "";
  return `《${escapeHtml(item.guideline)}》${yearSuffix}`;
}

function renderCitationList(citations) {
  if (!citations || !citations.length) return "";
  return `<div class="citation-list">${citations.map((citation) => {
    const url = safeUrl(citation.source_url);
    const link = url
      ? `<a href="${escapeHtml(url)}" target="_blank" rel="noreferrer">查看指南来源 ↗</a>`
      : "";
    const recClass = citation.recommendation_class
      ? `<span class="tag">${escapeHtml(citation.recommendation_class)} 类推荐</span>`
      : "";
    const evidenceLevel = citation.evidence_level
      ? `<span class="tag">${escapeHtml(citation.evidence_level)} 级证据</span>`
      : "";
    return `<div class="citation-card">
      <h3>[${citation.id}] ${guidelineLabel(citation)}</h3>
      <div class="meta">${escapeHtml(citation.section || "未标注章节")}${citation.page ? ` · 第 ${escapeHtml(citation.page)} 页` : ""}</div>
      ${(recClass || evidenceLevel) ? `<div class="mode-strip">${recClass}${evidenceLevel}</div>` : ""}
      <div class="excerpt">${escapeHtml(citation.quote)}</div>
      ${link}
    </div>`;
  }).join("")}</div>`;
}

function renderRAGResult(data) {
  const container = $("#ragResult");
  const mode = data.mode || {};
  const citations = data.citations || [];
  const chunks = data.chunks || [];
  const rewritten = data.rewritten_query && data.rewritten_query !== data.query
    ? `<span class="tag">改写：${escapeHtml(data.rewritten_query)}</span>`
    : "";
  const mockTag = mode.mock ? `<span class="tag warn">离线演示模式</span>` : "";
  const providerTag = mode.mock
    ? ""
    : `<span class="tag">${escapeHtml(mode.provider_label || mode.provider || "")}</span>`;
  const warning = data.insufficient_evidence
    ? `<div class="insufficient">${
        data.low_retrieval_confidence
          ? "检索置信度较低，系统已拒绝生成结论性回答。"
          : "当前指南库未检索到足够依据。"
      }请补充更具体的疾病、人群或药物信息，或查阅原始指南。</div>`
    : "";
  const confidenceTag = `<span class="tag ${data.low_retrieval_confidence ? "warn" : ""}">
    检索置信度 ${Number(data.retrieval_confidence || 0).toFixed(2)} · ${escapeHtml(data.retrieval_method || "bm25")}
  </span>`;
  const versionTag = `<span class="tag">${data.latest_only === false ? "含历史版本" : "仅最新版"}</span>`;
  const patientTag = data.patient_id
    ? `<span class="tag">患者 ${escapeHtml(data.patient_id)}</span>`
    : "";
  const patientBlock = data.patient_context
    ? `<details class="trace-details" open>
        <summary>患者背景（仅用于适用性判断，不是指南证据）</summary>
        <div class="excerpt">${escapeHtml(data.patient_context)}</div>
      </details>`
    : "";

  const citationHtml = renderCitationList(citations);

  const chunkHtml = chunks.length
    ? `<details class="trace-details">
        <summary>检索片段（${chunks.length} 个，含分数）</summary>
        <div class="chunk-list">${chunks.map((chunk, index) => `
          <div class="chunk-card">
            <h3>片段 ${index + 1} · ${guidelineLabel(chunk)}</h3>
            <div class="meta">${escapeHtml(chunk.section || "")} · score ${Number(chunk.score || 0).toFixed(4)}</div>
            <div class="excerpt">${escapeHtml(chunk.text)}</div>
          </div>`).join("")}</div>
      </details>`
    : "";

  container.innerHTML = `
    <div class="result-head">
      <div>
        <span class="verdict ${data.insufficient_evidence ? "review" : "pass"}">${data.insufficient_evidence ? "证据不足" : "已检索"}</span>
        <h2 class="result-title">指南回答</h2>
        <div class="result-meta">${escapeHtml(data.query || "")}</div>
      </div>
    </div>
    <div class="mode-strip">
      ${mockTag}
      ${patientTag}
      ${rewritten}
      <span class="tag">引用 ${citations.length} 条</span>
      <span class="tag">检索 ${chunks.length} 个片段</span>
      ${confidenceTag}
      ${versionTag}
      ${providerTag}
    </div>
    ${warning}
    ${patientBlock}
    <div class="md-body" style="margin-top:${warning ? "12px" : "0"}">${renderMarkdown(data.answer || "")}</div>
    ${citationHtml}
    ${chunkHtml}
    ${renderTrace(data.trace)}
  `;
}

async function askGuidelines() {
  const query = $("#queryInput").value.trim();
  if (!query) {
    showToast("请输入指南问题");
    return;
  }
  const button = $("#askBtn");
  button.disabled = true;
  button.textContent = "查询中…";
  setLoading($("#ragResult"), "正在检索指南并生成带引用的回答…");
  try {
    const patientId = $("#ragPatientIdInput").value.trim() || null;
    const data = await fetchJSON("/api/guidelines/query", {
      method: "POST",
      body: JSON.stringify({ query, top_k: 6, patient_id: patientId }),
    });
    applyMode(data.mode);
    renderRAGResult(data);
  } catch (error) {
    renderError($("#ragResult"), error.message);
    showToast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "查询指南";
  }
}

async function loadSampleQuestions() {
  try {
    const data = await fetchJSON("/api/samples/questions");
    const container = $("#sampleQuestions");
    container.innerHTML = (data.questions || []).map((question) =>
      `<button class="chip" type="button">${escapeHtml(question)}</button>`
    ).join("");
    container.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("#queryInput").value = chip.textContent;
        askGuidelines();
      });
    });
  } catch (error) {
    showToast(error.message);
  }
}

const REVIEW_EDITABLE_ROOTS = new Set([
  "patient",
  "chief_complaint",
  "present_illness",
  "past_history",
  "personal_history",
  "family_history",
  "physical_exam",
  "auxiliary_exams",
]);

function getByPath(root, path) {
  let current = root;
  for (const segment of String(path || "").split(".")) {
    const match = segment.match(/^([A-Za-z_]+)(?:\[(\d+)\])?$/);
    if (!match || current == null) return undefined;
    const [, name, index] = match;
    current = current[name];
    if (index !== undefined) {
      if (!Array.isArray(current)) return undefined;
      current = current[Number(index)];
    }
    if (current === undefined) return undefined;
  }
  return current;
}

function reviewEditableFields(item) {
  const seen = new Set();
  const fields = [];
  for (const diff of item.diffs || []) {
    const field = diff.field || "";
    if (!field || seen.has(field)) continue;
    const root = field.split(".")[0].split("[")[0];
    if (!REVIEW_EDITABLE_ROOTS.has(root)) continue;
    if (getByPath(item.extraction, field) === undefined) continue;
    seen.add(field);
    fields.push(field);
  }
  return fields;
}

function renderReviewEditor(item) {
  const fields = reviewEditableFields(item);
  const rows = fields.map((field) => {
    const value = getByPath(item.extraction, field);
    let input;
    if (typeof value === "boolean") {
      input = `<select class="text-input" data-edit-field="${escapeHtml(field)}" data-edit-kind="bool">
        <option value="true" ${value ? "selected" : ""}>是</option>
        <option value="false" ${value ? "" : "selected"}>否</option>
      </select>`;
    } else if (value !== null && typeof value === "object") {
      input = `<textarea class="draft-editor review-field-json" rows="3" data-edit-field="${escapeHtml(field)}" data-edit-kind="json">${escapeHtml(JSON.stringify(value, null, 2))}</textarea>`;
    } else {
      input = `<input class="text-input" type="text" data-edit-field="${escapeHtml(field)}" data-edit-kind="text" value="${escapeHtml(value ?? "")}">`;
    }
    const remove = /\[\d+\]$/.test(field)
      ? `<label class="inline-check"><input type="checkbox" data-remove-field="${escapeHtml(field)}"> 删除此条</label>`
      : "";
    return `<div class="review-edit-row">
      ${renderFieldRef(field)}
      ${input}
      ${remove}
    </div>`;
  }).join("");
  return `<div class="review-editor-body">
    <label class="field-label">病历草稿（可直接修改；只改字段时会按字段重新渲染）</label>
    <textarea class="draft-editor review-markdown-editor" rows="12" data-review-markdown>${escapeHtml(item.record_markdown || "")}</textarea>
    ${fields.length ? `<div class="review-edit-fields"><h4>字段修正</h4>${rows}</div>` : ""}
    <label class="field-label">修改说明（可选）</label>
    <input class="text-input" type="text" maxlength="500" data-review-note placeholder="如：核对原文后删除幻觉药物">
    <div class="toolbar">
      <button class="btn primary small" data-save-review="${escapeHtml(item.item_id)}" type="button">保存修改</button>
      <span class="muted">保存后再批准或驳回；批准会使用修改后的抽取结果写回患者记忆。</span>
    </div>
  </div>`;
}

async function saveReviewEdits(itemId, container) {
  const item = state.reviewItems.find((entry) => entry.item_id === itemId);
  if (!item) return false;
  const removals = new Set(
    [...container.querySelectorAll("[data-remove-field]:checked")].map(
      (input) => input.dataset.removeField
    )
  );
  const updates = [];
  let parseError = "";
  container.querySelectorAll("[data-edit-field]").forEach((input) => {
    const field = input.dataset.editField;
    if (removals.has(field)) return;
    const kind = input.dataset.editKind;
    let value;
    if (kind === "bool") {
      value = input.value === "true";
    } else if (kind === "json") {
      try {
        value = JSON.parse(input.value);
      } catch (_) {
        parseError = `字段 ${field} 的 JSON 格式不合法`;
        return;
      }
    } else {
      value = input.value;
    }
    const oldValue = getByPath(item.extraction, field);
    if (JSON.stringify(value) !== JSON.stringify(oldValue)) {
      updates.push({ field, op: "set", value });
    }
  });
  for (const field of removals) updates.push({ field, op: "remove" });
  if (parseError) {
    showToast(parseError);
    return false;
  }

  const markdownInput = container.querySelector("[data-review-markdown]");
  const markdown = markdownInput ? markdownInput.value : null;
  const markdownChanged = markdown !== null && markdown !== item.record_markdown;
  if (!updates.length && !markdownChanged) {
    showToast("没有检测到修改");
    return false;
  }
  const noteInput = container.querySelector("[data-review-note]");
  try {
    await fetchJSON(`/api/review/${encodeURIComponent(itemId)}`, {
      method: "PATCH",
      body: JSON.stringify({
        record_markdown: markdownChanged ? markdown : undefined,
        field_updates: updates,
        note: noteInput ? noteInput.value : "",
      }),
    });
    showToast("复核内容已保存");
    await loadReviewQueue();
    return true;
  } catch (error) {
    showToast(error.message);
    return false;
  }
}

function auditHistoryHtml(item) {
  const audits = item.audits || [];
  if (!audits.length) return "";
  const actionLabels = { update: "修改内容", approve: "批准", reject: "驳回" };
  const rows = audits.map((entry) => {
    const changes = (entry.changes || []).map((change) => {
      const label = `${fieldLabel(change.field)}`;
      const action = change.operation === "remove"
        ? "删除"
        : `改为 ${JSON.stringify(change.new_value)}`;
      return `${escapeHtml(label)}（${escapeHtml(change.field)}）${escapeHtml(action)}`;
    }).join("；");
    return `<div class="audit-row">
      <span class="tag">${escapeHtml(actionLabels[entry.action] || entry.action)}</span>
      <span class="muted">${escapeHtml(entry.actor)} · ${escapeHtml(entry.at)}</span>
      ${entry.note ? `<div>${escapeHtml(entry.note)}</div>` : ""}
      ${changes ? `<div class="muted">${changes}</div>` : ""}
    </div>`;
  }).join("");
  return `<details class="trace-details">
    <summary>审核记录（${audits.length}）</summary>
    ${rows}
  </details>`;
}

function renderReviewQueue(items) {
  state.reviewItems = items || [];
  const container = $("#reviewQueue");
  const pending = (items || []).filter((item) => item.status === "pending").length;
  const count = $("#reviewCount");
  if (count) count.textContent = String(pending);
  if (!items || !items.length) {
    container.innerHTML = `<div class="empty-state">
      <div class="empty-icon">✅</div>
      <h2>队列为空</h2>
      <p>没有待处理的人工复核条目。</p>
    </div>`;
    return;
  }
  container.innerHTML = items.map((item) => {
    const statusLabel = {
      pending: "待复核",
      approved: "已批准",
      rejected: "已驳回",
    }[item.status] || item.status;
    const highRisk = (item.high_risk_fields || []).map(
      (field) => `<span class="tag warn field-tag" title="高风险字段：${escapeHtml(field)}">
        <span>高风险 · ${escapeHtml(fieldLabel(field))}</span>
        <code class="tag-code">${escapeHtml(field)}</code>
      </span>`
    ).join("");
    const diffs = (item.diffs || []).slice(0, 8).map((diff) => {
      const sourceLabel = { rule: "规则", tool: "工具", llm: "LLM" }[diff.source] || diff.source;
      const disputeHeading = diff.dispute_verified
        ? "（反证已通过原文回溯与确定性复核）"
        : diff.dispute_quote_traceable
          ? "（反证可回溯，规则类型不支持自动复核）"
          : "（反证未通过原文回溯）";
      const dispute = diff.disputed
        ? `<div class="dispute" style="flex-basis:100%">
            <strong>LLM 异议${disputeHeading}：</strong>
            ${escapeHtml(diff.dispute_reason || "未提供理由")}
            ${diff.dispute_quote ? `<span class="muted">引用：${escapeHtml(diff.dispute_quote)}</span>` : ""}
            ${diff.original_severity && diff.original_severity !== diff.severity ? `<span class="muted">严重度 ${escapeHtml(diff.original_severity)} → ${escapeHtml(diff.severity)}</span>` : ""}
          </div>`
        : "";
      return `
      <div class="review-diff">
        <span class="sev ${escapeHtml(diff.severity)}">${escapeHtml(diff.severity).toUpperCase()}</span>
        ${renderFieldRef(diff.field)}
        <span class="tag">${escapeHtml(actionLabels[diff.suggested_action] || diff.suggested_action)}</span>
        ${diff.source ? `<span class="tag source ${escapeHtml(diff.source)}">${escapeHtml(sourceLabel)}</span>` : ""}
        <span>${escapeHtml(diff.reason)}</span>
        ${dispute}
      </div>`;
    }).join("");
    const evidence = item.guideline_evidence || {};
    const evidenceCitations = evidence.citations || [];
    const evidenceHtml = evidenceCitations.length
      ? `<details class="trace-details" open>
          <summary>指南参考（${evidenceCitations.length} 条${evidence.low_confidence ? " · 低置信" : ""}）</summary>
          ${evidence.query ? `<div class="muted">检索：${escapeHtml(evidence.query)}</div>` : ""}
          ${renderCitationList(evidenceCitations)}
        </details>`
      : "";
    const actions = item.status === "pending"
      ? `<div class="toolbar" style="margin:8px 0 0">
          <button class="btn ghost small" data-edit-review-id="${escapeHtml(item.item_id)}" type="button">编辑复核内容</button>
          <button class="btn primary small" data-review-id="${escapeHtml(item.item_id)}" data-decision="approved" type="button">批准并写入记忆</button>
          <button class="btn ghost small" data-review-id="${escapeHtml(item.item_id)}" data-decision="rejected" type="button">驳回</button>
        </div>`
      : "";
    const editor = item.status === "pending"
      ? `<div class="review-editor" id="review-editor-${escapeHtml(item.item_id)}" hidden></div>`
      : "";
    const auditHtml = auditHistoryHtml(item);
    const updatedMeta = item.updated_by
      ? ` · 最近修改 ${escapeHtml(item.updated_by)} @ ${escapeHtml(item.updated_at || "")}`
      : "";
    return `<article class="review-item">
      <div class="result-head">
        <div>
          <span class="verdict ${item.status === "approved" ? "pass" : item.status === "rejected" ? "fail" : "review"}">${statusLabel}</span>
          <h3>${renderFieldText(item.reason, [
            ...(item.high_risk_fields || []),
            ...(item.diffs || []).map((diff) => diff.field),
          ])}</h3>
          <div class="muted">${escapeHtml(item.created_at)} · scope=${escapeHtml(item.patient_scope || "无")} · case=${escapeHtml(item.case_id || "无")} · #${escapeHtml(item.item_id)}${updatedMeta}</div>
        </div>
      </div>
      ${highRisk ? `<div class="mode-strip">${highRisk}</div>` : ""}
      ${diffs ? `<div class="review-diffs">${diffs}</div>` : ""}
      ${evidenceHtml}
      ${item.patient_scope ? `<div class="toolbar" style="margin:8px 0 0">
        <button class="btn ghost small" data-conflict-scope="${escapeHtml(item.patient_scope)}" type="button">查看该患者记忆冲突</button>
      </div>` : ""}
      <details class="trace-details">
        <summary>查看病历草稿</summary>
        <div class="md-body">${renderMarkdown(item.record_markdown || "")}</div>
      </details>
      ${auditHtml}
      ${editor}
      ${actions}
    </article>`;
  }).join("");
  container.querySelectorAll("[data-review-id]").forEach((button) => {
    button.addEventListener("click", () => {
      resolveReviewItem(button.dataset.reviewId, button.dataset.decision, button);
    });
  });
  container.querySelectorAll("[data-conflict-scope]").forEach((button) => {
    button.addEventListener("click", () => {
      $("#conflictPatientIdInput").value = button.dataset.conflictScope;
      switchTab("conflicts");
    });
  });
  container.querySelectorAll("[data-edit-review-id]").forEach((button) => {
    button.addEventListener("click", () => {
      const itemId = button.dataset.editReviewId;
      const editor = document.getElementById(`review-editor-${itemId}`);
      const item = state.reviewItems.find((entry) => entry.item_id === itemId);
      if (!editor || !item) return;
      if (!editor.hidden) {
        editor.hidden = true;
        button.textContent = "编辑复核内容";
        return;
      }
      editor.innerHTML = renderReviewEditor(item);
      editor.hidden = false;
      button.textContent = "收起编辑器";
      const saveButton = editor.querySelector("[data-save-review]");
      if (saveButton) {
        saveButton.addEventListener("click", async () => {
          saveButton.disabled = true;
          saveButton.textContent = "保存中…";
          const saved = await saveReviewEdits(itemId, editor);
          if (!saved) {
            saveButton.disabled = false;
            saveButton.textContent = "保存修改";
          }
        });
      }
    });
  });
}

async function loadReviewQueue() {
  try {
    const data = await fetchJSON("/api/review/queue?limit=50");
    renderReviewQueue(data.items || []);
  } catch (error) {
    const container = $("#reviewQueue");
    if (container) renderError(container, error.message);
    showToast(error.message);
  }
}

async function resolveReviewItem(itemId, decision, button) {
  if (!itemId) return;
  button.disabled = true;
  button.textContent = "处理中…";
  try {
    const data = await fetchJSON(`/api/review/${encodeURIComponent(itemId)}/resolve`, {
      method: "POST",
      body: JSON.stringify({ decision }),
    });
    const conflicts = data.memory_write?.conflicts || [];
    if (data.resume_error) {
      showToast(data.resume_error);
    } else if (conflicts.length) {
      showToast(`已处理；检测到 ${conflicts.length} 条记忆冲突，请查看“记忆冲突”`);
    } else {
      showToast(decision === "approved" ? "已批准并写入患者记忆" : "已驳回");
    }
    await loadReviewQueue();
    const currentId = state.sessionDetail?.session?.session_id;
    if (data.session?.session_id && currentId === data.session.session_id) {
      await selectSession(data.session.session_id);
    }
    await loadSessions();
  } catch (error) {
    showToast(error.message);
    button.disabled = false;
    button.textContent = decision === "approved" ? "批准并写入记忆" : "驳回";
  }
}

function renderMemoryConflicts(conflicts) {
  const container = $("#conflictList");
  const count = $("#conflictCount");
  if (count) count.textContent = String((conflicts || []).length);
  if (!conflicts || !conflicts.length) {
    container.innerHTML = `<div class="empty-state">
      <div class="empty-icon">✅</div>
      <h2>没有待裁决冲突</h2>
      <p>该患者的既往记忆与本次记录没有发现需要人工确认的矛盾。</p>
    </div>`;
    return;
  }

  container.innerHTML = conflicts.map((item) => {
    const category = conflictCategoryLabels[item.category] || item.category;
    const existing = item.existing_value || {};
    const incoming = item.incoming_value || {};
    const actionLabels = {
      deny_allergies: "本次记录否认过敏",
      deny_diagnosis: "本次记录否认该诊断",
      stop_medication: "本次记录提示停药",
    };
    const action = actionLabels[incoming.action] || "本次记录与既往记忆不一致";
    const quote = incoming.source_quote
      ? String(incoming.source_quote).slice(0, 80)
      : "";
    return `<article class="review-item">
      <div class="result-head">
        <div>
          <span class="verdict review">待裁决</span>
          <h3>${escapeHtml(category)}冲突</h3>
          <div class="muted">${escapeHtml(item.created_at || "")} · case=${escapeHtml(item.source_case_id || "无")} · #${escapeHtml(item.conflict_id)}</div>
        </div>
      </div>
      <p>${escapeHtml(item.summary || action)}</p>
      <div class="mode-strip">
        <span class="tag warn">${escapeHtml(action)}</span>
        ${existing.display_value ? `<span class="tag">既往：${escapeHtml(existing.display_value)}</span>` : ""}
        ${quote ? `<span class="tag">原文：${escapeHtml(quote)}</span>` : ""}
      </div>
      <details class="trace-details">
        <summary>查看冲突详情</summary>
        <pre>${escapeHtml(JSON.stringify({ existing_value: existing, incoming_value: incoming }, null, 2))}</pre>
      </details>
      <div class="toolbar" style="margin:8px 0 0">
        <button class="btn primary small" data-conflict-id="${escapeHtml(item.conflict_id)}" data-decision="approved" type="button">批准并更新记忆</button>
        <button class="btn ghost small" data-conflict-id="${escapeHtml(item.conflict_id)}" data-decision="rejected" type="button">驳回</button>
      </div>
    </article>`;
  }).join("");

  container.querySelectorAll("[data-conflict-id]").forEach((button) => {
    button.addEventListener("click", () => {
      resolveMemoryConflict(button.dataset.conflictId, button.dataset.decision, button);
    });
  });
}

async function loadMemoryConflicts(patientId = null) {
  const input = $("#conflictPatientIdInput");
  if (patientId) input.value = patientId;
  const scope = (input.value || "").trim();
  const container = $("#conflictList");
  if (!scope) {
    if ($("#conflictCount")) $("#conflictCount").textContent = "0";
    container.innerHTML = `<div class="empty-state">
      <div class="empty-icon">⚖️</div>
      <h2>请先输入患者 ID</h2>
      <p>记忆冲突按患者 scope 查询。</p>
    </div>`;
    return;
  }
  setLoading(container, "正在加载记忆冲突…");
  try {
    const data = await fetchJSON(
      `/api/memory/conflicts?patient_id=${encodeURIComponent(scope)}`
    );
    renderMemoryConflicts(data.conflicts || []);
  } catch (error) {
    renderError(container, error.message);
    showToast(error.message);
  }
}

async function resolveMemoryConflict(conflictId, decision, button) {
  if (!conflictId) return;
  button.disabled = true;
  button.textContent = "处理中…";
  try {
    await fetchJSON(
      `/api/memory/conflicts/${encodeURIComponent(conflictId)}/resolve`,
      {
        method: "POST",
        body: JSON.stringify({ decision, actor: "doctor" }),
      }
    );
    showToast(
      decision === "approved"
        ? "已批准并更新患者记忆"
        : "已驳回，原记忆保持不变"
    );
    await loadMemoryConflicts();
  } catch (error) {
    showToast(error.message);
    button.disabled = false;
    button.textContent = decision === "approved" ? "批准并更新记忆" : "驳回";
  }
}

const sessionStatusLabels = {
  active: "进行中",
  waiting_review: "待复核",
  completed: "已完成",
  rejected: "已驳回",
  expired: "已过期",
};
const sessionKindLabels = { emr: "病历", qa: "指南问答" };
const sessionRoleLabels = { doctor: "医生", assistant: "助手", system: "系统" };

function renderSessions(items) {
  state.sessions = items || [];
  const container = $("#sessionList");
  const count = $("#sessionCount");
  if (count) {
    count.textContent = String(
      (items || []).filter((item) => ["active", "waiting_review"].includes(item.status)).length
    );
  }
  if (!items || !items.length) {
    container.innerHTML = `<div class="empty-state">
      <div class="empty-icon">🗂️</div>
      <h2>还没有会话</h2>
      <p>生成病历或在左侧新建会话后会出现在这里。</p>
    </div>`;
    return;
  }
  const currentId = state.sessionDetail?.session?.session_id || state.activeSessionId;
  container.innerHTML = items.map((item) => {
    const status = sessionStatusLabels[item.status] || item.status;
    const kind = sessionKindLabels[item.kind] || item.kind;
    const tone = item.status === "completed"
      ? "pass"
      : item.status === "rejected" || item.status === "expired"
        ? "fail"
        : "review";
    return `<article class="session-item ${item.session_id === currentId ? "selected" : ""}" data-session-id="${escapeHtml(item.session_id)}">
      <div>
        <span class="verdict ${tone}">${escapeHtml(status)}</span>
        <span class="tag">${escapeHtml(kind)}</span>
        <strong>${escapeHtml(item.title || `会话 ${item.session_id.slice(0, 8)}`)}</strong>
      </div>
      <div class="muted">${escapeHtml(item.created_at)} · scope=${escapeHtml(item.patient_id || "无")} · #${escapeHtml(item.session_id.slice(0, 8))}${item.review_item_id ? ` · 复核 #${escapeHtml(item.review_item_id)}` : ""}</div>
    </article>`;
  }).join("");
  container.querySelectorAll("[data-session-id]").forEach((node) => {
    node.addEventListener("click", () => selectSession(node.dataset.sessionId));
  });
}

function renderSessionMessage(message) {
  const content = message.content || {};
  const type = content.type || "";
  let body = "";
  if (type === "qa_answer") {
    body = `<div class="md-body">${renderMarkdown(content.answer || "")}</div>${content.insufficient_evidence ? `<div class="muted">证据不足</div>` : ""}`;
  } else if (type === "emr_result" || type === "emr_reextract") {
    const record = content.record_markdown || "";
    body = `<div class="muted">branch=${escapeHtml(content.branch || "")} · finalized=${content.finalized ? "true" : "false"}</div>`;
    if (record) {
      body += `<details class="trace-details"><summary>查看病历</summary><div class="md-body">${renderMarkdown(record)}</div></details>`;
    }
  } else if (typeof content.text === "string") {
    const text = content.text.slice(0, 500);
    body = `<div>${escapeHtml(text)}${content.text.length > 500 ? "…" : ""}</div>`;
  } else if (typeof content.dialogue === "string") {
    const text = content.dialogue.slice(0, 300);
    body = `<div class="muted">${escapeHtml(text)}${content.dialogue.length > 300 ? "…" : ""}</div>`;
  } else {
    body = `<div class="muted">${escapeHtml(JSON.stringify(content).slice(0, 300))}</div>`;
  }
  return `<div class="session-message">
    <div class="session-message-head">
      <span class="tag">${escapeHtml(sessionRoleLabels[message.role] || message.role)}</span>
      ${type ? `<span class="tag">${escapeHtml(type)}</span>` : ""}
      <span class="muted">${escapeHtml(message.created_at || "")}</span>
    </div>
    ${body}
  </div>`;
}

function renderSessionDetail(data) {
  const container = $("#sessionDetail");
  const session = data.session || {};
  const messages = data.messages || [];
  const status = sessionStatusLabels[session.status] || session.status;
  const kind = sessionKindLabels[session.kind] || session.kind;
  const summary = data.state_summary || {};
  const summaryText = escapeHtml(JSON.stringify(summary, null, 2).slice(0, 3000));
  const reviewBtn = session.status === "waiting_review" && session.review_item_id
    ? `<div class="toolbar" style="margin:8px 0 0">
        <button class="btn primary small" data-open-review="1" type="button">去复核队列处理</button>
      </div>`
    : "";
  const messagesHtml = messages.length
    ? messages.map(renderSessionMessage).join("")
    : `<div class="muted">该会话还没有消息。</div>`;
  container.innerHTML = `
    <div class="result-head">
      <div>
        <span class="verdict ${session.status === "completed" ? "pass" : session.status === "rejected" || session.status === "expired" ? "fail" : "review"}">${escapeHtml(status)}</span>
        <span class="tag">${escapeHtml(kind)}</span>
        <h2>${escapeHtml(session.title || `会话 ${String(session.session_id || "").slice(0, 8)}`)}</h2>
        <div class="muted">#${escapeHtml(session.session_id || "")} · scope=${escapeHtml(session.patient_id || "无")} · 创建于 ${escapeHtml(session.created_at || "")}</div>
      </div>
    </div>
    ${reviewBtn}
    <div class="session-messages">${messagesHtml}</div>
    <details class="trace-details">
      <summary>流程状态摘要</summary>
      <pre class="session-summary">${summaryText}</pre>
    </details>`;
  container.querySelectorAll("[data-open-review]").forEach((button) => {
    button.addEventListener("click", () => switchTab("review"));
  });
}

async function loadSessions() {
  const container = $("#sessionList");
  try {
    const data = await fetchJSON("/api/sessions?limit=50");
    renderSessions(data.items || []);
  } catch (error) {
    renderError(container, error.message);
  }
}

async function selectSession(sessionId) {
  if (!sessionId) return;
  const container = $("#sessionDetail");
  setLoading(container, "正在加载会话…");
  try {
    const data = await fetchJSON(`/api/sessions/${encodeURIComponent(sessionId)}`);
    state.sessionDetail = data;
    const session = data.session || {};
    if (session.kind === "emr" && session.status === "active") {
      state.activeSessionId = sessionId;
      if (session.patient_id) $("#patientIdInput").value = session.patient_id;
      const messages = data.messages || [];
      const fragments = messages
        .filter((message) => message.content?.type === "dialogue_fragment")
        .map((message) => message.content.text)
        .filter(Boolean);
      const lastDialogue = [...messages].reverse().find((message) => message.content?.type === "dialogue");
      if (fragments.length) $("#dialogueInput").value = fragments.join("\n");
      else if (lastDialogue?.content?.dialogue) $("#dialogueInput").value = lastDialogue.content.dialogue;
      updateCharCount();
      showToast("已切换到进行中的会话，可继续编辑对话并生成");
    } else if (state.activeSessionId === sessionId) {
      state.activeSessionId = null;
    }
    history.replaceState(null, "", `?session_id=${encodeURIComponent(sessionId)}`);
    renderSessionDetail(data);
    renderSessions(state.sessions);
  } catch (error) {
    renderError(container, error.message);
    showToast(error.message);
  }
}

function startNewSession() {
  state.activeSessionId = null;
  history.replaceState(null, "", window.location.pathname);
  showToast("已取消当前会话，下次生成将创建新会话");
  renderSessions(state.sessions);
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((item) => {
    item.classList.toggle("active", item.dataset.tab === name);
  });
  document.querySelectorAll(".panel").forEach((item) => {
    item.classList.toggle("active", item.id === `panel-${name}`);
  });
  if (name === "review") loadReviewQueue();
  if (name === "conflicts" && $("#conflictPatientIdInput").value.trim()) {
    loadMemoryConflicts();
  }
  if (name === "sessions") loadSessions();
}

function initTabs() {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
  });
}

function init() {
  const keyInput = $("#apiKeyInput");
  keyInput.value = apiKey();
  keyInput.addEventListener("change", () => {
    const value = keyInput.value.trim();
    if (value) localStorage.setItem(API_KEY_STORAGE, value);
    else localStorage.removeItem(API_KEY_STORAGE);
    showToast(value ? "API Key 已保存，仅存于本浏览器" : "API Key 已清除");
  });
  initTabs();
  $("#dialogueInput").addEventListener("input", updateCharCount);
  $("#loadSampleBtn").addEventListener("click", loadSampleDialogue);
  $("#generateBtn").addEventListener("click", generateEMR);
  $("#askBtn").addEventListener("click", askGuidelines);
  $("#refreshQueueBtn").addEventListener("click", loadReviewQueue);
  $("#refreshConflictsBtn").addEventListener("click", () => loadMemoryConflicts());
  $("#loadConflictsBtn").addEventListener("click", () => loadMemoryConflicts());
  const refreshSessions = $("#refreshSessionsBtn");
  if (refreshSessions) refreshSessions.addEventListener("click", () => loadSessions());
  const newSession = $("#newSessionBtn");
  if (newSession) newSession.addEventListener("click", startNewSession);
  $("#conflictPatientIdInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter") loadMemoryConflicts();
  });
  $("#queryInput").addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      askGuidelines();
    }
  });
  loadHealth();
  loadSampleQuestions();
  loadReviewQueue();
  loadSessions();
  const initialSessionId = new URLSearchParams(window.location.search).get("session_id");
  if (initialSessionId) selectSession(initialSessionId);
}

document.addEventListener("DOMContentLoaded", init);
