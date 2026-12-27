/**
 * Tiara Chrome Extension — Side Panel Controller (v1.1.0)
 * 1-to-1 with Project Tiara's Flutter app:
 * - 1-click Webpage Note / Task / Signal Sniper Watch
 * - Contextual Site Copilots (WhatsApp Web, Gmail, YouTube, LinkedIn, X)
 * - Interactive `/plan` & `/followup` cards
 * - Built-in `Life` tab (Tasks & Vault Notes) + `Inbox` Approvals
 * - Whisper Voice Mic input (`/v1/chat/voice`)
 */

const DEFAULT_SERVER = "https://t.autaenergy.com";
const MINI_CROWN_SVG = `
  <svg class="tiara-crown" viewBox="0 0 145 100" width="18" height="12" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
    <path d="M11.6 78 Q27.55 62 37.7 42 Q47.85 62 56.55 60 Q65.25 56 72.5 24 Q79.75 56 88.45 60 Q97.15 62 107.3 42 Q117.45 62 133.4 78" stroke="currentColor" stroke-width="8.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M20.3 86 Q72.5 72 124.7 86" stroke="currentColor" stroke-width="6.2" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M72.5 3 L77.7 11 L72.5 19 L67.3 11 Z" fill="currentColor"/>
  </svg>
`;
const SEND_ICON_SVG = `
  <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
    <line x1="12" y1="19" x2="12" y2="5"></line>
    <polyline points="5 12 12 5 19 12"></polyline>
  </svg>
`;
const STOP_ICON_SVG = `
  <svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor">
    <rect x="6" y="6" width="12" height="12" rx="2"></rect>
  </svg>
`;

const SLASH_COMMANDS = [
  { cmd: "/briefing", desc: "Daily Chief of Staff briefing" },
  { cmd: "/plan ", desc: "Draft an executable multi-step plan" },
  { cmd: "/followup ", desc: "Clarify requirements before planning" },
  { cmd: "/notes ", desc: "Save or search your Vault notes" },
  { cmd: "/tasks ", desc: "Create, list, or complete tasks" },
  { cmd: "/email ", desc: "Check inbox or draft an email" },
  { cmd: "/calendar ", desc: "Check or schedule Google Calendar" },
  { cmd: "/whatsapp ", desc: "Read-only WhatsApp inbox digest" },
  { cmd: "/sniper ", desc: "Watch a URL for changes 24/7" },
  { cmd: "/search ", desc: "Live web search & synthesis" },
  { cmd: "/dump ", desc: "Explode a brain dump into tasks & notes" },
];

const SITE_COPILOTS = {
  whatsapp: {
    label: "WhatsApp Web Copilot",
    actions: [
      { id: "wa_draft", label: "Draft Reply (My Voice)", primary: true, mode: "draft_reply", prompt: "Read the recent messages in this WhatsApp chat and draft a concise, natural reply in my voice (Tobi). Return only the reply text ready to copy." },
      { id: "wa_sum", label: "Summarize", prompt: "Summarize this active WhatsApp conversation and highlight anything I need to respond to." },
      { id: "wa_tasks", label: "Extract Tasks", prompt: "/tasks Extract any action items or commitments from this WhatsApp conversation" },
    ],
  },
  gmail: {
    label: "Gmail Copilot",
    actions: [
      { id: "gm_draft", label: "Draft Reply (My Voice)", primary: true, mode: "draft_reply", prompt: "Read this Gmail thread and draft a clear, natural reply in my voice (Tobi). Return only the reply body ready to copy." },
      { id: "gm_sum", label: "Summarize Thread", prompt: "Summarize this email thread in 4 sharp bullets including any asks or deadlines." },
      { id: "gm_deadlines", label: "Extract Deadlines", prompt: "/tasks Extract any deadlines or follow-up tasks from this email thread" },
    ],
  },
  youtube: {
    label: "YouTube Study Copilot",
    actions: [
      { id: "yt_sum", label: "5-Bullet Summary", primary: true, prompt: "Summarize this YouTube video in 5 sharp, structured bullet points highlighting key technical concepts." },
      { id: "yt_notes", label: "Save Lecture Notes", prompt: "/notes Create structured Markdown study notes with key takeaways from this YouTube video" },
      { id: "yt_actions", label: "Action Items", prompt: "What practical takeaways or action items should I apply from this video?" },
    ],
  },
  linkedin: {
    label: "LinkedIn Copilot",
    actions: [
      { id: "li_comment", label: "Draft Comment (My Voice)", primary: true, mode: "draft_reply", prompt: "Draft a thoughtful, authentic LinkedIn comment in my voice (Tobi) on this post. Keep it sharp, zero AI fluff." },
      { id: "li_save", label: "Save Idea to Vault", prompt: "/notes Save the key insight and angle from this LinkedIn post for future content" },
      { id: "li_takeaways", label: "Key Takeaways", prompt: "Give me the 3 sharpest takeaways from this LinkedIn post." },
    ],
  },
  x: {
    label: "X / Twitter Copilot",
    actions: [
      { id: "x_reply", label: "Draft Reply (My Voice)", primary: true, mode: "draft_reply", prompt: "Draft a sharp, punchy X reply in my voice (Tobi) to this post. Return only the reply text." },
      { id: "x_save", label: "Save to Vault", prompt: "/notes Save the key points and link from this X post to my Vault" },
    ],
  },
};

const state = {
  serverUrl: DEFAULT_SERVER,
  accessToken: null,
  refreshToken: null,
  demoMode: false,
  demoSessionId: null,
  theme: "dark",
  contextEnabled: true,
  activeContext: null,
  history: [],
  abortCtrl: null,
  streaming: false,
  recording: false,
  mediaRecorder: null,
  audioChunks: [],
  currentReaderNote: null,
  quotes: [], // [{ id, text, sourceLabel, url, title }]
  activeFollowupSessionId: null,
};

// --- DOM refs ---
const authView = document.getElementById("auth-view");
const mainView = document.getElementById("main-view");
const loginForm = document.getElementById("login-form");
const serverUrlInput = document.getElementById("server-url");
const usernameInput = document.getElementById("username");
const passwordInput = document.getElementById("password");
const authError = document.getElementById("auth-error");
const loginBtn = document.getElementById("login-btn");

const themeToggleBtn = document.getElementById("theme-toggle-btn");
const iconSun = document.getElementById("icon-sun");
const iconMoon = document.getElementById("icon-moon");

const contextToggle = document.getElementById("context-toggle");
const contextLabel = document.getElementById("context-label");
const refreshContextBtn = document.getElementById("refresh-context-btn");
const pageActionsBar = document.getElementById("page-actions-bar");
const openNoteCaptureBtn = document.getElementById("open-note-capture-btn");
const openTaskCaptureBtn = document.getElementById("open-task-capture-btn");
const watchPageBtn = document.getElementById("watch-page-btn");

const captureDrawer = document.getElementById("capture-drawer");
const captureTitle = document.getElementById("capture-title");
const captureCloseBtn = document.getElementById("capture-close-btn");
const captureFeedback = document.getElementById("capture-feedback");
const noteCaptureForm = document.getElementById("note-capture-form");
const noteTitleInput = document.getElementById("note-title-input");
const noteBodyInput = document.getElementById("note-body-input");
const noteTagsInput = document.getElementById("note-tags-input");
const aiSummarizeNoteBtn = document.getElementById("ai-summarize-note-btn");

const taskCaptureForm = document.getElementById("task-capture-form");
const taskTitleInput = document.getElementById("task-title-input");
const taskDueInput = document.getElementById("task-due-input");
const taskPriorityInput = document.getElementById("task-priority-input");
const taskNotesInput = document.getElementById("task-notes-input");

const siteCopilotBar = document.getElementById("site-copilot-bar");
const siteCopilotTitle = document.getElementById("site-copilot-title");
const siteCopilotActions = document.getElementById("site-copilot-actions");

const messagesEl = document.getElementById("messages");
const promptInput = document.getElementById("prompt-input");
const sendBtn = document.getElementById("send-btn");
const micBtn = document.getElementById("mic-btn");
const chatError = document.getElementById("chat-error");
const quoteTray = document.getElementById("quote-tray");
const inlineQuoteBtn = document.getElementById("inline-quote-btn");
const slashMenu = document.getElementById("slash-menu");
const clearChatBtn = document.getElementById("clear-chat-btn");
const logoutBtn = document.getElementById("logout-btn");

const inboxBadge = document.getElementById("inbox-badge");
const inboxList = document.getElementById("inbox-list");
const refreshInboxBtn = document.getElementById("refresh-inbox-btn");

const lifeTasksView = document.getElementById("life-tasks-view");
const lifeNotesView = document.getElementById("life-notes-view");
const lifeQuickTaskForm = document.getElementById("life-quick-task-form");
const lifeQuickTaskInput = document.getElementById("life-quick-task-input");
const lifeTasksList = document.getElementById("life-tasks-list");
const lifeNotesSearch = document.getElementById("life-notes-search");
const lifeNotesRefresh = document.getElementById("life-notes-refresh");
const lifeNotesList = document.getElementById("life-notes-list");
const lifeNoteReader = document.getElementById("life-note-reader");
const noteReaderBack = document.getElementById("note-reader-back");
const noteReaderCopy = document.getElementById("note-reader-copy");
const noteReaderTitle = document.getElementById("note-reader-title");
const noteReaderTags = document.getElementById("note-reader-tags");
const noteReaderBody = document.getElementById("note-reader-body");

// --- Theme ---
function applyTheme(theme) {
  state.theme = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", state.theme);
  iconSun.classList.toggle("hidden", state.theme === "light");
  iconMoon.classList.toggle("hidden", state.theme === "dark");
}

// --- Helpers ---
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(md) {
  const escaped = escapeHtml(md || "");
  let html = escaped.replace(/```([\s\S]*?)```/g, (_, code) => `<pre><code>${code.trim()}</code></pre>`);
  html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  html = html.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );
  html = html.replace(
    /(^|[\s(>])(https?:\/\/[^\s<)]+)/g,
    '$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>'
  );
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  const lines = html.split("\n");
  const out = [];
  let inList = false;
  for (const line of lines) {
    if (/^\s*[-*]\s+/.test(line)) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${line.replace(/^\s*[-*]\s+/, "")}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      if (/^###\s+/.test(line)) {
        out.push(`<p><strong>${line.replace(/^###\s+/, "")}</strong></p>`);
      } else if (/^##\s+/.test(line)) {
        out.push(`<p><strong>${line.replace(/^##\s+/, "")}</strong></p>`);
      } else if (line.trim()) {
        out.push(`<p>${line}</p>`);
      }
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function showChatError(msg) {
  if (!msg) {
    chatError.classList.add("hidden");
    chatError.textContent = "";
    return;
  }
  chatError.textContent = msg;
  chatError.classList.remove("hidden");
}

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function removeEmptyState() {
  const empty = messagesEl.querySelector(".empty-state");
  if (empty) empty.remove();
}

function switchTab(target) {
  document.querySelectorAll(".dock-btn").forEach((b) => b.classList.toggle("active", b.getAttribute("data-tab") === target));
  document.getElementById("chat-tab").classList.toggle("hidden", target !== "chat");
  document.getElementById("inbox-tab").classList.toggle("hidden", target !== "inbox");
  document.getElementById("life-tab").classList.toggle("hidden", target !== "life");
  if (target === "inbox") loadInbox();
  if (target === "life") {
    loadLifeTasks();
    loadLifeNotes();
  }
}

// --- Auth & API ---
async function saveAuth() {
  await chrome.storage.local.set({
    tiara_server_url: state.serverUrl,
    tiara_access_token: state.accessToken,
    tiara_refresh_token: state.refreshToken,
  });
}

async function loadPrefs() {
  const data = await chrome.storage.local.get([
    "tiara_server_url",
    "tiara_access_token",
    "tiara_refresh_token",
    "tiara_theme",
    "tiara_demo_sid",
  ]);
  // Check for bundled demo_config.json (present when downloaded from demo.tiara-ai.xyz)
  try {
    const cfgResp = await fetch(chrome.runtime.getURL("demo_config.json"));
    if (cfgResp.ok) {
      const cfg = await cfgResp.json();
      if (cfg && cfg.demoMode) {
        state.demoMode = true;
        state.serverUrl = (cfg.serverUrl || "https://demo.tiara-ai.xyz").replace(/\/+$/, "");
        state.demoSessionId = cfg.sessionId || data.tiara_demo_sid || crypto.randomUUID();
        state.accessToken = "demo-sandbox";
        await chrome.storage.local.set({ tiara_demo_sid: state.demoSessionId });
        applyTheme(data.tiara_theme || "dark");
        return;
      }
    }
  } catch {
    // Normal private mode (no demo_config.json)
  }
  state.serverUrl = (data.tiara_server_url || DEFAULT_SERVER).replace(/\/+$/, "");
  state.accessToken = data.tiara_access_token || null;
  state.refreshToken = data.tiara_refresh_token || null;
  serverUrlInput.value = state.serverUrl;
  applyTheme(data.tiara_theme || "dark");
}

async function refreshAccessToken() {
  if (!state.refreshToken) return false;
  try {
    const r = await fetch(`${state.serverUrl}/v1/auth/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: state.refreshToken }),
    });
    if (!r.ok) return false;
    const data = await r.json();
    state.accessToken = data.access_token;
    if (data.refresh_token) state.refreshToken = data.refresh_token;
    await saveAuth();
    return true;
  } catch {
    return false;
  }
}

async function apiFetch(path, options = {}, retried = false) {
  if (state.demoMode) {
    const sid = state.demoSessionId || "ext-sandbox";
    const method = (options.method || "GET").toUpperCase();
    const mkJson = (obj) =>
      new Response(JSON.stringify(obj), { status: 200, headers: { "Content-Type": "application/json" } });

    if (path === "/v1/chat/stream") {
      const parsed = JSON.parse(options.body || "{}");
      parsed.session_id = sid;
      return fetch(`${state.serverUrl}/v1/demo/chat/stream`, {
        ...options,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed),
      });
    }
    if (method === "GET" && (path.startsWith("/v1/approvals") || path.startsWith("/v1/tasks") || path.startsWith("/v1/notes"))) {
      const r = await fetch(`${state.serverUrl}/v1/demo/state?session_id=${encodeURIComponent(sid)}`);
      const st = await r.json();
      if (path.startsWith("/v1/approvals")) {
        return mkJson((st.approvals || []).filter((a) => a.status === "pending"));
      }
      if (path.startsWith("/v1/tasks")) return mkJson(st.tasks || []);
      if (path.startsWith("/v1/notes")) return mkJson(st.notes || []);
    }
    if (method === "POST" && (path === "/v1/tasks" || path === "/v1/notes")) {
      const parsed = JSON.parse(options.body || "{}");
      parsed.session_id = sid;
      const target = path === "/v1/tasks" ? "/v1/demo/tasks" : "/v1/demo/notes";
      return fetch(`${state.serverUrl}${target}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed),
      });
    }
    if (method === "POST" && path.startsWith("/v1/approvals/")) {
      const code = path.split("/")[3];
      const parsed = JSON.parse(options.body || "{}");
      parsed.session_id = sid;
      return fetch(`${state.serverUrl}/v1/demo/approvals/${encodeURIComponent(code)}/resolve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed),
      });
    }
    return mkJson({});
  }

  const headers = { ...(options.headers || {}) };
  if (state.accessToken) headers.Authorization = `Bearer ${state.accessToken}`;
  const resp = await fetch(`${state.serverUrl}${path}`, { ...options, headers });
  if (resp.status === 401 && !retried) {
    const ok = await refreshAccessToken();
    if (ok) return apiFetch(path, options, true);
    await logout();
    throw new Error("Session expired — please sign in again.");
  }
  return resp;
}

async function logout() {
  state.accessToken = null;
  state.refreshToken = null;
  await chrome.storage.local.remove(["tiara_access_token", "tiara_refresh_token"]);
  mainView.classList.add("hidden");
  authView.classList.remove("hidden");
}

// --- Active Tab Context & Site Copilot Bar ---
function renderSiteCopilot(siteKind) {
  const spec = SITE_COPILOTS[siteKind];
  if (!spec) {
    siteCopilotBar.classList.add("hidden");
    return;
  }
  siteCopilotTitle.textContent = spec.label;
  siteCopilotActions.innerHTML = "";
  for (const act of spec.actions) {
    const btn = document.createElement("button");
    btn.className = `chip-btn${act.primary ? " primary" : ""}`;
    btn.textContent = act.label;
    btn.addEventListener("click", async () => {
      switchTab("chat");
      await refreshActiveContext();
      const ctx = state.activeContext;
      // On LinkedIn/X feeds, show the user which exact post was captured (or ask them to highlight if none visible)
      if ((siteKind === "linkedin" || siteKind === "x") && (!ctx || (!ctx.selected_text && !ctx.page_excerpt))) {
        showChatError("Highlight & click Quote on the specific post you want Tiara to read.");
        return;
      }
      const preview = (ctx?.selected_text || ctx?.page_excerpt || "").trim();
      const forcedQuotes =
        (siteKind === "linkedin" || siteKind === "x") && preview
          ? [{ text: preview.slice(0, 260), sourceLabel: ctx?.title || siteKind }]
          : [];
      await sendPrompt(act.prompt, {
        mode: act.mode || null,
        forcePageContext: true,
        displayQuotes: forcedQuotes,
      });
    });
    siteCopilotActions.appendChild(btn);
  }
  siteCopilotBar.classList.remove("hidden");
}

async function refreshActiveContext() {
  try {
    const resp = await chrome.runtime.sendMessage({
      type: "TIARA_GET_ACTIVE_CONTEXT",
      includeWhatsapp: true,
    });
    const ctx = resp?.context || null;
    state.activeContext = ctx;
    if (ctx && ctx.url) {
      let host = "";
      try {
        host = new URL(ctx.url).hostname.replace(/^www\./, "");
      } catch {
        host = ctx.url;
      }
      const label =
        ctx.site_kind === "whatsapp"
          ? `WhatsApp Web · ${ctx.chat_name || "Select a chat"}`
          : `${host}${ctx.title ? ` · ${ctx.title.slice(0, 32)}` : ""}`;
      contextLabel.textContent = state.contextEnabled ? `Reading: ${label}` : `Context paused (${host})`;
      pageActionsBar.classList.remove("hidden");
      renderSiteCopilot(ctx.site_kind);
    } else if (resp?.tab?.url) {
      contextLabel.textContent = state.contextEnabled
        ? "Chrome internal page (open any website)"
        : "Page context paused";
      pageActionsBar.classList.add("hidden");
      siteCopilotBar.classList.add("hidden");
    } else {
      contextLabel.textContent = state.contextEnabled ? "Open any webpage to attach context" : "Page context paused";
      pageActionsBar.classList.add("hidden");
      siteCopilotBar.classList.add("hidden");
    }
  } catch {
    contextLabel.textContent = "Tap refresh to attach active tab";
    pageActionsBar.classList.add("hidden");
    siteCopilotBar.classList.add("hidden");
  }
}

// --- 1-Click Quick Capture Drawer (Note & Task) ---
function closeCaptureDrawer() {
  captureDrawer.classList.add("hidden");
  noteCaptureForm.classList.add("hidden");
  taskCaptureForm.classList.add("hidden");
  captureFeedback.classList.add("hidden");
}

async function openCaptureDrawer(kind) {
  await refreshActiveContext();
  const ctx = state.activeContext || {};
  captureFeedback.classList.add("hidden");
  noteCaptureForm.classList.add("hidden");
  taskCaptureForm.classList.add("hidden");

  if (kind === "note") {
    captureTitle.textContent = "Clip Note to Vault";
    noteTitleInput.value = (ctx.title || "Web Note").slice(0, 90);
    const clip = ctx.selected_text || (ctx.page_excerpt || "").slice(0, 600);
    noteBodyInput.value = `${clip}${ctx.url ? `\n\nSource: ${ctx.url}` : ""}`.trim();
    noteTagsInput.value = ctx.site_kind && ctx.site_kind !== "web" ? `${ctx.site_kind}, web` : "web, clip";
    noteCaptureForm.classList.remove("hidden");
    captureDrawer.classList.remove("hidden");
    noteTitleInput.focus();
  } else if (kind === "task") {
    captureTitle.textContent = "Add Task from Page";
    taskTitleInput.value = (ctx.selected_text || ctx.title || "").slice(0, 120);
    taskDueInput.value = "";
    taskPriorityInput.value = "medium";
    taskNotesInput.value = ctx.url ? `Source: ${ctx.url}` : "";
    taskCaptureForm.classList.remove("hidden");
    captureDrawer.classList.remove("hidden");
    taskTitleInput.focus();
  }
}

// --- Interactive Plan & Follow-Up Cards ---
function mountPlanCard(container, plan) {
  if (!plan) return;
  const existing = container.querySelector(".plan-card");
  if (existing) existing.remove();

  const card = document.createElement("div");
  card.className = "plan-card";
  const steps = Array.isArray(plan.steps) ? plan.steps : [];
  const status = String(plan.status || "draft").toUpperCase();

  card.innerHTML = `
    <div class="plan-head">
      <span class="plan-tag">PLAN · ${escapeHtml(plan.short_code || "")}</span>
      <span class="plan-status">${escapeHtml(status)}</span>
    </div>
    <div class="plan-title">${escapeHtml(plan.title || "Execution Plan")}</div>
    <div class="plan-steps">
      ${steps
        .map(
          (s, i) => `
        <div class="plan-step">
          <div class="plan-step-title">${i + 1}. ${escapeHtml(s.title || s.detail || "Step")}</div>
          ${s.detail ? `<div style="color:var(--muted);font-size:11.5px;margin-top:2px;">${escapeHtml(s.detail)}</div>` : ""}
          <div class="plan-step-meta">${escapeHtml(s.diadem || "")}.${escapeHtml(s.tool || "")}${s.status ? ` · ${escapeHtml(s.status)}` : ""}</div>
        </div>`
        )
        .join("")}
    </div>
    ${
      status === "DRAFT"
        ? `<div class="plan-actions">
            <button class="chip-btn primary exec-plan-btn" style="flex:1">Execute Plan</button>
            <button class="chip-btn cancel-plan-btn">Cancel</button>
          </div>`
        : ""
    }
  `;

  const execBtn = card.querySelector(".exec-plan-btn");
  const cancelBtn = card.querySelector(".cancel-plan-btn");
  if (execBtn) {
    execBtn.addEventListener("click", async () => {
      execBtn.disabled = true;
      execBtn.textContent = "Executing…";
      try {
        const r = await apiFetch(`/v1/plans/${plan.id || plan.short_code}/execute`, { method: "POST" });
        const data = await r.json();
        if (data.plan) mountPlanCard(container, data.plan);
        if (data.reply) {
          const replyWrap = createAssistantBubble();
          replyWrap.querySelector(".status-line").classList.add("hidden");
          replyWrap.querySelector(".msg-timer").textContent = "plan";
          replyWrap.querySelector(".msg-body").innerHTML = renderMarkdown(data.reply);
          scrollToBottom();
        }
        loadInbox();
      } catch (err) {
        execBtn.disabled = false;
        execBtn.textContent = "Retry Execute";
        showChatError(err.message || "Plan execution failed.");
      }
    });
  }
  if (cancelBtn) {
    cancelBtn.addEventListener("click", async () => {
      cancelBtn.disabled = true;
      await apiFetch(`/v1/plans/${plan.id || plan.short_code}/cancel`, { method: "POST" });
      mountPlanCard(container, { ...plan, status: "cancelled" });
    });
  }

  container.appendChild(card);
  scrollToBottom();
}

function mountFollowupCard(container, fu) {
  if (!fu) return;
  const existing = container.querySelector(".followup-card");
  if (existing) existing.remove();

  const card = document.createElement("div");
  card.className = "followup-card";
  const opts = Array.isArray(fu.options) ? fu.options : [];
  const ready = Boolean(fu.ready_for_plan);
  const round = fu.round || 1;
  const focusDim = (fu.focus_dimension || "").trim();
  const gapsRem = Number(fu.gaps_remaining || 0);
  const sessionId = (fu.session_id || "").trim();
  state.activeFollowupSessionId = sessionId || null;
  const headText = `FOLLOW-UP · Q${round}${focusDim ? ` · ${focusDim.toUpperCase()}` : ""}`;
  const statusText = ready ? "FINAL DETAIL" : gapsRem > 1 ? `~${gapsRem} LEFT` : "TAP OR TYPE BELOW";

  card.innerHTML = `
    <div class="plan-head">
      <span class="plan-tag">${escapeHtml(headText)}</span>
      <span class="plan-status">${escapeHtml(statusText)}</span>
      <button class="icon-btn fu-dismiss-btn" title="Dismiss follow-up" style="width:22px;height:22px;font-size:13px;">×</button>
    </div>
    <div class="followup-options"></div>
  `;
  const dismissBtn = card.querySelector(".fu-dismiss-btn");
  if (dismissBtn) {
    dismissBtn.addEventListener("click", () => {
      card.remove();
      state.activeFollowupSessionId = null;
      if (sessionId) {
        apiFetch(`/v1/followups/${encodeURIComponent(sessionId)}/dismiss`, { method: "POST" }).catch(() => {});
      }
    });
  }
  const list = card.querySelector(".followup-options");
  for (const opt of opts) {
    const b = document.createElement("button");
    b.className = "followup-opt-btn";
    b.textContent = opt;
    b.addEventListener("click", () =>
      sendPrompt(`/followup Selected: ${opt}`, { followupSessionId: sessionId || undefined })
    );
    list.appendChild(b);
  }
  if (fu.plan_prompt || fu.context_prompt) {
    const planBtn = document.createElement("button");
    planBtn.className = "chip-btn primary";
    planBtn.textContent = ready ? "Skip & Generate Now" : "Enough Context — Build Plan Now";
    planBtn.addEventListener("click", () => {
      if (fu.plan_prompt) {
        sendPrompt(fu.plan_prompt);
      } else {
        sendPrompt(`/plan ${fu.context_prompt}`);
      }
    });
    list.appendChild(planBtn);
  }

  container.appendChild(card);
  scrollToBottom();
}

// --- Quote & Comment Tray (Webpage + Side Panel selections) ---
function renderQuoteTray() {
  if (!state.quotes.length) {
    quoteTray.classList.add("hidden");
    quoteTray.innerHTML = "";
    promptInput.placeholder = "Ask Tiara or type / for Diadems…";
    return;
  }
  quoteTray.innerHTML = "";
  for (const q of state.quotes) {
    const chip = document.createElement("div");
    chip.className = "quote-chip";
    chip.innerHTML = `
      <div class="quote-chip-body">
        <div class="quote-chip-source">❝ ${escapeHtml(q.sourceLabel)}</div>
        <div class="quote-chip-text">${escapeHtml(q.text)}</div>
      </div>
      <button class="quote-chip-remove" title="Remove quote" type="button">×</button>
    `;
    chip.querySelector(".quote-chip-remove").addEventListener("click", () => {
      state.quotes = state.quotes.filter((item) => item.id !== q.id);
      renderQuoteTray();
    });
    quoteTray.appendChild(chip);
  }
  quoteTray.classList.remove("hidden");
  promptInput.placeholder = "Add your comment or question about this quote…";
}

function addQuote({ text, sourceLabel = "Selected quote", url = "", title = "" }) {
  const clean = (text || "").trim();
  if (!clean) return;
  // Avoid exact duplicate quotes in the tray
  if (state.quotes.some((q) => q.text === clean)) {
    promptInput.focus();
    return;
  }
  state.quotes.push({
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    text: clean.slice(0, 1200),
    sourceLabel,
    url,
    title,
  });
  // Keep at most 4 stacked quotes so the composer stays compact
  if (state.quotes.length > 4) state.quotes.shift();
  renderQuoteTray();
  promptInput.focus();
}

// --- Chat Rendering & Streaming ---
function appendUserBubble(text, quotes = []) {
  removeEmptyState();
  const wrap = document.createElement("div");
  wrap.className = "msg user";
  const quoteHtml = (quotes || [])
    .map(
      (q) =>
        `<div class="user-quote-block">❝ ${escapeHtml(q.text.slice(0, 260))}${q.text.length > 260 ? "…" : ""}</div>`
    )
    .join("");
  wrap.innerHTML = `<div class="bubble">${quoteHtml}<div>${escapeHtml(text)}</div></div>`;
  messagesEl.appendChild(wrap);
  scrollToBottom();
}

function createAssistantBubble() {
  removeEmptyState();
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";
  wrap.innerHTML = `
    <div class="bubble">
      <div class="msg-meta">
        <span class="msg-author">${MINI_CROWN_SVG}<span>Tiara</span></span>
        <span class="msg-timer">0.0s</span>
      </div>
      <div class="status-line">Thinking…</div>
      <div class="msg-body"></div>
      <div class="card-slot"></div>
      <div class="msg-actions hidden">
        <button class="chip-btn copy-btn">Copy</button>
      </div>
    </div>
  `;
  messagesEl.appendChild(wrap);
  scrollToBottom();
  return wrap;
}

const PAGE_REF_RE =
  /\b(this\s+(?:page|post|article|thread|video|email|chat|site|tab|link|doc|paper|profile|message)|summarize|tl;?dr|read\s+this|what\s+does\s+this|on\s+(?:my\s+)?screen|above\s+post)\b/i;

async function sendPrompt(
  rawText,
  { mode = null, overrideContext = null, forcePageContext = false, displayQuotes = [], followupSessionId = null } = {}
) {
  const activeQuotes = [...state.quotes];
  const text = (rawText || "").trim() || (activeQuotes.length ? "Explain or comment on the quoted text." : "");
  if (!text || state.streaming) return;

  const effectiveFollowupId = followupSessionId || (!text.startsWith("/") ? state.activeFollowupSessionId : null);
  if (effectiveFollowupId) state.activeFollowupSessionId = null;

  state.quotes = [];
  renderQuoteTray();
  showChatError("");
  appendUserBubble(text, activeQuotes.length ? activeQuotes : displayQuotes);
  const bubbleWrap = createAssistantBubble();
  const statusEl = bubbleWrap.querySelector(".status-line");
  const bodyEl = bubbleWrap.querySelector(".msg-body");
  const cardSlot = bubbleWrap.querySelector(".card-slot");
  const timerEl = bubbleWrap.querySelector(".msg-timer");
  const actionsEl = bubbleWrap.querySelector(".msg-actions");
  const copyBtn = bubbleWrap.querySelector(".copy-btn");

  const startTs = performance.now();
  const timerId = setInterval(() => {
    timerEl.textContent = `${((performance.now() - startTs) / 1000).toFixed(1)}s`;
  }, 100);

  state.streaming = true;
  state.abortCtrl = new AbortController();
  sendBtn.innerHTML = STOP_ICON_SVG;
  sendBtn.classList.add("stop");

  let fullReply = "";
  try {
    let surfaceContext = overrideContext;
    if (activeQuotes.length) {
      // When the user explicitly quoted text, send ONLY the quoted text (never unrelated feed DOM noise!)
      const combinedQuotes = activeQuotes
        .map((q, idx) => (activeQuotes.length > 1 ? `[Quote ${idx + 1} — ${q.sourceLabel}]\n${q.text}` : q.text))
        .join("\n\n");
      surfaceContext = {
        source: "chrome_extension",
        selected_text: combinedQuotes.slice(0, 1000),
        url: activeQuotes[0].url || "",
        title: activeQuotes[0].title || "",
      };
    } else if (!surfaceContext && state.contextEnabled && (forcePageContext || PAGE_REF_RE.test(text))) {
      // Only attach full page DOM when explicitly requested (Site Copilot button or "this page/post/summarize")
      await refreshActiveContext();
      surfaceContext = state.activeContext ? { ...state.activeContext } : null;
    }
    if (surfaceContext && mode) {
      surfaceContext.mode = mode;
    }

    const messagePayload = activeQuotes.length
      ? `${activeQuotes.map((q) => `> "${q.text.slice(0, 320)}"`).join("\n")}\n\n${text}`
      : text;

    const resp = await apiFetch("/v1/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortCtrl.signal,
      body: JSON.stringify({
        message: messagePayload,
        channel: "chrome_ext",
        history: state.history.slice(-6),
        surface_context: surfaceContext,
        ...(effectiveFollowupId ? { followup_session_id: effectiveFollowupId } : {}),
      }),
    });

    if (!resp.ok || !resp.body) {
      const errTxt = await resp.text().catch(() => `HTTP ${resp.status}`);
      throw new Error(errTxt || `Request failed (${resp.status})`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const chunks = buf.split("\n\n");
      buf = chunks.pop() || "";
      for (const chunk of chunks) {
        const line = chunk.trim();
        if (!line.startsWith("data:")) continue;
        let evt;
        try {
          evt = JSON.parse(line.slice(5).trim());
        } catch {
          continue;
        }
        if (evt.type === "status") {
          statusEl.textContent = evt.text || "Thinking…";
        } else if (evt.type === "tool_start") {
          statusEl.textContent = `Running ${evt.diadem} · ${evt.tool}…`;
        } else if (evt.type === "token" && evt.text) {
          statusEl.classList.add("hidden");
          fullReply += evt.text;
          bodyEl.innerHTML = renderMarkdown(fullReply);
          scrollToBottom();
        } else if (evt.type === "tool_result" && evt.ui_card) {
          const dName = evt.ui_card.diadem;
          if (dName === "tasks_calendar") loadLifeTasks();
          if (dName === "notetaker") loadLifeNotes();
        } else if (evt.type === "plan_card" && evt.plan) {
          mountPlanCard(cardSlot, evt.plan);
        } else if (evt.type === "followup_card" && evt.followup) {
          mountFollowupCard(cardSlot, evt.followup);
        } else if (evt.type === "approval_card") {
          loadInbox();
        } else if (evt.type === "done") {
          statusEl.classList.add("hidden");
          if (evt.reply && (!fullReply || evt.reply.length > fullReply.length)) {
            fullReply = evt.reply;
          }
          bodyEl.innerHTML = renderMarkdown(fullReply || "Done.");
          if (evt.plan_card) mountPlanCard(cardSlot, evt.plan_card);
          if (evt.followup_card) mountFollowupCard(cardSlot, evt.followup_card);
          scrollToBottom();
        }
      }
    }

    if (fullReply) {
      state.history.push({ role: "user", content: text });
      state.history.push({ role: "assistant", content: fullReply });
      actionsEl.classList.remove("hidden");
      copyBtn.addEventListener("click", async () => {
        await navigator.clipboard.writeText(fullReply);
        copyBtn.textContent = "Copied ✓";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
      });
    }
  } catch (err) {
    statusEl.classList.add("hidden");
    if (err.name === "AbortError") {
      bodyEl.innerHTML = renderMarkdown(fullReply || "*Stopped.*");
    } else {
      bodyEl.innerHTML = `<p style="color:var(--primary)">${escapeHtml(err.message || String(err))}</p>`;
    }
  } finally {
    clearInterval(timerId);
    state.streaming = false;
    state.abortCtrl = null;
    sendBtn.innerHTML = SEND_ICON_SVG;
    sendBtn.classList.remove("stop");
    scrollToBottom();
  }
}

// --- Voice Mic Input (`/v1/chat/voice` Whisper STT) ---
async function toggleVoiceRecording() {
  if (state.streaming) return;
  showChatError("");
  if (state.recording && state.mediaRecorder) {
    state.recording = false;
    micBtn.classList.remove("recording");
    state.mediaRecorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.audioChunks = [];
    const mr = new MediaRecorder(stream);
    state.mediaRecorder = mr;
    mr.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) state.audioChunks.push(e.data);
    };
    mr.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(state.audioChunks, { type: "audio/webm" });
      if (!blob.size) return;
      const bubbleWrap = createAssistantBubble();
      const statusEl = bubbleWrap.querySelector(".status-line");
      const bodyEl = bubbleWrap.querySelector(".msg-body");
      const timerEl = bubbleWrap.querySelector(".msg-timer");
      statusEl.textContent = "Transcribing voice…";
      const t0 = performance.now();
      const tid = setInterval(() => {
        timerEl.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}s`;
      }, 100);
      try {
        const fd = new FormData();
        fd.append("audio", blob, "voice.webm");
        const sttResp = await apiFetch("/v1/stt/transcribe", { method: "POST", body: fd });
        if (sttResp.status !== 404 && sttResp.status !== 405) {
          const sttData = await sttResp.json();
          if (!sttResp.ok) throw new Error(sttData.detail || "Voice transcription failed.");
          clearInterval(tid);
          bubbleWrap.remove();
          await sendPrompt(sttData.transcript);
          return;
        }
        // Fallback for older server without /v1/stt/transcribe
        const fd2 = new FormData();
        fd2.append("audio", blob, "voice.webm");
        const r = await apiFetch("/v1/chat/voice", { method: "POST", body: fd2 });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || "Voice transcription failed.");
        if (data.transcript) {
          const userDiv = document.createElement("div");
          userDiv.className = "msg user";
          userDiv.innerHTML = `<div class="bubble">🎙 ${escapeHtml(data.transcript)}</div>`;
          messagesEl.insertBefore(userDiv, bubbleWrap);
        }
        statusEl.classList.add("hidden");
        bodyEl.innerHTML = renderMarkdown(data.reply || "Done.");
      } catch (err) {
        statusEl.classList.add("hidden");
        bodyEl.innerHTML = `<p style="color:var(--primary)">${escapeHtml(err.message || String(err))}</p>`;
      } finally {
        clearInterval(tid);
        scrollToBottom();
      }
    };
    mr.start();
    state.recording = true;
    micBtn.classList.add("recording");
  } catch {
    showChatError("Microphone permission denied — allow mic access for Tiara in Chrome site settings.");
  }
}

// --- Pending Actions from Floating Pill / Context Menu ---
async function handlePendingAction(payload) {
  if (!payload || !state.accessToken) return;
  switchTab("chat");

  const ctx = {
    source: "chrome_extension",
    url: payload.url || "",
    title: payload.title || "",
    selected_text: payload.selectedText || "",
  };
  const sel = (payload.selectedText || "").trim();

  if (payload.kind === "quote" || payload.kind === "ask") {
    let host = "Webpage";
    try {
      if (payload.url) host = new URL(payload.url).hostname.replace(/^www\./, "");
    } catch {
      host = payload.title || "Webpage";
    }
    addQuote({
      text: sel,
      sourceLabel: host,
      url: payload.url || "",
      title: payload.title || "",
    });
  } else if (payload.kind === "draft_reply") {
    await sendPrompt("Draft a concise, natural reply in my voice to the selected message.", {
      mode: "draft_reply",
      overrideContext: ctx,
    });
  } else if (payload.kind === "save_note") {
    state.activeContext = ctx;
    await openCaptureDrawer("note");
  } else if (payload.kind === "add_task") {
    state.activeContext = ctx;
    await openCaptureDrawer("task");
  } else if (payload.kind === "summarize_page") {
    await sendPrompt("Summarize this page in 5 concise bullet points with any deadlines or action items.");
  } else if (payload.kind === "watch_page") {
    await sendPrompt(`/sniper Watch ${payload.url} for any important updates or deadline changes`, {
      overrideContext: ctx,
    });
  }
}

async function consumeSessionPendingAction() {
  try {
    const data = await chrome.storage.session.get(["tiara_pending_action"]);
    const pending = data?.tiara_pending_action;
    if (pending && Date.now() - (pending.ts || 0) < 300000) {
      await chrome.storage.session.remove(["tiara_pending_action"]);
      chrome.runtime.sendMessage({ type: "TIARA_CLEAR_BADGE" }).catch(() => {});
      await handlePendingAction(pending);
    }
  } catch {
    // ignore
  }
}

// --- Inbox Approvals ---
async function loadInbox() {
  if (!state.accessToken) return;
  try {
    const r = await apiFetch("/v1/approvals?status_filter=pending");
    if (!r.ok) return;
    const items = await r.json();
    inboxBadge.textContent = String(items.length);
    inboxBadge.classList.toggle("hidden", items.length === 0);

    if (!items.length) {
      inboxList.innerHTML = `<div class="empty-state"><p>Inbox is clear — no pending drafts.</p></div>`;
      return;
    }
    inboxList.innerHTML = "";
    for (const item of items) {
      const card = document.createElement("div");
      card.className = "approval-card";
      card.innerHTML = `
        <div class="approval-head">
          <span class="approval-code">DRAFT · ${escapeHtml(item.short_code || "")}</span>
          <span>${escapeHtml(item.diadem_name)}.${escapeHtml(item.tool_name)}</span>
        </div>
        <div class="approval-draft">${escapeHtml(item.draft_text || "")}</div>
        <div class="approval-actions">
          <button class="chip-btn primary" data-act="approve">Approve</button>
          <button class="chip-btn" data-act="reject">Reject</button>
        </div>
      `;
      card.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", async () => {
          btn.disabled = true;
          const action = btn.getAttribute("data-act");
          await apiFetch(`/v1/approvals/${item.id}/resolve`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action }),
          });
          await loadInbox();
        });
      });
      inboxList.appendChild(card);
    }
  } catch {
    // ignore
  }
}

// --- Life Tab (Tasks & Vault Notes) ---
async function loadLifeTasks() {
  if (!state.accessToken) return;
  try {
    const r = await apiFetch("/v1/tasks");
    if (!r.ok) return;
    const tasks = await r.json();
    const sorted = [...tasks].sort((a, b) => (a.status === "done") - (b.status === "done"));
    if (!sorted.length) {
      lifeTasksList.innerHTML = `<div class="empty-state"><p>No tasks yet — add one above or from any webpage.</p></div>`;
      return;
    }
    lifeTasksList.innerHTML = "";
    for (const t of sorted.slice(0, 40)) {
      const isDone = t.status === "done";
      const row = document.createElement("div");
      row.className = `task-row${isDone ? " done" : ""}`;
      const dueStr = t.due_at ? new Date(t.due_at).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "";
      row.innerHTML = `
        <input type="checkbox" class="task-check" ${isDone ? "checked" : ""} />
        <div class="task-info">
          <div class="task-title">${escapeHtml(t.title || "")}</div>
          <div class="task-meta">${escapeHtml((t.priority || "medium").toUpperCase())}${dueStr ? ` · Due ${escapeHtml(dueStr)}` : ""}</div>
        </div>
      `;
      row.querySelector(".task-check").addEventListener("change", async (e) => {
        const nextStatus = e.target.checked ? "done" : "pending";
        await apiFetch(`/v1/tasks/${t.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: nextStatus }),
        });
        await loadLifeTasks();
      });
      lifeTasksList.appendChild(row);
    }
  } catch {
    // ignore
  }
}

async function loadLifeNotes(query = "") {
  if (!state.accessToken) return;
  try {
    const path = query.trim() ? `/v1/notes?q=${encodeURIComponent(query.trim())}` : "/v1/notes";
    const r = await apiFetch(path);
    if (!r.ok) return;
    const notes = await r.json();
    if (!notes.length) {
      lifeNotesList.innerHTML = `<div class="empty-state"><p>Your Vault is clean — click "+ Note" on any webpage to save one.</p></div>`;
      return;
    }
    lifeNotesList.innerHTML = "";
    for (const n of notes) {
      const row = document.createElement("div");
      row.className = "note-row";
      const tags = Array.isArray(n.tags) ? n.tags : [];
      row.innerHTML = `
        <div class="note-row-title">${escapeHtml(n.title || "Untitled")}</div>
        <div class="note-row-preview">${escapeHtml((n.markdown_body || "").slice(0, 140))}</div>
        ${tags.length ? `<div class="note-tags">${tags.slice(0, 4).map((tg) => `<span class="note-tag">${escapeHtml(tg)}</span>`).join("")}</div>` : ""}
      `;
      row.addEventListener("click", () => {
        state.currentReaderNote = n;
        noteReaderTitle.textContent = n.title || "Untitled";
        noteReaderTags.innerHTML = tags.map((tg) => `<span class="note-tag">${escapeHtml(tg)}</span>`).join("");
        noteReaderBody.innerHTML = renderMarkdown(n.markdown_body || "");
        lifeNotesList.classList.add("hidden");
        lifeNoteReader.classList.remove("hidden");
      });
      lifeNotesList.appendChild(row);
    }
  } catch {
    // ignore
  }
}

// --- Slash Autocomplete ---
function updateSlashMenu() {
  const val = promptInput.value;
  if (!val.startsWith("/") || val.includes(" ")) {
    slashMenu.classList.add("hidden");
    return;
  }
  const matches = SLASH_COMMANDS.filter((c) => c.cmd.startsWith(val.toLowerCase()));
  if (!matches.length) {
    slashMenu.classList.add("hidden");
    return;
  }
  slashMenu.innerHTML = matches
    .map(
      (m) =>
        `<button class="slash-item" data-cmd="${m.cmd}"><span class="slash-cmd">${m.cmd.trim()}</span><span class="slash-desc">${m.desc}</span></button>`
    )
    .join("");
  slashMenu.querySelectorAll(".slash-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      promptInput.value = btn.getAttribute("data-cmd");
      slashMenu.classList.add("hidden");
      promptInput.focus();
    });
  });
  slashMenu.classList.remove("hidden");
}

// --- Event Listeners ---
themeToggleBtn.addEventListener("click", async () => {
  const next = state.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  await chrome.storage.local.set({ tiara_theme: next });
});

loginForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  authError.classList.add("hidden");
  loginBtn.disabled = true;
  loginBtn.textContent = "Signing in…";
  try {
    state.serverUrl = serverUrlInput.value.trim().replace(/\/+$/, "");
    const r = await fetch(`${state.serverUrl}/v1/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: usernameInput.value.trim(),
        password: passwordInput.value,
      }),
    });
    if (!r.ok) throw new Error("Invalid username or password.");
    const data = await r.json();
    state.accessToken = data.access_token;
    state.refreshToken = data.refresh_token;
    await saveAuth();
    passwordInput.value = "";
    await enterMainView();
  } catch (err) {
    authError.textContent = err.message || "Could not connect to Tiara server.";
    authError.classList.remove("hidden");
  } finally {
    loginBtn.disabled = false;
    loginBtn.textContent = "Sign In";
  }
});

openNoteCaptureBtn.addEventListener("click", () => openCaptureDrawer("note"));
openTaskCaptureBtn.addEventListener("click", () => openCaptureDrawer("task"));
captureCloseBtn.addEventListener("click", closeCaptureDrawer);

watchPageBtn.addEventListener("click", async () => {
  await refreshActiveContext();
  const url = state.activeContext?.url;
  if (!url) return;
  switchTab("chat");
  await sendPrompt(`/sniper Watch ${url} for any important updates or deadline changes`);
});

noteCaptureForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  captureFeedback.classList.add("hidden");
  const tags = noteTagsInput.value.split(",").map((s) => s.trim()).filter(Boolean);
  const r = await apiFetch("/v1/notes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: noteTitleInput.value.trim(),
      markdown_body: noteBodyInput.value.trim(),
      tags,
      source_type: "web",
      source_url: state.activeContext?.url || null,
    }),
  });
  if (r.ok) {
    captureFeedback.textContent = "Saved to Vault ✓";
    captureFeedback.classList.remove("hidden");
    setTimeout(closeCaptureDrawer, 900);
  } else {
    captureFeedback.textContent = "Failed to save note.";
    captureFeedback.classList.remove("hidden");
  }
});

aiSummarizeNoteBtn.addEventListener("click", async () => {
  const url = state.activeContext?.url || "";
  closeCaptureDrawer();
  switchTab("chat");
  await sendPrompt(`/notes Summarize key takeaways and deadlines from this webpage and save to Vault (${url})`);
});

taskCaptureForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  captureFeedback.classList.add("hidden");
  const r = await apiFetch("/v1/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: taskTitleInput.value.trim(),
      due_text: taskDueInput.value.trim() || null,
      priority: taskPriorityInput.value,
      notes: taskNotesInput.value.trim(),
    }),
  });
  if (r.ok) {
    captureFeedback.textContent = "Task added ✓";
    captureFeedback.classList.remove("hidden");
    setTimeout(closeCaptureDrawer, 900);
  } else {
    captureFeedback.textContent = "Failed to add task.";
    captureFeedback.classList.remove("hidden");
  }
});

sendBtn.addEventListener("click", () => {
  if (state.streaming && state.abortCtrl) {
    state.abortCtrl.abort();
    return;
  }
  const val = promptInput.value;
  promptInput.value = "";
  promptInput.style.height = "auto";
  slashMenu.classList.add("hidden");
  sendPrompt(val);
});

micBtn.addEventListener("click", toggleVoiceRecording);

promptInput.addEventListener("input", () => {
  promptInput.style.height = "auto";
  promptInput.style.height = `${Math.min(promptInput.scrollHeight, 110)}px`;
  updateSlashMenu();
});

promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendBtn.click();
  }
});

contextToggle.addEventListener("click", async () => {
  state.contextEnabled = !state.contextEnabled;
  contextToggle.classList.toggle("active", state.contextEnabled);
  await refreshActiveContext();
});

refreshContextBtn.addEventListener("click", refreshActiveContext);
refreshInboxBtn.addEventListener("click", loadInbox);
logoutBtn.addEventListener("click", logout);

clearChatBtn.addEventListener("click", () => {
  state.history = [];
  const effectiveFollowupId = followupSessionId || (!text.startsWith("/") ? state.activeFollowupSessionId : null);
  if (effectiveFollowupId) state.activeFollowupSessionId = null;

  state.quotes = [];
  renderQuoteTray();
  messagesEl.innerHTML = "";
  showChatError("");
});

// Inline Quote button when highlighting text inside Tiara's replies in the Side Panel
let inlineSelectedText = "";
messagesEl.addEventListener("mouseup", () => {
  const sel = window.getSelection();
  const txt = sel && !sel.isCollapsed ? sel.toString().trim() : "";
  if (txt.length < 4) {
    inlineQuoteBtn.classList.add("hidden");
    return;
  }
  try {
    const rect = sel.getRangeAt(0).getBoundingClientRect();
    inlineSelectedText = txt;
    inlineQuoteBtn.style.left = `${Math.max(12, Math.min(window.innerWidth - 96, rect.left + rect.width / 2 - 42))}px`;
    inlineQuoteBtn.style.top = `${Math.max(54, rect.top - 36)}px`;
    inlineQuoteBtn.classList.remove("hidden");
  } catch {
    inlineQuoteBtn.classList.add("hidden");
  }
});

document.addEventListener("mousedown", (e) => {
  if (e.target !== inlineQuoteBtn && !inlineQuoteBtn.contains(e.target)) {
    inlineQuoteBtn.classList.add("hidden");
  }
});

inlineQuoteBtn.addEventListener("click", () => {
  const txt = inlineSelectedText;
  inlineQuoteBtn.classList.add("hidden");
  window.getSelection()?.removeAllRanges();
  if (txt) {
    addQuote({ text: txt, sourceLabel: "Tiara Reply" });
  }
});

document.querySelectorAll(".dock-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
});

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const sub = btn.getAttribute("data-life");
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    lifeTasksView.classList.toggle("hidden", sub !== "tasks");
    lifeNotesView.classList.toggle("hidden", sub !== "notes");
    if (sub === "tasks") loadLifeTasks();
    else loadLifeNotes(lifeNotesSearch.value);
  });
});

lifeQuickTaskForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const title = lifeQuickTaskInput.value.trim();
  if (!title) return;
  lifeQuickTaskInput.value = "";
  await apiFetch("/v1/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, priority: "medium" }),
  });
  await loadLifeTasks();
});

let notesSearchTimer = null;
lifeNotesSearch.addEventListener("input", () => {
  clearTimeout(notesSearchTimer);
  notesSearchTimer = setTimeout(() => loadLifeNotes(lifeNotesSearch.value), 250);
});
lifeNotesRefresh.addEventListener("click", () => loadLifeNotes(lifeNotesSearch.value));

noteReaderBack.addEventListener("click", () => {
  lifeNoteReader.classList.add("hidden");
  lifeNotesList.classList.remove("hidden");
});
noteReaderCopy.addEventListener("click", async () => {
  if (!state.currentReaderNote) return;
  await navigator.clipboard.writeText(state.currentReaderNote.markdown_body || "");
  noteReaderCopy.textContent = "Copied ✓";
  setTimeout(() => (noteReaderCopy.textContent = "Copy"), 1500);
});

document.querySelectorAll("[data-quick]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const q = btn.getAttribute("data-quick");
    if (q.endsWith(" ")) {
      promptInput.value = q;
      promptInput.focus();
    } else {
      sendPrompt(q);
    }
  });
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "TIARA_PENDING_ACTION") {
    chrome.storage.session.remove(["tiara_pending_action"]).catch(() => {});
    chrome.runtime.sendMessage({ type: "TIARA_CLEAR_BADGE" }).catch(() => {});
    handlePendingAction(msg.payload);
    sendResponse({ received: true });
    return false;
  }
  return false;
});

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && state.accessToken) {
    consumeSessionPendingAction();
  }
});

if (chrome.tabs?.onActivated) {
  chrome.tabs.onActivated.addListener(() => refreshActiveContext());
}
if (chrome.tabs?.onUpdated) {
  chrome.tabs.onUpdated.addListener((_id, info) => {
    if (info.status === "complete" || info.url) refreshActiveContext();
  });
}
if (chrome.windows?.onFocusChanged) {
  chrome.windows.onFocusChanged.addListener(() => refreshActiveContext());
}
window.addEventListener("focus", () => refreshActiveContext());

async function enterMainView() {
  authView.classList.add("hidden");
  mainView.classList.remove("hidden");
  await refreshActiveContext();
  await loadInbox();
  await consumeSessionPendingAction();
}

// --- Boot ---
(async () => {
  await loadPrefs();
  if (state.accessToken) {
    await enterMainView();
  } else {
    authView.classList.remove("hidden");
  }
})();
