/**
 * Tiara Chrome Extension — Content Script (v1.1.0)
 * 1. Style-isolated Shadow DOM floating selection pill with exact TiaraCrownMark vector
 * 2. Safe read-only page & site-specific extractors (WhatsApp Web, Gmail, LinkedIn, X, YouTube)
 *    — strictly read-only: zero DOM mutation, zero auto-send, zero ban risk.
 */

(() => {
  if (window.__TIARA_CONTENT_LOADED__) return;
  window.__TIARA_CONTENT_LOADED__ = true;

  const HOST_ID = "tiara-shadow-pill-host";
  const CROWN_SVG = `
    <svg viewBox="0 0 145 100" width="20" height="14" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <path d="M11.6 78 Q27.55 62 37.7 42 Q47.85 62 56.55 60 Q65.25 56 72.5 24 Q79.75 56 88.45 60 Q97.15 62 107.3 42 Q117.45 62 133.4 78" stroke="#E9588A" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M20.3 86 Q72.5 72 124.7 86" stroke="#E9588A" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M72.5 3 L77.7 11 L72.5 19 L67.3 11 Z" fill="#E9588A"/>
    </svg>
  `;

  let shadowHost = null;
  let pillEl = null;
  let toastEl = null;
  let toastTimer = null;
  let currentSelection = "";
  let pillMutedOnOrigin = false;

  try {
    chrome.storage.local.get(["tiara_muted_origins"], (res) => {
      const list = Array.isArray(res?.tiara_muted_origins) ? res.tiara_muted_origins : [];
      pillMutedOnOrigin = list.includes(location.origin);
    });
  } catch {
    // Ignore storage errors
  }

  function ensurePill() {
    if (pillEl) return pillEl;
    shadowHost = document.createElement("div");
    shadowHost.id = HOST_ID;
    shadowHost.style.cssText =
      "position:fixed;top:0;left:0;width:0;height:0;z-index:2147483647;pointer-events:none;";
    const shadow = shadowHost.attachShadow({ mode: "open" });

    const style = document.createElement("style");
    style.textContent = `
      * { box-sizing: border-box; font-family: "Bricolage Grotesque", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
      .pill {
        position: fixed;
        display: none;
        align-items: center;
        gap: 3px;
        padding: 5px 8px;
        background: #171118;
        border: 1px solid #2B2029;
        border-radius: 999px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(233, 88, 138, 0.16);
        pointer-events: auto;
        animation: tiaraPop 140ms cubic-bezier(0.2, 0.8, 0.2, 1);
        user-select: none;
      }
      @keyframes tiaraPop {
        from { opacity: 0; transform: translateY(4px) scale(0.96); }
        to { opacity: 1; transform: translateY(0) scale(1); }
      }
      .brand {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 0 4px 0 3px;
      }
      button {
        border: none;
        background: transparent;
        color: #F6F1F4;
        font-size: 12px;
        font-weight: 500;
        padding: 5px 10px;
        border-radius: 999px;
        cursor: pointer;
        transition: background 120ms ease, color 120ms ease;
        white-space: nowrap;
      }
      button:hover {
        background: #3A1525;
        color: #FFD8E6;
      }
      .primary {
        background: #E9588A;
        color: #FFFFFF;
        font-weight: 600;
      }
      .primary:hover {
        background: #D81B60;
        color: #FFFFFF;
      }
      .close {
        padding: 4px 7px;
        color: #A796A0;
        font-size: 13px;
      }
      .close:hover {
        color: #F6F1F4;
        background: rgba(255, 255, 255, 0.08);
      }
      .toast {
        position: fixed;
        right: 18px;
        bottom: 18px;
        display: none;
        align-items: center;
        gap: 8px;
        padding: 10px 14px;
        background: #171118;
        color: #F6F1F4;
        border: 1px solid rgba(233, 88, 138, 0.45);
        border-radius: 12px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55);
        font-size: 12.5px;
        font-weight: 500;
        pointer-events: auto;
        animation: tiaraPop 160ms cubic-bezier(0.2, 0.8, 0.2, 1);
      }
      .toast kbd {
        background: #2B2029;
        color: #FFD8E6;
        border: 1px solid rgba(233, 88, 138, 0.35);
        border-radius: 5px;
        padding: 1px 5px;
        font-size: 11px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      }
    `;
    shadow.appendChild(style);

    pillEl = document.createElement("div");
    pillEl.className = "pill";
    pillEl.innerHTML = `
      <span class="brand" title="Tiara Chief of Staff">${CROWN_SVG}</span>
      <button class="primary" data-kind="quote">Quote</button>
      <button data-kind="draft_reply">Draft Reply</button>
      <button data-kind="save_note">Save Note</button>
      <button data-kind="add_task">Task</button>
      <button class="close" data-kind="dismiss" title="Dismiss">×</button>
    `;
    shadow.appendChild(pillEl);

    toastEl = document.createElement("div");
    toastEl.className = "toast";
    shadow.appendChild(toastEl);

    pillEl.addEventListener("mousedown", (e) => {
      e.preventDefault();
      e.stopPropagation();
    });

    pillEl.addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      const kind = btn.getAttribute("data-kind");
      if (kind === "dismiss") {
        hidePill();
        return;
      }
      const text = currentSelection;
      hidePill();
      if (!text) return;
      try {
        chrome.runtime.sendMessage(
          {
            type: "TIARA_PILL_ACTION",
            payload: {
              kind,
              selectedText: text,
              url: location.href,
              title: document.title,
            },
          },
          (resp) => {
            if (chrome.runtime.lastError) {
              showToast("Tiara updated — refresh this tab once to reconnect.");
              return;
            }
            if (resp?.needsPanelOpen) {
              const labelMap = {
                quote: "Quoted for Tiara",
                draft_reply: "Draft queued",
                save_note: "Note ready",
                add_task: "Task ready",
              };
              const label = labelMap[kind] || "Sent to Tiara";
              showToast(`${label} — press <kbd>Alt+T</kbd> or click the Tiara crown`);
            }
          }
        );
      } catch {
        showToast("Tiara updated — refresh this tab once to reconnect.");
      }
    });

    (document.body || document.documentElement).appendChild(shadowHost);
    return pillEl;
  }

  function showToast(htmlMsg) {
    ensurePill();
    if (!toastEl) return;
    toastEl.innerHTML = `<span class="brand">${CROWN_SVG}</span><span>${htmlMsg}</span>`;
    toastEl.style.display = "flex";
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      if (toastEl) toastEl.style.display = "none";
    }, 4200);
  }

  function hidePill() {
    if (pillEl) pillEl.style.display = "none";
  }

  function showPillAtSelection() {
    if (pillMutedOnOrigin) return;
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed) {
      hidePill();
      return;
    }
    const text = sel.toString().trim();
    if (text.length < 6 || text.length > 4000) {
      hidePill();
      return;
    }
    const active = document.activeElement;
    if (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA")) {
      hidePill();
      return;
    }

    let rect;
    try {
      rect = sel.getRangeAt(0).getBoundingClientRect();
    } catch {
      return;
    }
    if (!rect || (rect.width === 0 && rect.height === 0)) return;

    currentSelection = text;
    const el = ensurePill();
    el.style.display = "flex";
    const pillW = el.offsetWidth || 330;
    const pillH = el.offsetHeight || 38;
    const left = Math.max(10, Math.min(window.innerWidth - pillW - 10, rect.left + rect.width / 2 - pillW / 2));
    const top = rect.top > pillH + 14 ? rect.top - pillH - 10 : Math.min(window.innerHeight - pillH - 10, rect.bottom + 10);
    el.style.left = `${Math.round(left)}px`;
    el.style.top = `${Math.round(top)}px`;
  }

  let selTimer = null;
  document.addEventListener("mouseup", () => {
    clearTimeout(selTimer);
    selTimer = setTimeout(showPillAtSelection, 120);
  });
  document.addEventListener("keyup", (e) => {
    if (e.key === "Escape") hidePill();
  });
  document.addEventListener("mousedown", (e) => {
    if (shadowHost && e.composedPath().includes(shadowHost)) return;
    hidePill();
  });

  function getSelectedText() {
    return (window.getSelection()?.toString() || "").trim().slice(0, 1000);
  }

  function extractCleanPageExcerpt() {
    const root =
      document.querySelector("article") ||
      document.querySelector("main") ||
      document.querySelector('[role="main"]') ||
      document.body;
    if (!root) return "";
    return (root.innerText || "").replace(/\s+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim().slice(0, 2200);
  }

  function extractWhatsappWebContext() {
    const main = document.querySelector("#main");
    if (!main) {
      return {
        source: "whatsapp_web",
        site_kind: "whatsapp",
        title: "WhatsApp Web",
        url: location.href,
        selected_text: getSelectedText(),
        page_excerpt: "",
        chat_name: "Select a chat",
      };
    }

    const headerTitle =
      main.querySelector("header span[title]")?.getAttribute("title") ||
      main.querySelector("header [data-testid='conversation-info-header-chat-title']")?.textContent ||
      main.querySelector("header span[dir='auto']")?.textContent ||
      "Active WhatsApp Chat";

    const msgNodes = Array.from(main.querySelectorAll("div.message-in, div.message-out"));
    const recent = msgNodes
      .slice(-10)
      .map((node) => {
        const isOut = node.classList.contains("message-out");
        const pre = node.querySelector("[data-pre-plain-text]")?.getAttribute("data-pre-plain-text") || "";
        const senderMatch = pre.match(/\]\s*([^:]+):/);
        const sender = isOut ? "Me (Tobi)" : senderMatch ? senderMatch[1].trim() : headerTitle;
        const textSpans = Array.from(node.querySelectorAll("span.selectable-text"));
        const body = textSpans.map((s) => s.innerText.trim()).filter(Boolean).join(" ").trim();
        return body ? `${sender}: ${body}` : null;
      })
      .filter(Boolean);

    return {
      source: "whatsapp_web",
      site_kind: "whatsapp",
      title: `WhatsApp: ${headerTitle.trim()}`,
      url: location.href,
      selected_text: getSelectedText(),
      page_excerpt: recent.join("\n").slice(0, 2200),
      chat_name: headerTitle.trim(),
      message_count: recent.length,
    };
  }

  function extractGmailContext() {
    const subject =
      document.querySelector("h2.hP")?.textContent?.trim() ||
      document.title.replace(/\s*-\s*Gmail$/i, "").trim();
    const sender =
      document.querySelector("span.gD")?.getAttribute("name") ||
      document.querySelector("span.gD")?.textContent?.trim() ||
      "";
    const bodies = Array.from(document.querySelectorAll("div.a3s.aiL, div.a3s"))
      .map((el) => (el.innerText || "").trim())
      .filter(Boolean);
    const threadText = bodies.slice(-3).join("\n---\n");
    return {
      source: "gmail_web",
      site_kind: "gmail",
      title: subject || "Gmail",
      url: location.href,
      selected_text: getSelectedText(),
      page_excerpt: (sender ? `From: ${sender}\nSubject: ${subject}\n\n` : "") + (threadText || extractCleanPageExcerpt()).slice(0, 2100),
      chat_name: subject.slice(0, 42),
    };
  }

  function extractYouTubeContext() {
    const title =
      document.querySelector("h1.ytd-watch-metadata yt-formatted-string, h1.ytd-video-primary-info-renderer")?.textContent?.trim() ||
      document.title.replace(/\s*-\s*YouTube$/i, "").trim();
    const channel =
      document.querySelector("ytd-channel-name a, #owner-name a")?.textContent?.trim() || "";
    const desc =
      document.querySelector("#description-inline-expander, #description")?.innerText?.trim() || "";
    const transcriptSegments = Array.from(
      document.querySelectorAll("ytd-transcript-segment-renderer .segment-text")
    )
      .map((s) => s.textContent?.trim())
      .filter(Boolean);
    const body = transcriptSegments.length
      ? `Transcript excerpt:\n${transcriptSegments.join(" ").slice(0, 1900)}`
      : `Description:\n${desc.slice(0, 1900)}`;
    return {
      source: "youtube_web",
      site_kind: "youtube",
      title: title || "YouTube Video",
      url: location.href,
      selected_text: getSelectedText(),
      page_excerpt: `Video: ${title}\nChannel: ${channel}\n${body}`.slice(0, 2200),
      chat_name: title.slice(0, 42),
    };
  }

  function findMostVisible(selector) {
    const nodes = Array.from(document.querySelectorAll(selector));
    if (!nodes.length) return null;
    const vh = window.innerHeight || 800;
    const center = vh / 2;
    let best = null;
    let bestScore = -Infinity;
    for (const el of nodes) {
      const r = el.getBoundingClientRect();
      if (r.height < 40 || r.bottom < 0 || r.top > vh) continue;
      const visibleH = Math.min(r.bottom, vh) - Math.max(r.top, 0);
      const mid = (r.top + r.bottom) / 2;
      const distPenalty = Math.abs(mid - center) * 0.5;
      const score = visibleH - distPenalty;
      if (score > bestScore) {
        bestScore = score;
        best = el;
      }
    }
    return best;
  }

  function extractSocialContext(kind) {
    const sel = getSelectedText();
    let postText = "";
    let author = "";
    if (kind === "linkedin") {
      const card = findMostVisible("div.feed-shared-update-v2, article, [data-urn*='activity']");
      if (card) {
        author =
          card.querySelector(".update-components-actor__name span[aria-hidden='true'], .update-components-actor__title span[aria-hidden='true']")?.textContent?.trim() || "";
        const bodyEl = card.querySelector(".feed-shared-update-v2__description, .update-components-text");
        postText = (bodyEl?.innerText || "").trim();
      }
    } else {
      const tweet = findMostVisible('article[data-testid="tweet"]');
      if (tweet) {
        author = tweet.querySelector('[data-testid="User-Name"]')?.innerText?.split("\n")[0]?.trim() || "";
        postText = (tweet.querySelector('[data-testid="tweetText"]')?.innerText || tweet.innerText || "").trim();
      }
    }
    const header = author ? `Post by ${author}:\n` : "";
    return {
      source: `${kind}_web`,
      site_kind: kind,
      title: author ? `${kind === "linkedin" ? "LinkedIn" : "X"} post by ${author}` : document.title || kind,
      url: location.href,
      selected_text: sel,
      page_excerpt: (header + postText).trim().slice(0, 1800),
      chat_name: author || (kind === "linkedin" ? "LinkedIn" : "X / Twitter"),
    };
  }

  function extractContextForCurrentPage() {
    const host = location.hostname.toLowerCase();
    if (host === "web.whatsapp.com") return extractWhatsappWebContext();
    if (host === "mail.google.com") return extractGmailContext();
    if ((host === "www.youtube.com" || host === "youtube.com" || host === "m.youtube.com") && location.pathname.startsWith("/watch")) {
      return extractYouTubeContext();
    }
    if (host.endsWith("linkedin.com")) return extractSocialContext("linkedin");
    if (host === "x.com" || host === "twitter.com") return extractSocialContext("x");

    return {
      source: "chrome_extension",
      site_kind: "web",
      title: document.title || "",
      url: location.href,
      selected_text: getSelectedText(),
      page_excerpt: extractCleanPageExcerpt(),
    };
  }

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (message?.type === "TIARA_EXTRACT_CONTEXT") {
      sendResponse(extractContextForCurrentPage());
      return true;
    }
    return false;
  });
})();
