/**
 * Tiara Chrome Extension — Manifest V3 Service Worker
 * Handles Side Panel opening, Context Menus, reliable active-tab context extraction, and relays.
 */

const MENU_ROOT = "tiara-root";
const MENU_ASK = "tiara-ask-selection";
const MENU_DRAFT = "tiara-draft-reply";
const MENU_SAVE = "tiara-save-note";
const MENU_TASK = "tiara-add-task";
const MENU_SUMMARIZE = "tiara-summarize-page";
const MENU_WATCH = "tiara-watch-page";

function registerContextMenus() {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: MENU_ROOT,
      title: "Tiara Chief of Staff",
      contexts: ["page", "selection", "link"],
    });
    chrome.contextMenus.create({
      id: MENU_ASK,
      parentId: MENU_ROOT,
      title: "Quote & comment in Tiara",
      contexts: ["selection"],
    });
    chrome.contextMenus.create({
      id: MENU_DRAFT,
      parentId: MENU_ROOT,
      title: "Draft reply in my voice",
      contexts: ["selection"],
    });
    chrome.contextMenus.create({
      id: MENU_SAVE,
      parentId: MENU_ROOT,
      title: "Save selection to Vault",
      contexts: ["selection"],
    });
    chrome.contextMenus.create({
      id: MENU_TASK,
      parentId: MENU_ROOT,
      title: "Create Task from selection",
      contexts: ["selection"],
    });
    chrome.contextMenus.create({
      id: MENU_SUMMARIZE,
      parentId: MENU_ROOT,
      title: "Summarize this page",
      contexts: ["page", "selection"],
    });
    chrome.contextMenus.create({
      id: MENU_WATCH,
      parentId: MENU_ROOT,
      title: "Watch page with Signal Sniper",
      contexts: ["page", "link"],
    });
  });
}

chrome.runtime.onInstalled.addListener(() => {
  registerContextMenus();
  if (chrome.sidePanel?.setPanelBehavior) {
    chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
  }
});

chrome.runtime.onStartup.addListener(() => {
  if (chrome.sidePanel?.setPanelBehavior) {
    chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
  }
});

function clearActionBadge(tabId) {
  try {
    if (tabId) {
      chrome.action.setBadgeText({ text: "", tabId }).catch(() => {});
    }
    chrome.action.setBadgeText({ text: "" }).catch(() => {});
  } catch {
    // ignore
  }
}

function setQueuedBadge(tabId) {
  try {
    const opts = tabId ? { text: "1", tabId } : { text: "1" };
    chrome.action.setBadgeText(opts).catch(() => {});
    chrome.action.setBadgeBackgroundColor({ color: "#E9588A", ...(tabId ? { tabId } : {}) }).catch(() => {});
  } catch {
    // ignore
  }
}

/**
 * IMPORTANT (Chrome MV3): chrome.sidePanel.open() MUST be invoked synchronously
 * on the first tick before any `await`, otherwise Chrome drops the user gesture.
 */
function dispatchToSidePanel(tab, actionPayload) {
  const tabId = tab?.id;
  const windowId = tab?.windowId;

  // 1. Call sidePanel.open() IMMEDIATELY & synchronously before any await!
  let openPromise = Promise.resolve(false);
  if (chrome.sidePanel?.open && (tabId || windowId)) {
    const target = tabId ? { tabId } : { windowId };
    openPromise = chrome.sidePanel
      .open(target)
      .then(() => true)
      .catch(() => {
        if (tabId && windowId) {
          return chrome.sidePanel
            .open({ windowId })
            .then(() => true)
            .catch(() => false);
        }
        return false;
      });
  }

  // 2. Persist payload for cold-open consumption
  const payloadWithTs = { ...actionPayload, ts: Date.now() };
  const storePromise = chrome.storage.session
    .set({ tiara_pending_action: payloadWithTs })
    .catch(() => {});

  return Promise.all([openPromise, storePromise]).then(async ([opened]) => {
    // 3. If the side panel is already mounted, deliver immediately and clear storage
    let deliveredLive = false;
    try {
      const ack = await chrome.runtime.sendMessage({
        type: "TIARA_PENDING_ACTION",
        payload: payloadWithTs,
      });
      if (ack?.received) {
        deliveredLive = true;
        await chrome.storage.session.remove(["tiara_pending_action"]).catch(() => {});
        clearActionBadge(tabId);
      }
    } catch {
      // Side panel isn't mounted yet — it will consume tiara_pending_action on boot
    }

    if (opened || deliveredLive) {
      clearActionBadge(tabId);
      return { ok: true, opened: true, delivered: deliveredLive, needsPanelOpen: false };
    }

    // Chrome blocked programmatic open from a content-script click:
    // keep payload queued, light up the Tiara icon badge, and let content.js show a sleek toast.
    setQueuedBadge(tabId);
    return { ok: true, opened: false, delivered: false, needsPanelOpen: true };
  });
}

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (!tab?.id) return;
  const url = info.linkUrl || info.pageUrl || tab.url || "";
  const title = tab.title || "";
  const selected = (info.selectionText || "").trim();

  const map = {
    [MENU_ASK]: { kind: "quote", selectedText: selected, url, title },
    [MENU_DRAFT]: { kind: "draft_reply", selectedText: selected, url, title },
    [MENU_SAVE]: { kind: "save_note", selectedText: selected, url, title },
    [MENU_TASK]: { kind: "add_task", selectedText: selected, url, title },
    [MENU_SUMMARIZE]: { kind: "summarize_page", selectedText: selected, url, title },
    [MENU_WATCH]: { kind: "watch_page", selectedText: selected, url, title },
  };
  const payload = map[info.menuItemId];
  if (payload) {
    // Call synchronously (no await before open) to preserve Chrome's user gesture
    dispatchToSidePanel(tab, payload);
  }
});

/** Find the currently active web tab reliably across windows. */
async function findActiveTab() {
  let tabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  if (tabs?.[0]?.url) return tabs[0];
  tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tabs?.[0]?.url) return tabs[0];
  tabs = await chrome.tabs.query({ active: true });
  return tabs.find((t) => t.url && /^https?:\/\//i.test(t.url)) || tabs[0] || null;
}

/** Inline fallback extractor executed directly via chrome.scripting when content.js isn't attached yet. */
function inlinePageExtractor() {
  const host = location.hostname.toLowerCase();
  const sel = (window.getSelection()?.toString() || "").trim().slice(0, 1000);
  if (host === "web.whatsapp.com") {
    const main = document.querySelector("#main");
    if (main) {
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
        selected_text: sel,
        page_excerpt: recent.join("\n").slice(0, 2200),
        chat_name: headerTitle.trim(),
        message_count: recent.length,
      };
    }
    return { source: "whatsapp_web", site_kind: "whatsapp", title: "WhatsApp Web", url: location.href, selected_text: sel, page_excerpt: "", chat_name: "Select a chat" };
  }
  const siteKind =
    host === "mail.google.com"
      ? "gmail"
      : (host.endsWith("youtube.com") && location.pathname.startsWith("/watch"))
        ? "youtube"
        : host.endsWith("linkedin.com")
          ? "linkedin"
          : (host === "x.com" || host === "twitter.com")
            ? "x"
            : "web";
  const root =
    document.querySelector("article") ||
    document.querySelector("main") ||
    document.querySelector('[role="main"]') ||
    document.body;
  const raw = root ? (root.innerText || "").replace(/\s+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim() : "";
  return {
    source: siteKind === "web" ? "chrome_extension" : `${siteKind}_web`,
    site_kind: siteKind,
    title: document.title || "",
    url: location.href,
    selected_text: sel,
    page_excerpt: raw.slice(0, 2200),
    chat_name: (document.title || "").slice(0, 42),
  };
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || typeof message !== "object") return false;

  if (message.type === "TIARA_CLEAR_BADGE") {
    clearActionBadge(sender.tab?.id);
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === "TIARA_PILL_ACTION") {
    dispatchToSidePanel(sender.tab, {
      ...message.payload,
      url: sender.tab?.url || message.payload?.url || "",
      title: sender.tab?.title || message.payload?.title || "",
    })
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true;
  }

  if (message.type === "TIARA_GET_ACTIVE_CONTEXT") {
    (async () => {
      try {
        const tab = await findActiveTab();
        if (!tab?.id || !tab.url || !/^https?:\/\//i.test(tab.url)) {
          sendResponse({
            ok: true,
            context: null,
            reason: tab?.url ? "restricted_page" : "no_tab",
            tab: tab ? { title: tab.title || "", url: tab.url || "" } : null,
          });
          return;
        }

        // 1. Try existing content script first
        try {
          const resp = await chrome.tabs.sendMessage(tab.id, {
            type: "TIARA_EXTRACT_CONTEXT",
            includeWhatsapp: Boolean(message.includeWhatsapp),
          });
          if (resp && resp.url) {
            sendResponse({ ok: true, context: resp, tab: { title: tab.title, url: tab.url } });
            return;
          }
        } catch {
          // Content script wasn't attached yet (e.g. tab open before extension install)
        }

        // 2. Fallback: execute inline extractor directly via scripting API
        try {
          const results = await chrome.scripting.executeScript({
            target: { tabId: tab.id },
            func: inlinePageExtractor,
          });
          const extracted = results?.[0]?.result || null;
          if (extracted) {
            sendResponse({ ok: true, context: extracted, tab: { title: tab.title, url: tab.url } });
            return;
          }
        } catch {
          // Restricted Chrome Web Store or PDF viewer — still return URL + Title metadata!
        }

        sendResponse({
          ok: true,
          context: {
            source: "chrome_extension",
            title: tab.title || "",
            url: tab.url,
            selected_text: "",
            page_excerpt: "",
            is_whatsapp_web: tab.url.includes("web.whatsapp.com"),
          },
          tab: { title: tab.title, url: tab.url },
        });
      } catch (err) {
        sendResponse({ ok: false, error: String(err), context: null });
      }
    })();
    return true;
  }

  return false;
});
