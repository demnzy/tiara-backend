# Tiara Chrome Extension (Manifest V3)

Bring **Project Tiara** everywhere you browse — persistent Side Panel (`Alt+T`), Shadow DOM floating selection pill on any webpage, right-click Context Menu, Inbox Approvals, and a 100% read-only WhatsApp Web reply copilot.

## Load Unpacked in Chrome (10 seconds)

1. Open Chrome and navigate to `chrome://extensions`
2. Enable **Developer mode** (top-right toggle)
3. Click **Load unpacked** and select this folder:
   `c:\Users\Admin\Desktop\Code\Project Tiara\tiara-extension`
4. Click the **Tiara crown icon** in your Chrome toolbar (or press **`Alt+T`**) and sign in with your Tiara credentials (`https://t.autaenergy.com`).

## Features

- **Persistent Side Panel (`Alt+T`)**: Full streaming chat with `/plan`, `/followup`, `/briefing`, `/notes`, `/tasks`, `/sniper`, and `/whatsapp`, plus a **Page Context toggle pill** so you control when Tiara reads your active tab.
- **Shadow DOM Selection Pill**: Highlight text on any site -> **Ask Tiara**, **Draft Reply**, **Save Note**, or **Task**.
- **Right-Click Context Menu**: Right-click any selection, page, or link -> **Tiara Chief of Staff**.
- **WhatsApp Web Copilot (Read-Only / Ban-Safe)**: When `web.whatsapp.com` is open, a dedicated bar appears with **Draft Reply (My Voice)** (`tobi-voice` 3B), **Summarize**, and **Extract Tasks** — 1-click Copy, zero DOM mutation, zero auto-send.
- **Zero Memory Poisoning**: Active page/chat context is injected strictly for that single turn (`surface_context`) and never saved into Tiara's permanent memory (`Fact` / `Episode`).
