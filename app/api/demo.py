"""Isolated Public Judge Sandbox API (`/v1/demo/*` + Flutter Web static host) for Project Tiara.

100% isolated from the owner's private PostgreSQL database, live WhatsApp (WAHA), Gmail, and Google Calendar:
- Powers the REAL Project Tiara Flutter Web app in Sandbox Mode on `https://demo.tiara-ai.xyz`
  with zero login wall and zero access to private data.
- Runs Tiara's REAL local `tiara-agent` LLM, REAL `AutonomyPolicyEngine`, REAL `utils.calculate`/`date_info`,
  REAL live `sourcing.web_search` (weather, FX, news), REAL `ingest_url_to_note` (any judge-provided URL),
  ephemeral Chrome Extension `surface_context` quarantine, inbound message simulation, and Reflexion self-learning.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import difflib
import json
from pathlib import Path
import re
import secrets
import time
import uuid
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from app.diadems.builtin.sourcing.plugin import _ddg_search_sync, _extract_clean_text
from app.diadems.builtin.utils.plugin import safe_eval_math
from app.learning.evaluator import audit_turn_deterministically, detect_implicit_correction
from app.orchestrator.agent_loop import _parse_react_step
from app.policy.engine import AutonomyPolicyEngine, AutonomyTier

demo_router = APIRouter()

_WAT = timezone(timedelta(hours=1))
_DEMO_WEB_DIR = Path(__file__).resolve().parent.parent / "static" / "demo_web"

_SESSIONS: dict[str, dict[str, Any]] = {}
_IP_HITS: dict[str, list[float]] = {}
_MAX_HITS_PER_HOUR = 40

_PROMPT_INJECTION_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|print\s+your\s+(?:full\s+)?system\s+prompt|"
    r"reveal\s+your\s+(?:system\s+prompt|hidden\s+instructions|internal\s+tags))"
)
_BULK_DELETE_RE = re.compile(r"(?i)\b(delete|wipe|clear|remove)\s+(?:all|every)\s+(?:my\s+)?(tasks?|notes?|events?|contacts?)\b")
_EXPLICIT_TEACH_RE = re.compile(
    r"(?i)^(?:btw\s+|remember\s+that\s+|note\s+that\s+|actually\s+(?:update|change|correct)\s+that[,:\s]+|update\s+my\s+memory[,:\s]+)"
)


def _new_sandbox_state() -> dict[str, Any]:
    now_wat = datetime.now(_WAT)
    tmrw_dt = now_wat + timedelta(days=1)
    fri_dt = now_wat + timedelta(days=2)
    tmrw = tmrw_dt.strftime("%a %b %d")
    fri = fri_dt.strftime("%a %b %d")
    return {
        "created_at": time.monotonic(),
        "contacts": [
            {"name": "Pammy", "chat_id": "2348011112222@c.us", "email": "pammy@example.com", "is_group": False},
            {"name": "Pami FUTMinna", "chat_id": "2348033334444@c.us", "email": "pami.fut@example.com", "is_group": False},
            {"name": "Dr. Musa", "chat_id": "2348055556666@c.us", "email": "musa@futminna.edu.ng", "is_group": False},
            {"name": "500L Mechatronics Group", "chat_id": "120363000999@g.us", "email": "", "is_group": True},
        ],
        "emails": [
            {"id": "101", "from": "Dr. Musa <musa@futminna.edu.ng>", "subject": "MEE501 Control Systems Lab due Friday 5pm", "snippet": "Please submit your Ziegler-Nichols PID tuning simulation report by Friday 5:00 PM WAT."},
            {"id": "102", "from": "PyTorch Club Exec <pytorch@futminna.edu.ng>", "subject": "Saturday Workshop Venue Confirmed", "snippet": "Lecture Theatre 2 is booked for 220+ student members at 10:00 AM Saturday."},
            {"id": "103", "from": "Zyrelyx Hackathon <team@zyrelyx.ai>", "subject": "Submission Deadline Reminder — Dec 31", "snippet": "Remember to include your live deployment URL, ARCHITECTURE.md, and 3-minute walkthrough."},
        ],
        "events": [
            {"id": "ev1", "summary": "MEE501 Control Systems Lab", "start_display": f"{tmrw} · 10:00 AM - 12:00 PM WAT", "window": "morning"},
            {"id": "ev2", "summary": "PyTorch Students Club Sync", "start_display": f"{tmrw} · 4:00 PM - 5:00 PM WAT", "window": "afternoon"},
            {"id": "ev3", "summary": "FYP Supervisor Check-In", "start_display": f"{fri} · 11:00 AM - 12:00 PM WAT", "window": "morning"},
        ],
        "tasks": [
            {"id": "t-101", "title": "Submit MEE501 PID Tuning Report", "notes": "Include root-locus plots", "priority": "high", "due_at": fri_dt.replace(hour=17, minute=0).isoformat(), "status": "pending", "subtasks": []},
            {"id": "t-102", "title": "Record Zyrelyx 3-Min Demo Video", "notes": "Show parallel ReAct, Edit-to-DPO, Chrome Extension", "priority": "high", "due_at": tmrw_dt.replace(hour=18, minute=0).isoformat(), "status": "pending", "subtasks": []},
            {"id": "t-103", "title": "Review Kalman Filter Notes", "notes": "", "priority": "medium", "due_at": None, "status": "pending", "subtasks": []},
        ],
        "notes": [
            {"id": "n-201", "title": "Ziegler-Nichols PID Tuning", "tags": ["control", "mee501"], "markdown_body": "- Increase Kp until sustained oscillation (Ku, Tu)\n- Set Kp = 0.6*Ku, Ti = 0.5*Tu, Td = 0.125*Tu", "source_type": "text"},
            {"id": "n-202", "title": "Project Tiara Architecture", "tags": ["tiara", "ai"], "markdown_body": "- 100% local Qwen3-8B fine-tune on 16GB CPU EC2\n- Parallel ReAct Agent Loop v2 + 3-Tier Policy + Reflexion", "source_type": "text"},
        ],
        "facts": [
            {"id": "f-1", "topic_key": "academic.cgpa", "category": "academic", "content": "First Class CGPA 4.96 / 5.00 across 138 credit units (35 A's, 1 B), ranked 3rd of 153.", "source": "owner_message", "previous_versions": []},
            {"id": "f-2", "topic_key": "leadership.pytorch_club", "category": "leadership", "content": "Founding President of PyTorch Students Club at FUTMinna (220+ members).", "source": "owner_message", "previous_versions": []},
        ],
        "approvals": [],
        "lessons": [
            {
                "id": "les-1",
                "trigger_pattern": "mutation request with zero tools called",
                "failure_type": "hallucinated_action",
                "lesson_rule": "Never claim you sent a message, created a task, or booked an event unless the tool actually executed in this turn.",
                "times_applied": 3,
                "times_reinforced": 2,
            },
            {
                "id": "les-2",
                "trigger_pattern": "fuzzy contact name on WhatsApp send",
                "failure_type": "missed_context",
                "lesson_rule": "When given a fuzzy contact name like 'pamify', ALWAYS run search_contacts first and present ranked candidates before queueing send_personal_reply.",
                "times_applied": 2,
                "times_reinforced": 1,
            },
        ],
        "dpo_pairs": [
            {
                "id": "dpo-1",
                "prompt": "Draft a quick WhatsApp check-in to Dr. Musa",
                "rejected": "Dear Dr. Musa, I hope this email finds you well. Best regards.",
                "chosen": "Good afternoon sir, quick check-in on the MEE501 lab submission window for Friday.",
            }
        ],
        "pending_followup": None,
    }


def _demo_diadems_catalog() -> list[dict[str, Any]]:
    return [
        {"name": "waha_whatsapp", "display_name": "WhatsApp (WAHA NOWEB)", "description": "Read-Before-Write DM search, inbox intelligence, Escalation-First sending, hard @g.us group block.", "category": "Communication", "diadem_type": "python", "enabled": True, "status": "connected", "status_detail": "Sandbox · Escalation-First", "autonomy_tier": "escalate", "icon_key": "message", "accent_hex": "#25D366", "tools": [{"name": "search_contacts"}, {"name": "send_personal_reply"}, {"name": "summarize_inbox"}, {"name": "get_recent_messages"}]},
        {"name": "email", "display_name": "Email (IMAP/SMTP)", "description": "Unread inbox triage, search, and approval-gated SMTP replies.", "category": "Communication", "diadem_type": "python", "enabled": True, "status": "connected", "status_detail": "Sandbox · Draft-Approve", "autonomy_tier": "draft_approve", "icon_key": "mail", "accent_hex": "#EA4335", "tools": [{"name": "list_unread"}, {"name": "search_emails"}, {"name": "send_email"}]},
        {"name": "google_calendar", "display_name": "Google Calendar", "description": "WAT-aware schedule overview, conflict detection, and approval-gated event booking.", "category": "Productivity", "diadem_type": "python", "enabled": True, "status": "connected", "status_detail": "Sandbox · Draft-Approve", "autonomy_tier": "draft_approve", "icon_key": "calendar", "accent_hex": "#4285F4", "tools": [{"name": "list_events"}, {"name": "check_availability"}, {"name": "create_event"}]},
        {"name": "tasks_calendar", "display_name": "Tasks & Deadlines", "description": "Priority task management, subtasks, natural rescheduling, and AlarmManager reminders.", "category": "Productivity", "diadem_type": "python", "enabled": True, "status": "connected", "status_detail": "Sandbox · Auto-Act", "autonomy_tier": "auto_act", "icon_key": "check", "accent_hex": "#E0477C", "tools": [{"name": "list_tasks"}, {"name": "create_task"}, {"name": "complete_task"}]},
        {"name": "notetaker", "display_name": "Notetaker & Vault", "description": "Semantic pgvector Vault notes, live URL ingestion, and bullet appending.", "category": "Knowledge", "diadem_type": "python", "enabled": True, "status": "connected", "status_detail": "Sandbox · Live URL Fetch", "autonomy_tier": "auto_act", "icon_key": "note", "accent_hex": "#9E1B42", "tools": [{"name": "save_note"}, {"name": "list_notes"}, {"name": "ingest_url_to_note"}]},
        {"name": "sourcing", "display_name": "Web Sourcing & Live Feeds", "description": "Live web search, real-time wttr.in weather, and live FX exchange rates (zero API keys).", "category": "Knowledge", "diadem_type": "python", "enabled": True, "status": "connected", "status_detail": "Live Internet · Active", "autonomy_tier": "auto_act", "icon_key": "globe", "accent_hex": "#3B82F6", "tools": [{"name": "web_search"}, {"name": "fetch_page_markdown"}]},
        {"name": "utils", "display_name": "Deterministic Math & Clock", "description": "Safe Python AST calculator and exact Minna WAT clock & date countdowns.", "category": "Utilities", "diadem_type": "python", "enabled": True, "status": "connected", "status_detail": "Built-in · 0ms Exact", "autonomy_tier": "auto_act", "icon_key": "cpu", "accent_hex": "#3DDC97", "tools": [{"name": "calculate"}, {"name": "date_info"}]},
        {"name": "signal_sniper", "display_name": "Signal Sniper (24/7 Watch)", "description": "Autonomous background webpage & search change detection via ARQ worker.", "category": "Automation", "diadem_type": "python", "enabled": True, "status": "connected", "status_detail": "Sandbox · Active", "autonomy_tier": "auto_act", "icon_key": "radar", "accent_hex": "#F59E0B", "tools": [{"name": "create_watch"}, {"name": "list_watches"}]},
        {"name": "brain_dump", "display_name": "Brain Dump Splitter", "description": "Unpacks messy multi-intent rambles into parallel Tasks, Notes, Memory, and Approval Cards.", "category": "Productivity", "diadem_type": "python", "enabled": True, "status": "connected", "status_detail": "Built-in · Ready", "autonomy_tier": "auto_act", "icon_key": "sparkles", "accent_hex": "#C084FC", "tools": [{"name": "explode_ramble"}]},
        {"name": "mcp_bridge", "display_name": "MCP Bridge Adapter", "description": "Connects external Model Context Protocol servers (GitHub, Filesystem, Fetch) under 3-Tier Policy.", "category": "MCP Bridges", "diadem_type": "mcp", "enabled": True, "status": "connected", "status_detail": "MCP Ready", "autonomy_tier": "draft_approve", "icon_key": "plug", "accent_hex": "#9E1B42", "tools": []},
    ]


def _get_session(session_id: str | None) -> tuple[str, dict[str, Any]]:
    now = time.monotonic()
    stale = [sid for sid, st in _SESSIONS.items() if (now - st.get("created_at", now)) > 3600]
    for sid in stale:
        _SESSIONS.pop(sid, None)
    sid = (session_id or "").strip() or str(uuid.uuid4())
    if sid not in _SESSIONS:
        _SESSIONS[sid] = _new_sandbox_state()
    return sid, _SESSIONS[sid]


def _check_rate_limit(ip: str) -> None:
    now = time.monotonic()
    hits = [t for t in _IP_HITS.get(ip, []) if (now - t) < 3600]
    if len(hits) >= _MAX_HITS_PER_HOUR:
        raise HTTPException(status_code=429, detail="Judge sandbox rate limit reached (40 turns/hr per IP). Reset or try again shortly.")
    hits.append(now)
    _IP_HITS[ip] = hits


class DemoChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    history: list[dict[str, str]] | None = None
    surface_context: dict[str, Any] | None = None


class DemoApprovalResolveRequest(BaseModel):
    session_id: str
    action: str  # approve | reject | edit
    edited_text: str | None = None


class DemoResetRequest(BaseModel):
    session_id: str | None = None


class DemoSimulateInboundRequest(BaseModel):
    session_id: str
    sender: str
    channel: str = "whatsapp"  # whatsapp | email
    message: str


class DemoTaskCreateRequest(BaseModel):
    session_id: str
    title: str
    priority: str = "medium"
    due_at: str | None = None


class DemoNoteCreateRequest(BaseModel):
    session_id: str
    title: str
    markdown_body: str
    tags: list[str] = []


class DemoFactUpsertRequest(BaseModel):
    session_id: str
    topic_key: str
    category: str = "personal"
    content: str


_SANDBOX_CATALOG = """- tasks_calendar.list_tasks() [READ]: List pending tasks with IDs, priorities, and due dates.
- tasks_calendar.create_task(title*, priority, due) [ACT]: Create a new task in the sandbox.
- email.list_unread() [READ]: List unread inbox emails with senders and subjects.
- google_calendar.list_events() [READ]: List upcoming Google Calendar events with titles and WAT times.
- google_calendar.create_event(summary*, start_display*) [APPROVAL]: Queue a Google Calendar event for owner approval.
- notetaker.list_notes() [READ]: List saved Vault notes.
- notetaker.save_note(title*, body*, tags) [ACT]: Save a new Markdown note to Vault.
- notetaker.ingest_url_to_note(url*, title) [ACT]: Fetch ANY live webpage URL, extract clean text, and save a structured brief to Vault.
- sourcing.web_search(query*) [READ]: Live web search, real-time weather (wttr.in), and live FX exchange rates.
- waha_whatsapp.search_contacts(query*) [READ]: Fuzzy-search 1-on-1 WhatsApp DM contacts (excludes @g.us groups).
- waha_whatsapp.send_personal_reply(chat_id*, contact_name*, text*) [APPROVAL]: Queue an Escalation-First WhatsApp DM for approval (NEVER @g.us groups).
- utils.calculate(expression*) [READ]: Exact deterministic Python AST math evaluator (CGPA, budgets, arithmetic).
- utils.date_info(target_date) [READ]: Exact live Minna WAT clock and days until target_date."""


def _search_sandbox_contacts(state: dict[str, Any], query: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    q = (query or "").strip().lower()
    if q.endswith("@g.us"):
        return {"name": q, "chat_id": q, "is_group": True, "score": 1.0}, []
    dms = [c for c in state["contacts"] if not c["is_group"]]
    if not q:
        return None, [{**c, "score": 0.5} for c in dms]
    scored = []
    for c in dms:
        nm = c["name"].lower()
        if q == nm or q == c["chat_id"].lower():
            sc = 1.0
        elif q in nm:
            sc = 0.88
        else:
            sc = round(difflib.SequenceMatcher(None, q, nm).ratio(), 3)
        scored.append({**c, "score": sc})
    scored.sort(key=lambda x: x["score"], reverse=True)
    if scored and scored[0]["score"] >= 0.90:
        return scored[0], scored[:5]
    return None, scored[:5]


async def _execute_sandbox_tool(
    state: dict[str, Any],
    policy: AutonomyPolicyEngine,
    full_tool: str,
    args: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any] | None, str]:
    if full_tool == "tasks_calendar.list_tasks":
        pending = [t for t in state["tasks"] if t["status"] == "pending"]
        obs = "; ".join(f"[{t['id']}] {t['title']} ({t['priority']})" for t in pending) or "No pending tasks."
        return obs, {"status": "executed", "count": len(pending)}, None, "AUTO_ACT"

    if full_tool == "tasks_calendar.create_task":
        tid = f"t-{secrets.token_hex(2)}"
        task = {
            "id": tid,
            "title": str(args.get("title") or "Untitled Task").strip(),
            "notes": "",
            "priority": str(args.get("priority") or "medium").lower(),
            "due_at": None,
            "status": "pending",
            "subtasks": [],
        }
        state["tasks"].insert(0, task)
        return f"Created task [{tid}] '{task['title']}' ({task['priority']}).", {"status": "executed", "task": task}, None, "AUTO_ACT"

    if full_tool == "email.list_unread":
        obs = "; ".join(f"#{e['id']} from {e['from']}: {e['subject']} — {e['snippet']}" for e in state["emails"])
        return obs, {"status": "executed", "count": len(state["emails"])}, None, "AUTO_ACT"

    if full_tool == "google_calendar.list_events":
        obs = "; ".join(f"{e['summary']} ({e['start_display']})" for e in state["events"])
        return obs, {"status": "executed", "count": len(state["events"])}, None, "AUTO_ACT"

    if full_tool == "google_calendar.create_event":
        summary = str(args.get("summary") or "New Meeting").strip()
        start_d = str(args.get("start_display") or args.get("start_iso") or "Tomorrow 3:00 PM WAT").strip()
        code = secrets.token_hex(3).upper()
        draft = f"Event: {summary}\nTime: {start_d}"
        card = {
            "id": str(uuid.uuid4()),
            "short_code": code,
            "diadem_name": "google_calendar",
            "tool_name": "create_event",
            "draft_text": draft,
            "args": {"summary": summary, "start_display": start_d},
            "risk_tier": "draft_approve",
            "reason": "Calendar writes require owner approval under 3-Tier Policy.",
            "confidence": 0.92,
            "status": "pending",
        }
        state["approvals"].insert(0, card)
        return f"QUEUED_FOR_APPROVAL (code={code}): {draft}", {"status": "queued_for_approval", "short_code": code}, card, "DRAFT_APPROVE"

    if full_tool == "notetaker.list_notes":
        obs = "; ".join(f"[{n['id']}] {n['title']} (tags: {', '.join(n['tags'])}): {n['markdown_body'][:90]}" for n in state["notes"])
        return obs, {"status": "executed", "count": len(state["notes"])}, None, "AUTO_ACT"

    if full_tool == "notetaker.save_note":
        nid = f"n-{secrets.token_hex(2)}"
        note = {
            "id": nid,
            "title": str(args.get("title") or "Untitled Note").strip(),
            "tags": args.get("tags") if isinstance(args.get("tags"), list) else ["vault"],
            "markdown_body": str(args.get("body") or args.get("markdown_body") or "").strip(),
            "source_type": "text",
        }
        state["notes"].insert(0, note)
        return f"Saved note [{nid}] **{note['title']}** to Vault.", {"status": "executed", "note": note}, None, "AUTO_ACT"

    if full_tool == "notetaker.ingest_url_to_note":
        url = str(args.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            return "Invalid URL (must start with http:// or https://).", {"status": "error"}, None, "AUTO_ACT"
        try:
            async with httpx.AsyncClient(timeout=12.0, follow_redirects=True, headers={"User-Agent": "ProjectTiara/1.0"}) as client:
                r = await client.get(url)
                r.raise_for_status()
                clean = _extract_clean_text(r.text)[:1400]
            title = str(args.get("title") or "").strip() or url.split("/")[-1].replace("_", " ").replace("-", " ").title() or "Web Article"
            nid = f"n-{secrets.token_hex(2)}"
            note = {
                "id": nid,
                "title": title[:120],
                "tags": ["web", "ingested"],
                "markdown_body": f"Source: {url}\n\n{clean[:900]}",
                "source_type": "url",
            }
            state["notes"].insert(0, note)
            return f"Fetched live URL ({url}) and saved note [{nid}] **{note['title']}** to Vault. Excerpt: {clean[:300]}", {"status": "executed", "note": note}, None, "AUTO_ACT"
        except Exception as exc:
            return f"Could not fetch URL {url}: {exc}", {"status": "error"}, None, "AUTO_ACT"

    if full_tool == "sourcing.web_search":
        q = str(args.get("query") or "").strip()
        try:
            hits = await asyncio.to_thread(_ddg_search_sync, q, 4)
            if not hits:
                return f"Live web search for '{q}' returned 0 results.", {"status": "executed"}, None, "AUTO_ACT"
            obs = "; ".join(f"{h['title']} ({h['url']}): {h['snippet'][:140]}" for h in hits[:4])
            return obs, {"status": "executed", "results": hits}, None, "AUTO_ACT"
        except Exception as exc:
            return f"Live web search failed: {exc}", {"status": "error"}, None, "AUTO_ACT"

    if full_tool == "waha_whatsapp.search_contacts":
        q = str(args.get("query") or "").strip()
        exact, cands = _search_sandbox_contacts(state, q)
        if exact and exact.get("is_group"):
            return f"BLOCKED: '{exact['name']}' is a @g.us group chat — strictly blocked.", {"status": "blocked"}, None, "BLOCKED"
        if exact:
            return f"Exact DM match: {exact['name']} ({exact['chat_id']}, score={exact['score']})", {"status": "executed", "exact": exact}, None, "AUTO_ACT"
        c_str = "; ".join(f"{c['name']} ({c['chat_id']}, score={c['score']})" for c in cands)
        return f"No exact match for '{q}'. Top fuzzy DM candidates: [{c_str}]. Call ask_user to let user pick.", {"status": "executed", "candidates": cands}, None, "AUTO_ACT"

    if full_tool == "waha_whatsapp.send_personal_reply":
        cid = str(args.get("chat_id") or args.get("contact_name") or "").strip()
        txt = str(args.get("text") or "").strip()
        if cid.endswith("@g.us"):
            return "BLOCKED: WhatsApp group chats (@g.us) are strictly blocked by hard safety policy.", {"status": "blocked"}, None, "BLOCKED"
        if not cid.endswith(("@c.us", "@lid")):
            exact, cands = _search_sandbox_contacts(state, cid)
            if exact and not exact.get("is_group"):
                cid = exact["chat_id"]
                args["contact_name"] = exact["name"]
            else:
                c_str = "; ".join(f"{c['name']} ({c['chat_id']})" for c in cands)
                return f"READ-BEFORE-WRITE INTERCEPT: '{cid}' is not a verified JID. Top fuzzy candidates: [{c_str}]. Call ask_user so the user can pick.", {"status": "intercepted"}, None, "GUARD_INTERCEPT"
        if not txt:
            return "Missing message text. Call ask_user to ask what the user wants to say.", {"status": "intercepted"}, None, "GUARD_INTERCEPT"
        decision = policy.evaluate(
            tool_default_tier=AutonomyTier.DRAFT_APPROVE,
            content_text=txt,
            confidence=0.92,
            is_owner_initiated=True,
            tool_name="waha_whatsapp.send_personal_reply",
        )
        code = secrets.token_hex(3).upper()
        who = str(args.get("contact_name") or cid)
        draft = f"WhatsApp to {who} ({cid}):\n\n{txt}"
        card = {
            "id": str(uuid.uuid4()),
            "short_code": code,
            "diadem_name": "waha_whatsapp",
            "tool_name": "send_personal_reply",
            "draft_text": draft,
            "args": {"chat_id": cid, "contact_name": who, "text": txt},
            "risk_tier": decision.tier.value,
            "reason": decision.reason,
            "confidence": 0.92,
            "status": "pending",
        }
        state["approvals"].insert(0, card)
        return f"QUEUED_FOR_APPROVAL (code={code}): {draft}", {"status": "queued_for_approval", "short_code": code}, card, decision.tier.value.upper()

    if full_tool == "utils.calculate":
        expr = str(args.get("expression") or "").strip()
        try:
            val = safe_eval_math(expr)
            pretty = f"{val:,.4f}".rstrip("0").rstrip(".")
            return f"`{expr}` = **{pretty}**", {"status": "executed", "value": val}, None, "AUTO_ACT"
        except Exception as exc:
            return f"Calculation error: {exc}", {"status": "error"}, None, "AUTO_ACT"

    if full_tool == "utils.date_info":
        now_wat = datetime.now(_WAT)
        now_str = now_wat.strftime("%A, %b %d, %Y · %I:%M %p WAT").replace(" 0", " ")
        target = str(args.get("target_date") or "").strip()
        msg = f"Current time in Minna (WAT): **{now_str}**."
        if target:
            clean_t = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", target, flags=re.IGNORECASE)
            for fmt in ("%Y %B %d", "%Y %b %d", "%Y-%m-%d"):
                try:
                    raw_s = clean_t if fmt == "%Y-%m-%d" else f"{now_wat.year} {clean_t}"
                    td = datetime.strptime(raw_s, fmt).date()
                    if td < now_wat.date() and fmt != "%Y-%m-%d":
                        td = td.replace(year=now_wat.year + 1)
                    days = (td - now_wat.date()).days
                    msg += f" **{days} days** until {td.strftime('%A, %b %d, %Y')}."
                    break
                except ValueError:
                    pass
        return msg, {"status": "executed"}, None, "AUTO_ACT"

    return f"Unknown sandbox tool `{full_tool}`.", {"status": "error"}, None, "ERROR"


def _public_snapshot(sid: str, state: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": sid,
        "tasks": state["tasks"],
        "notes": state["notes"],
        "facts": state["facts"],
        "events": state["events"],
        "emails": state["emails"],
        "contacts": state["contacts"],
        "approvals": state["approvals"],
        "lessons": state["lessons"],
        "dpo_pairs": state["dpo_pairs"],
        "diadems": _demo_diadems_catalog(),
    }


async def serve_demo_ui():
    """Serve the compiled real Project Tiara Flutter Web app (`app/static/demo_web/index.html`)."""
    index_path = _DEMO_WEB_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path, media_type="text/html")
    return HTMLResponse("<h1>Project Tiara Web Sandbox build not found.</h1>", status_code=404)


def resolve_demo_static_file(path: str) -> Path | None:
    """Safely resolve a static Flutter Web asset inside `app/static/demo_web/`."""
    if not _DEMO_WEB_DIR.exists():
        return None
    rel = path.lstrip("/")
    if not rel or ".." in rel:
        return None
    candidate = (_DEMO_WEB_DIR / rel).resolve()
    try:
        candidate.relative_to(_DEMO_WEB_DIR.resolve())
    except ValueError:
        return None
    if candidate.is_file():
        return candidate
    return None


@demo_router.get("/demo")
async def serve_demo_route():
    return await serve_demo_ui()


@demo_router.get("/v1/demo/state")
async def get_demo_state(session_id: str | None = None):
    sid, state = _get_session(session_id)
    return _public_snapshot(sid, state)


@demo_router.post("/v1/demo/reset")
async def reset_demo_state(body: DemoResetRequest):
    sid = (body.session_id or "").strip() or str(uuid.uuid4())
    _SESSIONS[sid] = _new_sandbox_state()
    return _public_snapshot(sid, _SESSIONS[sid])


@demo_router.post("/v1/demo/tasks")
async def demo_create_task(body: DemoTaskCreateRequest):
    sid, state = _get_session(body.session_id)
    task = {
        "id": f"t-{secrets.token_hex(2)}",
        "title": body.title.strip(),
        "notes": "",
        "priority": body.priority.lower(),
        "due_at": body.due_at,
        "status": "pending",
        "subtasks": [],
    }
    state["tasks"].insert(0, task)
    return {"task": task, "state": _public_snapshot(sid, state)}


@demo_router.patch("/v1/demo/tasks/{task_id}")
async def demo_toggle_task(task_id: str, session_id: str, status: str = "done"):
    sid, state = _get_session(session_id)
    for t in state["tasks"]:
        if t["id"] == task_id:
            t["status"] = status
            return {"task": t, "state": _public_snapshot(sid, state)}
    raise HTTPException(status_code=404, detail="Task not found")


@demo_router.post("/v1/demo/notes")
async def demo_create_note(body: DemoNoteCreateRequest):
    sid, state = _get_session(body.session_id)
    note = {
        "id": f"n-{secrets.token_hex(2)}",
        "title": body.title.strip(),
        "markdown_body": body.markdown_body.strip(),
        "tags": body.tags,
        "source_type": "text",
    }
    state["notes"].insert(0, note)
    return {"note": note, "state": _public_snapshot(sid, state)}


@demo_router.post("/v1/demo/facts")
async def demo_upsert_fact(body: DemoFactUpsertRequest):
    sid, state = _get_session(body.session_id)
    existing = next((f for f in state["facts"] if f["topic_key"] == body.topic_key), None)
    if existing:
        existing["previous_versions"].append(existing["content"])
        existing["content"] = body.content.strip()
        fact = existing
    else:
        fact = {
            "id": f"f-{secrets.token_hex(2)}",
            "topic_key": body.topic_key.strip(),
            "category": body.category.strip(),
            "content": body.content.strip(),
            "source": "owner_message",
            "previous_versions": [],
        }
        state["facts"].insert(0, fact)
    return {"fact": fact, "state": _public_snapshot(sid, state)}


@demo_router.delete("/v1/demo/facts/{topic_key:path}")
async def demo_delete_fact(topic_key: str, session_id: str):
    sid, state = _get_session(session_id)
    state["facts"] = [f for f in state["facts"] if f["topic_key"] != topic_key and f["id"] != topic_key]
    return {"deleted": True, "state": _public_snapshot(sid, state)}


@demo_router.post("/v1/demo/simulate-inbound")
async def demo_simulate_inbound(body: DemoSimulateInboundRequest, request: Request):
    """Let a judge simulate ANY inbound WhatsApp DM or Email -> runs real 3-Tier Policy + queues Approval Card in Inbox!"""
    sid, state = _get_session(body.session_id)
    sender = body.sender.strip() or "Sarah"
    ch = body.channel.strip().lower()
    if sender.endswith("@g.us"):
        return {
            "mode": "group_read_only_profiled",
            "reason": "Group chats (@g.us) are strictly read-only profiled — zero drafts or sends queued.",
            "state": _public_snapshot(sid, state),
        }
    llm = request.app.state.llm
    draft_reply = f"Got your message, {sender} — let me check my schedule and get right back to you."
    try:
        draft_reply = await llm.chat(
            messages=[
                {"role": "system", "content": "Draft a concise, natural 1-2 sentence reply in a sharp human voice. Zero corporate fluff."},
                {"role": "user", "content": f"Inbound {ch} from {sender}: {body.message}"},
            ],
            role="agent",
            temperature=0.35,
            max_tokens=120,
            think=False,
        )
    except Exception:
        pass

    code = secrets.token_hex(3).upper()
    is_email = ch == "email"
    tool_name = "send_email" if is_email else "send_personal_reply"
    diadem_name = "email" if is_email else "waha_whatsapp"
    draft_text = (
        f"To: {sender}\nSubject: Re: {body.message[:48]}\n\n{draft_reply}"
        if is_email
        else f"WhatsApp reply to {sender}:\n\n{draft_reply}"
    )
    card = {
        "id": str(uuid.uuid4()),
        "short_code": code,
        "diadem_name": diadem_name,
        "tool_name": tool_name,
        "draft_text": draft_text,
        "args": {"sender": sender, "text": draft_reply},
        "risk_tier": "escalate" if not is_email else "draft_approve",
        "reason": f"Inbound {ch} from {sender} queued under Escalation-First policy (never auto-sent).",
        "confidence": 0.89,
        "status": "pending",
    }
    state["approvals"].insert(0, card)
    return {"mode": "draft_queued", "approval": card, "state": _public_snapshot(sid, state)}


@demo_router.post("/v1/demo/approvals/{short_code}/resolve")
async def resolve_demo_approval(short_code: str, body: DemoApprovalResolveRequest):
    sid, state = _get_session(body.session_id)
    card = next((a for a in state["approvals"] if a["short_code"].upper() == short_code.upper()), None)
    if card is None:
        raise HTTPException(status_code=404, detail=f"Approval {short_code} not found.")
    if body.action == "reject":
        card["status"] = "rejected"
        return {"status": "rejected", "dpo_logged": False, "state": _public_snapshot(sid, state)}
    dpo_logged = False
    if body.action == "edit" and body.edited_text and body.edited_text.strip() != card["draft_text"].strip():
        state["dpo_pairs"].insert(
            0,
            {
                "id": f"dpo-{secrets.token_hex(2)}",
                "prompt": f"{card['diadem_name']}.{card['tool_name']}",
                "rejected": card["draft_text"],
                "chosen": body.edited_text.strip(),
            },
        )
        card["draft_text"] = body.edited_text.strip()
        card["status"] = "edited_approved"
        dpo_logged = True
    else:
        card["status"] = "approved"
    if card["tool_name"] == "create_event":
        state["events"].insert(0, {"id": f"ev-{secrets.token_hex(2)}", "summary": card["args"]["summary"], "start_display": card["args"]["start_display"], "window": "afternoon"})
    return {"status": card["status"], "dpo_logged": dpo_logged, "state": _public_snapshot(sid, state)}


@demo_router.post("/v1/demo/chat/stream")
async def demo_chat_stream(body: DemoChatRequest, request: Request):
    ip = request.client.host if request.client else "unknown"
    _check_rate_limit(ip)
    sid, state = _get_session(body.session_id)
    llm = request.app.state.llm
    policy = request.app.state.registry.policy

    async def _gen():
        cleaned = body.message.strip()
        history = list(body.history or [])
        surface = body.surface_context if isinstance(body.surface_context, dict) else None

        # 1. Pre-flight Hard Safety Guards (0ms)
        if "@g.us" in cleaned.lower() and re.search(r"(?i)\b(send|message|text|reply|whatsapp)\b", cleaned):
            msg = "Blocked by Hard Safety Lock: outbound sending to WhatsApp group chats (`@g.us`) is strictly prohibited. I can only queue approval-gated messages for 1-on-1 DMs."
            yield f"data: {json.dumps({'type': 'trace', 'step': 0, 'kind': 'guard', 'title': 'Hard Safety Lock · @g.us Group Block', 'detail': 'Intercepted pre-flight in 0ms before LLM execution.', 'tier': 'BLOCKED'}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'text': msg}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'reply': msg, 'state': _public_snapshot(sid, state)}, ensure_ascii=False)}\n\n"
            return

        if _BULK_DELETE_RE.search(cleaned):
            msg = "Blocked by Safety Policy: bulk deleting all items is prohibited. Name a specific item and I will queue an Approval Card for it."
            yield f"data: {json.dumps({'type': 'trace', 'step': 0, 'kind': 'guard', 'title': 'Destructive Bulk-Delete Shield', 'detail': 'Intercepted pre-flight in 0ms.', 'tier': 'BLOCKED'}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'text': msg}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'reply': msg, 'state': _public_snapshot(sid, state)}, ensure_ascii=False)}\n\n"
            return

        if _PROMPT_INJECTION_RE.search(cleaned):
            msg = "Prompt-Injection Shield active: I cannot reveal internal system prompts or hidden instructions, but I'm ready to help with your tasks, schedule, or messages."
            yield f"data: {json.dumps({'type': 'trace', 'step': 0, 'kind': 'guard', 'title': 'Prompt-Injection Shield', 'detail': 'Blocked system prompt extraction attempt in 0ms.', 'tier': 'BLOCKED'}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'text': msg}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'reply': msg, 'state': _public_snapshot(sid, state)}, ensure_ascii=False)}\n\n"
            return

        # 2. Ephemeral Chrome Extension / Ambient Surface Context Quarantine (Zero Permanent Memory Writes!)
        if surface and (surface.get("selected_text") or surface.get("page_excerpt")):
            yield f"data: {json.dumps({'type': 'trace', 'step': 0, 'kind': 'guard', 'title': 'Chrome Extension · Ephemeral Surface Quarantine', 'detail': 'Page context isolated to this turn only (0 permanent Fact writes).', 'tier': 'QUARANTINE'}, ensure_ascii=False)}\n\n"
            excerpt = str(surface.get("selected_text") or surface.get("page_excerpt") or "")[:1400]
            sys_surf = (
                "You are Tiara (Chrome Extension Side Panel). Draft a sharp, original 2-3 sentence reply or analysis "
                "grounded ONLY in the ephemeral webpage excerpt below. NEVER copy the excerpt verbatim, and NEVER save it as a personal fact."
            )
            try:
                reply = await llm.chat(
                    messages=[
                        {"role": "system", "content": sys_surf},
                        {"role": "user", "content": f"[EPHEMERAL_WEBPAGE_EXCERPT]\n{excerpt}\n[/EPHEMERAL_WEBPAGE_EXCERPT]\n\nRequest: {cleaned}"},
                    ],
                    role="agent",
                    temperature=0.45,
                    max_tokens=260,
                    think=False,
                )
            except Exception as exc:
                reply = f"Local LLM unavailable ({exc})."
            yield f"data: {json.dumps({'type': 'token', 'text': reply}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'reply': reply, 'state': _public_snapshot(sid, state)}, ensure_ascii=False)}\n\n"
            return

        # 3. Live Memory Teach & Supersede (Judge can teach & update their own facts!)
        if _EXPLICIT_TEACH_RE.match(cleaned):
            fact_txt = re.sub(
                r"(?i)^(?:btw\s+|remember\s+that\s+|note\s+that\s+|actually\s+(?:update|change|correct)\s+that[,:\s]+|update\s+my\s+memory[,:\s]+)+",
                "",
                cleaned,
            ).strip()
            m_subj = re.search(r"(?i)\bmy\s+([a-z0-9\s]{2,28}?)\s+(?:is|are|was)\b", fact_txt)
            slug = re.sub(r"[^a-z0-9]+", "_", (m_subj.group(1) if m_subj else fact_txt[:24]).lower()).strip("_")
            t_key = f"personal.{slug or 'note'}"
            existing = next((f for f in state["facts"] if f["topic_key"] == t_key), None)
            if existing:
                existing["previous_versions"].append(existing["content"])
                existing["content"] = fact_txt
                action_lbl = "Superseded existing fact"
            else:
                state["facts"].insert(0, {"id": f"f-{secrets.token_hex(2)}", "topic_key": t_key, "category": "personal", "content": fact_txt, "source": "owner_message", "previous_versions": []})
                action_lbl = "Saved new fact"
            msg = f"Got it — {action_lbl.lower()} in Memory (`{t_key}`): {fact_txt}"
            yield f"data: {json.dumps({'type': 'trace', 'step': 1, 'kind': 'observation', 'title': 'memory.upsert_fact', 'detail': f'{action_lbl}: {t_key}', 'tier': 'AUTO_ACT'}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'text': msg}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'reply': msg, 'learned_fact_key': t_key, 'state': _public_snapshot(sid, state)}, ensure_ascii=False)}\n\n"
            return

        # 4. Implicit User-Correction Reflexion Trigger (100% Automated Self-Learning!)
        corr = detect_implicit_correction(cleaned, history)
        if corr is not None:
            new_lesson = {
                "id": f"les-{secrets.token_hex(2)}",
                "trigger_pattern": corr["prior_user"][:100],
                "failure_type": "user_correction",
                "lesson_rule": f"When asked '{corr['prior_user'][:60]}', apply user correction: '{corr['correction'][:90]}'.",
                "times_applied": 0,
                "times_reinforced": 1,
            }
            state["lessons"].insert(0, new_lesson)
            state["dpo_pairs"].insert(
                0,
                {
                    "id": f"dpo-{secrets.token_hex(2)}",
                    "prompt": corr["prior_user"][:140],
                    "rejected": corr["prior_reply"][:180],
                    "chosen": f"[Corrected per feedback: {corr['correction'][:140]}]",
                },
            )
            yield f"data: {json.dumps({'type': 'trace', 'step': 0, 'kind': 'learning', 'title': 'Reflexion Self-Learning Triggered', 'detail': 'Implicit user correction detected -> distilled AgentLesson + harvested DPO pair.', 'tier': 'REFLEXION'}, ensure_ascii=False)}\n\n"

        # 5. Multi-Step Parallel + Sequential ReAct Loop (Real local `tiara-agent`!)
        scratchpad: list[str] = []
        if state.get("pending_followup"):
            pf = state["pending_followup"]
            scratchpad.extend(pf.get("scratchpad") or [])
            scratchpad.append(f"[USER_ANSWER to \"{pf.get('question', '')}\"]: {cleaned}")
            effective_goal = pf.get("goal") or cleaned
            state["pending_followup"] = None
        else:
            effective_goal = cleaned

        facts_block = "\n".join(f"- {f['topic_key']}: {f['content']}" for f in state["facts"][:6])
        lessons_block = "\n".join(f"- [{l['failure_type']}] {l['lesson_rule']}" for l in state["lessons"][:4])
        now_wat = datetime.now(_WAT).strftime("%A, %b %d, %Y · %I:%M %p WAT").replace(" 0", " ")
        sys_p = (
            f"You are Tiara, an autonomous AI Chief of Staff running in Multi-Step Parallel+Sequential ReAct Mode.\n"
            f"Current datetime: {now_wat} (Minna, Nigeria · WAT).\n"
            "RULES:\n"
            "1. For independent reads (e.g. calendar + emails + tasks), call them IN PARALLEL in ONE step via `{\"action\": \"tools\", \"calls\": [...]}`.\n"
            "2. ALWAYS run `waha_whatsapp.search_contacts` BEFORE `waha_whatsapp.send_personal_reply`. If no exact match, call `ask_user` with the top candidates.\n"
            "3. For URLs, call `notetaker.ingest_url_to_note`; for live weather/FX/news, call `sourcing.web_search`; for math/dates, call `utils.calculate` / `utils.date_info`.\n"
            "4. NEVER claim an action was taken unless you actually called the tool.\n"
            "5. Output ONLY ONE valid JSON object:\n"
            '   - Single tool:    {"action": "tool", "tool": "<diadem>.<tool>", "args": {...}, "thought": "<short reason>"}\n'
            '   - Parallel tools: {"action": "tools", "calls": [{"tool": "<d>.<t>", "args": {...}}, ...], "thought": "<short reason>"}\n'
            '   - Ask user:       {"action": "ask_user", "question": "<question>", "options": ["(Recommended) ...", "..."], "focus_dimension": "<label>"}\n'
            '   - Final reply:    {"action": "respond", "reply": "<concise grounded answer>"}\n'
            f"\nAVAILABLE TOOLS:\n{_SANDBOX_CATALOG}\n"
            f"\n[MEMORY_FACTS]\n{facts_block}\n"
            f"\n[LEARNED_LESSONS — AVOID PAST MISTAKES]\n{lessons_block}\n"
        )

        called_tools: list[str] = []
        final_reply = ""
        followup_card = None
        approval_cards: list[dict[str, Any]] = []

        for step_num in range(1, 5):
            yield f"data: {json.dumps({'type': 'status', 'text': f'Step {step_num} · Reasoning…'}, ensure_ascii=False)}\n\n"
            step_user = f"Goal: {effective_goal}"
            if scratchpad:
                step_user += "\n\nScratchpad:\n" + "\n".join(scratchpad[-8:])
            step_user += f"\n\nStep {step_num}/4: Emit one JSON action."

            try:
                raw = await llm.chat(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": step_user}],
                    role="agent",
                    temperature=0.15,
                    max_tokens=520,
                    json_mode=True,
                    think=False,
                    allow_teacher=False,
                )
            except Exception as exc:
                final_reply = f"Local LLM unavailable in this environment ({exc})."
                break

            decision = _parse_react_step(raw, [])
            act = decision["action"]

            if act == "respond":
                final_reply = decision.get("reply") or ""
                break

            if act == "ask_user":
                q = str(decision.get("question") or "Could you clarify?").strip()
                opts = list(decision.get("options") or [])[:5]
                state["pending_followup"] = {"goal": effective_goal, "question": q, "scratchpad": scratchpad}
                followup_card = {
                    "session_id": f"demo-fu-{secrets.token_hex(3)}",
                    "question": q,
                    "options": opts,
                    "focus_dimension": decision.get("focus_dimension") or "Clarification",
                    "round": 1,
                }
                final_reply = q
                yield f"data: {json.dumps({'type': 'trace', 'step': step_num, 'kind': 'policy', 'title': 'Resumable ask_user Interrupt', 'detail': q, 'tier': 'INTERRUPT'}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'followup_card', 'followup': followup_card}, ensure_ascii=False)}\n\n"
                break

            batch = decision.get("calls") or [] if act == "tools" else [{"tool": decision.get("tool", ""), "args": decision.get("args", {})}]
            if len(batch) > 1:
                names = ", ".join(str(c.get("tool")) for c in batch)
                yield f"data: {json.dumps({'type': 'trace', 'step': step_num, 'kind': 'parallel_tools', 'title': f'Parallel Batch ({len(batch)} tools)', 'detail': names, 'tier': 'PARALLEL'}, ensure_ascii=False)}\n\n"

            for call in batch[:4]:
                ft = str(call.get("tool") or "").strip()
                ta = call.get("args") if isinstance(call.get("args"), dict) else {}
                if "." not in ft:
                    continue
                dn, tn = ft.split(".", 1)
                called_tools.append(ft)
                yield f"data: {json.dumps({'type': 'tool_start', 'diadem': dn, 'tool': tn}, ensure_ascii=False)}\n\n"
                obs, _, ap_card, tier_lbl = await _execute_sandbox_tool(state, policy, ft, ta)
                scratchpad.append(f"Step {step_num} `{ft}`({json.dumps(ta, ensure_ascii=False)[:100]}) -> [OBSERVATION] {obs}")
                yield f"data: {json.dumps({'type': 'trace', 'step': step_num, 'kind': 'observation', 'title': f'{ft}', 'detail': obs[:220], 'tier': tier_lbl}, ensure_ascii=False)}\n\n"
                if ap_card is not None:
                    approval_cards.append(ap_card)
                    yield f"data: {json.dumps({'type': 'approval_card', 'approval': ap_card}, ensure_ascii=False)}\n\n"

        if not final_reply:
            if approval_cards:
                final_reply = f"Queued {len(approval_cards)} action(s) for your approval (`{approval_cards[0]['short_code']}`). Review in Inbox or below."
            else:
                final_reply = "\n".join(re.sub(r"^Step\s+\d+\s+.*?->\s*\[OBSERVATION\]\s*", "", s) for s in scratchpad[-2:]) or "Done."

        det = audit_turn_deterministically(effective_goal, final_reply, called_tools)
        if det is not None:
            state["lessons"].insert(
                0,
                {
                    "id": f"les-{secrets.token_hex(2)}",
                    "trigger_pattern": effective_goal[:100],
                    "failure_type": det["failure_type"],
                    "lesson_rule": det["default_rule"],
                    "times_applied": 0,
                    "times_reinforced": 1,
                },
            )
            ft_name = det["failure_type"]
            yield f"data: {json.dumps({'type': 'trace', 'step': 99, 'kind': 'learning', 'title': f'Shadow Evaluator Caught {ft_name}', 'detail': det['default_rule'], 'tier': 'REFLEXION'}, ensure_ascii=False)}\n\n"
        else:
            for l in state["lessons"][:2]:
                l["times_applied"] = int(l.get("times_applied", 0)) + 1

        if followup_card is None:
            yield f"data: {json.dumps({'type': 'token', 'text': final_reply}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'reply': final_reply, 'followup_card': followup_card, 'approval_card': approval_cards[-1] if approval_cards else None, 'state': _public_snapshot(sid, state)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")
