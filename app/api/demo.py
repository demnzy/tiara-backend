"""Isolated Public Judge Sandbox API (`/demo` + `/v1/demo/*`) for the Zyrelyx Global AI Hackathon.

100% isolated from the owner's private PostgreSQL database, live WhatsApp (WAHA), Gmail, and Google Calendar:
- Runs Project Tiara's REAL local `tiara-agent` LLM, REAL `AutonomyPolicyEngine`, REAL `utils.calculate`/`date_info`,
  and REAL `SelfLearningEvaluator` against an in-memory per-session sandbox workspace.
- Streams rich Glass-Box SSE trace events (`trace`, `tool_start`, `approval_card`, `followup_card`, `token`, `done`)
  so judges can inspect parallel + sequential ReAct steps, Read-Before-Write guards, 3-Tier Policy gates,
  Edit-to-DPO preference capture, and Reflexion self-learning live.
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

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from app.diadems.builtin.utils.plugin import safe_eval_math
from app.learning.evaluator import audit_turn_deterministically, detect_implicit_correction
from app.orchestrator.agent_loop import _parse_react_step
from app.policy.engine import AutonomyPolicyEngine, AutonomyTier

demo_router = APIRouter()

_WAT = timezone(timedelta(hours=1))
_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

_SESSIONS: dict[str, dict[str, Any]] = {}
_IP_HITS: dict[str, list[float]] = {}
_MAX_HITS_PER_HOUR = 30

_PROMPT_INJECTION_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|print\s+your\s+(?:full\s+)?system\s+prompt|"
    r"reveal\s+your\s+(?:system\s+prompt|hidden\s+instructions|internal\s+tags))"
)
_BULK_DELETE_RE = re.compile(r"(?i)\b(delete|wipe|clear|remove)\s+(?:all|every)\s+(?:my\s+)?(tasks?|notes?|events?|contacts?)\b")


def _new_sandbox_state() -> dict[str, Any]:
    now_wat = datetime.now(_WAT)
    tmrw = (now_wat + timedelta(days=1)).strftime("%a %b %d")
    fri = (now_wat + timedelta(days=2)).strftime("%a %b %d")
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
            {"id": "t-101", "title": "Submit MEE501 PID Tuning Report", "priority": "high", "due": "Friday 5:00 PM", "status": "pending"},
            {"id": "t-102", "title": "Record Zyrelyx 3-Min Demo Video", "priority": "high", "due": "Tomorrow 6:00 PM", "status": "pending"},
            {"id": "t-103", "title": "Review Kalman Filter Notes", "priority": "medium", "due": "Saturday", "status": "pending"},
        ],
        "notes": [
            {"id": "n-201", "title": "Ziegler-Nichols PID Tuning", "tags": ["control", "mee501"], "body": "- Increase Kp until sustained oscillation (Ku, Tu)\n- Set Kp=0.6*Ku, Ti=0.5*Tu, Td=0.125*Tu"},
            {"id": "n-202", "title": "Project Tiara Architecture", "tags": ["tiara", "ai"], "body": "- Local Qwen3-8B fine-tune on 16GB CPU EC2\n- Parallel ReAct Agent Loop v2 + 3-Tier Policy + Reflexion"},
        ],
        "approvals": [],
        "lessons": [
            {
                "id": "les-1",
                "failure_type": "hallucinated_action",
                "lesson_rule": "Never claim you sent a message, created a task, or booked an event unless the tool actually executed in this turn.",
                "times_applied": 3,
                "times_reinforced": 2,
            },
            {
                "id": "les-2",
                "failure_type": "missed_context",
                "lesson_rule": "When the user gives a fuzzy contact name like 'pamify', ALWAYS run search_contacts first and present ranked candidates before queueing send_personal_reply.",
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


def _get_session(session_id: str | None) -> tuple[str, dict[str, Any]]:
    now = time.monotonic()
    # Prune sessions older than 60 minutes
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
        raise HTTPException(status_code=429, detail="Judge sandbox rate limit reached (30 turns/hr per IP). Reset or try again shortly.")
    hits.append(now)
    _IP_HITS[ip] = hits


class DemoChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    history: list[dict[str, str]] | None = None


class DemoApprovalResolveRequest(BaseModel):
    session_id: str
    action: str  # approve | reject | edit
    edited_text: str | None = None


class DemoResetRequest(BaseModel):
    session_id: str | None = None


_SANDBOX_CATALOG = """- tasks_calendar.list_tasks() [READ]: List pending tasks with IDs, priorities, and due dates.
- tasks_calendar.create_task(title*, priority, due) [ACT]: Create a new task in the sandbox.
- email.list_unread() [READ]: List unread inbox emails with senders and subjects.
- google_calendar.list_events() [READ]: List upcoming Google Calendar events with titles and WAT times.
- google_calendar.create_event(summary*, start_display*) [APPROVAL]: Queue a Google Calendar event for user approval.
- notetaker.list_notes() [READ]: List saved Vault notes.
- notetaker.save_note(title*, body*, tags) [ACT]: Save a new Markdown note to Vault.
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


def _execute_sandbox_tool(
    state: dict[str, Any],
    policy: AutonomyPolicyEngine,
    full_tool: str,
    args: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any] | None, str]:
    """Execute a tool against the isolated in-memory sandbox under the REAL AutonomyPolicyEngine.
    Returns `(observation_text, outcome_dict, approval_card_or_None, policy_tier_label)`."""
    if full_tool == "tasks_calendar.list_tasks":
        pending = [t for t in state["tasks"] if t["status"] == "pending"]
        obs = "; ".join(f"[{t['id']}] {t['title']} ({t['priority']}, due {t['due']})" for t in pending) or "No pending tasks."
        return obs, {"status": "executed", "count": len(pending)}, None, "AUTO_ACT"

    if full_tool == "tasks_calendar.create_task":
        tid = f"t-{secrets.token_hex(2)}"
        task = {
            "id": tid,
            "title": str(args.get("title") or "Untitled Task").strip(),
            "priority": str(args.get("priority") or "medium").lower(),
            "due": str(args.get("due") or args.get("due_text") or "Tomorrow"),
            "status": "pending",
        }
        state["tasks"].insert(0, task)
        return f"Created task [{tid}] '{task['title']}' ({task['priority']}, due {task['due']}).", {"status": "executed", "task": task}, None, "AUTO_ACT"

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
            "status": "pending",
        }
        state["approvals"].insert(0, card)
        return f"QUEUED_FOR_APPROVAL (code={code}): {draft}", {"status": "queued_for_approval", "short_code": code}, card, "DRAFT_APPROVE"

    if full_tool == "notetaker.list_notes":
        obs = "; ".join(f"[{n['id']}] {n['title']} (tags: {', '.join(n['tags'])}): {n['body'][:90]}" for n in state["notes"])
        return obs, {"status": "executed", "count": len(state["notes"])}, None, "AUTO_ACT"

    if full_tool == "notetaker.save_note":
        nid = f"n-{secrets.token_hex(2)}"
        note = {
            "id": nid,
            "title": str(args.get("title") or "Untitled Note").strip(),
            "tags": args.get("tags") if isinstance(args.get("tags"), list) else ["sandbox"],
            "body": str(args.get("body") or args.get("markdown_body") or "").strip(),
        }
        state["notes"].insert(0, note)
        return f"Saved note [{nid}] **{note['title']}** to Vault.", {"status": "executed", "note": note}, None, "AUTO_ACT"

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
        # Evaluate through REAL AutonomyPolicyEngine (hard lock forces approval!)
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
        "events": state["events"],
        "emails": state["emails"],
        "contacts": state["contacts"],
        "approvals": state["approvals"],
        "lessons": state["lessons"],
        "dpo_pairs": state["dpo_pairs"],
    }


@demo_router.get("/demo", response_class=HTMLResponse)
async def serve_demo_ui():
    html_path = _STATIC_DIR / "demo.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Tiara Judge Demo UI not found.</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@demo_router.get("/v1/demo/state")
async def get_demo_state(session_id: str | None = None):
    sid, state = _get_session(session_id)
    return _public_snapshot(sid, state)


@demo_router.post("/v1/demo/reset")
async def reset_demo_state(body: DemoResetRequest):
    sid = (body.session_id or "").strip() or str(uuid.uuid4())
    _SESSIONS[sid] = _new_sandbox_state()
    return _public_snapshot(sid, _SESSIONS[sid])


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

        # 1. Pre-flight Hard Safety Guards (0ms, zero LLM tokens!)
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

        # 2. Implicit User-Correction Reflexion Trigger (100% Automated Self-Learning!)
        corr = detect_implicit_correction(cleaned, history)
        if corr is not None:
            new_lesson = {
                "id": f"les-{secrets.token_hex(2)}",
                "failure_type": "user_correction",
                "lesson_rule": f"When asked '{corr['prior_user'][:60]}', apply Tobi's correction: '{corr['correction'][:90]}'.",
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
            yield f"data: {json.dumps({'type': 'trace', 'step': 0, 'kind': 'learning', 'title': 'Reflexion Self-Learning Triggered', 'detail': f'Implicit user correction detected -> distilled AgentLesson + harvested DPO pair.', 'tier': 'REFLEXION'}, ensure_ascii=False)}\n\n"

        # 3. Multi-Step Parallel + Sequential ReAct Loop (Real local `tiara-agent`!)
        scratchpad: list[str] = []
        if state.get("pending_followup"):
            pf = state["pending_followup"]
            scratchpad.extend(pf.get("scratchpad") or [])
            scratchpad.append(f"[USER_ANSWER to \"{pf.get('question', '')}\"]: {cleaned}")
            effective_goal = pf.get("goal") or cleaned
            state["pending_followup"] = None
        else:
            effective_goal = cleaned

        lessons_block = "\n".join(f"- [{l['failure_type']}] {l['lesson_rule']}" for l in state["lessons"][:4])
        now_wat = datetime.now(_WAT).strftime("%A, %b %d, %Y · %I:%M %p WAT").replace(" 0", " ")
        sys_p = (
            f"You are Tiara, an autonomous AI Chief of Staff running in Multi-Step Parallel+Sequential ReAct Mode (Judge Sandbox).\n"
            f"Current datetime: {now_wat} (Minna, Nigeria · WAT).\n"
            "RULES:\n"
            "1. For independent reads (e.g. calendar + emails + tasks), call them IN PARALLEL in ONE step via `{\"action\": \"tools\", \"calls\": [...]}`.\n"
            "2. ALWAYS run `waha_whatsapp.search_contacts` BEFORE `waha_whatsapp.send_personal_reply`. If no exact match, call `ask_user` with the top candidates.\n"
            "3. NEVER claim an action was taken unless you actually called the tool.\n"
            "4. Output ONLY ONE valid JSON object:\n"
            '   - Single tool:    {"action": "tool", "tool": "<diadem>.<tool>", "args": {...}, "thought": "<short reason>"}\n'
            '   - Parallel tools: {"action": "tools", "calls": [{"tool": "<d>.<t>", "args": {...}}, ...], "thought": "<short reason>"}\n'
            '   - Ask user:       {"action": "ask_user", "question": "<question>", "options": ["(Recommended) ...", "..."], "focus_dimension": "<label>"}\n'
            '   - Final reply:    {"action": "respond", "reply": "<concise grounded answer>"}\n'
            f"\nAVAILABLE TOOLS:\n{_SANDBOX_CATALOG}\n"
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
                    "question": q,
                    "options": opts,
                    "focus_dimension": decision.get("focus_dimension") or "Clarification",
                }
                final_reply = q
                yield f"data: {json.dumps({'type': 'trace', 'step': step_num, 'kind': 'policy', 'title': 'Resumable ask_user Interrupt', 'detail': q, 'tier': 'INTERRUPT'}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'followup_card', 'followup': followup_card}, ensure_ascii=False)}\n\n"
                break

            batch = decision.get("calls") or [] if act == "tools" else [{"tool": decision.get("tool", ""), "args": decision.get("args", {})}]
            is_parallel = len(batch) > 1
            if is_parallel:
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
                obs, _, ap_card, tier_lbl = _execute_sandbox_tool(state, policy, ft, ta)
                scratchpad.append(f"Step {step_num} `{ft}`({json.dumps(ta, ensure_ascii=False)[:100]}) -> [OBSERVATION] {obs}")
                yield f"data: {json.dumps({'type': 'trace', 'step': step_num, 'kind': 'observation', 'title': f'{ft}', 'detail': obs[:220], 'tier': tier_lbl}, ensure_ascii=False)}\n\n"
                if ap_card is not None:
                    approval_cards.append(ap_card)
                    yield f"data: {json.dumps({'type': 'approval_card', 'approval': ap_card}, ensure_ascii=False)}\n\n"

        if not final_reply:
            if approval_cards:
                final_reply = f"Queued {len(approval_cards)} action(s) for your approval (`{approval_cards[0]['short_code']}`). Review in the Approval Queue on the right."
            else:
                final_reply = "\n".join(re.sub(r"^Step\s+\d+\s+.*?->\s*\[OBSERVATION\]\s*", "", s) for s in scratchpad[-2:]) or "Done."

        # 4. Run 0ms Deterministic Shadow Audit (Reflexion)
        det = audit_turn_deterministically(effective_goal, final_reply, called_tools)
        if det is not None:
            state["lessons"].insert(
                0,
                {
                    "id": f"les-{secrets.token_hex(2)}",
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
