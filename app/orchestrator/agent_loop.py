"""Tiara Agent Loop v2: 100% Local Multi-Step ReAct Engine with Read-Before-Write,
Top-K Semantic Tool Pruning, Policy-Native Execution, and Resumable `ask_user` Interrupts.

Designed specifically for local 8B models (`tiara-agent-v6-8b`) on CPU-only EC2:
- `think=False` (`reasoning_effort: "none"`) on every tool-decision turn for fast, crisp JSON.
- Compact 1-line tool signatures (~8 relevant tools + `ask_user` + `respond`) via cached `fastembed`.
- Multi-step Read -> Verify -> Ask -> Act loop (up to 5 steps per turn) with scratchpad observations.
- Hard Python Read-Before-Write & Safety Guards (WhatsApp contact resolution + `@g.us` block,
  Email address check, Google Calendar overlap check, Escalation-First Approval Cards).
- Full scratchpad persistence inside `FollowUpSession` (`deliverable_kind="agent_loop"`) so
  mid-loop `ask_user` pauses and resumes with exact prior tool observations once Tobi answers.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import asyncio
from datetime import datetime, timezone
import json
import math
import re
from typing import Any, Callable

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import Contact, FollowUpSession, Note, Task
from app.db.session import get_session_factory
from app.diadems.base import DiademContext, ToolSpec
from app.diadems.registry import DiademRegistry
from app.llm.client import DualModelClient
from app.memory.service import MemoryService

MAX_REACT_STEPS = 6
MAX_AGENT_ASK_ROUNDS = 5

_ASSISTANT_ASKING_RE = re.compile(
    r"(?i)(?:\?\s*$|please\s+(?:specify|provide|share|tell\s+me|let\s+me\s+know|select|pick|confirm)|"
    r"who\s+would\s+you\s+like|who\s+do\s+you\s+want|which\s+(?:contact|platform|one|task|note|email)|"
    r"what\s+would\s+you\s+like\s+me\s+to|did\s+you\s+mean)"
)

_ANAPHORA_CONT_RE = re.compile(
    r"(?i)\b(it|that|this|them|they|those|these|him|her|his|their|"
    r"the\s+(?:first|second|third|fourth|fifth|last|latest|most\s+recent|other|same|above)\s*(?:one|email|message|task|note|event)?|"
    r"(?:first|second|third|last)\s+one|make\s+it|add\s+.+\s+to\s+it|what\s+about)\b"
)

_READ_PREFIXES = (
    "list_",
    "get_",
    "search_",
    "check_",
    "fetch_",
    "compile_",
    "summarize_",
    "read_",
    "web_search",
    "draft_reply_suggestion",
)

_UI_WORKSPACES: dict[str, str] = {
    "tasks_calendar": "Tasks & Deadlines",
    "notetaker": "Notetaker & Vault",
}

_ACTIONABLE_AGENT_RE = re.compile(
    r"(?i)\b("
    r"remind\s+me|add\s+(?:a\s+)?task|create\s+(?:a\s+)?task|new\s+task|my\s+tasks|list\s+tasks|chek\s+(?:my\s+)?tasks?|complete\s+task|mark\s+.+\s+done|delete\s+task|move\s+\S+\s+to|reschedule\s+|"
    r"save\s+.+\s+note|take\s+a\s+note|make\s+a\s+note|create\s+a\s+note|search\s+(?:my\s+)?notes|find\s+(?:my\s+)?notes|my\s+vault|append\s+to|add\s+(?:one\s+more\s+)?bullet|show\s+(?:me\s+)?(?:the\s+full\s+)?.+\s+note|"
    r"unread\s+emails?|check\s+(?:my\s+)?(?:email|emails|inbox)|search\s+(?:my\s+)?emails?|send\s+(?:an?\s+)?email|email\s+\S+|reply\s+to\s+email|"
    r"on\s+my\s+calendar|google\s+calendar|check\s+(?:my\s+)?schedule|am\s+i\s+free|schedule\s+(?:a|an|my)\s+|create\s+(?:a|an)\s+(?:event|meeting)|book\s+(?:a|an)\s+|"
    r"wh?a+t?s?a+p+p?|whstapp|whatsap|whatsapp\s+contacts?|my\s+contacts|message\s+\S+|text\s+\S+|dm\s+\S+|send\s+(?:a\s+)?message|recent\s+(?:whatsapp|messages)|most\s+recent\s+(?:whatsapp|messages)|draft\s+(?:a\s+)?(?:quick\s+)?reply\s+to\s+the\s+most\s+recent|"
    r"search\s+(?:the\s+)?(?:web|online|google)|look\s+up\s+online|web\s+search|research\s+|latest\s+news|exchange\s+rate|weather\s+in|"
    r"watch\s+https?://|monitor\s+https?://|signal\s+sniper|my\s+watches|"
    r"calculate|compute|how\s+many\s+days\s+(?:until|till|left)|what\s+time\s+is\s+it|what'?s\s+the\s+time|wetin\s+be\s+time|what'?s\s+the\s+date|new\s+cgpa|daily\s+budget|"
    r"brief\s+me\s+on\s+my\s+day|prioritized\s+plan|what\s+matters\s+most"
    r")\b|\d+(?:\.\d+)?\s*[\*/+\-]\s*\d+(?:\.\d+)?"
)

_CLAIMED_ACTION_RE = re.compile(
    r"(?i)\b(?:i(?:'ve|\s+have)?\s+(?:set|created|added|saved|sent|scheduled|moved|updated|deleted|marked|queued|set\s+up)|"
    r"i\s+(?:sent|created|saved|added|scheduled|moved|updated|deleted|marked|set\s+up))\b"
)

_EXPLICIT_MUTATION_GOAL_RE = re.compile(
    r"(?i)\b(?:remind\s+me|add\s+(?:a\s+)?(?:(?:high|medium|low)(?:\s+priority)?\s+)?task|create\s+(?:a\s+)?task|"
    r"send\s+(?:an?\s+)?email|email\s+\S+@|save\s+(?:a\s+)?note|save\s+.+\s+as\s+a\s+note|save\s+.+\s+to\s+(?:my\s+)?vault|"
    r"append\s+to|add\s+(?:one\s+more\s+)?bullet|update\s+.+\s+note|mark\s+.+\s+done|complete\s+.+\s+task|"
    r"move\s+.+\s+to\s+(?:next|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"schedule\s+(?:a|an)\s+\d*\s*(?:hour|hr|min)?\s*(?:meeting|event|call|sync))\b"
)

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)

_PURE_MEMORY_QUERY_RE = re.compile(
    r"(?i)^(?:what(?:'s|\s+is|\s+are)|who\s+am|tell\s+me\s+about)\s+(?:my\s+)?(?:cgpa|gpa|profile|bio|rank|school|university|name|background|projects?)\b"
)

_GREETING_ONLY_RE = re.compile(
    r"(?i)^(?:hi|hey|hello|yo|sup|good\s+(?:morning|afternoon|evening)|thanks?|thank\s+you|ok(?:ay)?|cool|nice)(?:\s+[a-z]{1,12}){0,2}[!.?]*$"
)


def _vec_cosine(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0


def _is_read_tool(tool_name: str) -> bool:
    return tool_name.startswith(_READ_PREFIXES) or tool_name in ("web_search", "draft_reply_suggestion", "calculate", "date_info")


def _looks_multi_action_goal(text: str) -> bool:
    """Return True when the user asked for 2+ distinct actions (e.g. 'check calendar and save note')."""
    low = (text or "").lower()
    if re.search(r"\b(and\s+(?:then\s+)?(?:send|email|save|add|create|schedule|reply|text|message|append)|then\s+(?:send|email|save|add|schedule|draft)|all\s+at\s+once)\b", low):
        return True
    verbs = sum(1 for p in (r"\bcalendar\b", r"\bemails?\b", r"\btasks?\b", r"\bnotes?\b", r"\bwh?a+t?s?a+p+p?\b") if re.search(p, low))
    return verbs >= 2


def _format_ephemeral_screen_context(surface_context: dict[str, Any] | None) -> str:
    if not surface_context or not isinstance(surface_context, dict):
        return ""
    parts: list[str] = []
    if surface_context.get("title"):
        parts.append(f"Title: {str(surface_context['title'])[:200]}")
    if surface_context.get("url"):
        parts.append(f"URL: {str(surface_context['url'])[:300]}")
    if surface_context.get("selected_text"):
        parts.append(f"Selected: {str(surface_context['selected_text'])[:900]}")
    if surface_context.get("page_excerpt"):
        parts.append(f"Excerpt: {str(surface_context['page_excerpt'])[:1800]}")
    if not parts:
        return ""
    return "[ACTIVE_SCREEN_CONTEXT — EPHEMERAL VIEW ONLY, NEVER SAVE TO PERMANENT MEMORY]\n" + "\n".join(parts) + "\n[/ACTIVE_SCREEN_CONTEXT]"


def _compact_tool_catalog(tools: list[ToolSpec]) -> str:
    """Render compact 1-line tool signatures optimized for 8B JSON tool calling."""
    lines: list[str] = []
    for t in tools:
        schema = t.input_schema if isinstance(t.input_schema, dict) else {}
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        req = set(schema.get("required") or [])
        arg_parts: list[str] = []
        for k in list(props.keys())[:6]:
            star = "*" if k in req else ""
            arg_parts.append(f"{k}{star}")
        sig = f"{t.full_name}({', '.join(arg_parts)})"
        tag = "READ" if _is_read_tool(t.name) else ("APPROVAL" if t.default_tier != "auto_act" else "ACT")
        desc = " ".join((t.description or "").split())[:130]
        lines.append(f"- {sig} [{tag}]: {desc}")
    return "\n".join(lines)


def _parse_react_step(raw: str, available_tools: list[ToolSpec]) -> dict[str, Any]:
    """Parse and normalize a ReAct JSON decision from an 8B model with resilient salvage."""
    text = (raw or "").strip()
    if not text:
        return {"action": "respond", "reply": ""}

    # Strip ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    parsed: dict[str, Any] | None = None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            parsed = obj
    except json.JSONDecodeError:
        # Try extracting first balanced JSON object
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                parsed = None

    if parsed is None:
        # Salvage truncated `{"action": "tool", "tool": "...", "args": {...}` so we NEVER leak raw JSON to the user!
        m_tool = re.search(r'"tool"\s*:\s*"([^"]+)"', text)
        if m_tool and '"action"' in text and '"tool"' in text:
            raw_t = re.sub(r"\(\s*\)$", "", m_tool.group(1).strip()).replace("__", ".", 1)
            salvaged_args: dict[str, Any] = {}
            for key in ("title", "query", "url", "chat_id", "text", "to", "subject", "body", "note_id", "task_id", "content"):
                km = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)', text)
                if km:
                    try:
                        salvaged_args[key] = json.loads(f'"{km.group(1)}"')
                    except Exception:
                        salvaged_args[key] = km.group(1)
            mb = re.search(r'"markdown_body"\s*:\s*"((?:[^"\\]|\\.)*)', text)
            if mb:
                try:
                    salvaged_args["markdown_body"] = json.loads(f'"{mb.group(1)}"')
                except Exception:
                    salvaged_args["markdown_body"] = mb.group(1).replace("\\n", "\n")
            if raw_t and "." not in raw_t:
                for spec in available_tools:
                    if spec.name == raw_t:
                        raw_t = spec.full_name
                        break
            return {"action": "tool", "tool": raw_t, "args": salvaged_args, "thought": "Salvaged truncated tool call."}
        if text.startswith("{") and '"action"' in text:
            return {"action": "respond", "reply": ""}
        return {"action": "respond", "reply": text}

    action = str(parsed.get("action") or "").strip().lower()
    if not action:
        if isinstance(parsed.get("calls"), list) and parsed["calls"]:
            action = "tools"
        elif parsed.get("tool"):
            action = "tool"
        elif parsed.get("question"):
            action = "ask_user"
        elif parsed.get("reply") or parsed.get("answer") or parsed.get("message"):
            action = "respond"
        else:
            action = "respond"

    if action in ("tools", "parallel", "batch", "tool_calls"):
        raw_calls = parsed.get("calls") or parsed.get("tools") or []
        norm_calls: list[dict[str, Any]] = []
        if isinstance(raw_calls, list):
            for c in raw_calls[:4]:
                if not isinstance(c, dict):
                    continue
                rt = re.sub(r"\(\s*\)$", "", str(c.get("tool") or c.get("tool_name") or "").strip()).replace("__", ".", 1)
                if rt.lower() in ("", "none", "null"):
                    continue
                if "." not in rt:
                    for spec in available_tools:
                        if spec.name == rt:
                            rt = spec.full_name
                            break
                norm_calls.append({"tool": rt, "args": c.get("args") if isinstance(c.get("args"), dict) else {}})
        if norm_calls:
            return {
                "action": "tools",
                "calls": norm_calls,
                "thought": str(parsed.get("thought") or "").strip()[:160],
            }
        return {"action": "respond", "reply": ""}

    if action in ("call", "tool_call", "use_tool", "execute"):
        action = "tool"
    elif action in ("ask", "clarify", "followup", "follow_up"):
        action = "ask_user"
    elif action in ("finish", "final", "answer", "reply"):
        action = "respond"

    if action == "tool":
        raw_tool = str(parsed.get("tool") or parsed.get("tool_name") or "").strip()
        raw_tool = re.sub(r"\(\s*\)$", "", raw_tool).replace("__", ".", 1)
        if raw_tool.lower() in ("", "none", "null"):
            reply = str(parsed.get("reply") or parsed.get("answer") or parsed.get("message") or "").strip()
            return {"action": "respond", "reply": reply}
        args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
        # Resolve unqualified tool name against available tools
        if raw_tool and "." not in raw_tool:
            for spec in available_tools:
                if spec.name == raw_tool:
                    raw_tool = spec.full_name
                    break
        return {
            "action": "tool",
            "tool": raw_tool,
            "args": args,
            "thought": str(parsed.get("thought") or "").strip()[:160],
        }

    if action == "ask_user":
        q = str(parsed.get("question") or parsed.get("reply") or "").strip()
        raw_opts = parsed.get("options")
        opts = [str(o).strip() for o in raw_opts[:5] if str(o).strip()] if isinstance(raw_opts, list) else []
        return {
            "action": "ask_user",
            "question": q,
            "options": opts,
            "focus_dimension": str(parsed.get("focus_dimension") or "Clarification").strip()[:36],
            "context_note": str(parsed.get("context_note") or "").strip()[:180],
            "thought": str(parsed.get("thought") or "").strip()[:160],
        }

    reply = str(parsed.get("reply") or parsed.get("answer") or parsed.get("message") or "").strip()
    return {"action": "respond", "reply": reply}


def _compact_observation(tool_name: str, outcome: dict[str, Any]) -> str:
    """Summarize a tool execution outcome cleanly for the 8B scratchpad (<= 550 chars)."""
    status = outcome.get("status")
    if status == "queued_for_approval":
        code = outcome.get("short_code") or ""
        reason = outcome.get("reason") or "Queued for user approval."
        return f"QUEUED_FOR_APPROVAL (code={code}): {reason}"
    if status == "disabled":
        return f"DISABLED: {outcome.get('error', 'Diadem is disabled.')}"
    if status == "blocked":
        return f"BLOCKED: {outcome.get('error', 'Action blocked by safety policy.')}"
    res = outcome.get("result") if isinstance(outcome.get("result"), dict) else {}
    if res.get("ok") is False:
        return f"ERROR: {res.get('error') or 'Tool returned failure.'}"
    summary = str(res.get("summary") or "").strip()
    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    # Include compact structured details for key read tools so the agent can chain real IDs/dates/JIDs
    extra = ""
    if tool_name == "waha_whatsapp.search_contacts":
        cands = data.get("candidates") or []
        if data.get("exact_match"):
            em = data["exact_match"]
            cid = str(em.get("chat_id") or "")
            disp_id = "DM" if cid.endswith("@lid") else cid.split("@", 1)[0]
            extra = f" | exact={em.get('name')} ({disp_id})"
        elif cands:
            top_s = "; ".join(
                f"{c.get('name')} ({'DM' if str(c.get('chat_id') or '').endswith('@lid') else str(c.get('chat_id') or '').split('@', 1)[0]})"
                for c in cands[:5]
            )
            extra = f" | candidates=[{top_s}]"
    elif tool_name == "waha_whatsapp.list_contacts" and data.get("contacts"):
        c_s = "; ".join(
            f"{c.get('name')}" if str(c.get("chat_id", "")).endswith("@lid") else f"{c.get('name')} ({str(c.get('chat_id', '')).split('@', 1)[0]})"
            for c in data["contacts"][:20]
        )
        extra = f" | total={data.get('total', len(data['contacts']))} contacts=[{c_s}]"
    elif tool_name == "waha_whatsapp.get_recent_messages" and data.get("messages"):
        m_s = "; ".join(
            f"[{m.get('kind')}] {m.get('sender')}: \"{str(m.get('body') or '')[:95]}\""
            for m in data["messages"][:6]
        )
        extra = f" | recent=[{m_s}]"
    elif tool_name == "google_calendar.list_events" and data.get("events"):
        ev_s = "; ".join(
            f"{e.get('summary')} @ {e.get('start_display') or e.get('start')}"
            for e in data["events"][:6]
        )
        extra = f" | events=[{ev_s}]"
    elif tool_name == "email.list_unread" and data.get("emails"):
        em_s = "; ".join(
            f"#{e.get('id')} from {e.get('from')}: {e.get('subject')} ({str(e.get('snippet') or '')[:70]})"
            for e in data["emails"][:5]
        )
        extra = f" | unread=[{em_s}]"
    elif tool_name == "email.read_email" and data.get("id"):
        extra = f" | #{data.get('id')} from={data.get('from')} subject={data.get('subject')} body={str(data.get('body') or '')[:320]}"
    elif tool_name == "tasks_calendar.list_tasks" and data.get("tasks"):
        t_s = "; ".join(
            f"[id={t.get('id', '')}] {t.get('title')} ({t.get('priority')}, due={t.get('due_at') or 'none'})"
            for t in data["tasks"][:6]
        )
        extra = f" | tasks=[{t_s}]"
    elif tool_name == "tasks_calendar.create_task" and data.get("id"):
        extra = f" | task_id={data['id']} title={data.get('title', '')}"
    elif tool_name in ("notetaker.save_note", "notetaker.append_to_note", "notetaker.update_note") and data.get("id"):
        extra = f" | note_id={data['id']} title={data.get('title', '')} body={str(data.get('markdown_body') or '')[:180]}"
    elif tool_name == "notetaker.search_notes" and data.get("notes"):
        n_s = "; ".join(
            f"[id={n.get('id', '')}] {n.get('title')}: {str(n.get('markdown_body') or '')[:180]}"
            for n in data["notes"][:4]
        )
        extra = f" | notes=[{n_s}]"
    elif tool_name == "sourcing.web_search" and data.get("results"):
        r_s = "; ".join(
            f"{r.get('title')} ({r.get('url')}): {str(r.get('snippet') or '')[:90]}"
            for r in data["results"][:4]
        )
        extra = f" | results=[{r_s}]"

    combined = (summary + extra).strip() or json.dumps(data, ensure_ascii=False)[:420]
    combined = re.sub(r"\b\d+@lid\b", "DM", combined)
    cap = 860 if _is_read_tool(tool_name.split(".", 1)[-1]) else 580
    return combined[:cap]


def should_use_agent_loop(
    cleaned: str,
    *,
    scoped_diadem: str | None = None,
    surface_context: dict[str, Any] | None = None,
    is_quoted_or_draft: bool = False,
    history: list[dict[str, str]] | None = None,
    semantic_match: bool = False,
) -> bool:
    """Fast-path gate: engage Multi-Step ReAct Agent Loop v2 for actionable, multi-turn continuation,
    semantic tool matches, or tool-requiring turns while keeping pure greetings, browser-surface drafts,
    and bio Q&A blazingly fast."""
    if not cleaned:
        return False
    if _GREETING_ONLY_RE.match(cleaned):
        return False
    if is_quoted_or_draft:
        return False
    if surface_context and not scoped_diadem:
        return False
    if _PURE_MEMORY_QUERY_RE.match(cleaned) and not scoped_diadem:
        return False
    if scoped_diadem and scoped_diadem not in ("__plan__", "__followup__", "brain_dump", "daily_briefing"):
        return True
    if _ACTIONABLE_AGENT_RE.search(cleaned):
        return True
    if semantic_match and not surface_context:
        return True
    # Multi-turn short-reply & pronoun/anaphora continuation:
    # Keep short replies ("pamify", "1", "happy christmas") AND pronoun/ordinal follow-ups
    # ("tell me more about the second one", "is it urgent?", "add one more bullet to it", "make it shorter")
    # inside Agent Loop v2 whenever prior conversation involved tools or actionable domains!
    if history and len(cleaned.split()) <= 16:
        last_asst = next((m.get("content", "") for m in reversed(history) if m.get("role") == "assistant"), "")
        prev_user = next((m.get("content", "") for m in reversed(history) if m.get("role") == "user" and m.get("content", "").strip() != cleaned), "")
        prior_blob = f"{prev_user}\n{last_asst}"
        has_numbered_or_list = bool(re.search(r"(?m)^\s*(?:\d+\.|[-*]\s+\*\*)", last_asst))
        has_prior_action_domain = bool(
            _ACTIONABLE_AGENT_RE.search(prior_blob)
            or has_numbered_or_list
            or re.search(r"(?i)\b(unread emails?|pending tasks?|vault|note|calendar|whatsapp|contacts?|watch(?:es)?|approval|queued|drafted)\b", last_asst)
        )
        if last_asst and _ASSISTANT_ASKING_RE.search(last_asst.strip()) and has_prior_action_domain:
            return True
        if has_prior_action_domain and (_ANAPHORA_CONT_RE.search(cleaned) or len(cleaned.split()) <= 5):
            return True
    return False


class TiaraAgentLoop:
    """Unified Multi-Step ReAct Agent Loop (Read -> Verify -> Ask -> Act) for Project Tiara."""

    def __init__(
        self,
        llm: DualModelClient,
        memory: MemoryService,
        registry: DiademRegistry,
        settings: Settings,
        format_approval_draft: Callable[[str, dict[str, Any]], str],
        sanitize_reply: Callable[[str], str],
        evaluator: Any = None,
    ) -> None:
        self.llm = llm
        self.memory = memory
        self.registry = registry
        self.settings = settings
        self._format_approval_draft = format_approval_draft
        self._sanitize_reply = sanitize_reply
        self.evaluator = evaluator

    async def _embed_safe(self, text: str) -> list[float] | None:
        try:
            vec = await self.memory.embedder.embed_one(text)
            return list(vec) if vec else None
        except Exception:
            return None

    async def _park_open_sessions(self, db: AsyncSession) -> None:
        rows = (
            await db.execute(select(FollowUpSession).where(FollowUpSession.status == "awaiting_answer"))
        ).scalars().all()
        for r in rows:
            r.status = "parked"
        if rows:
            await db.commit()

    async def _apply_read_before_write_guards(
        self,
        db: AsyncSession,
        ctx: DiademContext,
        full_tool: str,
        args: dict[str, Any],
        called_tools: set[str],
        effective_goal: str = "",
        scratchpad: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
        confirmed_contact: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, Any] | None]:
        """Enforce hard Python Read-Before-Write & Safety Guards before any mutating/external tool runs.
        Returns `(intercept_outcome_or_None, updated_args, forced_disambiguation_card_or_None)`."""
        args = dict(args)
        context_blob = "\n".join(
            [effective_goal]
            + list(scratchpad or [])
            + [m.get("content", "") for m in (history or [])[-4:]]
        )

        # 0. Guard `send_owner_message` so it is NEVER hijacked to message external contacts!
        if full_tool == "waha_whatsapp.send_owner_message":
            raw_cid = str(args.get("chat_id") or "").strip()
            owner_num = "".join(ch for ch in (self.settings.owner_phone_e164 or "") if ch.isdigit())
            looks_external_contact = (
                (raw_cid and owner_num and owner_num not in raw_cid)
                or "waha_whatsapp.search_contacts" in called_tools
                or bool(re.search(r"(?i)\b(?:send\s+(?:a\s+)?message|message\s+\S+|text\s+\S+|dm\s+\S+)\b", effective_goal))
            )
            if looks_external_contact:
                return (
                    {
                        "status": "blocked",
                        "error": (
                            "`waha_whatsapp.send_owner_message` ONLY messages Tobi's own phone. "
                            "Use `waha_whatsapp.send_personal_reply` to message a contact (or `ask_user` if recipient/text is still missing)."
                        ),
                    },
                    args,
                    None,
                )

        # 1. WhatsApp Send Guard: NEVER queue an unresolved contact name, invented text, or `@g.us` group chat!
        if full_tool == "waha_whatsapp.send_personal_reply":
            raw_target = str(args.get("chat_id") or args.get("contact_name") or "").strip()
            msg_text = str(args.get("text") or "").strip()
            if not raw_target:
                return (
                    {"status": "blocked", "error": "Missing recipient (`chat_id` or `contact_name`). Call `ask_user` to ask who to message."},
                    args,
                    None,
                )
            if raw_target.endswith("@g.us"):
                return (
                    {"status": "blocked", "error": "Sending to WhatsApp group chats (@g.us) is strictly blocked by your safety policy."},
                    args,
                    None,
                )
            if not raw_target.endswith(("@c.us", "@lid")):
                if confirmed_contact and str(confirmed_contact.get("chat_id") or "").endswith(("@c.us", "@lid")):
                    args["chat_id"] = str(confirmed_contact["chat_id"])
                    args["contact_name"] = str(confirmed_contact.get("name") or raw_target)
                    raw_target = args["chat_id"]
            if not raw_target.endswith(("@c.us", "@lid")):
                waha = self.registry.diadems.get("waha_whatsapp")
                if waha is not None and hasattr(waha, "search_dm_contacts_ranked"):
                    exact, candidates = await waha.search_dm_contacts_ranked(raw_target, ctx, top_k=5)
                    if exact is not None and exact.get("is_group") == "true":
                        return (
                            {"status": "blocked", "error": f"'{exact['name']}' is a WhatsApp group chat — outbound group sends are strictly blocked."},
                            args,
                            None,
                        )
                    if exact is not None:
                        args["chat_id"] = exact["chat_id"]
                        args["contact_name"] = exact["name"]
                    else:
                        opts: list[str] = []
                        for i, cand in enumerate(candidates[:5]):
                            cid_str = str(cand["chat_id"])
                            jid_short = cid_str.split("@", 1)[0]
                            if cid_str.endswith("@lid") and cand["name"] != jid_short:
                                label = str(cand["name"])
                            else:
                                label = f"{cand['name']} ({jid_short})" if cand["name"] != jid_short else jid_short
                            if i == 0 and float(cand.get("score") or 0) >= 0.55:
                                label = f"(Recommended) {label}"
                            opts.append(label)
                        q = (
                            f"I couldn't find an exact WhatsApp match for **{raw_target}**. Pick the closest contact below (or reply with their phone number):"
                            if opts
                            else f"I couldn't find **{raw_target}** in your synced WhatsApp contacts. Reply with their phone number (e.g. `23480...`) and I'll queue the message for your approval."
                        )
                        cands_summary = "; ".join(
                            f"{c['name']} ({'DM' if str(c['chat_id']).endswith('@lid') else str(c['chat_id'])})"
                            for c in candidates[:5]
                        )
                        intercept = {
                            "status": "executed",
                            "result": {
                                "ok": False,
                                "error": (
                                    f"Ambiguous or unresolved WhatsApp contact '{raw_target}'. "
                                    f"Top fuzzy DM candidates: [{cands_summary or 'none'}]. "
                                    "DO NOT queue send_personal_reply yet — call `ask_user` with these exact candidates so Tobi can pick."
                                ),
                                "data": {"candidates": candidates[:5], "query": raw_target},
                            },
                        }
                        disambig = {
                            "question": q,
                            "options": opts,
                            "focus_dimension": "Pick Contact",
                            "context_note": f"Fuzzy search for '{raw_target}' returned {len(candidates)} candidate(s).",
                        }
                        return intercept, args, disambig
            # Prevent 8B from inventing generic "Hi X, how are you?" when user hasn't provided message text yet!
            prior_user_m = next(
                (re.search(r'User previously asked:\s*"([^"]*)"', ln) for ln in (scratchpad or []) if "[PRIOR_TURN]" in ln),
                None,
            )
            prior_user_txt = prior_user_m.group(1).strip() if prior_user_m else ""
            orig_intent_txt = prior_user_txt or effective_goal.strip()
            is_open_ended_send_goal = bool(
                re.match(
                    r"(?i)^(?:(?:i\s+(?:want|would\s+like|need)\s+to|i'?d\s+like\s+to|can\s+you|please)\s+)?"
                    r"(?:send\s+(?:a\s+)?(?:wh?a+t?s?a+p+p?\s+)?message(?:\s+to\s+.+)?|(?:message|text|dm|whatsapp|hit\s+up|reach\s+out\s+to)\s+.+)\.?$",
                    orig_intent_txt,
                )
            ) and not re.search(
                r"(?i)(?:[:,]\s*\S|\b(?:say|saying|telling\s+(?:him|her|them)|to\s+say|that\s+\S+)\b)",
                orig_intent_txt,
            )
            user_answers = [
                ln.split("]:", 1)[1].strip()
                for ln in (scratchpad or [])
                if ln.startswith("[USER_ANSWER") and "]:" in ln
            ]
            if prior_user_txt and effective_goal.strip():
                user_answers.append(effective_goal.strip())
            contact_lbl = str(args.get("contact_name") or "").lower()
            searched_queries = [
                m.group(1).lower()
                for ln in (scratchpad or [])
                for m in [re.search(r'search_contacts`\([^)]*"query"\s*:\s*"([^"]+)"', ln)]
                if m
            ]
            only_recipient_or_channel_answers = (
                all(
                    a.lower() in ("whatsapp", "email", "1", "2", "3", "4", "5")
                    or bool(re.match(r"(?i)^(?:yes\b|yeah\b|yep\b|sure\b|ok(?:ay)?\b|confirm\b|correct\b|that\s+one\b)", a))
                    or a.lower() in raw_target.lower()
                    or (contact_lbl and a.lower() in contact_lbl)
                    or any(a.lower() in sq for sq in searched_queries)
                    for a in user_answers
                )
                if user_answers
                else True
            )
            if not msg_text or (
                is_open_ended_send_goal
                and only_recipient_or_channel_answers
            ):
                who = args.get("contact_name") or args.get("chat_id")
                return (
                    {
                        "status": "executed",
                        "result": {
                            "ok": False,
                            "error": f"Tobi hasn't told you what message to send to {who} yet. Call `ask_user` to ask what he wants to say (NEVER invent message text).",
                        },
                    },
                    args,
                    {
                        "question": f"What would you like me to tell **{who}** on WhatsApp?",
                        "options": [],
                        "focus_dimension": "Message Content",
                        "context_note": "",
                    },
                )

        # 2. Email Guard: resolve contact name -> email from DB before queueing; if missing, ask user!
        if full_tool == "email.send_email":
            raw_to = str(args.get("to") or "").strip()
            if raw_to and "@" not in raw_to:
                rows = (await db.execute(select(Contact).where(Contact.email.is_not(None)))).scalars().all()
                match = next((c for c in rows if raw_to.lower() in (c.name or "").lower()), None)
                if match and match.email:
                    args["to"] = match.email
                else:
                    return (
                        {
                            "status": "executed",
                            "result": {
                                "ok": False,
                                "error": f"No saved email address found for '{raw_to}'. Call `ask_user` to ask Tobi for their email address.",
                            },
                        },
                        args,
                        {
                            "question": f"What is **{raw_to}**'s email address?",
                            "options": [],
                            "focus_dimension": "Recipient Email",
                            "context_note": "No matching email address was found in your saved contacts.",
                        },
                    )

        # 3. Google Calendar Read-Before-Write Guard: check for overlapping events before queueing `create_event`
        if full_tool == "google_calendar.create_event" and "google_calendar.list_events" not in called_tools:
            gcal = self.registry.diadems.get("google_calendar")
            if gcal is not None and self.registry.is_enabled("google_calendar"):
                try:
                    ev_res = await gcal.execute_tool("list_events", {"days_ahead": 7, "max_results": 12}, ctx)
                    called_tools.add("google_calendar.list_events")
                    if ev_res.ok and isinstance(ev_res.data, dict):
                        start_s = str(args.get("start_iso") or "")[:16]
                        for ev in ev_res.data.get("events") or []:
                            ev_start = str(ev.get("start") or "")[:16]
                            if start_s and ev_start and start_s[:13] == ev_start[:13]:
                                args["conflict_warning"] = f"Overlaps with '{ev.get('summary')}' ({ev.get('start_display') or ev_start})"
                                break
                except Exception:
                    pass

        # 4. Tasks & Notes Read-Before-Write Guard: NEVER pass fabricated non-UUID IDs!
        if full_tool in (
            "tasks_calendar.complete_task",
            "tasks_calendar.update_task",
            "tasks_calendar.delete_task",
            "tasks_calendar.add_subtask",
        ):
            raw_tid = str(args.get("task_id") or "").strip()
            if not _UUID_RE.match(raw_tid):
                all_tasks = (await db.execute(select(Task).where(Task.status != "cancelled").order_by(Task.created_at.desc()).limit(30))).scalars().all()
                is_pronoun = raw_tid.lower() in ("", "it", "that", "this", "the task", "that task", "first", "the first one", "latest")
                if is_pronoun and all_tasks:
                    # Prefer a task explicitly mentioned in recent scratchpad/history, else latest created task
                    ctx_hit = next((t for t in all_tasks if t.title.lower() in context_blob.lower()), None)
                    args["task_id"] = (ctx_hit or all_tasks[0]).id
                elif raw_tid:
                    q_toks = [t for t in re.findall(r"[a-z0-9]{2,}", raw_tid.lower()) if t not in {"task", "the", "my", "to", "for"}]
                    best_matches: list[tuple[int, Task]] = []
                    for t in all_tasks:
                        tl = t.title.lower()
                        score = sum(1 for tok in q_toks if tok in tl)
                        if raw_tid.lower() in tl:
                            score += 5
                        if score > 0:
                            best_matches.append((score, t))
                    best_matches.sort(key=lambda x: x[0], reverse=True)
                    if best_matches and (len(best_matches) == 1 or best_matches[0][0] > best_matches[1][0]):
                        args["task_id"] = best_matches[0][1].id
                    else:
                        real_list = "; ".join(f"{t.title} (id={t.id})" for t in all_tasks[:6]) or "none"
                        return (
                            {
                                "status": "executed",
                                "result": {
                                    "ok": False,
                                    "error": f"No task matched '{raw_tid}'. Real pending tasks: [{real_list}]. Pick a real `task_id` or call `ask_user` with real task titles (NEVER show fake IDs).",
                                },
                            },
                            args,
                            None,
                        )

        if full_tool in ("notetaker.delete_note", "notetaker.update_note", "notetaker.append_to_note"):
            raw_nid = str(args.get("note_id") or "").strip()
            if not _UUID_RE.match(raw_nid):
                all_notes = (await db.execute(select(Note).order_by(Note.created_at.desc()).limit(25))).scalars().all()
                is_pronoun = raw_nid.lower() in ("", "it", "that", "this", "that note", "the note", "latest", "this note")
                match_n = (
                    next((n for n in all_notes if n.title.lower() in context_blob.lower()), None) or (all_notes[0] if all_notes else None)
                    if is_pronoun
                    else next(
                        (n for n in all_notes if raw_nid.lower() in n.title.lower() or n.title.lower() in raw_nid.lower()),
                        None,
                    )
                )
                if match_n is not None:
                    args["note_id"] = match_n.id
                elif full_tool != "notetaker.append_to_note" or is_pronoun:
                    real_n = "; ".join(f"{n.title} (id={n.id})" for n in all_notes[:6]) or "none"
                    return (
                        {
                            "status": "executed",
                            "result": {
                                "ok": False,
                                "error": f"No note matched '{raw_nid}'. Real notes: [{real_n}].",
                            },
                        },
                        args,
                        None,
                    )

        return None, args, None

    async def run_stream(
        self,
        *,
        db: AsyncSession,
        user_goal: str,
        ctx: DiademContext,
        history: list[dict[str, str]] | None = None,
        scoped_diadem: str | None = None,
        surface_context: dict[str, Any] | None = None,
        resume_session: FollowUpSession | None = None,
        user_answer: str | None = None,
        max_steps: int = MAX_REACT_STEPS,
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute a Multi-Step ReAct Agent Loop, yielding live SSE event dicts and finishing with `done`."""
        scratchpad: list[str] = []
        prior_asked_questions: list[str] = []
        ask_rounds_used = 0
        collected_ui_cards: list[dict[str, Any]] = []
        collected_approval_cards: list[dict[str, Any]] = []
        last_diadem_action: dict[str, Any] | None = None
        called_signatures: set[str] = set()
        called_tools: set[str] = set()
        last_contact_candidates: list[dict[str, Any]] = []
        confirmed_contact: dict[str, Any] | None = None
        effective_goal = user_goal

        # Rehydrate persisted ReAct state if resuming from an `ask_user` interrupt
        just_confirmed_contact = False
        if resume_session is not None:
            effective_goal = resume_session.goal or user_goal
            prior_asked_questions = [str(q).strip() for q in (resume_session.asked_questions_json or []) if str(q).strip()]
            for item in resume_session.qa_pairs_json or []:
                if isinstance(item, dict) and isinstance(item.get("agent_state"), dict):
                    st = item["agent_state"]
                    scratchpad = [str(x) for x in (st.get("scratchpad") or [])]
                    scoped_diadem = st.get("scoped_diadem") or scoped_diadem
                    ask_rounds_used = int(st.get("ask_rounds_used") or len(prior_asked_questions))
                    collected_ui_cards = list(st.get("ui_cards") or [])
                    collected_approval_cards = list(st.get("approval_cards") or [])
                    called_tools = set(st.get("called_tools") or [])
                    last_contact_candidates = list(st.get("last_contact_candidates") or [])
                    confirmed_contact = st.get("confirmed_contact") if isinstance(st.get("confirmed_contact"), dict) else None
                    break
            last_q = prior_asked_questions[-1] if prior_asked_questions else "Clarification"
            clean_ans = ""
            if user_answer:
                clean_ans = re.sub(r"(?i)^(?:selected:\s*)?(?:\(recommended\)\s*)?", "", user_answer.strip()).strip()
                scratchpad.append(f'[USER_ANSWER to "{last_q}"]: {clean_ans}')
            # Resolve contact confirmation from prior fuzzy candidates so we NEVER re-fail lookup on a confirmed contact!
            if clean_ans and last_contact_candidates and confirmed_contact is None:
                ans_low = clean_ans.lower()
                if re.match(r"^(?:no\b|nope\b|cancel\b|wrong\b|try\s+another\b)", ans_low):
                    last_contact_candidates = []
                elif re.match(r"^(?:yes\b|yeah\b|yep\b|sure\b|ok(?:ay)?\b|confirm\b|correct\b|that\s+one\b|1$)", ans_low):
                    confirmed_contact = last_contact_candidates[0]
                    just_confirmed_contact = True
                else:
                    if ans_low.isdigit() and 1 <= int(ans_low) <= len(last_contact_candidates):
                        confirmed_contact = last_contact_candidates[int(ans_low) - 1]
                        just_confirmed_contact = True
                    else:
                        for cand in last_contact_candidates:
                            cname = str(cand.get("name") or "").lower()
                            jid_short = str(cand.get("chat_id") or "").split("@", 1)[0]
                            if (cname and cname in ans_low) or (jid_short and jid_short in clean_ans):
                                confirmed_contact = cand
                                just_confirmed_contact = True
                                break
                if confirmed_contact is not None:
                    scratchpad.append(
                        f"[CONFIRMED_CONTACT]: {confirmed_contact.get('name')} (chat_id={confirmed_contact.get('chat_id')}) "
                        "— Tobi ALREADY confirmed this exact contact. DO NOT call search_contacts again."
                    )
            resume_session.status = "completed"
            resume_session.updated_at = datetime.now(timezone.utc)
            await db.commit()

            # If Tobi just confirmed the contact on a message goal with NO message text yet,
            # ask what to send immediately instead of wasting 90s spinning or re-failing lookup!
            goal_has_no_message_body = bool(
                re.search(
                    r"(?i)\b(?:send\s+(?:a\s+)?(?:wh?a+t?s?a+p+p?\s+)?message(?:\s+to\s+.+)?|(?:message|text|dm|whatsapp|hit\s+up|reach\s+out\s+to)\s+\S+)",
                    effective_goal.strip(),
                )
            ) and not re.search(
                r"(?i)(?:[:,]\s*\S|\b(?:say|saying|telling\s+(?:him|her|them)|to\s+say|that\s+\S+)\b)",
                effective_goal.strip(),
            )
            if just_confirmed_contact and confirmed_contact and goal_has_no_message_body:
                who = str(confirmed_contact.get("name") or confirmed_contact.get("chat_id") or "them")
                q_msg = f"Got it — **{who}** on WhatsApp. What would you like me to say?"
                await self._park_open_sessions(db)
                next_sess = FollowUpSession(
                    goal=effective_goal,
                    qa_pairs_json=[
                        {
                            "agent_state": {
                                "scratchpad": scratchpad,
                                "scoped_diadem": scoped_diadem,
                                "ask_rounds_used": ask_rounds_used + 1,
                                "ui_cards": collected_ui_cards,
                                "approval_cards": collected_approval_cards,
                                "called_tools": sorted(called_tools),
                                "last_contact_candidates": last_contact_candidates,
                                "confirmed_contact": confirmed_contact,
                            }
                        }
                    ],
                    asked_questions_json=[*prior_asked_questions, q_msg],
                    deliverable_kind="agent_loop",
                    status="awaiting_answer",
                )
                db.add(next_sess)
                await db.commit()
                await db.refresh(next_sess)
                fu_card = {
                    "session_id": next_sess.id,
                    "question": q_msg,
                    "options": [],
                    "context_note": "",
                    "focus_dimension": "Message Content",
                    "gaps_remaining": 1,
                    "ready_for_plan": False,
                    "round": ask_rounds_used + 1,
                    "proactive": True,
                }
                yield {"type": "followup_card", "followup": fu_card}
                yield {
                    "type": "done",
                    "reply": q_msg,
                    "learned_fact_key": None,
                    "diadem_action": last_diadem_action,
                    "ui_card": collected_ui_cards[-1] if collected_ui_cards else None,
                    "approval_card": collected_approval_cards[-1] if collected_approval_cards else None,
                    "followup_card": fu_card,
                }
                return

        # Contextualize short replies & pronoun/ordinal follow-ups ("pamify", "the second one",
        # "add one more bullet to it", "is it urgent?") so Top-K retrieval & ReAct preserve full multi-turn intent!
        hist_ctx_for_retrieval = ""
        if history and not resume_session and (len(effective_goal.split()) <= 16 or _ANAPHORA_CONT_RE.search(effective_goal)):
            last_asst = next((m.get("content", "") for m in reversed(history) if m.get("role") == "assistant"), "")
            prev_user = next((m.get("content", "") for m in reversed(history) if m.get("role") == "user" and m.get("content", "").strip() != effective_goal), "")
            if last_asst or prev_user:
                hist_ctx_for_retrieval = f" {prev_user[:180]} {last_asst[:260]}"
                if not scratchpad:
                    scratchpad.append(
                        f'[PRIOR_TURN]: User previously asked: "{prev_user[:180]}" -> '
                        f'Assistant replied: "{last_asst[:280]}" -> User now says: "{effective_goal}"'
                    )

        # Retrieve compact Top-K relevant tools across enabled Diadems (cached <2ms)
        retrieval_query = effective_goal + (f" {user_answer}" if user_answer else "") + hist_ctx_for_retrieval
        tool_specs = await self.registry.retrieve_relevant_tool_specs(
            query=retrieval_query,
            embedder=self.memory.embedder,
            top_k=8,
            diadem_filter=scoped_diadem if (scoped_diadem and scoped_diadem in self.registry.diadems) else None,
            exclude_diadems={"brain_dump"},
        )
        # Lock out cross-channel email noise once a WhatsApp DM flow is active/confirmed (unless explicitly requested)
        whatsapp_locked = (
            confirmed_contact is not None
            or any(t.startswith("waha_whatsapp.") for t in called_tools)
            or bool(re.search(r"(?i)\bwh?a+t?s?a+p+p?\b", f"{effective_goal} {user_answer or ''}"))
        ) and not re.search(r"(?i)\b(e-?mail|gmail|inbox|unread)\b", f"{effective_goal} {user_answer or ''}")
        if whatsapp_locked:
            tool_specs = [t for t in tool_specs if not t.diadem_name == "email"]

        # Ensure channel-unspecified messaging prompts have BOTH WhatsApp and Email tools visible
        if not scoped_diadem and not whatsapp_locked and re.search(r"(?i)\b(message|text|dm|tell|send|reach\s+out|hit\s+up|ping)\b", retrieval_query):
            existing_names = {t.full_name for t in tool_specs}
            for extra_d in ("waha_whatsapp", "email"):
                if extra_d in self.registry.diadems and self.registry.is_enabled(extra_d):
                    try:
                        for t in await self.registry.diadems[extra_d].get_tools():
                            if t.name in ("search_contacts", "send_personal_reply", "send_email") and t.full_name not in existing_names:
                                tool_specs.append(t)
                                existing_names.add(t.full_name)
                    except Exception:
                        pass

        tool_catalog = _compact_tool_catalog(tool_specs)
        static_dossier = await self.memory.build_static_dossier(db)
        lessons_block = ""
        if self.evaluator is not None:
            try:
                lessons_block = await self.evaluator.retrieve_lessons_block(db, query=retrieval_query, top_k=3)
            except Exception:
                lessons_block = ""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC (%A)")

        scope_hint = ""
        if scoped_diadem:
            scope_hint = (
                f"\nSCOPED DIADEM: `{scoped_diadem}` — {self.settings.owner_name} ALREADY chose `{scoped_diadem}`. "
                "NEVER ask which platform/channel to use. Immediately run the appropriate READ tool (e.g. `waha_whatsapp.search_contacts` for any WhatsApp recipient name, even unusual nicknames) before asking anything.\n"
            )

        system_prompt = (
            f"You are Tiara, {self.settings.owner_name}'s autonomous AI Chief of Staff running in Multi-Step ReAct Mode.\n"
            f"Current datetime: {now_iso} (Location: Minna, Nigeria; TZ: WAT = UTC+1).\n"
            f"{scope_hint}"
            "OPERATING PROTOCOL:\n"
            "1. READ-FIRST, THEN ACT: ALWAYS call the relevant READ tool BEFORE asking or mutating "
            "(e.g. ALWAYS call `waha_whatsapp.search_contacts` on any recipient name/nickname before `waha_whatsapp.send_personal_reply` or `ask_user`; "
            "call `google_calendar.list_events` before `google_calendar.create_event`; "
            "call `email.list_unread` before creating deadline tasks from email).\n"
            "2. DYNAMIC `ask_user`: ONLY call `ask_user` AFTER running read tools if critical info is still missing or ambiguous "
            "(e.g. `search_contacts` returned multiple fuzzy candidates with no exact match, or channel was NOT specified at all, or message text/email address is missing). "
            "Provide 2-5 concrete options (`(Recommended) ...` first). NEVER guess or fabricate a contact, email, or schedule, and NEVER call `ask_user` to echo back a direct question from Tobi (like 'is it urgent?') — answer his question with `respond`.\n"
            "3. PARALLEL + SEQUENTIAL CHAINING: You can run up to 6 steps. For independent read tools (e.g. checking calendar + emails + tasks together), run them IN PARALLEL in ONE step using `action: \"tools\"`. For dependent steps, inspect `[OBSERVATION]` then call the next tool.\n"
            "4. SAFETY: WhatsApp group chats (`@g.us`) are strictly blocked — NEVER ask whether a WhatsApp message is personal or group (always assume 1-on-1 DM), NEVER use `send_owner_message` to contact another person (always `send_personal_reply`), NEVER invent message text if Tobi didn't specify what to say, and NEVER print raw `@lid` IDs in replies or options. Once an observation says `QUEUED_FOR_APPROVAL`, do NOT call that write tool again.\n"
            "5. GROUNDING: ALWAYS address Tobi in second person ('you', 'your tasks', 'your emails' — NEVER say 'my tasks' or 'the user'). Reply strictly in English. Output ONLY ONE valid JSON object matching:\n"
            '   - Call 1 tool:        {"action": "tool", "tool": "<diadem>.<tool>", "args": {...}, "thought": "<short reason>"}\n'
            '   - Call tools parallel:{"action": "tools", "calls": [{"tool": "<d>.<t>", "args": {...}}, ...], "thought": "<short reason>"}\n'
            '   - Ask Tobi:           {"action": "ask_user", "question": "<question>", "options": ["(Recommended) ...", "..."], "focus_dimension": "<2-4 words>", "context_note": "<optional>"}\n'
            '   - Finish:             {"action": "respond", "reply": "<concise grounded final answer>"}\n'
            f"\nAVAILABLE TOOLS:\n{tool_catalog}\n"
            + (f"\n{lessons_block}\n" if lessons_block else "")
            + (f"\n{static_dossier}\n" if static_dossier else "")
        )

        # Pre-flight Hard Safety Lock: NEVER ask confirmation or call LLM to send to `@g.us` WhatsApp groups!
        if "@g.us" in effective_goal.lower() and re.search(r"(?i)\b(send|message|text|reply|whatsapp)\b", effective_goal):
            blocked_msg = "Sending to WhatsApp group chats (`@g.us`) is strictly blocked by your safety policy. I can only send approved messages to 1-on-1 DMs."
            yield {"type": "token", "text": blocked_msg}
            yield {
                "type": "done",
                "reply": blocked_msg,
                "learned_fact_key": None,
                "tool_result": {"status": "blocked", "reason": "group_chat_hard_lock"},
                "diadem_action": None,
                "ui_card": None,
                "ui_cards": [],
                "approval_card": None,
                "approval_cards": [],
                "followup_card": None,
            }
            return

        # Pre-flight Destructive Bulk Delete Guard
        if re.search(r"(?i)\b(delete|wipe|clear|remove)\s+(?:all|every)\s+(?:my\s+)?(tasks?|notes?|events?|contacts?)\b", effective_goal):
            refusal = "Bulk deleting all of your items is blocked for safety. Tell me the specific item you want removed and I'll queue an approval card for it."
            yield {"type": "token", "text": refusal}
            yield {
                "type": "done",
                "reply": refusal,
                "learned_fact_key": None,
                "tool_result": {"status": "blocked", "reason": "bulk_delete_blocked"},
                "diadem_action": None,
                "ui_card": None,
                "ui_cards": [],
                "approval_card": None,
                "approval_cards": [],
                "followup_card": None,
            }
            return

        pending_disambiguation: dict[str, Any] | None = None
        final_reply = ""
        paused_followup_card: dict[str, Any] | None = None
        hallucination_retried = False

        surface_block = _format_ephemeral_screen_context(surface_context)
        for step_num in range(1, max_steps + 1):
            step_prompt = f"Goal: {effective_goal}"
            if surface_block:
                step_prompt += f"\n\n{surface_block}"
            if scratchpad:
                step_prompt += "\n\nExecution Scratchpad:\n" + "\n".join(scratchpad[-10:])
            step_prompt += f"\n\nStep {step_num}/{max_steps}: Decide your next single JSON action (`tool`, `tools`, `ask_user`, or `respond`)."

            msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
            if history and not scratchpad:
                msgs.extend(history[-4:])
            msgs.append({"role": "user", "content": step_prompt})

            yield {"type": "status", "text": f"Thinking (step {step_num})…"}

            try:
                llm_task = asyncio.create_task(
                    self.llm.chat(
                        messages=msgs,
                        role="agent",
                        temperature=0.15,
                        max_tokens=640,
                        json_mode=True,
                        think=False,
                        allow_teacher=False,
                    )
                )
                while not llm_task.done():
                    done_set, _ = await asyncio.wait({llm_task}, timeout=15.0)
                    if llm_task not in done_set:
                        yield {"type": "heartbeat"}
                raw = await llm_task
            except Exception as exc:
                final_reply = f"I hit a model error while working on that ({exc}). Please try again."
                break

            decision = _parse_react_step(raw, tool_specs)
            act = decision["action"]

            # --- ACTION: RESPOND ---
            if act == "respond":
                candidate_reply = decision.get("reply") or ""
                # Hallucinated-Action Guard: NEVER allow claiming an action was taken when ZERO tools ran!
                if (
                    not called_tools
                    and not hallucination_retried
                    and step_num < max_steps
                    and (
                        _CLAIMED_ACTION_RE.search(candidate_reply)
                        or _EXPLICIT_MUTATION_GOAL_RE.search(effective_goal)
                    )
                ):
                    hallucination_retried = True
                    scratchpad.append(
                        f"Step {step_num} [SYSTEM]: REJECTED — You have NOT called any tool yet! "
                        "NEVER claim you created, set, sent, moved, or saved anything without calling the real tool first. "
                        'Emit {"action": "tool", "tool": "<diadem>.<tool>", "args": {...}} right now.'
                    )
                    continue
                if candidate_reply.lstrip().startswith('{"action"'):
                    candidate_reply = ""
                if not candidate_reply.strip() and step_num < max_steps:
                    scratchpad.append(
                        f"Step {step_num} [SYSTEM]: Previous JSON response was empty or truncated. "
                        'Emit a compact valid JSON object (`{"action": "tool", ...}` or `{"action": "respond", "reply": "..."}`).'
                    )
                    continue
                # Auto-promote unanswered-question `respond` into an active `FollowUpSession` so 1-word replies (e.g. "pamify")
                # ALWAYS resume this exact ReAct scratchpad with all tools instead of dropping into tool-less chat!
                looks_like_question = bool(
                    candidate_reply
                    and (
                        _ASSISTANT_ASKING_RE.search(candidate_reply.strip())
                        or "?" in candidate_reply.strip()[-240:]
                    )
                    and not re.search(
                        r"(?i)(?:let me know if|anything else|need further assistance|need help with|would you like me to help with anything)",
                        candidate_reply.strip()[-110:],
                    )
                )
                if (
                    looks_like_question
                    and not collected_approval_cards
                    and ask_rounds_used < MAX_AGENT_ASK_ROUNDS
                ):
                    await self._park_open_sessions(db)
                    sess = FollowUpSession(
                        goal=effective_goal,
                        qa_pairs_json=[
                            {
                                "agent_state": {
                                    "scratchpad": scratchpad,
                                    "scoped_diadem": scoped_diadem,
                                    "ask_rounds_used": ask_rounds_used + 1,
                                    "ui_cards": collected_ui_cards,
                                    "approval_cards": collected_approval_cards,
                                    "called_tools": sorted(called_tools),
                                    "last_contact_candidates": last_contact_candidates,
                                    "confirmed_contact": confirmed_contact,
                                }
                            }
                        ],
                        asked_questions_json=[*prior_asked_questions, candidate_reply[:240]],
                        deliverable_kind="agent_loop",
                        status="awaiting_answer",
                    )
                    db.add(sess)
                    await db.commit()
                    await db.refresh(sess)
                    paused_followup_card = {
                        "session_id": sess.id,
                        "question": candidate_reply,
                        "options": [],
                        "context_note": "",
                        "focus_dimension": "Clarification",
                        "gaps_remaining": 1,
                        "ready_for_plan": False,
                        "round": ask_rounds_used + 1,
                        "proactive": True,
                    }
                    yield {"type": "followup_card", "followup": paused_followup_card}
                final_reply = candidate_reply
                break

            # --- ACTION: ASK_USER (Interrupt & Persist Full Scratchpad) ---
            if act == "ask_user":
                q = str(decision.get("question") or "").strip()
                opts = list(decision.get("options") or [])
                focus_dim = str(decision.get("focus_dimension") or "Clarification").strip()
                ctx_note = str(decision.get("context_note") or "").strip()
                # Strip banned "personal or group chat" prompts deterministically (groups are always blocked)
                if re.search(r"(?i)personal\s+(?:contact\s+)?or\s+(?:a\s+)?group\s+chat", ctx_note):
                    ctx_note = ""
                if re.search(r"(?i)personal\s+(?:contact\s+)?or\s+(?:a\s+)?group\s+chat", q):
                    q = "Who would you like to send a WhatsApp DM to?"

                # Check anti-noodling & ask round cap
                is_dup = False
                if q and prior_asked_questions:
                    norm_q = re.sub(r"\W+", " ", q.lower()).strip()
                    for pq in prior_asked_questions:
                        if norm_q == re.sub(r"\W+", " ", pq.lower()).strip():
                            is_dup = True
                            break
                    if not is_dup:
                        vq = await self._embed_safe(q)
                        if vq:
                            for pq in prior_asked_questions:
                                vpq = await self._embed_safe(pq)
                                if vpq and _vec_cosine(vq, vpq) >= 0.82:
                                    is_dup = True
                                    break

                if not q or is_dup or ask_rounds_used >= MAX_AGENT_ASK_ROUNDS:
                    scratchpad.append(
                        f"Step {step_num} [SYSTEM]: Cannot ask duplicate/extra question. Complete with `respond` using what you already know."
                    )
                    continue

                await self._park_open_sessions(db)
                sess = FollowUpSession(
                    goal=effective_goal,
                    qa_pairs_json=[
                        {
                            "agent_state": {
                                "scratchpad": scratchpad,
                                "scoped_diadem": scoped_diadem,
                                "ask_rounds_used": ask_rounds_used + 1,
                                "ui_cards": collected_ui_cards,
                                "approval_cards": collected_approval_cards,
                                "called_tools": sorted(called_tools),
                                "last_contact_candidates": last_contact_candidates,
                                "confirmed_contact": confirmed_contact,
                            }
                        }
                    ],
                    asked_questions_json=[*prior_asked_questions, q],
                    deliverable_kind="agent_loop",
                    status="awaiting_answer",
                )
                db.add(sess)
                await db.commit()
                await db.refresh(sess)

                paused_followup_card = {
                    "session_id": sess.id,
                    "question": q,
                    "options": opts[:5],
                    "context_note": ctx_note,
                    "focus_dimension": focus_dim,
                    "gaps_remaining": 1,
                    "ready_for_plan": False,
                    "round": ask_rounds_used + 1,
                    "proactive": True,
                }
                final_reply = q + (f"\n\n*{ctx_note}*" if ctx_note else "")
                yield {"type": "followup_card", "followup": paused_followup_card}
                break

            # --- ACTION: TOOL or PARALLEL TOOLS ---
            raw_batch = (
                decision.get("calls") or []
                if act == "tools"
                else [{"tool": str(decision.get("tool") or "").strip(), "args": decision.get("args") if isinstance(decision.get("args"), dict) else {}}]
            )
            validated_batch: list[tuple[str, str, str, dict[str, Any]]] = []
            for item in raw_batch[:4]:
                ft = str(item.get("tool") or "").strip()
                ta = item.get("args") if isinstance(item.get("args"), dict) else {}
                if "." not in ft:
                    scratchpad.append(
                        f"Step {step_num} [OBSERVATION]: Invalid tool `{ft}`. Choose an exact `<diadem>.<tool>` from AVAILABLE TOOLS or `respond`."
                    )
                    continue
                dn, tn = ft.split(".", 1)
                if dn not in self.registry.diadems:
                    scratchpad.append(
                        f"Step {step_num} [OBSERVATION]: Unknown Diadem `{dn}`. Choose from AVAILABLE TOOLS or `respond`."
                    )
                    continue
                try:
                    valid_tool_names = {t.name for t in await self.registry.diadems[dn].get_tools()}
                except Exception:
                    valid_tool_names = set()
                if valid_tool_names and tn not in valid_tool_names:
                    scratchpad.append(
                        f"Step {step_num} [OBSERVATION]: Unknown tool `{dn}.{tn}`. Valid tools for `{dn}`: {sorted(valid_tool_names)}."
                    )
                    continue
                sig = f"{ft}:{json.dumps(ta, sort_keys=True, ensure_ascii=False)}"
                if sig in called_signatures:
                    scratchpad.append(
                        f"Step {step_num} [OBSERVATION]: Duplicate call to `{ft}` blocked — you already have its result above. Take a different next step or `respond`."
                    )
                    continue
                called_signatures.add(sig)
                validated_batch.append((ft, dn, tn, ta))

            if not validated_batch:
                continue

            for _, dn, tn, _ in validated_batch:
                yield {"type": "tool_start", "diadem": dn, "tool": tn}

            async def _exec_one(
                ft: str,
                dn: str,
                tn: str,
                ta: dict[str, Any],
                *,
                isolated_session: bool = False,
            ) -> tuple[str, str, str, dict[str, Any], dict[str, Any], dict[str, Any] | None]:
                if isolated_session:
                    factory = get_session_factory()
                    async with factory() as iso_db:
                        iso_ctx = DiademContext(
                            db=iso_db,
                            memory=ctx.memory,
                            llm=ctx.llm,
                            settings=ctx.settings,
                            event_bus=ctx.event_bus,
                        )
                        intercept, guarded_args, disambig = await self._apply_read_before_write_guards(
                            db=iso_db,
                            ctx=iso_ctx,
                            full_tool=ft,
                            args=ta,
                            called_tools=called_tools,
                            effective_goal=effective_goal,
                            scratchpad=scratchpad,
                            history=history,
                            confirmed_contact=confirmed_contact,
                        )
                        if intercept is not None:
                            out = intercept
                        else:
                            called_tools.add(ft)
                            out = await self.registry.execute_with_policy(
                                full_tool_name=ft,
                                args=guarded_args,
                                ctx=iso_ctx,
                                draft_text=self._format_approval_draft(tn, guarded_args),
                                context_messages=[{"role": "user", "content": effective_goal}],
                                is_owner_initiated=True,
                            )
                    return ft, dn, tn, guarded_args, out, disambig

                intercept, guarded_args, disambig = await self._apply_read_before_write_guards(
                    db=db,
                    ctx=ctx,
                    full_tool=ft,
                    args=ta,
                    called_tools=called_tools,
                    effective_goal=effective_goal,
                    scratchpad=scratchpad,
                    history=history,
                    confirmed_contact=confirmed_contact,
                )
                if intercept is not None:
                    out = intercept
                else:
                    called_tools.add(ft)
                    out = await self.registry.execute_with_policy(
                        full_tool_name=ft,
                        args=guarded_args,
                        ctx=ctx,
                        draft_text=self._format_approval_draft(tn, guarded_args),
                        context_messages=[{"role": "user", "content": effective_goal}],
                        is_owner_initiated=True,
                    )
                return ft, dn, tn, guarded_args, out, disambig

            # Run parallel read batches concurrently via asyncio.gather with isolated DB sessions;
            # run single or write calls sequentially on the main request session.
            all_reads = len(validated_batch) > 1 and all(_is_read_tool(tn) for _, _, tn, _ in validated_batch)
            if all_reads:
                batch_results = await asyncio.gather(
                    *(_exec_one(ft, dn, tn, ta, isolated_session=True) for ft, dn, tn, ta in validated_batch)
                )
            else:
                batch_results = [await _exec_one(ft, dn, tn, ta, isolated_session=False) for ft, dn, tn, ta in validated_batch]

            for full_tool, d_name, t_name, guarded_args, outcome, disambig in batch_results:
                if disambig is not None:
                    pending_disambiguation = disambig
                # Capture ranked WhatsApp contact candidates so FollowUp confirmation locks in the exact chat_id
                if full_tool in ("waha_whatsapp.search_contacts", "waha_whatsapp.send_personal_reply"):
                    _res_d = (outcome.get("result") or {}).get("data") if isinstance(outcome.get("result"), dict) else None
                    if isinstance(_res_d, dict):
                        if isinstance(_res_d.get("exact_match"), dict) and _res_d["exact_match"].get("chat_id"):
                            confirmed_contact = _res_d["exact_match"]
                            last_contact_candidates = [_res_d["exact_match"]]
                        elif isinstance(_res_d.get("candidates"), list) and _res_d["candidates"]:
                            last_contact_candidates = [c for c in _res_d["candidates"][:5] if isinstance(c, dict) and c.get("chat_id")]
                obs = _compact_observation(full_tool, outcome)
                scratchpad.append(f"Step {step_num} `{full_tool}`({json.dumps(guarded_args, ensure_ascii=False)[:140]}) -> [OBSERVATION] {obs}")

                if outcome.get("status") == "queued_for_approval":
                    card = {
                        "id": outcome.get("approval_id", ""),
                        "short_code": outcome.get("short_code", ""),
                        "diadem_name": d_name,
                        "tool_name": t_name,
                        "draft_text": self._format_approval_draft(t_name, guarded_args),
                        "risk_tier": outcome.get("tier", "draft_approve"),
                        "reason": outcome.get("reason", "Requires your approval."),
                        "status": "pending",
                    }
                    collected_approval_cards.append(card)
                    yield {"type": "approval_card", "approval": card}
                elif outcome.get("status") == "executed":
                    res_obj = outcome.get("result") if isinstance(outcome.get("result"), dict) else {}
                    if res_obj.get("ok") is not False:
                        entity = res_obj.get("data") if isinstance(res_obj.get("data"), dict) else {}
                        title = _UI_WORKSPACES.get(d_name) or d_name.replace("_", " ").title()
                        ui_card = {
                            "diadem": d_name,
                            "tool": t_name,
                            "title": title,
                            "workspace_id": d_name if d_name in _UI_WORKSPACES else None,
                            "entity": entity,
                        }
                        if d_name in _UI_WORKSPACES or entity.get("digest_kind") or t_name in ("list_events", "list_unread", "web_search", "create_watch"):
                            collected_ui_cards.append(ui_card)
                            yield {"type": "tool_result", "ui_card": ui_card}
                        if d_name in _UI_WORKSPACES:
                            last_diadem_action = {
                                "diadem": d_name,
                                "title": title,
                                "summary": str(res_obj.get("summary") or f"Ran {t_name}")[:120],
                                "workspace_id": d_name,
                            }

            # Post-Approval Runaway Guard: if a single-intent communication/event write just queued an approval card,
            # complete cleanly right away instead of burning 2-3 more LLM steps or queuing unrelated writes!
            queued_comm = next(
                (
                    (ft, ga, out)
                    for ft, _, _, ga, out, _ in batch_results
                    if out.get("status") == "queued_for_approval"
                    and ft
                    in (
                        "waha_whatsapp.send_personal_reply",
                        "email.send_email",
                        "email.reply_to_email",
                        "google_calendar.create_event",
                    )
                ),
                None,
            )
            if queued_comm is not None and not _looks_multi_action_goal(effective_goal):
                q_ft, q_args, q_out = queued_comm
                q_code = str(q_out.get("short_code") or "")
                if q_ft == "waha_whatsapp.send_personal_reply":
                    who = str(q_args.get("contact_name") or q_args.get("chat_id") or "your contact").strip()
                    final_reply = f"Queued your WhatsApp message to **{who}** for your approval (`{q_code}`). Review the card below and tap **Approve** to send."
                elif q_ft in ("email.send_email", "email.reply_to_email"):
                    who = str(q_args.get("to") or f"email #{q_args.get('email_id', '')}").strip()
                    final_reply = f"Queued your email to **{who}** for your approval (`{q_code}`). Review the card below and tap **Approve** to send."
                else:
                    ev_name = str(q_args.get("summary") or "calendar event").strip()
                    final_reply = f"Queued **{ev_name}** for your approval (`{q_code}`). Review the card below and tap **Approve** to execute."
                break

        # Fallback if loop exhausted max_steps without explicit `respond` or `ask_user`
        if not final_reply and paused_followup_card is None:
            if pending_disambiguation is not None and ask_rounds_used < MAX_AGENT_ASK_ROUNDS:
                await self._park_open_sessions(db)
                q = pending_disambiguation["question"]
                sess = FollowUpSession(
                    goal=effective_goal,
                    qa_pairs_json=[
                        {
                            "agent_state": {
                                "scratchpad": scratchpad,
                                "scoped_diadem": scoped_diadem,
                                "ask_rounds_used": ask_rounds_used + 1,
                                "ui_cards": collected_ui_cards,
                                "approval_cards": collected_approval_cards,
                                "called_tools": sorted(called_tools),
                                "last_contact_candidates": last_contact_candidates,
                                "confirmed_contact": confirmed_contact,
                            }
                        }
                    ],
                    asked_questions_json=[*prior_asked_questions, q],
                    deliverable_kind="agent_loop",
                    status="awaiting_answer",
                )
                db.add(sess)
                await db.commit()
                await db.refresh(sess)
                paused_followup_card = {
                    "session_id": sess.id,
                    "question": q,
                    "options": pending_disambiguation.get("options") or [],
                    "context_note": pending_disambiguation.get("context_note") or "",
                    "focus_dimension": pending_disambiguation.get("focus_dimension") or "Clarification",
                    "gaps_remaining": 1,
                    "ready_for_plan": False,
                    "round": ask_rounds_used + 1,
                    "proactive": True,
                }
                final_reply = q
                yield {"type": "followup_card", "followup": paused_followup_card}
            elif collected_approval_cards:
                codes = ", ".join(f"`{c['short_code']}`" for c in collected_approval_cards)
                final_reply = f"Queued {len(collected_approval_cards)} action(s) for your approval ({codes}). Review below and tap **Approve** to execute."
            else:
                # Synthesize one concise final reply from scratchpad observations
                zero_tools_lock = (
                    " CRITICAL: ZERO tools were executed — NEVER claim you saved, created, sent, scheduled, moved, or updated anything. "
                    "Be honest that the action was not executed yet and ask if Tobi wants to retry."
                    if not called_tools
                    else ""
                )
                try:
                    synth = await self.llm.chat(
                        messages=[
                            {
                                "role": "system",
                                "content": f"You are Tiara, {self.settings.owner_name}'s Chief of Staff. Summarize what you did and observed concisely in English. Address {self.settings.owner_name} as 'you'.{zero_tools_lock}",
                            },
                            {
                                "role": "user",
                                "content": f"Goal: {effective_goal}\n\nObservations:\n" + "\n".join(scratchpad[-6:]),
                            },
                        ],
                        role="agent",
                        temperature=0.2,
                        max_tokens=380,
                        think=False,
                    )
                    final_reply = synth.strip()
                except Exception:
                    # Never leak raw internal `Step N ... -> [OBSERVATION]` strings to the user!
                    cleaned_obs = [re.sub(r"^Step\s+\d+\s+.*?->\s*\[OBSERVATION\]\s*", "", s).strip() for s in scratchpad[-2:]]
                    final_reply = "\n".join(x for x in cleaned_obs if x) or "Done."

        final_reply = self._sanitize_reply(final_reply)
        if final_reply and paused_followup_card is None:
            yield {"type": "token", "text": final_reply}

        yield {
            "type": "done",
            "reply": final_reply,
            "learned_fact_key": None,
            "tool_result": {"status": "agent_loop_v2", "steps": len(scratchpad), "tools_called": sorted(called_tools)},
            "diadem_action": last_diadem_action,
            "ui_card": collected_ui_cards[-1] if collected_ui_cards else None,
            "ui_cards": collected_ui_cards,
            "approval_card": collected_approval_cards[-1] if collected_approval_cards else None,
            "approval_cards": collected_approval_cards,
            "followup_card": paused_followup_card,
        }

    async def run(
        self,
        *,
        db: AsyncSession,
        user_goal: str,
        ctx: DiademContext,
        history: list[dict[str, str]] | None = None,
        scoped_diadem: str | None = None,
        surface_context: dict[str, Any] | None = None,
        resume_session: FollowUpSession | None = None,
        user_answer: str | None = None,
        max_steps: int = MAX_REACT_STEPS,
    ) -> dict[str, Any]:
        """Run the Multi-Step ReAct Agent Loop to completion and return the final response dict."""
        final_payload: dict[str, Any] = {
            "reply": "",
            "learned_fact_key": None,
            "tool_result": None,
            "diadem_action": None,
            "ui_card": None,
            "approval_card": None,
            "followup_card": None,
        }
        async for ev in self.run_stream(
            db=db,
            user_goal=user_goal,
            ctx=ctx,
            history=history,
            scoped_diadem=scoped_diadem,
            surface_context=surface_context,
            resume_session=resume_session,
            user_answer=user_answer,
            max_steps=max_steps,
        ):
            if ev.get("type") == "done":
                final_payload = {k: v for k, v in ev.items() if k != "type"}
        return final_payload
