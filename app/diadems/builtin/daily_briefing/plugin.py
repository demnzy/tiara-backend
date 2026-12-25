"""Unified Chief-of-Staff Daily Briefing Diadem aggregating Calendar, Tasks, Email, WhatsApp, Approvals & Signal Alerts."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import re
from typing import Any

from sqlalchemy import select

from app.db.models import ApprovalItem, MessageLog, Note, Task
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec

_WAT = timezone(timedelta(hours=1))  # Africa/Lagos (UTC+1)


class DailyBriefingDiadem(BaseDiadem):
    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="compile_briefing",
                description="Compile Tobi's unified Chief-of-Staff briefing across Google Calendar, overdue/today tasks, unread emails, WhatsApp DMs, approvals, and Signal Sniper alerts.",
                input_schema={"type": "object", "properties": {}},
                default_tier=self.get_tool_default_tier("compile_briefing"),
            )
        ]

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        if tool_name != "compile_briefing":
            return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")

        now_wat = datetime.now(_WAT)
        today_date = now_wat.date()
        since_24h = datetime.now(timezone.utc) - timedelta(hours=24)

        tasks = (
            await ctx.db.execute(select(Task).where(Task.status == "pending").order_by(Task.due_at.asc()).limit(20))
        ).scalars().all()
        approvals = (
            await ctx.db.execute(select(ApprovalItem).where(ApprovalItem.status == "pending").order_by(ApprovalItem.created_at.desc()).limit(10))
        ).scalars().all()
        notes = (
            await ctx.db.execute(select(Note).order_by(Note.created_at.desc()).limit(5))
        ).scalars().all()
        wa_rows = (
            await ctx.db.execute(
                select(MessageLog)
                .where(MessageLog.channel == "waha_personal", MessageLog.direction == "inbound", MessageLog.created_at >= since_24h)
                .order_by(MessageLog.created_at.desc())
                .limit(10)
            )
        ).scalars().all()

        # Fetch live Google Calendar & unread Emails concurrently (gracefully skipped if unconnected)
        async def _fetch_gcal() -> list[dict[str, Any]]:
            try:
                from app.diadems.builtin.google_calendar.plugin import GoogleCalendarDiadem

                gcal = GoogleCalendarDiadem()
                g_res = await gcal.execute_tool("list_events", {"days_ahead": 1, "max_results": 6}, ctx)
                if g_res.ok and isinstance(g_res.data, dict):
                    return list(g_res.data.get("events") or [])
            except Exception:
                pass
            return []

        async def _fetch_email() -> list[dict[str, Any]]:
            try:
                from app.diadems.builtin.email.plugin import EmailDiadem

                mail_d = EmailDiadem()
                m_res = await mail_d.execute_tool("list_unread", {"limit": 5}, ctx)
                if m_res.ok and isinstance(m_res.data, dict):
                    return list(m_res.data.get("emails") or [])
            except Exception:
                pass
            return []

        cal_events, unread_emails = await asyncio.gather(_fetch_gcal(), _fetch_email())

        overdue_tasks: list[Task] = []
        today_tasks: list[Task] = []
        upcoming_tasks: list[Task] = []
        for t in tasks:
            if t.due_at is None:
                upcoming_tasks.append(t)
            else:
                dt_wat = (t.due_at if t.due_at.tzinfo else t.due_at.replace(tzinfo=timezone.utc)).astimezone(_WAT)
                if dt_wat.date() < today_date:
                    overdue_tasks.append(t)
                elif dt_wat.date() == today_date:
                    today_tasks.append(t)
                else:
                    upcoming_tasks.append(t)

        today_str = now_wat.strftime("%a %b %d, %Y")
        greeting = "Good morning" if now_wat.hour < 12 else ("Good afternoon" if now_wat.hour < 17 else "Good evening")
        sections: list[str] = [f"## {greeting} {ctx.settings.owner_name} — Tiara Briefing ({today_str})"]

        if cal_events:
            cal_lines = [f"- **{e['summary']}** — {e.get('start_display') or e.get('start', '')}" for e in cal_events[:6]]
            sections.append(f"### Today's Calendar ({len(cal_events)})\n" + "\n".join(cal_lines))

        if overdue_tasks or today_tasks:
            t_lines = [
                f"- **[OVERDUE · {t.priority.upper()}]** {t.title}" for t in overdue_tasks[:5]
            ] + [
                f"- **[{t.priority.upper()}]** {t.title} ({t.due_at.astimezone(_WAT).strftime('%I:%M %p') if t.due_at else 'today'})"
                for t in today_tasks[:6]
            ]
            sections.append(f"### Priority Tasks Today ({len(overdue_tasks) + len(today_tasks)})\n" + "\n".join(t_lines))
        elif upcoming_tasks:
            u_lines = [f"- **[{t.priority.upper()}]** {t.title}" for t in upcoming_tasks[:5]]
            sections.append(f"### Upcoming Tasks ({len(upcoming_tasks)})\n" + "\n".join(u_lines))
        else:
            sections.append("### Tasks\n- Clear schedule — no pending tasks.")

        if unread_emails:
            e_lines = [f"- **{e['subject']}** — *{e['from']}*" for e in unread_emails[:4]]
            sections.append(f"### Unread Emails ({len(unread_emails)})\n" + "\n".join(e_lines))

        # Filter out WhatsApp status broadcasts/newsletters and resolve raw @lid/@c.us JIDs to real names
        clean_wa = [
            m
            for m in wa_rows
            if not str(m.sender or "").endswith(("@broadcast", "@newsletter")) and str(m.sender or "") != "status@broadcast"
        ]
        if clean_wa:
            name_map: dict[str, str] = {}
            try:
                from app.diadems.builtin.waha_whatsapp.plugin import WAHAWhatsAppDiadem

                waha = WAHAWhatsAppDiadem()
                name_map = await waha._build_jid_name_map(ctx)
            except Exception:
                name_map = {}
            wa_lines: list[str] = []
            for m in clean_wa[:4]:
                raw_s = str(m.sender or "").strip()
                disp = name_map.get(raw_s) or name_map.get(raw_s.split("@", 1)[0])
                if not disp:
                    if raw_s.endswith("@lid"):
                        disp = "WhatsApp DM"
                    elif raw_s.endswith("@c.us") and raw_s.split("@", 1)[0].isdigit():
                        disp = f"+{raw_s.split('@', 1)[0]}"
                    else:
                        disp = re.sub(r"@(?:lid|c\.us|g\.us)$", "", raw_s) or "Contact"
                wa_lines.append(f"- **{disp}**: \"{' '.join(m.content.split())[:100]}\"")
            sections.append(f"### Recent WhatsApp Activity ({len(clean_wa)})\n" + "\n".join(wa_lines))

        if approvals:
            a_lines = [f"- **`{a.short_code}`** {a.diadem_name}.{a.tool_name} ({a.risk_tier}): {a.draft_text[:80]}" for a in approvals[:5]]
            sections.append(f"### Waiting for Your Approval ({len(approvals)})\n" + "\n".join(a_lines))

        signal_notes = [n for n in notes if "signal_sniper" in (n.tags or [])]
        if signal_notes:
            s_lines = [f"- **{n.title}**" for n in signal_notes[:3]]
            sections.append(f"### Signal Sniper Alerts ({len(signal_notes)})\n" + "\n".join(s_lines))

        briefing_text = "\n\n".join(sections)
        return ToolResult(
            ok=True,
            data={
                "briefing": briefing_text,
                "calendar_events": len(cal_events),
                "pending_tasks": len(tasks),
                "unread_emails": len(unread_emails),
                "whatsapp_messages": len(wa_rows),
                "pending_approvals": len(approvals),
                "recent_notes": len(notes),
            },
            summary=briefing_text,
        )
