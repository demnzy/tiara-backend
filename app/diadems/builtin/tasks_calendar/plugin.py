"""Tasks, Deadlines & Calendar Diadem with natural due-date parsing, subtasks, and live mutations."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, select

from app.db.models import Task
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec

_WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}


_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


_WAT = timezone(timedelta(hours=1))  # Africa/Lagos (UTC+1)


def _next_recurrence_dt(current: datetime | None, rrule: str | None) -> datetime | None:
    """Spawn the next due datetime for DAILY, WEEKDAY (BYDAY=MO..FR), WEEKLY, or MONTHLY recurrence rules."""
    if not rrule:
        return None
    rule = rrule.upper()
    base = current or datetime.now(_WAT)
    if "MO,TU,WE,TH,FR" in rule or "WEEKDAY" in rule:
        nxt = base + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        return nxt
    if "DAILY" in rule:
        return base + timedelta(days=1)
    if "WEEKLY" in rule:
        return base + timedelta(weeks=1)
    if "MONTHLY" in rule:
        month = base.month + 1
        year = base.year + (1 if month > 12 else 0)
        month = 1 if month > 12 else month
        day = min(base.day, 28)
        return base.replace(year=year, month=month, day=day)
    return None


def parse_due_datetime(due_iso: str | None = None, due_text: str | None = None) -> datetime | None:
    """Parse ISO-8601, calendar dates ('Dec 20', '2026-12-20', '20/12/2026'), or natural deadlines in WAT."""
    for candidate in (due_iso, due_text):
        if candidate:
            try:
                raw_c = candidate.strip()
                if re.match(r"^\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?)?", raw_c):
                    dt = datetime.fromisoformat(raw_c.replace("Z", "+00:00"))
                    if dt.hour == 0 and dt.minute == 0 and len(raw_c) == 10:
                        dt = dt.replace(hour=17, minute=0)
                    return dt if dt.tzinfo else dt.replace(tzinfo=_WAT)
            except ValueError:
                pass

    if not due_text:
        return None
    low = due_text.strip().lower()
    now = datetime.now(_WAT)

    m_in = re.search(r"in\s+(\d+)\s+(minute|min|hour|hr|day|week|wk)s?", low)
    if m_in:
        amt = int(m_in.group(1))
        unit = m_in.group(2)
        if unit.startswith("min"):
            return now + timedelta(minutes=amt)
        if unit.startswith(("hour", "hr")):
            return now + timedelta(hours=amt)
        if unit.startswith(("week", "wk")):
            return now + timedelta(weeks=amt)
        return now + timedelta(days=amt)

    base = now
    explicit_day = False

    # Calendar month-name formats: "Dec 20", "20 Dec 2026", "December 20th"
    m_mon1 = re.search(r"\b([a-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?\b", low)
    m_mon2 = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]{3,9})(?:,?\s*(\d{4}))?\b", low)
    if m_mon1 and m_mon1.group(1) in _MONTHS:
        mon = _MONTHS[m_mon1.group(1)]
        day = int(m_mon1.group(2))
        yr = int(m_mon1.group(3)) if m_mon1.group(3) else now.year
        try:
            cand = datetime(yr, mon, day, 17, 0, tzinfo=timezone.utc)
            if not m_mon1.group(3) and cand.date() < now.date():
                cand = cand.replace(year=yr + 1)
            base, explicit_day = cand, True
        except ValueError:
            pass
    elif m_mon2 and m_mon2.group(2) in _MONTHS:
        mon = _MONTHS[m_mon2.group(2)]
        day = int(m_mon2.group(1))
        yr = int(m_mon2.group(3)) if m_mon2.group(3) else now.year
        try:
            cand = datetime(yr, mon, day, 17, 0, tzinfo=timezone.utc)
            if not m_mon2.group(3) and cand.date() < now.date():
                cand = cand.replace(year=yr + 1)
            base, explicit_day = cand, True
        except ValueError:
            pass

    # Numeric DD/MM/YYYY or MM/DD/YYYY fallback
    if not explicit_day:
        m_num = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", low)
        if m_num:
            a, b = int(m_num.group(1)), int(m_num.group(2))
            yr_raw = m_num.group(3)
            yr = (2000 + int(yr_raw)) if yr_raw and len(yr_raw) == 2 else (int(yr_raw) if yr_raw else now.year)
            day, mon = (a, b) if a > 12 else (b, a) if b > 12 else (a, b)
            try:
                base = datetime(yr, mon, day, 17, 0, tzinfo=timezone.utc)
                explicit_day = True
            except ValueError:
                pass

    if not explicit_day:
        if "tomorrow" in low or "tmrw" in low:
            base = now + timedelta(days=1)
            explicit_day = True
        elif "today" in low or "tonight" in low:
            base = now
            explicit_day = True
        elif "next week" in low:
            base = now + timedelta(days=7)
            explicit_day = True
        else:
            for name, wd in _WEEKDAYS.items():
                if re.search(rf"\b{name}\b", low):
                    delta = (wd - now.weekday()) % 7
                    delta = 7 if delta == 0 else delta
                    base = now + timedelta(days=delta)
                    explicit_day = True
                    break

    m_time = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", low)
    if m_time:
        hr = int(m_time.group(1))
        mn = int(m_time.group(2) or 0)
        ampm = m_time.group(3)
        if ampm == "pm" and hr != 12:
            hr += 12
        elif ampm == "am" and hr == 12:
            hr = 0
        return base.replace(hour=hr, minute=mn, second=0, microsecond=0)

    if "tonight" in low:
        return base.replace(hour=20, minute=0, second=0, microsecond=0)
    if explicit_day:
        return base.replace(hour=17, minute=0, second=0, microsecond=0)
    return None


def serialize_task(t: Task) -> dict[str, Any]:
    return {
        "id": t.id,
        "title": t.title,
        "notes": t.notes or "",
        "priority": t.priority,
        "status": t.status,
        "due_at": t.due_at.isoformat() if t.due_at else None,
        "subtasks": list(t.subtasks or []),
    }


class TasksCalendarDiadem(BaseDiadem):
    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="create_task",
                description="Create a task/deadline with priority, subtasks, and optional reminders.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "notes": {"type": "string"},
                        "due_iso": {"type": "string"},
                        "due_text": {"type": "string"},
                        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        "subtasks": {"type": "array", "items": {"type": "object"}},
                        "reminders_min": {"type": "array", "items": {"type": "integer"}},
                        "recurrence_rrule": {"type": "string"},
                        "source_channel": {"type": "string"},
                    },
                    "required": ["title"],
                },
                default_tier=self.get_tool_default_tier("create_task"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="update_task",
                description="Update a task's title, due date, priority, notes, status, or subtasks.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string"},
                        "title": {"type": "string"},
                        "notes": {"type": "string"},
                        "due_iso": {"type": "string"},
                        "due_text": {"type": "string"},
                        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                        "status": {"type": "string", "enum": ["pending", "done", "cancelled"]},
                        "subtasks": {"type": "array", "items": {"type": "object"}},
                    },
                    "required": ["task_id"],
                },
                default_tier=self.get_tool_default_tier("create_task"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="list_tasks",
                description="List pending, completed, or all tasks sorted by due date.",
                input_schema={"type": "object", "properties": {"status": {"type": "string"}}},
                default_tier=self.get_tool_default_tier("list_tasks"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="search_tasks",
                description="Search tasks by keyword in title or notes.",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                default_tier=self.get_tool_default_tier("search_tasks"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="complete_task",
                description="Mark a task as completed by ID (automatically spawns next occurrence if recurring).",
                input_schema={"type": "object", "properties": {"task_id": {"type": "string"}}, "required": ["task_id"]},
                default_tier=self.get_tool_default_tier("complete_task"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="add_subtask",
                description="Append a subtask checklist item to an existing task.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}, "title": {"type": "string"}},
                    "required": ["task_id", "title"],
                },
                default_tier=self.get_tool_default_tier("add_subtask"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="toggle_subtask",
                description="Toggle a subtask's completion state by 0-based index.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}, "subtask_index": {"type": "integer"}},
                    "required": ["task_id", "subtask_index"],
                },
                default_tier=self.get_tool_default_tier("toggle_subtask"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="sync_to_google_calendar",
                description="Create a Google Calendar time-block event from an existing task's title and due date (approval-gated).",
                input_schema={"type": "object", "properties": {"task_id": {"type": "string"}}, "required": ["task_id"]},
                default_tier=self.get_tool_default_tier("sync_to_google_calendar"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="delete_task",
                description="Delete a task by ID.",
                input_schema={"type": "object", "properties": {"task_id": {"type": "string"}}, "required": ["task_id"]},
                default_tier=self.get_tool_default_tier("delete_task"),
            ),
        ]

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        if tool_name == "create_task":
            title = str(args.get("title", "")).strip()
            if not title:
                return ToolResult(ok=False, error="`title` is required.")
            due_at = parse_due_datetime(args.get("due_iso"), args.get("due_text"))
            reminders = [int(x) for x in args.get("reminders_min", [60])]
            subtasks = [
                {"title": str(s.get("title", "")).strip(), "done": bool(s.get("done", False))}
                for s in (args.get("subtasks") or [])
                if isinstance(s, dict) and str(s.get("title", "")).strip()
            ]
            task = Task(
                title=title,
                notes=str(args.get("notes", "")),
                due_at=due_at,
                priority=str(args.get("priority", "medium")),
                recurrence_rrule=args.get("recurrence_rrule"),
                reminder_offsets_min=reminders,
                subtasks=subtasks,
                source_channel=str(args.get("source_channel", "api")),
            )
            ctx.db.add(task)
            await ctx.db.commit()
            await ctx.db.refresh(task)
            if ctx.event_bus is not None:
                await ctx.event_bus.broadcast({"type": "task_created", **serialize_task(task)})
            return ToolResult(
                ok=True,
                data=serialize_task(task),
                summary=f"Created task '{task.title}' ({task.priority} priority).",
            )

        if tool_name == "update_task":
            task_id = str(args.get("task_id", ""))
            task = (await ctx.db.execute(select(Task).where(Task.id == task_id))).scalar_one_or_none()
            if task is None:
                return ToolResult(ok=False, error=f"Task {task_id!r} not found.")
            if args.get("title") is not None and str(args["title"]).strip():
                task.title = str(args["title"]).strip()
            if args.get("notes") is not None:
                task.notes = str(args["notes"])
            if args.get("priority") in ("low", "medium", "high"):
                task.priority = str(args["priority"])
            if args.get("status") in ("pending", "done", "cancelled"):
                task.status = str(args["status"])
            if args.get("due_iso") is not None or args.get("due_text") is not None:
                if args.get("due_text") == "" and not args.get("due_iso"):
                    task.due_at = None
                else:
                    parsed = parse_due_datetime(args.get("due_iso"), args.get("due_text"))
                    if parsed is not None:
                        task.due_at = parsed
            if args.get("subtasks") is not None:
                task.subtasks = [
                    {"title": str(s.get("title", "")).strip(), "done": bool(s.get("done", False))}
                    for s in args["subtasks"]
                    if isinstance(s, dict) and str(s.get("title", "")).strip()
                ]
            await ctx.db.commit()
            await ctx.db.refresh(task)
            return ToolResult(ok=True, data=serialize_task(task), summary=f"Updated task '{task.title}'.")

        if tool_name == "list_tasks":
            status = str(args.get("status", "pending"))
            stmt = select(Task)
            if status != "all":
                stmt = stmt.where(Task.status == status)
            rows = (await ctx.db.execute(stmt.order_by(Task.due_at.asc()))).scalars().all()
            items = [serialize_task(t) for t in rows]
            if not items:
                summary = f"No {status} tasks right now."
            else:
                lines = [
                    f"- **{t.title}** (`{t.priority}`"
                    + (f" · due {t.due_at.astimezone(_WAT).strftime('%b %d %I:%M %p')}" if t.due_at else "")
                    + ")"
                    for t in rows[:12]
                ]
                summary = f"### Tasks ({len(items)} {status})\n" + "\n".join(lines)
            return ToolResult(ok=True, data={"tasks": items}, summary=summary)

        if tool_name == "search_tasks":
            q = str(args.get("query", "")).strip().lower()
            if not q:
                return ToolResult(ok=False, error="`query` is required.")
            rows = (await ctx.db.execute(select(Task).order_by(Task.due_at.asc()))).scalars().all()
            matched = [t for t in rows if q in t.title.lower() or q in (t.notes or "").lower()]
            items = [serialize_task(t) for t in matched]
            if not items:
                return ToolResult(ok=True, data={"tasks": []}, summary=f"No tasks found matching **{q}**.")
            lines = [f"- **{t.title}** (`{t.status}` · `{t.priority}`)" for t in matched[:10]]
            return ToolResult(ok=True, data={"tasks": items}, summary=f"### Matching Tasks ({len(items)})\n" + "\n".join(lines))

        if tool_name == "complete_task":
            task_id = str(args.get("task_id", ""))
            task = (await ctx.db.execute(select(Task).where(Task.id == task_id))).scalar_one_or_none()
            if task is None:
                return ToolResult(ok=False, error=f"Task {task_id!r} not found.")
            task.status = "done"
            next_due = _next_recurrence_dt(task.due_at, task.recurrence_rrule)
            spawned_id = None
            if next_due is not None:
                next_task = Task(
                    title=task.title,
                    notes=task.notes,
                    due_at=next_due,
                    priority=task.priority,
                    recurrence_rrule=task.recurrence_rrule,
                    reminder_offsets_min=list(task.reminder_offsets_min or [60]),
                    subtasks=[{"title": s.get("title", ""), "done": False} for s in (task.subtasks or []) if isinstance(s, dict)],
                    source_channel=task.source_channel,
                )
                ctx.db.add(next_task)
                await ctx.db.flush()
                spawned_id = next_task.id
            await ctx.db.commit()
            data = serialize_task(task)
            if spawned_id:
                data["next_occurrence_id"] = spawned_id
                return ToolResult(
                    ok=True,
                    data=data,
                    summary=f"Marked **{task.title}** as done and scheduled the next recurring instance for {next_due.strftime('%b %d')}.",
                )
            return ToolResult(ok=True, data=data, summary=f"Marked **{task.title}** as done.")

        if tool_name == "add_subtask":
            task_id = str(args.get("task_id", ""))
            st_title = str(args.get("title", "")).strip()
            if not task_id or not st_title:
                return ToolResult(ok=False, error="`task_id` and `title` are required.")
            task = (await ctx.db.execute(select(Task).where(Task.id == task_id))).scalar_one_or_none()
            if task is None:
                return ToolResult(ok=False, error=f"Task {task_id!r} not found.")
            subs = list(task.subtasks or [])
            subs.append({"title": st_title, "done": False})
            task.subtasks = subs
            await ctx.db.commit()
            await ctx.db.refresh(task)
            return ToolResult(ok=True, data=serialize_task(task), summary=f"Added subtask **{st_title}** to **{task.title}**.")

        if tool_name == "toggle_subtask":
            task_id = str(args.get("task_id", ""))
            idx = int(args.get("subtask_index", -1))
            task = (await ctx.db.execute(select(Task).where(Task.id == task_id))).scalar_one_or_none()
            if task is None:
                return ToolResult(ok=False, error=f"Task {task_id!r} not found.")
            subs = list(task.subtasks or [])
            if idx < 0 or idx >= len(subs):
                return ToolResult(ok=False, error=f"Subtask index {idx} out of range.")
            subs[idx] = {**subs[idx], "done": not bool(subs[idx].get("done", False))}
            task.subtasks = subs
            await ctx.db.commit()
            await ctx.db.refresh(task)
            state_lbl = "done" if subs[idx]["done"] else "pending"
            return ToolResult(ok=True, data=serialize_task(task), summary=f"Marked subtask **{subs[idx]['title']}** as {state_lbl}.")

        if tool_name == "sync_to_google_calendar":
            task_id = str(args.get("task_id", ""))
            task = (await ctx.db.execute(select(Task).where(Task.id == task_id))).scalar_one_or_none()
            if task is None:
                return ToolResult(ok=False, error=f"Task {task_id!r} not found.")
            if task.due_at is None:
                return ToolResult(ok=False, error=f"Task '{task.title}' has no due date to sync to Google Calendar.")
            from app.diadems.builtin.google_calendar.plugin import GoogleCalendarDiadem

            gcal = GoogleCalendarDiadem()
            res = await gcal.execute_tool(
                "create_event",
                {"summary": f"[Task] {task.title}", "start_iso": task.due_at.isoformat(), "description": task.notes or ""},
                ctx,
            )
            if res.ok and isinstance(res.data, dict) and res.data.get("id"):
                task.gcal_event_id = str(res.data["id"])
                await ctx.db.commit()
            return res

        if tool_name == "delete_task":
            task_id = str(args.get("task_id", ""))
            await ctx.db.execute(delete(Task).where(Task.id == task_id))
            await ctx.db.commit()
            return ToolResult(ok=True, data={"id": task_id, "deleted": True}, summary=f"Deleted task {task_id}.")

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
