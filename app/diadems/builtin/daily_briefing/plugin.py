"""Daily Chief-of-Staff Briefing Diadem aggregating tasks, pending approvals, and recent notes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select

from app.db.models import ApprovalItem, Note, Task
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec


class DailyBriefingDiadem(BaseDiadem):
    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="compile_briefing",
                description="Compile Tobi's morning Chief-of-Staff briefing across pending tasks, approvals, and recent notes.",
                input_schema={"type": "object", "properties": {}},
                default_tier=self.get_tool_default_tier("compile_briefing"),
            )
        ]

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        if tool_name != "compile_briefing":
            return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")

        tasks = (
            await ctx.db.execute(select(Task).where(Task.status == "pending").order_by(Task.due_at.asc()).limit(10))
        ).scalars().all()
        approvals = (
            await ctx.db.execute(select(ApprovalItem).where(ApprovalItem.status == "pending").order_by(ApprovalItem.created_at.desc()).limit(10))
        ).scalars().all()
        notes = (
            await ctx.db.execute(select(Note).order_by(Note.created_at.desc()).limit(5))
        ).scalars().all()

        today_str = datetime.now(timezone.utc).strftime("%a %b %d, %Y")
        lines = [f"Good morning {ctx.settings.owner_name} — Tiara Briefing ({today_str})\n"]

        lines.append(f"Tasks Pending ({len(tasks)}):")
        if tasks:
            for t in tasks:
                due = t.due_at.strftime("%b %d %H:%M") if t.due_at else "no due date"
                lines.append(f"- [{t.priority.upper()}] {t.title} ({due})")
        else:
            lines.append("- Clear schedule — no pending tasks.")

        lines.append(f"\nPending Approvals / Escalations ({len(approvals)}):")
        if approvals:
            for a in approvals:
                lines.append(f"- [{a.short_code}] {a.diadem_name}.{a.tool_name} ({a.risk_tier}): {a.draft_text[:80]}")
        else:
            lines.append("- None waiting.")

        if notes:
            lines.append(f"\nRecent Notes ({len(notes)}):")
            for n in notes:
                lines.append(f"- {n.title}")

        briefing_text = "\n".join(lines)
        return ToolResult(
            ok=True,
            data={
                "briefing": briefing_text,
                "pending_tasks": len(tasks),
                "pending_approvals": len(approvals),
                "recent_notes": len(notes),
            },
            summary=briefing_text,
        )
