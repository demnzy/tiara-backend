"""Multi-Action Brain Dump Orchestrator Diadem (Policy-Native Split across all Diadems)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec


class BrainDumpDiadem(BaseDiadem):
    """Decomposes a single messy voice/text ramble into parallel structured actions."""

    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="explode_ramble",
                description="Decompose a multi-intent voice or text ramble into parallel Tasks, Notes, Calendar events, Emails, and Memory facts.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "ramble": {"type": "string", "description": "Raw unstructured voice or text brain dump."}
                    },
                    "required": ["ramble"],
                },
                default_tier=self.get_tool_default_tier("explode_ramble"),
            )
        ]

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        if tool_name != "explode_ramble":
            return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
        ramble = str(args.get("ramble") or "").strip()
        if not ramble:
            return ToolResult(ok=False, error="`ramble` text is required.")

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC (%A)")
        sys_prompt = (
            f"You are Tiara, {ctx.settings.owner_name}'s Brain Dump Orchestrator.\n"
            f"Current datetime: {now_iso} (User timezone: {ctx.settings.timezone}).\n"
            "Extract EVERY distinct actionable item from the user's messy ramble and output ONLY a single valid JSON object in English:\n"
            '{"actions": [\n'
            '  {"tool": "tasks_calendar.create_task", "args": {"title": str, "due_text": str|null, "priority": "low"|"medium"|"high"}},\n'
            '  {"tool": "notetaker.save_note", "args": {"title": str, "markdown_body": str, "tags": [str]}},\n'
            '  {"tool": "google_calendar.create_event", "args": {"summary": str, "start_iso": str, "location": str|null}},\n'
            '  {"tool": "email.send_email", "args": {"to": str, "subject": str, "body": str}},\n'
            '  {"tool": "signal_sniper.create_watch", "args": {"name": str, "target": str, "watch_for": str|null}},\n'
            '  {"tool": "sourcing.research_and_save", "args": {"topic": str}},\n'
            '  {"tool": "memory.upsert_fact", "args": {"key": str, "category": str, "fact": str}}\n'
            "]}\n"
            "Rules:\n"
            "- Output 1 to 6 concrete actions ONLY for things explicitly mentioned in the ramble.\n"
            "- Never invent recipients or facts not in the ramble. Respond strictly in English."
        )
        try:
            raw = await ctx.llm.chat(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": ramble},
                ],
                role="agent",
                temperature=0.15,
                max_tokens=520,
                json_mode=True,
            )
            parsed = json.loads(raw)
        except Exception as exc:
            return ToolResult(ok=False, error=f"Failed to parse brain dump: {exc}")

        actions = parsed.get("actions") if isinstance(parsed, dict) else None
        if not isinstance(actions, list) or not actions:
            return ToolResult(ok=False, error="No distinct actions found in that brain dump.")

        return ToolResult(
            ok=True,
            data={"actions": actions[:6]},
            summary=f"Extracted {min(len(actions), 6)} action(s) from your brain dump.",
        )
