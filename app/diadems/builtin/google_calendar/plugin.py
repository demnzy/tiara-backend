"""Native Python Google Calendar Diadem (OAuth2 + Calendar API v3, zero Node/MCP dependencies)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any

import httpx
from sqlalchemy import select

from app.db.models import DiademConfig
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec
from app.diadems.secrets import decrypt_secret

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_CALENDAR_API = "https://www.googleapis.com/calendar/v3"
GOOGLE_CALENDAR_SCOPE = "https://www.googleapis.com/auth/calendar"


def parse_google_client_secret(raw_json: str) -> tuple[str, str]:
    """Extract (client_id, client_secret) from either 'web' or 'installed' Google OAuth JSON."""
    data = json.loads(raw_json)
    block = data.get("web") or data.get("installed") or data
    client_id = str(block.get("client_id") or "").strip()
    client_secret = str(block.get("client_secret") or "").strip()
    if not client_id or not client_secret:
        raise ValueError("Invalid client_secret.json: missing client_id or client_secret.")
    return client_id, client_secret


async def load_google_calendar_creds(ctx: DiademContext) -> dict[str, str]:
    """Load decrypted Google Calendar OAuth config from PostgreSQL DiademConfig."""
    res = await ctx.db.execute(select(DiademConfig).where(DiademConfig.name == "google_calendar"))
    row = res.scalar_one_or_none()
    out = {"client_secret_json": "", "refresh_token": "", "calendar_id": "primary"}
    if row and isinstance(row.settings_json, dict):
        vals = row.settings_json.get("values") or {}
        if isinstance(vals, dict):
            master = ctx.settings.jwt_secret_key
            if vals.get("client_secret_json"):
                out["client_secret_json"] = decrypt_secret(str(vals["client_secret_json"]), master).strip()
            if vals.get("refresh_token"):
                out["refresh_token"] = decrypt_secret(str(vals["refresh_token"]), master).strip()
            if vals.get("calendar_id"):
                out["calendar_id"] = str(vals["calendar_id"]).strip() or "primary"
    return out


async def fetch_access_token(client_secret_json: str, refresh_token: str) -> str:
    """Exchange a saved Google OAuth refresh_token for a fresh short-lived access_token."""
    client_id, client_secret = parse_google_client_secret(client_secret_json)
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Google OAuth token refresh failed ({resp.status_code}): {resp.text[:200]}")
        token = str(resp.json().get("access_token") or "").strip()
        if not token:
            raise RuntimeError("Google OAuth did not return an access_token.")
        return token


class GoogleCalendarDiadem(BaseDiadem):
    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="list_events",
                description="List upcoming events from Tobi's Google Calendar for today or the next N days.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "days_ahead": {"type": "integer", "description": "Number of days ahead to fetch (default 7)."},
                        "max_results": {"type": "integer", "description": "Maximum events to return (default 10)."},
                    },
                },
                default_tier=self.get_tool_default_tier("list_events"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="check_availability",
                description="Check busy/free time windows on Tobi's Google Calendar for a date or next N days.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "days_ahead": {"type": "integer", "description": "Days ahead to check (default 2)."},
                    },
                },
                default_tier=self.get_tool_default_tier("check_availability"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="create_event",
                description="Create a new event on Tobi's Google Calendar.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string", "description": "Event title"},
                        "start_iso": {"type": "string", "description": "ISO-8601 start datetime, e.g. 2026-12-18T14:00:00+01:00"},
                        "end_iso": {"type": "string", "description": "ISO-8601 end datetime (defaults to +1h if omitted)"},
                        "description": {"type": "string"},
                        "location": {"type": "string"},
                    },
                    "required": ["summary", "start_iso"],
                },
                default_tier=self.get_tool_default_tier("create_event"),
            ),
        ]

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        creds = await load_google_calendar_creds(ctx)
        if not creds["client_secret_json"]:
            return ToolResult(ok=False, error="Paste your Google OAuth client_secret.json in Diadem Studio first.")
        if not creds["refresh_token"]:
            return ToolResult(ok=False, error="Google Calendar not authorized yet — click 'Connect Google Calendar' in Diadem Studio.")

        try:
            access_token = await fetch_access_token(creds["client_secret_json"], creds["refresh_token"])
        except Exception as exc:
            return ToolResult(ok=False, error=str(exc))

        headers = {"Authorization": f"Bearer {access_token}"}
        cal_id = creds["calendar_id"] or "primary"
        now = datetime.now(timezone.utc)

        if tool_name == "list_events":
            days_ahead = max(1, min(30, int(args.get("days_ahead", 7))))
            max_results = max(1, min(25, int(args.get("max_results", 10))))
            params = {
                "timeMin": now.isoformat(),
                "timeMax": (now + timedelta(days=days_ahead)).isoformat(),
                "singleEvents": "true",
                "orderBy": "startTime",
                "maxResults": str(max_results),
            }
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get(
                        f"{GOOGLE_CALENDAR_API}/calendars/{cal_id}/events",
                        headers=headers,
                        params=params,
                    )
                    resp.raise_for_status()
                    items = resp.json().get("items", [])
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to list Google Calendar events: {exc}")

            events = [
                {
                    "id": e.get("id", ""),
                    "summary": e.get("summary", "(No title)"),
                    "start": (e.get("start") or {}).get("dateTime") or (e.get("start") or {}).get("date", ""),
                    "end": (e.get("end") or {}).get("dateTime") or (e.get("end") or {}).get("date", ""),
                    "location": e.get("location", ""),
                    "htmlLink": e.get("htmlLink", ""),
                }
                for e in items
            ]
            if not events:
                summary = f"Your Google Calendar is clear for the next {days_ahead} day(s)."
            else:
                lines = [f"- **{ev['summary']}** ({ev['start']})" for ev in events[:8]]
                summary = f"Upcoming Google Calendar events ({len(events)}):\n" + "\n".join(lines)
            return ToolResult(ok=True, data={"events": events}, summary=summary)

        if tool_name == "check_availability":
            days_ahead = max(1, min(14, int(args.get("days_ahead", 2))))
            body = {
                "timeMin": now.isoformat(),
                "timeMax": (now + timedelta(days=days_ahead)).isoformat(),
                "items": [{"id": cal_id}],
            }
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        f"{GOOGLE_CALENDAR_API}/freeBusy",
                        headers={**headers, "Content-Type": "application/json"},
                        json=body,
                    )
                    resp.raise_for_status()
                    busy = (resp.json().get("calendars", {}).get(cal_id, {}) or {}).get("busy", [])
            except Exception as exc:
                return ToolResult(ok=False, error=f"FreeBusy check failed: {exc}")

            summary = (
                f"You are completely free over the next {days_ahead} day(s)."
                if not busy
                else f"You have {len(busy)} busy block(s) over the next {days_ahead} day(s): "
                + ", ".join(f"{b.get('start')} -> {b.get('end')}" for b in busy[:5])
            )
            return ToolResult(ok=True, data={"busy": busy}, summary=summary)

        if tool_name == "create_event":
            title = str(args.get("summary") or "").strip()
            start_iso = str(args.get("start_iso") or "").strip()
            end_iso = str(args.get("end_iso") or "").strip()
            if not title or not start_iso:
                return ToolResult(ok=False, error="`summary` and `start_iso` are required.")
            try:
                start_dt = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
                if start_dt.tzinfo is None:
                    start_dt = start_dt.replace(tzinfo=timezone(timedelta(hours=1)))  # Africa/Lagos UTC+1
                end_dt = (
                    datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
                    if end_iso
                    else start_dt + timedelta(hours=1)
                )
                if end_dt.tzinfo is None:
                    end_dt = end_dt.replace(tzinfo=start_dt.tzinfo)
            except ValueError as exc:
                return ToolResult(ok=False, error=f"Invalid start_iso/end_iso format: {exc}")

            payload: dict[str, Any] = {
                "summary": title,
                "start": {"dateTime": start_dt.isoformat(), "timeZone": ctx.settings.timezone},
                "end": {"dateTime": end_dt.isoformat(), "timeZone": ctx.settings.timezone},
            }
            if args.get("description"):
                payload["description"] = str(args["description"])
            if args.get("location"):
                payload["location"] = str(args["location"])

            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        f"{GOOGLE_CALENDAR_API}/calendars/{cal_id}/events",
                        headers={**headers, "Content-Type": "application/json"},
                        json=payload,
                    )
                    resp.raise_for_status()
                    created = resp.json()
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to create Google Calendar event: {exc}")

            return ToolResult(
                ok=True,
                data={
                    "id": created.get("id", ""),
                    "summary": created.get("summary", title),
                    "start": start_dt.isoformat(),
                    "htmlLink": created.get("htmlLink", ""),
                },
                summary=f"Created Google Calendar event **{title}** on {start_dt.strftime('%b %d, %I:%M %p')}.",
            )

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
