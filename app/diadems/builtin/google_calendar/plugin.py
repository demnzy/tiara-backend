"""Native Python Google Calendar Diadem (OAuth2 + Calendar API v3, zero Node/MCP dependencies)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any
import uuid

import httpx
from sqlalchemy import select

from app.db.models import DiademConfig
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec
from app.diadems.secrets import decrypt_secret

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_CALENDAR_API = "https://www.googleapis.com/calendar/v3"
GOOGLE_CALENDAR_SCOPE = "https://www.googleapis.com/auth/calendar"
_WAT = timezone(timedelta(hours=1))  # Africa/Lagos (UTC+1)


def _fmt_local_dt(raw: str) -> str:
    """Format an ISO datetime or date string into crisp local WAT time (e.g. 'Fri Dec 18 · 2:00 PM')."""
    if not raw:
        return ""
    if len(raw) == 10 and raw[4] == "-":
        try:
            d = datetime.strptime(raw, "%Y-%m-%d")
            return d.strftime("%a %b %d (All day)")
        except ValueError:
            return raw
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(_WAT)
        return dt.strftime("%a %b %d · %I:%M %p").replace(" 0", " ")
    except ValueError:
        return raw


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
                description="List upcoming Google Calendar events WITH TITLES, times, and locations (use this whenever asked 'what does my calendar look like' or 'what events do I have').",
                input_schema={
                    "type": "object",
                    "properties": {
                        "days_ahead": {"type": "integer", "description": "Number of days ahead to fetch (default 7)."},
                        "max_results": {"type": "integer", "description": "Maximum events to return (default 10)."},
                        "query": {"type": "string", "description": "Optional keyword filter (e.g. 'dentist' or 'TEDx')."},
                    },
                },
                default_tier=self.get_tool_default_tier("list_events"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="check_availability",
                description="Check whether Tobi is free or busy in a specific time window (morning/afternoon/evening/all_day) in WAT.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "days_ahead": {"type": "integer", "description": "Days ahead to check (default 2)."},
                        "window": {"type": "string", "description": "Optional window: 'morning' (6am-12pm), 'afternoon' (12pm-5pm), 'evening' (5pm-10pm), or 'all_day'."},
                    },
                },
                default_tier=self.get_tool_default_tier("check_availability"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="create_event",
                description="Create a new event on Tobi's Google Calendar with optional attendees, location, and Google Meet link.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "summary": {"type": "string", "description": "Event title"},
                        "start_iso": {"type": "string", "description": "ISO-8601 start datetime, e.g. 2026-12-18T14:00:00+01:00"},
                        "end_iso": {"type": "string", "description": "ISO-8601 end datetime (defaults to +1h if omitted)"},
                        "description": {"type": "string"},
                        "location": {"type": "string"},
                        "attendees": {"type": "array", "items": {"type": "string"}, "description": "List of attendee email addresses"},
                        "add_meet_link": {"type": "boolean", "description": "Set true to attach a Google Meet video link"},
                    },
                    "required": ["summary", "start_iso"],
                },
                default_tier=self.get_tool_default_tier("create_event"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="update_event",
                description="Reschedule or edit an existing Google Calendar event by event_id (approval-gated).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "event_id": {"type": "string"},
                        "summary": {"type": "string"},
                        "start_iso": {"type": "string"},
                        "end_iso": {"type": "string"},
                        "location": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["event_id"],
                },
                default_tier=self.get_tool_default_tier("update_event"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="delete_event",
                description="Cancel/delete an existing Google Calendar event by event_id (approval-gated).",
                input_schema={"type": "object", "properties": {"event_id": {"type": "string"}}, "required": ["event_id"]},
                default_tier=self.get_tool_default_tier("delete_event"),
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
            days_ahead = max(1, min(60, int(args.get("days_ahead", 7))))
            max_results = max(1, min(25, int(args.get("max_results", 10))))
            params: dict[str, str] = {
                "timeMin": now.isoformat(),
                "timeMax": (now + timedelta(days=days_ahead)).isoformat(),
                "singleEvents": "true",
                "orderBy": "startTime",
                "maxResults": str(max_results),
            }
            if args.get("query"):
                params["q"] = str(args["query"]).strip()
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get(f"{GOOGLE_CALENDAR_API}/calendars/{cal_id}/events", headers=headers, params=params)
                    resp.raise_for_status()
                    items = resp.json().get("items", [])
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to list Google Calendar events: {exc}")

            events = [
                {
                    "id": e.get("id", ""),
                    "summary": e.get("summary", "(No title)"),
                    "start": (e.get("start") or {}).get("dateTime") or (e.get("start") or {}).get("date", ""),
                    "start_display": _fmt_local_dt((e.get("start") or {}).get("dateTime") or (e.get("start") or {}).get("date", "")),
                    "end": (e.get("end") or {}).get("dateTime") or (e.get("end") or {}).get("date", ""),
                    "location": e.get("location", ""),
                    "htmlLink": e.get("htmlLink", ""),
                }
                for e in items
            ]
            if not events:
                summary = f"Your Google Calendar is clear for the next {days_ahead} day(s)."
            else:
                lines = [
                    f"- **{ev['summary']}** — {ev['start_display']}"
                    + (f" ({ev['location']})" if ev["location"] else "")
                    + f"  `id:{ev['id'][:10]}`"
                    for ev in events[:10]
                ]
                summary = f"### Upcoming Google Calendar Events ({len(events)})\n" + "\n".join(lines)
            return ToolResult(ok=True, data={"events": events}, summary=summary)

        if tool_name == "check_availability":
            days_ahead = max(1, min(14, int(args.get("days_ahead", 2))))
            window = str(args.get("window") or "all_day").strip().lower()
            window_hours = {
                "morning": (6, 12),
                "afternoon": (12, 17),
                "evening": (17, 22),
            }.get(window)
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

            filtered_busy: list[dict[str, Any]] = []
            for b in busy:
                if window_hours is None:
                    filtered_busy.append(b)
                    continue
                try:
                    s_dt = datetime.fromisoformat(str(b.get("start", "")).replace("Z", "+00:00")).astimezone(_WAT)
                    e_dt = datetime.fromisoformat(str(b.get("end", "")).replace("Z", "+00:00")).astimezone(_WAT)
                    w_s, w_e = window_hours
                    if s_dt.hour < w_e and (e_dt.hour > w_s or (e_dt.hour == w_s and e_dt.minute > 0)):
                        filtered_busy.append(b)
                except ValueError:
                    filtered_busy.append(b)

            is_free = len(filtered_busy) == 0
            if is_free:
                lbl = f"during the {window} (WAT)" if window_hours else f"over the next {days_ahead} day(s)"
                summary = f"You are completely **free** {lbl}."
            else:
                lines = [f"- {_fmt_local_dt(b.get('start', ''))} -> {_fmt_local_dt(b.get('end', ''))}" for b in filtered_busy[:8]]
                lbl = f"({window.title()} WAT, Next {days_ahead} Day(s))" if window_hours else f"(Next {days_ahead} Day(s))"
                summary = f"### Busy Blocks {lbl}\n" + "\n".join(lines)
            return ToolResult(
                ok=True,
                data={"busy": filtered_busy, "window": window, "is_free_in_window": is_free},
                summary=summary,
            )

        if tool_name == "create_event":
            title = str(args.get("summary") or "").strip()
            start_iso = str(args.get("start_iso") or "").strip()
            end_iso = str(args.get("end_iso") or "").strip()
            if not title or not start_iso:
                return ToolResult(ok=False, error="`summary` and `start_iso` are required.")
            try:
                start_dt = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
                if start_dt.tzinfo is None:
                    start_dt = start_dt.replace(tzinfo=_WAT)
                end_dt = (
                    datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
                    if end_iso
                    else start_dt + timedelta(hours=1)
                )
                if end_dt.tzinfo is None:
                    end_dt = end_dt.replace(tzinfo=start_dt.tzinfo)
            except ValueError as exc:
                return ToolResult(ok=False, error=f"Invalid start_iso/end_iso format: {exc}")

            # Automatic conflict check so Tiara flags double-bookings
            conflicts: list[str] = []
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    c_resp = await client.get(
                        f"{GOOGLE_CALENDAR_API}/calendars/{cal_id}/events",
                        headers=headers,
                        params={
                            "timeMin": start_dt.isoformat(),
                            "timeMax": end_dt.isoformat(),
                            "singleEvents": "true",
                        },
                    )
                    if c_resp.status_code == 200:
                        conflicts = [str(e.get("summary") or "Busy event") for e in c_resp.json().get("items", [])]
            except Exception:
                pass

            payload: dict[str, Any] = {
                "summary": title,
                "start": {"dateTime": start_dt.isoformat(), "timeZone": ctx.settings.timezone},
                "end": {"dateTime": end_dt.isoformat(), "timeZone": ctx.settings.timezone},
            }
            if args.get("description"):
                payload["description"] = str(args["description"])
            if args.get("location"):
                payload["location"] = str(args["location"])
            if isinstance(args.get("attendees"), list):
                payload["attendees"] = [{"email": str(a).strip()} for a in args["attendees"] if "@" in str(a)]
            query_params: dict[str, str] = {}
            if args.get("add_meet_link"):
                payload["conferenceData"] = {
                    "createRequest": {
                        "requestId": str(uuid.uuid4()),
                        "conferenceSolutionKey": {"type": "hangoutsMeet"},
                    }
                }
                query_params["conferenceDataVersion"] = "1"

            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        f"{GOOGLE_CALENDAR_API}/calendars/{cal_id}/events",
                        headers={**headers, "Content-Type": "application/json"},
                        params=query_params,
                        json=payload,
                    )
                    resp.raise_for_status()
                    created = resp.json()
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to create Google Calendar event: {exc}")

            meet_link = str(created.get("hangoutLink") or "")
            conflict_note = f"\n> Note: overlaps with {', '.join(conflicts[:2])}." if conflicts else ""
            meet_note = f"\nGoogle Meet: {meet_link}" if meet_link else ""
            return ToolResult(
                ok=True,
                data={
                    "id": created.get("id", ""),
                    "summary": created.get("summary", title),
                    "start": start_dt.isoformat(),
                    "start_display": _fmt_local_dt(start_dt.isoformat()),
                    "location": payload.get("location", ""),
                    "htmlLink": created.get("htmlLink", ""),
                    "hangoutLink": meet_link,
                    "conflicts": conflicts,
                },
                summary=f"Created Google Calendar event **{title}** on {_fmt_local_dt(start_dt.isoformat())}.{meet_note}{conflict_note}",
            )

        if tool_name == "update_event":
            event_id = str(args.get("event_id") or "").strip()
            if not event_id:
                return ToolResult(ok=False, error="`event_id` is required.")
            patch: dict[str, Any] = {}
            if args.get("summary"):
                patch["summary"] = str(args["summary"]).strip()
            if args.get("location") is not None:
                patch["location"] = str(args["location"]).strip()
            if args.get("description") is not None:
                patch["description"] = str(args["description"]).strip()
            if args.get("start_iso"):
                sdt = datetime.fromisoformat(str(args["start_iso"]).replace("Z", "+00:00"))
                if sdt.tzinfo is None:
                    sdt = sdt.replace(tzinfo=_WAT)
                patch["start"] = {"dateTime": sdt.isoformat(), "timeZone": ctx.settings.timezone}
                edt = (
                    datetime.fromisoformat(str(args["end_iso"]).replace("Z", "+00:00"))
                    if args.get("end_iso")
                    else sdt + timedelta(hours=1)
                )
                if edt.tzinfo is None:
                    edt = edt.replace(tzinfo=sdt.tzinfo)
                patch["end"] = {"dateTime": edt.isoformat(), "timeZone": ctx.settings.timezone}
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.patch(
                        f"{GOOGLE_CALENDAR_API}/calendars/{cal_id}/events/{event_id}",
                        headers={**headers, "Content-Type": "application/json"},
                        json=patch,
                    )
                    resp.raise_for_status()
                    updated = resp.json()
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to update event {event_id}: {exc}")
            return ToolResult(
                ok=True,
                data={"id": updated.get("id", event_id), "summary": updated.get("summary", ""), "htmlLink": updated.get("htmlLink", "")},
                summary=f"Updated Google Calendar event **{updated.get('summary', event_id)}**.",
            )

        if tool_name == "delete_event":
            event_id = str(args.get("event_id") or "").strip()
            if not event_id:
                return ToolResult(ok=False, error="`event_id` is required.")
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.delete(f"{GOOGLE_CALENDAR_API}/calendars/{cal_id}/events/{event_id}", headers=headers)
                    resp.raise_for_status()
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to cancel event {event_id}: {exc}")
            return ToolResult(ok=True, data={"deleted_id": event_id}, summary=f"Cancelled Google Calendar event `{event_id}`.")

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
