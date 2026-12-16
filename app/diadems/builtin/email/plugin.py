"""100% Free IMAP/SMTP Email Triage & Approval-Gated Reply Diadem."""

from __future__ import annotations

import asyncio
import email as py_email
import imaplib
import smtplib
from email.message import EmailMessage
from typing import Any

from sqlalchemy import select

from app.db.models import DiademConfig
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec
from app.diadems.secrets import decrypt_secret


def _fetch_unread_sync(host: str, port: int, user: str, password: str, limit: int = 10) -> list[dict[str, str]]:
    with imaplib.IMAP4_SSL(host, port) as mail:
        mail.login(user, password)
        mail.select("INBOX")
        _, data = mail.search(None, "UNSEEN")
        ids = (data[0].split() if data and data[0] else [])[-limit:]
        items: list[dict[str, str]] = []
        for msg_id in reversed(ids):
            _, msg_data = mail.fetch(msg_id, "(RFC822)")
            if not msg_data or not isinstance(msg_data[0], tuple):
                continue
            msg = py_email.message_from_bytes(msg_data[0][1])
            body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        payload = part.get_payload(decode=True)
                        if payload:
                            body = payload.decode("utf-8", errors="replace")
                            break
            else:
                payload = msg.get_payload(decode=True)
                if payload:
                    body = payload.decode("utf-8", errors="replace")
            items.append(
                {
                    "id": msg_id.decode("utf-8", errors="replace"),
                    "from": str(msg.get("From", "")),
                    "subject": str(msg.get("Subject", "")),
                    "snippet": body.strip()[:400],
                }
            )
        return items


def _send_smtp_sync(host: str, port: int, user: str, password: str, to_addr: str, subject: str, body: str) -> None:
    msg = EmailMessage()
    msg["From"] = user
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.set_content(body)
    with smtplib.SMTP(host, port, timeout=20) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(msg)


class EmailDiadem(BaseDiadem):
    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="list_unread",
                description="Fetch unread emails via IMAP for triage and urgent summarization.",
                input_schema={"type": "object", "properties": {"limit": {"type": "integer"}}},
                default_tier=self.get_tool_default_tier("list_unread"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="send_email",
                description="Send an email via SMTP (mandatory Tier 2 approval-gated).",
                input_schema={
                    "type": "object",
                    "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["to", "subject", "body"],
                },
                default_tier=self.get_tool_default_tier("send_email"),
            ),
        ]

    async def _load_credentials(self, ctx: DiademContext) -> dict[str, Any]:
        """Resolve IMAP/SMTP credentials from encrypted DB DiademConfig first, then .env fallback."""
        s = ctx.settings
        creds: dict[str, Any] = {
            "imap_host": s.imap_host,
            "imap_port": s.imap_port,
            "smtp_host": s.smtp_host,
            "smtp_port": s.smtp_port,
            "email_address": s.email_username,
            "app_password": s.email_password,
        }
        res = await ctx.db.execute(select(DiademConfig).where(DiademConfig.name == "email"))
        row = res.scalar_one_or_none()
        if row and isinstance(row.settings_json, dict):
            vals = row.settings_json.get("values") or {}
            if isinstance(vals, dict):
                if vals.get("imap_host"):
                    creds["imap_host"] = str(vals["imap_host"]).strip()
                if vals.get("smtp_host"):
                    creds["smtp_host"] = str(vals["smtp_host"]).strip()
                if vals.get("email_address"):
                    creds["email_address"] = str(vals["email_address"]).strip()
                if vals.get("app_password"):
                    creds["app_password"] = decrypt_secret(
                        str(vals["app_password"]), s.jwt_secret_key
                    ).strip()
        return creds

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        creds = await self._load_credentials(ctx)
        if tool_name == "list_unread":
            if not (creds["imap_host"] and creds["email_address"] and creds["app_password"]):
                return ToolResult(ok=False, error="IMAP credentials not configured in Email Diadem setup.")
            limit = int(args.get("limit", 10))
            try:
                emails = await asyncio.to_thread(
                    _fetch_unread_sync,
                    creds["imap_host"],
                    int(creds["imap_port"]),
                    creds["email_address"],
                    creds["app_password"],
                    limit,
                )
            except Exception as exc:
                return ToolResult(ok=False, error=f"IMAP fetch failed: {exc}")
            return ToolResult(ok=True, data={"emails": emails}, summary=f"Fetched {len(emails)} unread emails.")

        if tool_name == "send_email":
            if not (creds["smtp_host"] and creds["email_address"] and creds["app_password"]):
                return ToolResult(ok=False, error="SMTP credentials not configured in Email Diadem setup.")
            to_addr = str(args.get("to", "")).strip()
            subject = str(args.get("subject", "")).strip()
            body = str(args.get("body", "")).strip()
            if not (to_addr and subject and body):
                return ToolResult(ok=False, error="`to`, `subject`, and `body` are required.")
            try:
                await asyncio.to_thread(
                    _send_smtp_sync,
                    creds["smtp_host"],
                    int(creds["smtp_port"]),
                    creds["email_address"],
                    creds["app_password"],
                    to_addr,
                    subject,
                    body,
                )
            except Exception as exc:
                return ToolResult(ok=False, error=f"SMTP send failed: {exc}")
            return ToolResult(ok=True, data={"to": to_addr, "subject": subject}, summary=f"Sent email to {to_addr}.")

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
