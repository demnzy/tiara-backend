"""100% Free IMAP/SMTP Email Triage, Search, Threaded Reply & Inbox Intelligence Diadem."""

from __future__ import annotations

import asyncio
import email as py_email
from email.header import decode_header
from email.message import EmailMessage
import imaplib
import re
import smtplib
from typing import Any

from sqlalchemy import select

from app.db.models import DiademConfig
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec
from app.diadems.secrets import decrypt_secret


def _decode_mime_header(raw: str | None) -> str:
    """Decode RFC-2047 encoded headers (e.g. `=?UTF-8?B?...?=`) into clean Unicode."""
    if not raw:
        return ""
    parts: list[str] = []
    for chunk, charset in decode_header(str(raw)):
        if isinstance(chunk, bytes):
            parts.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            parts.append(str(chunk))
    return " ".join("".join(parts).split())


def _html_to_plain(html: str) -> str:
    no_scripts = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
    plain = re.sub(r"<[^>]+>", " ", no_scripts)
    return re.sub(r"\s+", " ", plain).strip()


def _extract_body_and_attachments(msg: py_email.message.Message) -> tuple[str, list[str]]:
    """Extract plain text body (with clean HTML fallback) and attachment filenames."""
    text_body = ""
    html_body = ""
    attachments: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            disp = str(part.get("Content-Disposition") or "").lower()
            fname = part.get_filename()
            if fname or "attachment" in disp:
                attachments.append(_decode_mime_header(fname or "attachment"))
                continue
            ctype = part.get_content_type()
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            charset = part.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            if ctype == "text/plain" and not text_body:
                text_body = decoded
            elif ctype == "text/html" and not html_body:
                html_body = decoded
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            if msg.get_content_type() == "text/html":
                html_body = decoded
            else:
                text_body = decoded

    body = text_body.strip() or (_html_to_plain(html_body) if html_body else "")
    return body, attachments


def _parse_email_summary(msg_id: bytes, raw_bytes: bytes, snippet_len: int = 240) -> dict[str, Any]:
    msg = py_email.message_from_bytes(raw_bytes)
    body, attachments = _extract_body_and_attachments(msg)
    clean_body = re.sub(r"https?://\S{45,}", "[link]", body)
    return {
        "id": msg_id.decode("utf-8", errors="replace"),
        "from": _decode_mime_header(msg.get("From")),
        "subject": _decode_mime_header(msg.get("Subject")) or "(No subject)",
        "date": str(msg.get("Date") or "").strip(),
        "message_id": str(msg.get("Message-ID") or "").strip(),
        "snippet": " ".join(clean_body.split())[:snippet_len],
        "attachments": attachments,
    }


def _fetch_emails_sync(
    host: str, port: int, user: str, password: str, criteria: str = "UNSEEN", limit: int = 10
) -> list[dict[str, Any]]:
    with imaplib.IMAP4_SSL(host, port, timeout=15) as mail:
        mail.login(user, password)
        mail.select("INBOX")
        _, data = mail.search(None, criteria)
        ids = (data[0].split() if data and data[0] else [])[-limit:]
        items: list[dict[str, Any]] = []
        for msg_id in reversed(ids):
            _, msg_data = mail.fetch(msg_id, "(BODY.PEEK[])")
            if not msg_data or not isinstance(msg_data[0], tuple):
                continue
            items.append(_parse_email_summary(msg_id, msg_data[0][1]))
        return items


def _read_email_sync(host: str, port: int, user: str, password: str, email_id: str) -> dict[str, Any]:
    with imaplib.IMAP4_SSL(host, port, timeout=15) as mail:
        mail.login(user, password)
        mail.select("INBOX")
        _, msg_data = mail.fetch(email_id.encode("utf-8"), "(BODY.PEEK[])")
        if not msg_data or not isinstance(msg_data[0], tuple):
            raise LookupError(f"Email {email_id!r} not found in INBOX.")
        msg = py_email.message_from_bytes(msg_data[0][1])
        body, attachments = _extract_body_and_attachments(msg)
        return {
            "id": email_id,
            "from": _decode_mime_header(msg.get("From")),
            "to": _decode_mime_header(msg.get("To")),
            "subject": _decode_mime_header(msg.get("Subject")) or "(No subject)",
            "date": str(msg.get("Date") or "").strip(),
            "message_id": str(msg.get("Message-ID") or "").strip(),
            "references": str(msg.get("References") or "").strip(),
            "body": body[:4000],
            "attachments": attachments,
        }


def _mark_read_sync(host: str, port: int, user: str, password: str, email_id: str) -> None:
    with imaplib.IMAP4_SSL(host, port, timeout=15) as mail:
        mail.login(user, password)
        mail.select("INBOX")
        mail.store(email_id.encode("utf-8"), "+FLAGS", "\\Seen")


def _send_smtp_sync(
    host: str,
    port: int,
    user: str,
    password: str,
    to_addr: str,
    subject: str,
    body: str,
    in_reply_to: str | None = None,
    references: str | None = None,
) -> None:
    msg = EmailMessage()
    msg["From"] = user
    msg["To"] = to_addr
    msg["Subject"] = subject
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = f"{references} {in_reply_to}".strip() if references else in_reply_to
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
                description="Fetch and display unread emails from INBOX with decoded sender, subject, and preview.",
                input_schema={"type": "object", "properties": {"limit": {"type": "integer"}}},
                default_tier=self.get_tool_default_tier("list_unread"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="search_emails",
                description="Search INBOX emails by sender name, subject, or keyword.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Sender, subject, or keyword to search"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query"],
                },
                default_tier=self.get_tool_default_tier("search_emails"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="read_email",
                description="Read the full decoded body and attachment list of a specific email by its ID.",
                input_schema={"type": "object", "properties": {"email_id": {"type": "string"}}, "required": ["email_id"]},
                default_tier=self.get_tool_default_tier("read_email"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="summarize_inbox",
                description="Triage unread emails into Urgent / Direct Requests vs Newsletters & Receipts with verbatim quotes.",
                input_schema={"type": "object", "properties": {"limit": {"type": "integer"}}},
                default_tier=self.get_tool_default_tier("summarize_inbox"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="mark_as_read",
                description="Mark an email as read in INBOX by its ID.",
                input_schema={"type": "object", "properties": {"email_id": {"type": "string"}}, "required": ["email_id"]},
                default_tier=self.get_tool_default_tier("mark_as_read"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="send_email",
                description="Compose and send a new email via SMTP (approval-gated).",
                input_schema={
                    "type": "object",
                    "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["to", "subject", "body"],
                },
                default_tier=self.get_tool_default_tier("send_email"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="reply_to_email",
                description="Send a threaded reply (with In-Reply-To / References headers) to an existing email by ID (approval-gated).",
                input_schema={
                    "type": "object",
                    "properties": {"email_id": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["email_id", "body"],
                },
                default_tier=self.get_tool_default_tier("reply_to_email"),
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
            limit = max(1, min(25, int(args.get("limit", 10))))
            try:
                emails = await asyncio.to_thread(
                    _fetch_emails_sync, creds["imap_host"], int(creds["imap_port"]), creds["email_address"], creds["app_password"], "UNSEEN", limit
                )
            except Exception as exc:
                return ToolResult(ok=False, error=f"IMAP fetch failed: {exc}")
            if not emails:
                return ToolResult(ok=True, data={"emails": []}, summary="Your inbox is clear — zero unread emails.")
            lines = [
                f"- **#{e['id']} · {e['subject']}** — *{e['from']}*\n  > {e['snippet'][:160]}"
                for e in emails[:10]
            ]
            summary = f"### Unread Emails ({len(emails)})\n" + "\n".join(lines)
            return ToolResult(ok=True, data={"emails": emails}, summary=summary)

        if tool_name == "search_emails":
            if not (creds["imap_host"] and creds["email_address"] and creds["app_password"]):
                return ToolResult(ok=False, error="IMAP credentials not configured in Email Diadem setup.")
            query = str(args.get("query", "")).strip().replace('"', "")
            if not query:
                return ToolResult(ok=False, error="`query` is required.")
            limit = max(1, min(20, int(args.get("limit", 10))))
            criteria = f'(OR (OR (SUBJECT "{query}") (FROM "{query}")) (TEXT "{query}"))'
            try:
                emails = await asyncio.to_thread(
                    _fetch_emails_sync, creds["imap_host"], int(creds["imap_port"]), creds["email_address"], creds["app_password"], criteria, limit
                )
            except Exception as exc:
                return ToolResult(ok=False, error=f"IMAP search failed: {exc}")
            if not emails:
                return ToolResult(ok=True, data={"emails": []}, summary=f"No emails found matching **{query}**.")
            lines = [f"- **#{e['id']} · {e['subject']}** — *{e['from']}*\n  > {e['snippet'][:140]}" for e in emails[:8]]
            return ToolResult(ok=True, data={"emails": emails}, summary=f"### Emails matching `{query}` ({len(emails)})\n" + "\n".join(lines))

        if tool_name == "read_email":
            if not (creds["imap_host"] and creds["email_address"] and creds["app_password"]):
                return ToolResult(ok=False, error="IMAP credentials not configured in Email Diadem setup.")
            eid = str(args.get("email_id", "")).strip().lstrip("#")
            if not eid:
                return ToolResult(ok=False, error="`email_id` is required.")
            try:
                detail = await asyncio.to_thread(
                    _read_email_sync, creds["imap_host"], int(creds["imap_port"]), creds["email_address"], creds["app_password"], eid
                )
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to read email #{eid}: {exc}")
            att_line = f"\n**Attachments:** {', '.join(detail['attachments'])}" if detail["attachments"] else ""
            summary = f"### {detail['subject']}\n**From:** {detail['from']}  \n**Date:** {detail['date']}{att_line}\n\n{detail['body'][:1600]}"
            return ToolResult(ok=True, data=detail, summary=summary)

        if tool_name == "summarize_inbox":
            unread_res = await self.execute_tool("list_unread", {"limit": int(args.get("limit", 12))}, ctx)
            if not unread_res.ok:
                return unread_res
            emails = (unread_res.data or {}).get("emails") or []
            if not emails:
                return unread_res
            numbered = "\n".join(
                f'[{i}] From: {e["from"]} | Subject: {e["subject"]} | Snippet: "{e["snippet"][:160]}"'
                for i, e in enumerate(emails)
            )
            sys_p = (
                f"You are Tiara, {ctx.settings.owner_name}'s Chief-of-Staff Email Triage Profiler.\n"
                "Analyze the numbered emails below and output ONLY valid JSON in English:\n"
                '{"executive_summary": "<2 crisp sentences summarizing what matters across these unread emails>", '
                '"urgent_indices": [<int indices of human requests, deadlines, or interviews>], '
                '"recommended_actions": [{"label": "<short 3-6 word button label>", "prompt": "<exact /email, /tasks, or /calendar command>"}]}\n'
                "Bank alerts, newsletters, and promos are NOT urgent."
            )
            exec_summary = ""
            urgent_idx: set[int] = set()
            rec_actions: list[dict[str, str]] = []
            try:
                import json as _json

                raw_cls = await ctx.llm.chat(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": numbered}],
                    role="agent",
                    temperature=0.15,
                    max_tokens=240,
                    json_mode=True,
                )
                parsed = _json.loads(raw_cls)
                if isinstance(parsed, dict):
                    exec_summary = str(parsed.get("executive_summary") or "").strip()
                    if isinstance(parsed.get("urgent_indices"), list):
                        urgent_idx = {int(x) for x in parsed["urgent_indices"] if isinstance(x, int) and 0 <= x < len(emails)}
                    if isinstance(parsed.get("recommended_actions"), list):
                        for act in parsed["recommended_actions"][:3]:
                            if isinstance(act, dict) and act.get("label") and act.get("prompt"):
                                rec_actions.append({"label": str(act["label"]).strip(), "prompt": str(act["prompt"]).strip()})
            except Exception:
                exec_summary = f"Reviewed {len(emails)} unread email(s)."

            def _item_for(e: dict[str, Any]) -> dict[str, str]:
                return {
                    "kind": "Email",
                    "sender": f"#{e['id']} · {e['subject']} ({e['from']})",
                    "body": e["snippet"][:180],
                    "line": f"- **#{e['id']} · {e['subject']}** — *{e['from']}*\n  > {e['snippet'][:140]}",
                }

            urgent_items = [_item_for(emails[i]) for i in range(len(emails)) if i in urgent_idx]
            other_items = [_item_for(emails[i]) for i in range(len(emails)) if i not in urgent_idx]
            md_parts = []
            if exec_summary:
                md_parts.append(f"### Chief-of-Staff Summary\n{exec_summary}")
            md_parts.append(
                "### Urgent / Direct Requests\n"
                + ("\n".join(x["line"] for x in urgent_items) if urgent_items else "- None.")
            )
            if rec_actions:
                md_parts.append("### Recommended Actions\n" + "\n".join(f"- **{a['label']}**" for a in rec_actions))
            digest = "\n\n".join(md_parts)
            return ToolResult(
                ok=True,
                data={
                    "digest_kind": "email",
                    "count": len(emails),
                    "urgent_count": len(urgent_items),
                    "executive_summary": exec_summary,
                    "urgent": urgent_items,
                    "casual": other_items,
                    "recommended_actions": rec_actions,
                    "emails": emails,
                },
                summary=digest,
            )

        if tool_name == "mark_as_read":
            if not (creds["imap_host"] and creds["email_address"] and creds["app_password"]):
                return ToolResult(ok=False, error="IMAP credentials not configured in Email Diadem setup.")
            eid = str(args.get("email_id", "")).strip().lstrip("#")
            if not eid:
                return ToolResult(ok=False, error="`email_id` is required.")
            try:
                await asyncio.to_thread(
                    _mark_read_sync, creds["imap_host"], int(creds["imap_port"]), creds["email_address"], creds["app_password"], eid
                )
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to mark email #{eid} as read: {exc}")
            return ToolResult(ok=True, data={"email_id": eid, "marked_read": True}, summary=f"Marked email **#{eid}** as read.")

        if tool_name == "send_email":
            if not (creds["smtp_host"] and creds["email_address"] and creds["app_password"]):
                return ToolResult(ok=False, error="SMTP credentials not configured in Email Diadem setup.")
            to_addr = str(args.get("to", "")).strip()
            subject = str(args.get("subject", "")).strip()
            body = str(args.get("body", "")).strip()
            if not (to_addr and subject and body) or "@" not in to_addr:
                return ToolResult(ok=False, error="Valid `to` email address, `subject`, and `body` are required.")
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
            return ToolResult(ok=True, data={"to": to_addr, "subject": subject}, summary=f"Sent email **{subject}** to `{to_addr}`.")

        if tool_name == "reply_to_email":
            if not (creds["imap_host"] and creds["smtp_host"] and creds["email_address"] and creds["app_password"]):
                return ToolResult(ok=False, error="IMAP/SMTP credentials not configured in Email Diadem setup.")
            eid = str(args.get("email_id", "")).strip().lstrip("#")
            body = str(args.get("body", "")).strip()
            if not (eid and body):
                return ToolResult(ok=False, error="`email_id` and `body` are required.")
            try:
                orig = await asyncio.to_thread(
                    _read_email_sync, creds["imap_host"], int(creds["imap_port"]), creds["email_address"], creds["app_password"], eid
                )
                reply_to_addr = orig["from"]
                m_addr = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", reply_to_addr)
                if m_addr:
                    reply_to_addr = m_addr.group(0)
                subj = orig["subject"]
                if not subj.lower().startswith("re:"):
                    subj = f"Re: {subj}"
                await asyncio.to_thread(
                    _send_smtp_sync,
                    creds["smtp_host"],
                    int(creds["smtp_port"]),
                    creds["email_address"],
                    creds["app_password"],
                    reply_to_addr,
                    subj,
                    body,
                    orig.get("message_id") or None,
                    orig.get("references") or None,
                )
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to reply to email #{eid}: {exc}")
            return ToolResult(ok=True, data={"to": reply_to_addr, "subject": subj, "email_id": eid}, summary=f"Sent threaded reply **{subj}** to `{reply_to_addr}`.")

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
