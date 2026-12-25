"""Multi-endpoint WAHA Core (NOWEB) WhatsApp Diadem with typing delays & rate-limit guardrails."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import asyncio
import difflib
import re
import time
from typing import Any

import httpx
from sqlalchemy import select

from app.db.models import Contact, DiademConfig, MessageLog
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec


class WAHAWhatsAppDiadem(BaseDiadem):
    """Talks to one or more free WAHA Core containers (`tiara` active first; `personal` env-togglable)."""

    def __init__(self, manifest: dict[str, Any] | None = None) -> None:
        super().__init__(manifest=manifest)
        self._personal_sent_timestamps: list[float] = []

    def _resolve_endpoint(self, endpoint: str, settings: Any) -> tuple[str, str, str]:
        if endpoint == "personal":
            if not settings.waha_personal_enabled:
                raise RuntimeError("Personal WAHA endpoint is disabled. Set WAHA_PERSONAL_ENABLED=true.")
            # Seamlessly reuse the single paired `waha-tiara` container if no separate personal URL is set
            url = (settings.waha_personal_url or settings.waha_tiara_url or "").rstrip("/")
            key = settings.waha_personal_api_key or settings.waha_tiara_api_key or ""
            sess = settings.waha_personal_session or settings.waha_tiara_session or "default"
            if not url:
                raise RuntimeError("No WAHA server URL configured.")
            return url, key, sess
        return settings.waha_tiara_url.rstrip("/"), settings.waha_tiara_api_key, settings.waha_tiara_session

    def _check_personal_rate_limit(self, max_per_hour: int, max_per_day: int = 35) -> tuple[bool, str]:
        now = time.monotonic()
        self._personal_sent_timestamps = [t for t in self._personal_sent_timestamps if (now - t) < 86400]
        last_hour = [t for t in self._personal_sent_timestamps if (now - t) < 3600]
        if len(last_hour) >= max_per_hour:
            return False, f"Personal WhatsApp hourly rate limit reached ({max_per_hour}/hr)."
        if len(self._personal_sent_timestamps) >= max_per_day:
            return False, f"Personal WhatsApp daily safety cap reached ({max_per_day}/day)."
        return True, ""

    async def get_runtime_send_policy(self, ctx: DiademContext) -> dict[str, Any]:
        """Read live Diadem Studio settings (`send_mode`, `vip_draft_contacts`, `max_sends_per_hour`)."""
        cfg_row = (
            await ctx.db.execute(select(DiademConfig).where(DiademConfig.name == "waha_whatsapp"))
        ).scalar_one_or_none()
        raw_root = dict((cfg_row.settings_json or {}) if cfg_row else {})
        nested_vals = raw_root.get("values") if isinstance(raw_root.get("values"), dict) else {}
        nested_cfg = raw_root.get("config_values") if isinstance(raw_root.get("config_values"), dict) else {}
        raw = {**raw_root, **nested_cfg, **nested_vals}
        default_mode = "read_only" if ctx.settings.waha_personal_read_only else "escalate_approve"
        send_mode = str(raw.get("send_mode") or default_mode).strip().lower()
        if ctx.settings.waha_personal_read_only:
            send_mode = "read_only"
        vip_raw = str(raw.get("vip_draft_contacts") or "").strip()
        vip_list = [v.strip().lower() for v in vip_raw.split(",") if v.strip()]
        try:
            max_hr = max(1, min(30, int(raw.get("max_sends_per_hour") or ctx.settings.waha_personal_max_replies_per_hour or 10)))
        except (TypeError, ValueError):
            max_hr = 10
        return {"send_mode": send_mode, "vip_contacts": vip_list, "max_sends_per_hour": max_hr}

    @staticmethod
    def _norm_contact_text(s: str) -> str:
        """Strip apostrophes, punctuation, and emojis so e.g. 'ill manage it' == 'I'll manage it'."""
        cleaned = re.sub(r"['’`]", "", (s or "").lower())
        cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
        return " ".join(cleaned.split()).strip()

    async def _fetch_all_dm_directory(self, ctx: DiademContext) -> list[dict[str, Any]]:
        """Pull every 1-on-1 DM contact from WAHA `/api/contacts/all`, `/chats/overview`, and local Contacts DB.
        Strictly excludes `@g.us` group chats, broadcasts, and newsletters."""
        directory: list[dict[str, Any]] = []
        seen_jids: set[str] = set()

        def _is_masked_display(lbl: str) -> bool:
            return ("∙" in lbl or "•" in lbl) and any(ch.isdigit() for ch in lbl)

        def _add(name: str, jid: str, aliases: list[str], recency_bonus: float = 0.0) -> None:
            if not jid or jid.endswith(("@g.us", "@broadcast", "@newsletter")):
                return
            if jid.endswith("@s.whatsapp.net"):
                jid = jid.split("@", 1)[0] + "@c.us"
            if "@" not in jid:
                d = "".join(ch for ch in jid if ch.isdigit())
                if not d:
                    return
                jid = f"{d}@c.us"
            bare_digits = jid.split("@", 1)[0]
            if jid.endswith("@c.us") and (not bare_digits.isdigit() or len(bare_digits) < 7):
                return
            clean_name = (name or "").strip()
            if jid in seen_jids:
                # Merge extra aliases into existing entry without letting masked placeholders overwrite real names
                for existing in directory:
                    if existing["chat_id"] == jid:
                        for al in aliases:
                            if al and al not in existing["aliases"]:
                                existing["aliases"].append(al)
                        if recency_bonus > existing["recency_bonus"]:
                            existing["recency_bonus"] = recency_bonus
                        if (
                            (existing["name"] == jid or _is_masked_display(existing["name"]))
                            and clean_name
                            and clean_name != jid
                            and not _is_masked_display(clean_name)
                        ):
                            existing["name"] = clean_name
                        break
                return
            seen_jids.add(jid)
            clean_aliases = [a.strip() for a in [clean_name, *aliases] if a and a.strip()]
            directory.append(
                {
                    "name": clean_name or jid,
                    "chat_id": jid,
                    "aliases": clean_aliases or [jid],
                    "is_group": "false",
                    "recency_bonus": recency_bonus,
                }
            )

        try:
            base_url, api_key, session = self._resolve_endpoint("personal", ctx.settings)
            headers = {"X-Api-Key": api_key} if api_key else {}
            async with httpx.AsyncClient(timeout=12.0) as client:
                # 1a. Full WhatsApp Contacts Address Book
                try:
                    cr = await client.get(
                        f"{base_url}/api/contacts/all",
                        params={"session": session},
                        headers=headers,
                    )
                    if cr.status_code == 200 and isinstance(cr.json(), list):
                        for ct in cr.json():
                            if not isinstance(ct, dict):
                                continue
                            jid = str(ct.get("id") or "")
                            nm = str(ct.get("name") or "").strip()
                            pn = str(ct.get("pushname") or "").strip()
                            sn = str(ct.get("shortName") or "").strip()
                            num = str(ct.get("number") or "").strip()
                            display = nm or pn or sn or num or jid
                            _add(display, jid, [nm, pn, sn, num], recency_bonus=0.0)
                except Exception:
                    pass

                # 1b. Recent 200 Chats Overview (recency boost so active friends rank higher)
                try:
                    ov = await client.get(
                        f"{base_url}/api/{session}/chats/overview",
                        params={"limit": 200},
                        headers=headers,
                    )
                    if ov.status_code == 200 and isinstance(ov.json(), list):
                        chats = ov.json()
                        for idx, ch in enumerate(chats):
                            jid = str(ch.get("id") or "")
                            name = str(ch.get("name") or jid).strip()
                            bonus = max(0.0, 0.05 * (1.0 - idx / max(1, len(chats))))
                            _add(name, jid, [name], recency_bonus=bonus)
                except Exception:
                    pass

                # 1c. Merge duplicate @lid <-> @c.us entries belonging to the same person via /lids
                try:
                    lr = await client.get(
                        f"{base_url}/api/{session}/lids",
                        params={"limit": 200},
                        headers=headers,
                    )
                    if lr.status_code == 200 and isinstance(lr.json(), list):
                        lid_to_pn: dict[str, str] = {}
                        for entry in lr.json():
                            if isinstance(entry, dict) and entry.get("lid") and entry.get("pn"):
                                lid_val = str(entry["lid"]).strip()
                                pn_raw = str(entry["pn"]).strip()
                                pn_digits = "".join(ch for ch in pn_raw.split("@", 1)[0] if ch.isdigit())
                                pn_norm = f"{pn_digits}@c.us" if pn_digits else pn_raw.replace("@s.whatsapp.net", "@c.us")
                                lid_to_pn[lid_val] = pn_norm
                        if lid_to_pn:
                            by_jid = {d["chat_id"]: d for d in directory}
                            to_drop: set[str] = set()
                            for lid_jid, pn_jid in lid_to_pn.items():
                                lid_entry = by_jid.get(lid_jid)
                                pn_entry = by_jid.get(pn_jid)
                                if lid_entry and pn_entry:
                                    for al in lid_entry["aliases"]:
                                        if al and al not in pn_entry["aliases"]:
                                            pn_entry["aliases"].append(al)
                                    pn_entry["recency_bonus"] = max(pn_entry["recency_bonus"], lid_entry["recency_bonus"])
                                    to_drop.add(lid_jid)
                            if to_drop:
                                directory = [d for d in directory if d["chat_id"] not in to_drop]
                except Exception:
                    pass
        except Exception:
            pass

        # Also deduplicate masked @lid chat entries sharing the same normalized real alias with an @c.us contact
        cus_by_norm: dict[str, dict[str, Any]] = {}
        for d in directory:
            if str(d["chat_id"]).endswith("@c.us") and not _is_masked_display(d["name"]):
                nk = self._norm_contact_text(d["name"])
                if nk:
                    cus_by_norm[nk] = d
        deduped: list[dict[str, Any]] = []
        for d in directory:
            if str(d["chat_id"]).endswith("@lid"):
                matched_cus = next(
                    (
                        cus_by_norm[self._norm_contact_text(al)]
                        for al in d["aliases"]
                        if self._norm_contact_text(al) in cus_by_norm
                    ),
                    None,
                )
                if matched_cus is not None:
                    matched_cus["recency_bonus"] = max(matched_cus["recency_bonus"], d["recency_bonus"])
                    continue
            deduped.append(d)
        directory = deduped

        # 2. Local Tiara Contacts DB
        try:
            rows = (await ctx.db.execute(select(Contact))).scalars().all()
            for c in rows:
                if not c.phone_e164 or c.phone_e164.endswith(("@g.us", "@broadcast", "@newsletter")):
                    continue
                jid = c.phone_e164 if "@" in c.phone_e164 else f"{''.join(ch for ch in c.phone_e164 if ch.isdigit())}@c.us"
                _add(c.name or jid, jid, [c.name or "", c.phone_e164], recency_bonus=0.03)
        except Exception:
            pass

        return directory

    async def _build_jid_name_map(self, ctx: DiademContext) -> dict[str, str]:
        """Build a lookup map from `@lid`, `@c.us`, `@g.us`, and bare digits -> real contact/group display names."""
        name_map: dict[str, str] = {}

        def _put(jid: str, display: str) -> None:
            j = (jid or "").strip()
            d = (display or "").strip()
            if not j or not d or d == j or d.endswith(("@lid", "@c.us", "@g.us")):
                return
            name_map[j] = d
            bare = j.split("@", 1)[0]
            if bare and bare not in name_map:
                name_map[bare] = d

        # 1. Local Contacts DB
        try:
            rows = (await ctx.db.execute(select(Contact))).scalars().all()
            for c in rows:
                if c.phone_e164 and c.name:
                    _put(c.phone_e164, c.name)
        except Exception:
            pass

        # 2. Live WAHA contacts + chats overview + LID mapping
        try:
            base_url, api_key, session = self._resolve_endpoint("personal", ctx.settings)
            headers = {"X-Api-Key": api_key} if api_key else {}
            async with httpx.AsyncClient(timeout=10.0) as client:
                try:
                    cr = await client.get(f"{base_url}/api/contacts/all", params={"session": session}, headers=headers)
                    if cr.status_code == 200 and isinstance(cr.json(), list):
                        for ct in cr.json():
                            if not isinstance(ct, dict):
                                continue
                            jid = str(ct.get("id") or "")
                            disp = str(ct.get("name") or ct.get("pushname") or ct.get("shortName") or "").strip()
                            if jid and disp:
                                _put(jid, disp)
                except Exception:
                    pass
                try:
                    ov = await client.get(f"{base_url}/api/{session}/chats/overview", params={"limit": 150}, headers=headers)
                    if ov.status_code == 200 and isinstance(ov.json(), list):
                        for ch in ov.json():
                            jid = str(ch.get("id") or "")
                            disp = str(ch.get("name") or "").strip()
                            if jid and disp:
                                _put(jid, disp)
                except Exception:
                    pass
                try:
                    lr = await client.get(f"{base_url}/api/{session}/lids", params={"limit": 200}, headers=headers)
                    if lr.status_code == 200 and isinstance(lr.json(), list):
                        for entry in lr.json():
                            if not isinstance(entry, dict):
                                continue
                            lid = str(entry.get("lid") or "")
                            pn = str(entry.get("pn") or "")
                            if lid and pn:
                                resolved = name_map.get(pn) or name_map.get(pn.split("@", 1)[0])
                                if resolved:
                                    _put(lid, resolved)
                                else:
                                    _put(lid, "+" + pn.split("@", 1)[0])
                except Exception:
                    pass
        except Exception:
            pass
        return name_map

    @staticmethod
    def _resolve_sender_display(raw_sender: str, name_map: dict[str, str]) -> str:
        s = (raw_sender or "").strip()
        if not s:
            return "Unknown"
        if s in name_map:
            return name_map[s]
        bare = s.split("@", 1)[0]
        if bare in name_map:
            return name_map[bare]
        if s.endswith("@c.us") and bare.isdigit():
            return f"+{bare}"
        return s

    async def search_dm_contacts_ranked(
        self, target: str, ctx: DiademContext, top_k: int = 5
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Fuzzy + punctuation-normalized WhatsApp DM contact matcher.
        Returns `(exact_match_or_None, top_k_ranked_candidates)`.
        - Never returns `@g.us` group chats.
        - `exact_match` is set ONLY when there is a single unambiguous high-confidence hit (`score >= 0.90`).
        - Otherwise `top_k_ranked_candidates` gives up to 5 best fuzzy candidates for Follow-Up disambiguation!"""
        clean = (target or "").strip()
        if not clean:
            return None, []
        if clean.endswith("@g.us"):
            return {"name": clean, "chat_id": clean, "is_group": "true", "score": 1.0}, []
        if clean.endswith("@lid"):
            name_map = await self._build_jid_name_map(ctx)
            resolved = name_map.get(clean) or name_map.get(clean.split("@", 1)[0]) or clean
            hit = {"name": resolved, "chat_id": clean, "is_group": "false", "score": 1.0}
            return hit, [hit]
        if clean.endswith("@c.us"):
            hit = {"name": clean, "chat_id": clean, "is_group": "false", "score": 1.0}
            return hit, [hit]
        digits = "".join(ch for ch in clean if ch.isdigit())
        if len(digits) >= 10 and len(digits) >= len(clean) - 4:
            hit = {"name": clean, "chat_id": f"{digits}@c.us", "is_group": "false", "score": 1.0}
            return hit, [hit]

        q_norm = self._norm_contact_text(clean)
        q_tokens = [t for t in q_norm.split() if t]
        directory = await self._fetch_all_dm_directory(ctx)
        if not directory:
            return None, []

        scored: list[dict[str, Any]] = []
        for entry in directory:
            best = 0.0
            for alias in entry["aliases"]:
                a_norm = self._norm_contact_text(alias)
                if not a_norm:
                    continue
                if a_norm == q_norm:
                    best = max(best, 1.0)
                    continue
                if q_norm and q_norm in a_norm:
                    ratio = len(q_norm) / max(len(a_norm), 1)
                    best = max(best, 0.86 + 0.10 * ratio)
                elif a_norm and a_norm in q_norm and len(a_norm) >= 3:
                    best = max(best, 0.84)
                # Full-string fuzzy similarity
                seq_full = difflib.SequenceMatcher(None, q_norm, a_norm).ratio()
                best = max(best, seq_full * 0.88)
                # Token-level fuzzy similarity (catches "pamify" vs "Pammy" or "David FUTMinna")
                a_tokens = [t for t in a_norm.split() if t]
                if q_tokens and a_tokens:
                    tok_scores = [
                        max(difflib.SequenceMatcher(None, qt, at).ratio() for at in a_tokens)
                        for qt in q_tokens
                    ]
                    avg_tok = sum(tok_scores) / len(tok_scores)
                    best = max(best, avg_tok * 0.86)
            final_score = round(min(1.0, best + entry.get("recency_bonus", 0.0)), 4)
            scored.append(
                {
                    "name": entry["name"],
                    "chat_id": entry["chat_id"],
                    "is_group": "false",
                    "score": final_score,
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        top_candidates = [c for c in scored if c["score"] >= 0.38][:top_k]
        if not top_candidates:
            # Always surface top recent DM contacts as fallback options if directory isn't empty
            top_candidates = scored[:top_k]

        if scored and scored[0]["score"] >= 0.90:
            if len(scored) == 1 or (scored[0]["score"] - scored[1]["score"]) >= 0.08:
                return scored[0], top_candidates
            # If tied candidates within 0.08 share the exact same normalized contact name (e.g. duplicate @lid + @c.us),
            # prefer the @c.us entry as an unambiguous exact match!
            top_norm = self._norm_contact_text(scored[0]["name"])
            tied_close = [c for c in scored if (scored[0]["score"] - c["score"]) < 0.08]
            if top_norm and all(self._norm_contact_text(c["name"]) == top_norm for c in tied_close):
                cus_hit = next((c for c in tied_close if str(c["chat_id"]).endswith("@c.us")), scored[0])
                return cus_hit, top_candidates
        return None, top_candidates

    async def resolve_dm_contacts(self, target: str, ctx: DiademContext) -> list[dict[str, str]]:
        """Backward-compatible wrapper returning exact match or ranked fuzzy DM candidates."""
        exact, top = await self.search_dm_contacts_ranked(target, ctx, top_k=5)
        if exact is not None:
            return [exact]
        return top

    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="send_owner_message",
                description="Send a self-reminder/alert ONLY to Tobi's own phone — NEVER use this to message another contact (use send_personal_reply).",
                input_schema={"type": "object", "properties": {"chat_id": {"type": "string"}, "text": {"type": "string"}}, "required": ["text"]},
                default_tier=self.get_tool_default_tier("send_owner_message"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="send_personal_reply",
                description="Send a reply as Tobi via the optional personal WAHA endpoint (typing delay + rate-limited).",
                input_schema={"type": "object", "properties": {"chat_id": {"type": "string"}, "text": {"type": "string"}}, "required": ["chat_id", "text"]},
                default_tier=self.get_tool_default_tier("send_personal_reply"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="get_session_status",
                description="Check WAHA session connection status ('tiara' or 'personal').",
                input_schema={"type": "object", "properties": {"endpoint": {"type": "string"}}},
                default_tier=self.get_tool_default_tier("get_session_status"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="summarize_inbox",
                description="Read-only intelligence digest of recent inbound personal WhatsApp messages (urgent, casual/group) without ever sending any reply.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "hours": {"type": "integer", "description": "Lookback window in hours (default 24)."},
                        "limit": {"type": "integer", "description": "Max messages to inspect (default 50)."},
                        "unread_only": {"type": "boolean", "description": "Set true to focus only on unread chats."},
                    },
                },
                default_tier=self.get_tool_default_tier("summarize_inbox"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="read_chat_history",
                description="Read-only: fetch the last N messages from a specific WhatsApp contact or group chat by name.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "contact_or_group": {"type": "string", "description": "Name of the contact or group chat"},
                        "limit": {"type": "integer", "description": "Number of recent messages (default 15)"},
                    },
                    "required": ["contact_or_group"],
                },
                default_tier=self.get_tool_default_tier("read_chat_history"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="search_messages",
                description="Read-only: search logged personal WhatsApp messages by keyword or sender.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Keyword or sender name to search"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query"],
                },
                default_tier=self.get_tool_default_tier("search_messages"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="search_contacts",
                description="Read-only: fuzzy-search Tobi's 1-on-1 WhatsApp DM contacts (name, nickname, or phone) to get exact chat_id before sending.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Name, nickname, or phone number to look up"},
                        "top_k": {"type": "integer", "description": "Max fuzzy candidates to return (default 5)"},
                    },
                    "required": ["query"],
                },
                default_tier=self.get_tool_default_tier("search_contacts"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="list_contacts",
                description="Read-only: list Tobi's synced 1-on-1 WhatsApp DM contacts (names and phone/chat IDs, excluding group chats).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "description": "Max contacts to return (default 40)"},
                    },
                },
                default_tier=self.get_tool_default_tier("list_contacts"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="get_recent_messages",
                description="Read-only: return the N most recent personal WhatsApp messages with real resolved contact names (never raw @lid IDs).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "description": "Number of recent messages (default 5)"},
                    },
                },
                default_tier=self.get_tool_default_tier("get_recent_messages"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="draft_reply_suggestion",
                description="Read-only: read recent messages from a contact and draft a natural reply in Tobi's voice for copy/paste (NEVER sends automatically).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "contact_or_group": {"type": "string", "description": "Contact or group name"},
                        "instruction": {"type": "string", "description": "Optional guidance on what to say"},
                    },
                    "required": ["contact_or_group"],
                },
                default_tier=self.get_tool_default_tier("draft_reply_suggestion"),
            ),
        ]

    async def _send_waha_text(
        self,
        endpoint: str,
        chat_id: str,
        text: str,
        ctx: DiademContext,
        simulate_typing: bool = False,
    ) -> ToolResult:
        base_url, api_key, session = self._resolve_endpoint(endpoint, ctx.settings)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["X-Api-Key"] = api_key

        if not chat_id.endswith(("@c.us", "@g.us", "@lid")):
            digits = "".join(ch for ch in chat_id if ch.isdigit())
            chat_id = f"{digits}@c.us"

        async with httpx.AsyncClient(timeout=20.0) as client:
            if simulate_typing:
                # Human-like typing indicator & proportional delay for personal WhatsApp safety
                try:
                    await client.post(
                        f"{base_url}/api/startTyping",
                        json={"session": session, "chatId": chat_id},
                        headers=headers,
                    )
                    delay = min(6.0, max(1.5, len(text) * 0.04))
                    await asyncio.sleep(delay)
                    await client.post(
                        f"{base_url}/api/stopTyping",
                        json={"session": session, "chatId": chat_id},
                        headers=headers,
                    )
                except Exception:
                    pass

            try:
                resp = await client.post(
                    f"{base_url}/api/sendText",
                    json={"session": session, "chatId": chat_id, "text": text},
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                return ToolResult(ok=False, error=f"WAHA send failed ({endpoint}): {exc}")
        return ToolResult(ok=True, data={"endpoint": endpoint, "chat_id": chat_id, "response": data}, summary=f"Sent via {endpoint} WAHA.")

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        if tool_name == "send_owner_message":
            chat_id = str(args.get("chat_id") or ctx.settings.owner_phone_e164)
            text = str(args.get("text", "")).strip()
            if not chat_id or not text:
                return ToolResult(ok=False, error="Both `chat_id` (or OWNER_PHONE_E164) and `text` are required.")
            return await self._send_waha_text("tiara", chat_id, text, ctx, simulate_typing=False)

        if tool_name == "send_personal_reply":
            policy = await self.get_runtime_send_policy(ctx)
            if policy["send_mode"] == "read_only":
                return ToolResult(
                    ok=False,
                    error="Personal WhatsApp is locked in Read-Only mode (zero outbound sending). Switch Send Mode to `escalate_approve` in Diadem Studio to send approved drafts.",
                )
            chat_id = str(args.get("chat_id") or args.get("contact_name") or "").strip()
            text = str(args.get("text", "")).strip()
            if not chat_id or not text:
                return ToolResult(ok=False, error="Both `chat_id` (or contact name) and `text` are required.")
            # Hard Safety Lock: Group chats (@g.us) are STRICTLY BLOCKED for outbound sends
            if chat_id.endswith("@g.us"):
                return ToolResult(
                    ok=False,
                    error="Sending to WhatsApp group chats (@g.us) is strictly blocked by your safety policy.",
                )
            if not chat_id.endswith(("@c.us", "@lid")):
                resolved = await self.resolve_dm_contacts(chat_id, ctx)
                if not resolved:
                    return ToolResult(ok=False, error=f"Could not find WhatsApp contact matching '{chat_id}'.")
                if resolved[0].get("is_group") == "true":
                    return ToolResult(
                        ok=False,
                        error=f"'{resolved[0]['name']}' is a WhatsApp group chat — group sends are strictly blocked.",
                    )
                chat_id = resolved[0]["chat_id"]

            ok_rate, rate_err = self._check_personal_rate_limit(policy["max_sends_per_hour"])
            if not ok_rate:
                return ToolResult(ok=False, error=rate_err)

            res = await self._send_waha_text("personal", chat_id, text, ctx, simulate_typing=True)
            if res.ok:
                self._personal_sent_timestamps.append(time.monotonic())
                ctx.db.add(
                    MessageLog(
                        channel="waha_personal",
                        direction="outbound",
                        sender=ctx.settings.owner_name,
                        content=f"[To {args.get('contact_name') or chat_id}] {text}",
                    )
                )
                await ctx.db.commit()
            return res

        if tool_name == "search_contacts":
            q = str(args.get("query") or args.get("name") or "").strip()
            top_k = max(1, min(10, int(args.get("top_k") or 5)))
            # If user/model tapped "Search contacts" with no query yet, list top 10 recent DM contacts instead of scolding!
            if not q or q.lower() in ("all", "contacts", "list", "search contacts"):
                return await self.execute_tool("list_contacts", {"limit": 10}, ctx)
            exact, candidates = await self.search_dm_contacts_ranked(q, ctx, top_k=top_k)
            if exact is not None and exact.get("is_group") == "true":
                return ToolResult(
                    ok=False,
                    data={"exact_match": exact, "candidates": [], "blocked_group": True},
                    error=f"'{exact['name']}' is a WhatsApp group chat (@g.us) — outbound group sends are strictly blocked.",
                )
            lines: list[str] = []
            if exact is not None:
                eid = "DM" if str(exact["chat_id"]).endswith("@lid") else str(exact["chat_id"])
                lines.append(f"Exact DM match: {exact['name']} ({eid}, score={exact['score']})")
            elif candidates:
                lines.append(f"No exact match for '{q}'. Top {len(candidates)} fuzzy DM candidates:")
                for c in candidates:
                    cid_disp = "DM" if str(c["chat_id"]).endswith("@lid") else str(c["chat_id"])
                    lines.append(f"- {c['name']} ({cid_disp}, score={c['score']})")
            else:
                lines.append(f"No synced WhatsApp DM contacts matched '{q}'.")
            return ToolResult(
                ok=True,
                data={
                    "query": q,
                    "exact_match": exact,
                    "candidates": candidates,
                    "count": len(candidates),
                },
                summary="\n".join(lines),
            )

        if tool_name == "list_contacts":
            limit = max(1, min(150, int(args.get("limit") or 40)))
            directory = await self._fetch_all_dm_directory(ctx)
            # Prioritize named contacts & recent chats first
            directory.sort(
                key=lambda x: (
                    0 if x["name"] != x["chat_id"] else 1,
                    -float(x.get("recency_bonus") or 0.0),
                    x["name"].lower(),
                )
            )
            shown = directory[:limit]
            if not shown:
                return ToolResult(
                    ok=True,
                    data={"contacts": [], "total": 0},
                    summary="No synced 1-on-1 WhatsApp DM contacts found yet. Make sure WAHA is paired in Diadem Studio.",
                )
            lines = [f"Found **{len(directory)}** WhatsApp DM contacts (showing top {len(shown)}):"]
            for c in shown:
                short_id = str(c["chat_id"]).split("@", 1)[0]
                label = f"{c['name']} (`{short_id}`)" if c["name"] != short_id else f"`{short_id}`"
                lines.append(f"- {label}")
            return ToolResult(
                ok=True,
                data={
                    "contacts": [{"name": c["name"], "chat_id": c["chat_id"]} for c in shown],
                    "total": len(directory),
                },
                summary="\n".join(lines),
            )

        if tool_name == "get_recent_messages":
            limit = max(1, min(20, int(args.get("limit") or 5)))
            name_map = await self._build_jid_name_map(ctx)
            rows = (
                await ctx.db.execute(
                    select(MessageLog)
                    .where(MessageLog.channel == "waha_personal", MessageLog.direction == "inbound")
                    .order_by(MessageLog.created_at.desc())
                    .limit(limit * 3)
                )
            ).scalars().all()
            items: list[dict[str, str]] = []
            for r in rows:
                s = str(r.sender or "")
                if s.endswith(("@broadcast", "@newsletter")) or s == "status@broadcast":
                    continue
                display = self._resolve_sender_display(s, name_map)
                kind = "Group" if s.endswith("@g.us") else "DM"
                items.append(
                    {
                        "sender": display,
                        "raw_sender": s,
                        "kind": kind,
                        "body": " ".join((r.content or "").split())[:240],
                        "time": r.created_at.strftime("%b %d %H:%M UTC") if r.created_at else "recent",
                    }
                )
                if len(items) >= limit:
                    break
            if not items:
                return ToolResult(ok=True, data={"messages": []}, summary="No recent inbound WhatsApp messages found.")
            lines = [f"### {len(items)} Most Recent WhatsApp Messages"]
            for i, m in enumerate(items, start=1):
                lines.append(f'{i}. **[{m["kind"]}] {m["sender"]}** ({m["time"]}): "{m["body"]}"')
            return ToolResult(ok=True, data={"messages": items}, summary="\n".join(lines))

        if tool_name == "summarize_inbox":
            hours = max(1, min(168, int(args.get("hours", 24))))
            limit = max(5, min(100, int(args.get("limit", 50))))
            since = datetime.now(timezone.utc) - timedelta(hours=hours)
            rows = (
                await ctx.db.execute(
                    select(MessageLog)
                    .where(
                        MessageLog.channel == "waha_personal",
                        MessageLog.direction == "inbound",
                        MessageLog.created_at >= since,
                    )
                    .order_by(MessageLog.created_at.desc())
                    .limit(limit)
                )
            ).scalars().all()
            def _is_noise_jid(jid: str) -> bool:
                low = (jid or "").lower()
                return (
                    low == "status@broadcast"
                    or low.endswith("@broadcast")
                    or low.endswith("@newsletter")
                )

            def _clean_trim(text: str, max_len: int = 240) -> str:
                s = " ".join((text or "").split()).strip()
                if len(s) <= max_len:
                    return s
                cut = s[:max_len]
                # Prefer ending at a clean sentence boundary if reasonably near the end
                for sep in (". ", "! ", "? "):
                    pos = cut.rfind(sep)
                    if pos >= max_len // 2:
                        return cut[: pos + 1].strip()
                # Otherwise cut at the last full word (never mid-word like "Please " or "No")
                if " " in cut:
                    cut = cut.rsplit(" ", 1)[0]
                return cut.rstrip(" ,;:-") + "…"

            raw_items: list[dict[str, str]] = []
            seen_exact: set[str] = set()
            for m in reversed(rows):
                if _is_noise_jid(m.sender or ""):
                    continue
                clean_body = _clean_trim(m.content or "", 260)
                if not clean_body:
                    continue
                sig = f"{(m.sender or '').lower()}::{clean_body[:80].lower()}"
                if sig in seen_exact:
                    continue
                seen_exact.add(sig)
                ts = m.created_at.strftime("%H:%M") if m.created_at else "--:--"
                raw_items.append({"kind": "DM", "sender": str(m.sender or "Unknown"), "time": ts, "body": clean_body})

            # Always also pull live read-only chat overview from WAHA so recent DMs & Groups
            # appear even when only a few webhook events have arrived since pairing.
            waha_diag: str | None = None
            if ctx.settings.waha_tiara_url:
                try:
                    base_url, api_key, session = self._resolve_endpoint("tiara", ctx.settings)
                    headers = {"X-Api-Key": api_key} if api_key else {}
                    async with httpx.AsyncClient(timeout=12.0) as client:
                        ov = await client.get(
                            f"{base_url}/api/{session}/chats/overview",
                            params={"limit": 15},
                            headers=headers,
                        )
                        if ov.status_code in (400, 422) and "noweb" in ov.text.lower():
                            cfg_payload: dict[str, Any] = {
                                "config": {
                                    "noweb": {"store": {"enabled": True, "full_sync": True}},
                                    "webhooks": [
                                        {
                                            "url": "http://backend:8000/v1/webhooks/waha/personal",
                                            "events": ["message"],
                                            **(
                                                {"hmac": {"key": ctx.settings.waha_webhook_secret}}
                                                if ctx.settings.waha_webhook_secret
                                                else {}
                                            ),
                                        }
                                    ],
                                }
                            }
                            put_r = await client.put(
                                f"{base_url}/api/sessions/{session}",
                                json=cfg_payload,
                                headers=headers,
                            )
                            if put_r.status_code < 400:
                                await client.post(f"{base_url}/api/sessions/{session}/restart", headers=headers)
                                waha_diag = (
                                    "Enabled WAHA's NOWEB message store (`full_sync=True`) & read-only webhook on your paired session and restarted it. "
                                    "Wait ~8 seconds for sync, then ask again!"
                                )
                            else:
                                waha_diag = f"WAHA NOWEB store is disabled and auto-enable returned HTTP {put_r.status_code}: {put_r.text[:160]}"
                        elif ov.status_code == 200 and ov.content:
                            chats = ov.json() if isinstance(ov.json(), list) else []
                            for ch in chats:
                                chat_id_str = str(ch.get("id") or "")
                                if _is_noise_jid(chat_id_str):
                                    continue
                                name = str(ch.get("name") or chat_id_str or "Unknown")
                                kind = "Group" if chat_id_str.endswith("@g.us") else "DM"
                                last_msg = ch.get("lastMessage") or {}
                                if last_msg.get("fromMe") is True:
                                    continue
                                raw_msg = (last_msg.get("_data") or {}).get("message") or {}
                                body = str(
                                    last_msg.get("body")
                                    or raw_msg.get("conversation")
                                    or (raw_msg.get("extendedTextMessage") or {}).get("text")
                                    or ""
                                ).strip()
                                if body:
                                    clean_body = _clean_trim(body, 260)
                                    sig = f"{name.lower()}::{clean_body[:80].lower()}"
                                    if sig in seen_exact:
                                        continue
                                    seen_exact.add(sig)
                                    raw_items.append({"kind": kind, "sender": name, "time": "recent", "body": clean_body})
                        elif ov.status_code >= 400:
                            waha_diag = f"WAHA chats/overview returned HTTP {ov.status_code}: {ov.text[:160]}"
                except Exception as exc:
                    waha_diag = f"WAHA live overview error: {exc}"

            if not raw_items:
                msg = (
                    waha_diag
                    or f"No inbound personal WhatsApp messages found in the last {hours}h. (Read-only listener active — zero messages sent.)"
                )
                return ToolResult(
                    ok=True,
                    data={"count": 0, "hours": hours, "diagnostic": waha_diag},
                    summary=msg,
                )

            # Deduplicate identical/repeated forwards across multiple groups (e.g. TEDx announcement in 2 groups)
            deduped: list[dict[str, Any]] = []
            by_body_key: dict[str, dict[str, Any]] = {}
            for item in raw_items:
                body_key = item["body"][:70].lower().strip()
                if len(body_key) >= 24 and body_key in by_body_key:
                    existing = by_body_key[body_key]
                    if item["sender"] not in existing["senders"]:
                        existing["senders"].append(item["sender"])
                else:
                    entry = {
                        "kind": item["kind"],
                        "senders": [item["sender"]],
                        "body": item["body"],
                    }
                    deduped.append(entry)
                    if len(body_key) >= 24:
                        by_body_key[body_key] = entry

            name_map = await self._build_jid_name_map(ctx)
            verbatim_items: list[dict[str, str]] = []
            numbered_lines: list[str] = []
            for i, d in enumerate(deduped):
                resolved_senders = [self._resolve_sender_display(s, name_map) for s in d["senders"]]
                is_any_group = d["kind"] == "Group" or any(str(s).endswith("@g.us") for s in d["senders"])
                kind_lbl = "Group" if is_any_group else "DM"
                sender_label = " & ".join(dict.fromkeys(resolved_senders))
                line = f'- [{kind_lbl}] {sender_label}: "{d["body"]}"'
                verbatim_items.append({"kind": kind_lbl, "sender": sender_label, "body": d["body"], "line": line})
                numbered_lines.append(f"[{i}] {line}")

            sys_p = (
                f"You are Tiara, {ctx.settings.owner_name}'s Chief-of-Staff WhatsApp Intelligence Profiler (READ-ONLY).\n"
                "Analyze the numbered messages below and output ONLY a single valid JSON object in English:\n"
                '{"executive_summary": "<2-3 crisp sentences speaking DIRECTLY to Tobi as \'you\'/\'your\' (NEVER say \'The user\' or \'Tobi has\') — zero invented facts>", '
                '"urgent_indices": [<int indices of direct personal requests or real deadlines>], '
                '"recommended_actions": [{"label": "<specific 3-6 word action naming the person/topic, NEVER generic \'Create Task\' or \'Add to Calendar\'>", "prompt": "<exact /calendar, /tasks, or /whatsapp command Tiara can run>"}]}\n'
                "Rules:\n"
                "- ALWAYS address Tobi in second person ('You have...', 'Your...'). NEVER write 'The user' or 'Tobi has'.\n"
                "- Base every summary sentence and recommended action STRICTLY on facts written in the messages.\n"
                "- Recommend 0 to 3 SPECIFIC concrete actions (e.g. 'Send receipt to Pammy', 'Reply to David about Friday') — return [] if nothing actionable.\n"
                "- OTP/verification codes, casual greetings, memes, and broadcasts are NOT urgent."
            )
            exec_summary = ""
            urgent_idx: set[int] = set()
            rec_actions: list[dict[str, str]] = []
            try:
                import json as _json

                raw_cls = await ctx.llm.chat(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": "\n".join(numbered_lines)}],
                    role="agent",
                    temperature=0.15,
                    max_tokens=260,
                    json_mode=True,
                )
                parsed = _json.loads(raw_cls)
                if isinstance(parsed, dict):
                    exec_summary = str(parsed.get("executive_summary") or "").strip()
                    if isinstance(parsed.get("urgent_indices"), list):
                        urgent_idx = {int(x) for x in parsed["urgent_indices"] if isinstance(x, int) and 0 <= x < len(verbatim_items)}
                    if isinstance(parsed.get("recommended_actions"), list):
                        for act in parsed["recommended_actions"][:3]:
                            if isinstance(act, dict) and act.get("label") and act.get("prompt"):
                                rec_actions.append({"label": str(act["label"]).strip(), "prompt": str(act["prompt"]).strip()})
            except Exception:
                exec_summary = f"Scanned {len(verbatim_items)} unique WhatsApp conversation(s) from the last {hours}h."

            urgent_items = [verbatim_items[i] for i in range(len(verbatim_items)) if i in urgent_idx]
            casual_items = [verbatim_items[i] for i in range(len(verbatim_items)) if i not in urgent_idx]

            md_parts = []
            if exec_summary:
                md_parts.append(f"### Chief-of-Staff Summary\n{exec_summary}")
            md_parts.append(
                "### Urgent / Direct Requests\n"
                + ("\n".join(x["line"] for x in urgent_items) if urgent_items else "- None.")
            )
            if rec_actions:
                md_parts.append(
                    "### Recommended Actions\n"
                    + "\n".join(f"- **{a['label']}**" for a in rec_actions)
                )
            digest_md = "\n\n".join(md_parts)

            return ToolResult(
                ok=True,
                data={
                    "digest_kind": "whatsapp",
                    "count": len(verbatim_items),
                    "urgent_count": len(urgent_items),
                    "hours": hours,
                    "executive_summary": exec_summary,
                    "urgent": urgent_items,
                    "casual": casual_items,
                    "recommended_actions": rec_actions,
                    "digest": digest_md,
                },
                summary=digest_md,
            )

        if tool_name == "read_chat_history":
            target = str(args.get("contact_or_group") or "").strip()
            limit = max(3, min(30, int(args.get("limit", 15))))
            if not target:
                return ToolResult(ok=False, error="`contact_or_group` is required.")
            if not ctx.settings.waha_tiara_url:
                return ToolResult(ok=False, error="WAHA server URL is not configured.")
            base_url, api_key, session = self._resolve_endpoint("tiara", ctx.settings)
            headers = {"X-Api-Key": api_key} if api_key else {}
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    ov = await client.get(f"{base_url}/api/{session}/chats/overview", params={"limit": 40}, headers=headers)
                    ov.raise_for_status()
                    chats = ov.json() if isinstance(ov.json(), list) else []
                    t_low = target.lower()
                    matched = next(
                        (
                            c
                            for c in chats
                            if t_low in str(c.get("name") or "").lower() or t_low in str(c.get("id") or "").lower()
                        ),
                        None,
                    )
                    if matched is None:
                        exact, cands = await self.search_dm_contacts_ranked(target, ctx, top_k=1)
                        pick = exact or (cands[0] if cands and float(cands[0].get("score") or 0) >= 0.55 else None)
                        if pick is not None:
                            matched = {"id": pick["chat_id"], "name": pick["name"]}
                    if matched is None:
                        return ToolResult(ok=True, data={"messages": []}, summary=f"No WhatsApp chat found matching **{target}**.")
                    chat_id = str(matched.get("id") or "")
                    chat_name = str(matched.get("name") or chat_id)
                    m_resp = await client.get(
                        f"{base_url}/api/{session}/chats/{chat_id}/messages",
                        params={"limit": limit},
                        headers=headers,
                    )
                    m_resp.raise_for_status()
                    raw_msgs = m_resp.json() if isinstance(m_resp.json(), list) else []
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to read WhatsApp chat '{target}': {exc}")

            formatted: list[dict[str, Any]] = []
            lines: list[str] = []
            for m in reversed(raw_msgs):
                body = str(m.get("body") or "").strip()
                if not body:
                    continue
                who = "You" if m.get("fromMe") else str((m.get("_data") or {}).get("notifyName") or chat_name)
                clean = " ".join(body.split())[:240]
                formatted.append({"sender": who, "body": clean, "fromMe": bool(m.get("fromMe"))})
                lines.append(f'- **{who}**: "{clean}"')
            if not lines:
                return ToolResult(ok=True, data={"chat": chat_name, "messages": []}, summary=f"No recent text messages found in **{chat_name}**.")
            return ToolResult(
                ok=True,
                data={"chat": chat_name, "chat_id": chat_id, "messages": formatted},
                summary=f"### Recent WhatsApp Thread: {chat_name} ({len(lines)})\n" + "\n".join(lines[-limit:]),
            )

        if tool_name == "search_messages":
            query = str(args.get("query") or "").strip().lower()
            limit = max(3, min(30, int(args.get("limit", 15))))
            if not query:
                return ToolResult(ok=False, error="`query` is required.")
            name_map = await self._build_jid_name_map(ctx)
            rows = (
                await ctx.db.execute(
                    select(MessageLog)
                    .where(MessageLog.channel == "waha_personal", MessageLog.direction == "inbound")
                    .order_by(MessageLog.created_at.desc())
                    .limit(200)
                )
            ).scalars().all()
            hits: list[tuple[str, str, MessageLog]] = []
            for m in rows:
                s = str(m.sender or "")
                if s == "status@broadcast" or s.endswith(("@broadcast", "@newsletter")):
                    continue
                display = self._resolve_sender_display(s, name_map)
                if query in (m.content or "").lower() or query in s.lower() or query in display.lower():
                    kind = "Group" if s.endswith("@g.us") else "DM"
                    hits.append((display, kind, m))
                    if len(hits) >= limit:
                        break
            if not hits:
                return ToolResult(ok=True, data={"matches": []}, summary=f"No logged WhatsApp messages matched **{query}**.")
            lines = [f'- **[{kind}] {disp}**: "{" ".join((m.content or "").split())[:180]}"' for disp, kind, m in hits]
            return ToolResult(
                ok=True,
                data={"matches": [{"sender": disp, "kind": kind, "content": m.content} for disp, kind, m in hits]},
                summary=f"### WhatsApp Messages matching `{query}` ({len(hits)})\n" + "\n".join(lines),
            )

        if tool_name == "draft_reply_suggestion":
            target = str(args.get("contact_or_group") or "").strip()
            instruction = str(args.get("instruction") or "").strip()
            if not target:
                return ToolResult(ok=False, error="`contact_or_group` is required.")
            hist = await self.execute_tool("read_chat_history", {"contact_or_group": target, "limit": 8}, ctx)
            thread_ctx = hist.summary if hist.ok else f"(No recent thread history found for {target})"
            sys_p = (
                f"[MODE: proxy] [PLATFORM: whatsapp] [CONTACT: {target}]\n"
                f"Draft a single natural, concise WhatsApp reply as {ctx.settings.owner_name} in his authentic casual voice. "
                "Output ONLY the reply text (no quotes, no explanation, no AI disclaimers)."
            )
            user_p = f"Recent thread:\n{thread_ctx}\n\nGuidance: {instruction or 'Reply naturally and helpfully.'}"
            try:
                draft = await ctx.llm.chat(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                    role="voice",
                    temperature=0.45,
                    max_tokens=160,
                )
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to draft reply suggestion: {exc}")
            clean_draft = draft.strip().strip('"')
            return ToolResult(
                ok=True,
                data={"contact": target, "suggested_reply": clean_draft, "read_only": True},
                summary=f"**Suggested WhatsApp Reply to {target}** *(Read-Only — not sent)*:\n\n> {clean_draft}",
            )

        if tool_name == "get_session_status":
            endpoint = str(args.get("endpoint", "tiara"))
            base_url, api_key, session = self._resolve_endpoint(endpoint, ctx.settings)
            headers = {"X-Api-Key": api_key} if api_key else {}
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{base_url}/api/sessions/{session}", headers=headers)
                resp.raise_for_status()
                return ToolResult(ok=True, data=resp.json(), summary=f"WAHA {endpoint} session status retrieved.")

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
