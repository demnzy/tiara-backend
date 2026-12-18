"""Signal Sniper: 24/7 autonomous web & search-result diff watcher."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import difflib
import hashlib
import re
from typing import Any

import httpx
from sqlalchemy import delete, select

from app.db.models import Note, SignalWatch
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec
from app.diadems.builtin.sourcing.plugin import _ddg_search_sync, _extract_clean_text


async def _fetch_signal_snapshot(target: str, mode: str) -> tuple[str, str]:
    """Fetch normalized live text snapshot + SHA-256 hash for a URL or search query."""
    if mode == "url" or target.startswith(("http://", "https://")):
        async with httpx.AsyncClient(timeout=18.0, follow_redirects=True) as client:
            resp = await client.get(target, headers={"User-Agent": "ProjectTiara-SignalSniper/1.0"})
            resp.raise_for_status()
        text = _extract_clean_text(resp.text)[:4000]
    else:
        results = await asyncio.to_thread(_ddg_search_sync, target, 5)
        text = "\n".join(f"- {r['title']} ({r['url']}): {r['snippet']}" for r in results)

    normalized = re.sub(r"\s+", " ", text).strip()
    digest = hashlib.sha256(normalized.encode("utf-8", errors="ignore")).hexdigest()[:24]
    return normalized[:2000], digest


class SignalSniperDiadem(BaseDiadem):
    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="create_watch",
                description="Create a persistent 24/7 watch on a URL (e.g. scholarship/results page) or live web search query.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Short label for this watch"},
                        "target": {"type": "string", "description": "URL (https://...) or web search query to monitor"},
                        "watch_for": {"type": "string", "description": "Optional specific keyword/event condition to alert on (e.g. 'applications open')"},
                    },
                    "required": ["name", "target"],
                },
                default_tier=self.get_tool_default_tier("create_watch"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="list_watches",
                description="List all active Signal Sniper watches and when they were last checked.",
                input_schema={"type": "object", "properties": {}},
                default_tier=self.get_tool_default_tier("list_watches"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="check_watches_now",
                description="Poll all active Signal Sniper watches right now, diff against previous snapshots, and report any changes.",
                input_schema={"type": "object", "properties": {}},
                default_tier=self.get_tool_default_tier("check_watches_now"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="remove_watch",
                description="Delete an active Signal Sniper watch by ID or name.",
                input_schema={"type": "object", "properties": {"watch_id": {"type": "string"}}, "required": ["watch_id"]},
                default_tier=self.get_tool_default_tier("remove_watch"),
            ),
        ]

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        if tool_name == "create_watch":
            name = str(args.get("name") or "").strip()
            target = str(args.get("target") or "").strip()
            if not name or not target:
                return ToolResult(ok=False, error="Both `name` and `target` (URL or search query) are required.")
            mode = "url" if target.startswith(("http://", "https://")) else "search"
            snapshot, digest = "", ""
            try:
                snapshot, digest = await _fetch_signal_snapshot(target, mode)
            except Exception:
                # Allow registering watch even if target is temporarily unreachable
                snapshot, digest = "", ""

            watch_for = str(args.get("watch_for") or "").strip()
            watch = SignalWatch(
                name=name,
                target=target,
                mode=mode,
                watch_for=watch_for,
                last_hash=digest,
                last_snapshot=snapshot,
                last_checked_at=datetime.now(timezone.utc),
                active=True,
            )
            ctx.db.add(watch)
            await ctx.db.commit()
            await ctx.db.refresh(watch)
            cond_note = f" (alerting when `{watch_for}` appears)" if watch_for else ""
            return ToolResult(
                ok=True,
                data={"id": watch.id, "name": watch.name, "target": watch.target, "mode": watch.mode, "watch_for": watch_for},
                summary=f"Signal Sniper is now watching **{watch.name}** (`{watch.mode}`: `{watch.target}`){cond_note}. I'll alert you whenever it meaningfully changes.",
            )

        if tool_name == "list_watches":
            rows = (
                await ctx.db.execute(select(SignalWatch).where(SignalWatch.active.is_(True)).order_by(SignalWatch.created_at.desc()))
            ).scalars().all()
            if not rows:
                return ToolResult(
                    ok=True,
                    data={"watches": []},
                    summary="No active Signal Sniper watches yet. Tell me a URL or topic to watch (e.g. `/watch ETH Zurich SSRF results`).",
                )
            lines = [
                f"- **{w.name}** (`{w.mode}` · `{w.target}`) — last checked {w.last_checked_at.strftime('%b %d %H:%M UTC') if w.last_checked_at else 'never'}"
                for w in rows
            ]
            return ToolResult(
                ok=True,
                data={"watches": [{"id": w.id, "name": w.name, "target": w.target, "mode": w.mode} for w in rows]},
                summary=f"### Active Signal Sniper Watches ({len(rows)})\n" + "\n".join(lines),
            )

        if tool_name == "check_watches_now":
            rows = (
                await ctx.db.execute(select(SignalWatch).where(SignalWatch.active.is_(True)))
            ).scalars().all()
            if not rows:
                return ToolResult(ok=True, data={"changed": []}, summary="No active watches to check.")

            changed: list[dict[str, str]] = []
            for w in rows:
                try:
                    snap, digest = await _fetch_signal_snapshot(w.target, w.mode)
                except Exception:
                    continue
                prev_hash = w.last_hash or ""
                prev_snap = w.last_snapshot or ""
                w.last_checked_at = datetime.now(timezone.utc)
                if digest and prev_hash and digest != prev_hash:
                    # Semantic diff guard: ignore trivial <4% churn (timestamps, view counters)
                    similarity = difflib.SequenceMatcher(None, prev_snap[:1500], snap[:1500]).ratio() if prev_snap else 0.0
                    change_ratio = 1.0 - similarity
                    cond = (w.watch_for or "").strip().lower()
                    cond_hit = (not cond) or (cond in snap.lower())
                    if change_ratio >= 0.04 and cond_hit:
                        delta_summary = snap[:300]
                        try:
                            diff_msg = await ctx.llm.chat(
                                messages=[
                                    {
                                        "role": "system",
                                        "content": (
                                            "Compare PREVIOUS vs CURRENT webpage snapshots. "
                                            "If ONLY trivial timestamps/ads changed, reply strictly `NO_MATERIAL_CHANGE`. "
                                            "Otherwise summarize ONLY what meaningfully changed in 2-3 factual English bullets."
                                        ),
                                    },
                                    {"role": "user", "content": f"PREVIOUS:\n{prev_snap[:1000]}\n\nCURRENT:\n{snap[:1000]}"},
                                ],
                                role="agent",
                                temperature=0.1,
                                max_tokens=200,
                            )
                            if "NO_MATERIAL_CHANGE" in diff_msg.upper():
                                w.last_hash = digest
                                w.last_snapshot = snap
                                continue
                            if diff_msg.strip():
                                delta_summary = diff_msg.strip()
                        except Exception:
                            pass
                        changed.append({"name": w.name, "target": w.target, "preview": delta_summary})
                        note = Note(
                            title=f"Signal Alert: {w.name}",
                            markdown_body=f"**Meaningful change detected** on `{w.target}`\n\n{delta_summary}\n\n---\n{snap[:1000]}",
                            tags=["signal_sniper", "alert"],
                            source_type="signal_sniper",
                            source_url=w.target if w.mode == "url" else None,
                        )
                        ctx.db.add(note)
                if digest:
                    w.last_hash = digest
                    w.last_snapshot = snap
            await ctx.db.commit()

            if not changed:
                return ToolResult(
                    ok=True,
                    data={"checked": len(rows), "changed": []},
                    summary=f"Checked {len(rows)} watch(es) — no changes detected yet.",
                )
            lines = [f"- **{c['name']}** changed (`{c['target']}`): {c['preview'][:160]}…" for c in changed]
            return ToolResult(
                ok=True,
                data={"checked": len(rows), "changed": changed},
                summary=f"### Signal Sniper Alert — {len(changed)} Change(s) Detected\n" + "\n".join(lines),
            )

        if tool_name == "remove_watch":
            wid = str(args.get("watch_id") or "").strip()
            await ctx.db.execute(delete(SignalWatch).where((SignalWatch.id == wid) | (SignalWatch.name == wid)))
            await ctx.db.commit()
            return ToolResult(ok=True, data={"removed": wid}, summary=f"Removed watch `{wid}`.")

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
