"""Smart Notetaker & Second Brain Diadem backed by PostgreSQL + pgvector embeddings."""

from __future__ import annotations

from typing import Any

import httpx
from sqlalchemy import delete, select

from app.db.models import Note
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec
from app.diadems.builtin.sourcing.plugin import _extract_clean_text


class NotetakerDiadem(BaseDiadem):
    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="save_note",
                description="Save a structured Markdown note with tags into Tiara's semantic Second Brain.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "markdown_body": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "source_type": {"type": "string"},
                        "source_url": {"type": "string"},
                    },
                    "required": ["title", "markdown_body"],
                },
                default_tier=self.get_tool_default_tier("save_note"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="update_note",
                description="Edit an existing Vault note's title, markdown body, or tags by ID (re-embeds in pgvector).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "note_id": {"type": "string"},
                        "title": {"type": "string"},
                        "markdown_body": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["note_id"],
                },
                default_tier=self.get_tool_default_tier("update_note"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="append_to_note",
                description="Append new Markdown bullets or text to an existing Vault note by ID or title.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "note_id": {"type": "string", "description": "Note ID or exact title"},
                        "content": {"type": "string", "description": "Markdown text to append"},
                    },
                    "required": ["note_id", "content"],
                },
                default_tier=self.get_tool_default_tier("append_to_note"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="ingest_url_to_note",
                description="Fetch a webpage/article URL, synthesize a structured Markdown takeaway brief, and save it to the Vault.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "title": {"type": "string", "description": "Optional custom Vault note title"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["url"],
                },
                default_tier=self.get_tool_default_tier("ingest_url_to_note"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="search_notes",
                description="Semantically search saved notes by topic, keyword, or question and display matching note excerpts.",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]},
                default_tier=self.get_tool_default_tier("search_notes"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="list_notes",
                description="List recent Vault notes, optionally filtered by tag.",
                input_schema={"type": "object", "properties": {"tag": {"type": "string"}, "limit": {"type": "integer"}}},
                default_tier=self.get_tool_default_tier("list_notes"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="delete_note",
                description="Delete a saved note by ID (approval-gated).",
                input_schema={"type": "object", "properties": {"note_id": {"type": "string"}}, "required": ["note_id"]},
                default_tier=self.get_tool_default_tier("delete_note"),
            ),
        ]

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        if tool_name == "save_note":
            title = str(args.get("title", "Untitled Note")).strip()
            body = str(args.get("markdown_body", "")).strip()
            tags = [str(t).strip().lower() for t in args.get("tags", []) if str(t).strip()]
            source_type = str(args.get("source_type", "text"))
            source_url = args.get("source_url")
            emb = ctx.memory.embedder.embed(f"{title} {' '.join(tags)} {body}")

            note = Note(
                title=title,
                markdown_body=body,
                tags=tags,
                source_type=source_type,
                source_url=source_url,
                embedding=emb,
            )
            ctx.db.add(note)
            await ctx.db.flush()
            await ctx.memory.hippo.index_item(
                ctx.db, f"note:{note.id}", note.title, note.markdown_body, ctx.memory.embedder
            )
            await ctx.db.commit()
            await ctx.db.refresh(note)
            return ToolResult(
                ok=True,
                data={"id": note.id, "title": note.title, "markdown_body": note.markdown_body, "tags": note.tags},
                summary=f"Saved note **{note.title}** (tags: {', '.join(note.tags) or 'none'}).",
            )

        if tool_name == "update_note":
            nid = str(args.get("note_id", "")).strip()
            note = (await ctx.db.execute(select(Note).where(Note.id == nid))).scalar_one_or_none()
            if note is None:
                return ToolResult(ok=False, error=f"Note {nid!r} not found.")
            if args.get("title"):
                note.title = str(args["title"]).strip()
            if args.get("markdown_body") is not None:
                note.markdown_body = str(args["markdown_body"]).strip()
            if isinstance(args.get("tags"), list):
                note.tags = [str(t).strip().lower() for t in args["tags"] if str(t).strip()]
            note.embedding = ctx.memory.embedder.embed(f"{note.title} {' '.join(note.tags or [])} {note.markdown_body}")
            await ctx.memory.hippo.index_item(
                ctx.db, f"note:{note.id}", note.title, note.markdown_body, ctx.memory.embedder
            )
            await ctx.db.commit()
            await ctx.db.refresh(note)
            return ToolResult(
                ok=True,
                data={"id": note.id, "title": note.title, "markdown_body": note.markdown_body, "tags": note.tags},
                summary=f"Updated note **{note.title}**.",
            )

        if tool_name == "append_to_note":
            nid = str(args.get("note_id", "")).strip()
            content = str(args.get("content", "")).strip()
            if not nid or not content:
                return ToolResult(ok=False, error="`note_id` and `content` are required.")
            note = (
                await ctx.db.execute(select(Note).where((Note.id == nid) | (Note.title == nid)))
            ).scalar_one_or_none()
            if note is None:
                return ToolResult(ok=False, error=f"Note {nid!r} not found.")
            note.markdown_body = f"{note.markdown_body.rstrip()}\n\n{content}"
            note.embedding = ctx.memory.embedder.embed(f"{note.title} {' '.join(note.tags or [])} {note.markdown_body}")
            await ctx.memory.hippo.index_item(
                ctx.db, f"note:{note.id}", note.title, note.markdown_body, ctx.memory.embedder
            )
            await ctx.db.commit()
            await ctx.db.refresh(note)
            return ToolResult(
                ok=True,
                data={"id": note.id, "title": note.title, "markdown_body": note.markdown_body, "tags": note.tags},
                summary=f"Appended to note **{note.title}**.",
            )

        if tool_name == "ingest_url_to_note":
            url = str(args.get("url", "")).strip()
            if not url.startswith(("http://", "https://")):
                return ToolResult(ok=False, error="Valid http(s) `url` is required.")
            try:
                async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                    resp = await client.get(url, headers={"User-Agent": "ProjectTiara/1.0"})
                    resp.raise_for_status()
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to fetch {url}: {exc}")
            cleaned = _extract_clean_text(resp.text)[:5000]
            if not cleaned:
                return ToolResult(ok=False, error=f"Could not extract readable text from {url}.")

            custom_title = str(args.get("title") or "").strip()
            title = custom_title or f"Web Clip: {url[:60]}"
            body = f"Source: {url}\n\n{cleaned[:1600]}"
            bullets_preview = ""
            try:
                synth = await ctx.llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Summarize this webpage into a crisp, structured English Markdown note with a short title on the first line "
                                "(starting with `# `) followed by 3-5 key takeaway bullet points. Report ONLY facts in the text."
                            ),
                        },
                        {"role": "user", "content": f"URL: {url}\n\n{cleaned[:3500]}"},
                    ],
                    role="agent",
                    temperature=0.2,
                    max_tokens=420,
                )
                lines = [ln.strip() for ln in synth.strip().splitlines() if ln.strip()]
                if lines and lines[0].startswith("#"):
                    if not custom_title:
                        title = lines[0].lstrip("# ").strip()[:180]
                    takeaways = "\n".join(lines[1:]).strip()
                    body = f"Source: [{url}]({url})\n\n" + takeaways
                    bullets_preview = "\n".join(lines[1:4])
                else:
                    body = f"Source: [{url}]({url})\n\n{synth.strip()}"
                    bullets_preview = "\n".join(lines[:3])
            except Exception:
                pass

            tags = [str(t).strip().lower() for t in (args.get("tags") or ["web_clip"]) if str(t).strip()]
            res = await self.execute_tool(
                "save_note",
                {"title": title, "markdown_body": body, "tags": tags, "source_type": "url", "source_url": url},
                ctx,
            )
            if res.ok and bullets_preview:
                res.summary = f"Saved note **{title}** to your Vault.\n\n{bullets_preview}"
            return res

        if tool_name == "search_notes":
            query = str(args.get("query", "")).strip()
            top_k = max(1, min(10, int(args.get("top_k", 5))))
            hits = await ctx.memory.semantic_search(ctx.db, query=query, top_k_notes=top_k)
            items = [
                {"id": n.id, "title": n.title, "tags": n.tags, "markdown_body": n.markdown_body}
                for n in hits["notes"]
            ]
            if not items:
                return ToolResult(ok=True, data={"notes": []}, summary=f"No Vault notes matched **{query}**.")
            lines = [
                f"- **{n['title']}**"
                + (f" ({', '.join(n['tags'])})" if n["tags"] else "")
                + f"\n  > {' '.join(n['markdown_body'].split())[:160]}"
                for n in items
            ]
            return ToolResult(ok=True, data={"notes": items}, summary=f"### Vault Notes matching `{query}` ({len(items)})\n" + "\n".join(lines))

        if tool_name == "list_notes":
            tag = str(args.get("tag", "")).strip().lower()
            limit = max(1, min(25, int(args.get("limit", 15))))
            rows = (await ctx.db.execute(select(Note).order_by(Note.created_at.desc()).limit(limit))).scalars().all()
            if tag:
                rows = [r for r in rows if tag in (r.tags or [])]
            items = [{"id": n.id, "title": n.title, "tags": n.tags, "source_type": n.source_type} for n in rows]
            if not items:
                return ToolResult(ok=True, data={"notes": []}, summary="Your Vault has no notes yet.")
            lines = [
                f"- **{n.title}**" + (f" ({', '.join(n.tags)})" if n.tags else "")
                for n in rows[:12]
            ]
            return ToolResult(ok=True, data={"notes": items}, summary=f"### Recent Vault Notes ({len(items)})\n" + "\n".join(lines))

        if tool_name == "delete_note":
            note_id = str(args.get("note_id", ""))
            await ctx.db.execute(delete(Note).where(Note.id == note_id))
            await ctx.memory.hippo.remove_source(ctx.db, f"note:{note_id}")
            await ctx.db.commit()
            return ToolResult(ok=True, data={"deleted_id": note_id}, summary=f"Deleted note `{note_id}`.")

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
