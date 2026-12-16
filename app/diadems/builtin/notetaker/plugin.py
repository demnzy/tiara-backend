"""Smart Notetaker & Second Brain Diadem backed by PostgreSQL + pgvector embeddings."""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete, select

from app.db.models import Note
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec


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
                name="search_notes",
                description="Semantically search saved notes by topic, keyword, or question.",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]},
                default_tier=self.get_tool_default_tier("search_notes"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="list_notes",
                description="List recent notes, optionally filtered by tag.",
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
            await ctx.db.commit()
            await ctx.db.refresh(note)
            return ToolResult(
                ok=True,
                data={
                    "id": note.id,
                    "title": note.title,
                    "markdown_body": note.markdown_body,
                    "tags": note.tags,
                },
                summary=f"Saved note '{note.title}' (tags: {', '.join(note.tags) or 'none'}).",
            )

        if tool_name == "search_notes":
            query = str(args.get("query", "")).strip()
            top_k = int(args.get("top_k", 5))
            hits = await ctx.memory.semantic_search(ctx.db, query=query, top_k_notes=top_k)
            items = [
                {"id": n.id, "title": n.title, "tags": n.tags, "markdown_body": n.markdown_body}
                for n in hits["notes"]
            ]
            return ToolResult(ok=True, data={"notes": items}, summary=f"Found {len(items)} matching notes.")

        if tool_name == "list_notes":
            tag = str(args.get("tag", "")).strip().lower()
            limit = int(args.get("limit", 20))
            rows = (await ctx.db.execute(select(Note).order_by(Note.created_at.desc()).limit(limit))).scalars().all()
            if tag:
                rows = [r for r in rows if tag in (r.tags or [])]
            items = [{"id": n.id, "title": n.title, "tags": n.tags, "source_type": n.source_type} for n in rows]
            return ToolResult(ok=True, data={"notes": items}, summary=f"Listed {len(items)} notes.")

        if tool_name == "delete_note":
            note_id = str(args.get("note_id", ""))
            await ctx.db.execute(delete(Note).where(Note.id == note_id))
            await ctx.db.commit()
            return ToolResult(ok=True, data={"deleted_id": note_id}, summary=f"Deleted note {note_id}.")

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
