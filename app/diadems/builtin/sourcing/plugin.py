"""100% Free Web Sourcing & Research Diadem (DuckDuckGo + clean webpage extraction)."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx

from app.db.models import Note
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec


def _ddg_search_sync(query: str, max_results: int = 5) -> list[dict[str, str]]:
    from duckduckgo_search import DDGS

    with DDGS() as ddgs:
        raw = list(ddgs.text(query, max_results=max_results))
    return [
        {
            "title": str(r.get("title", "")),
            "url": str(r.get("href", "")),
            "snippet": str(r.get("body", "")),
        }
        for r in raw
    ]


def _extract_clean_text(html: str) -> str:
    try:
        import trafilatura

        extracted = trafilatura.extract(html)
        if extracted:
            return extracted.strip()
    except Exception:
        pass
    # Lightweight regex fallback
    no_scripts = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
    plain = re.sub(r"<[^>]+>", " ", no_scripts)
    return re.sub(r"\s+", " ", plain).strip()


class SourcingDiadem(BaseDiadem):
    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                diadem_name=self.name,
                name="web_search",
                description="Run a free DuckDuckGo web search for products, suppliers, docs, or facts.",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query"]},
                default_tier=self.get_tool_default_tier("web_search"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="fetch_page_markdown",
                description="Fetch a webpage and extract its clean readable text.",
                input_schema={"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
                default_tier=self.get_tool_default_tier("fetch_page_markdown"),
            ),
            ToolSpec(
                diadem_name=self.name,
                name="research_and_save",
                description="Search a sourcing topic, synthesize findings into a Markdown brief, and save it to Notetaker.",
                input_schema={"type": "object", "properties": {"topic": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["topic"]},
                default_tier=self.get_tool_default_tier("research_and_save"),
            ),
        ]

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        if tool_name == "web_search":
            query = str(args.get("query", "")).strip()
            max_results = int(args.get("max_results", 5))
            if not query:
                return ToolResult(ok=False, error="`query` is required.")
            try:
                results = await asyncio.to_thread(_ddg_search_sync, query, max_results)
            except Exception as exc:
                return ToolResult(ok=False, error=f"Search failed: {exc}")
            return ToolResult(ok=True, data={"query": query, "results": results}, summary=f"Found {len(results)} results for '{query}'.")

        if tool_name == "fetch_page_markdown":
            url = str(args.get("url", "")).strip()
            if not url.startswith(("http://", "https://")):
                return ToolResult(ok=False, error="Valid http(s) `url` is required.")
            try:
                async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                    resp = await client.get(url, headers={"User-Agent": "ProjectTiara/1.0"})
                    resp.raise_for_status()
            except Exception as exc:
                return ToolResult(ok=False, error=f"Failed to fetch {url}: {exc}")
            cleaned = _extract_clean_text(resp.text)[:6000]
            return ToolResult(ok=True, data={"url": url, "text": cleaned}, summary=f"Extracted {len(cleaned)} chars from {url}.")

        if tool_name == "research_and_save":
            topic = str(args.get("topic", "")).strip()
            search_res = await self.execute_tool("web_search", {"query": topic, "max_results": int(args.get("max_results", 5))}, ctx)
            if not search_res.ok:
                return search_res
            bullets = "\n".join(
                f"- [{r['title']}]({r['url']}): {r['snippet']}" for r in search_res.data.get("results", [])
            )
            md = f"## Sourcing Research: {topic}\n\n{bullets}"
            emb = ctx.memory.embedder.embed(f"{topic} {bullets}")
            note = Note(title=f"Research: {topic}", markdown_body=md, tags=["sourcing", "research"], source_type="sourcing", embedding=emb)
            ctx.db.add(note)
            await ctx.db.commit()
            await ctx.db.refresh(note)
            return ToolResult(ok=True, data={"note_id": note.id, "markdown": md}, summary=f"Saved sourcing report for '{topic}'.")

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
