"""100% Free Web Sourcing & Research Diadem (DuckDuckGo + clean webpage extraction)."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx

from app.db.models import Note
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec


def _ddg_search_sync(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Multi-source 100% free English web search resilient on AWS datacenter IPs:
    1. Live FX API for currency/exchange rate queries (zero hallucination, real-time rates)
    2. Google News RSS (en-US) for current news/events/rates
    3. DuckDuckGo text search (region='us-en') + Wikipedia REST fallback
    """
    from urllib.parse import quote_plus
    import xml.etree.ElementTree as ET

    results: list[dict[str, str]] = []
    q_low = query.lower()

    # 1. Real-time currency exchange rates (100% free, no API key)
    if re.search(r"\b(naira|ngn|dollar|usd|euro|eur|pound|gbp|exchange\s+rate|rate)\b", q_low) and re.search(
        r"\b(naira|ngn|dollar|usd|euro|eur|pound|gbp|currency|forex)\b", q_low
    ):
        try:
            r_fx = httpx.get("https://open.er-api.com/v6/latest/USD", timeout=8.0)
            if r_fx.status_code == 200:
                fx = r_fx.json()
                rates = fx.get("rates") or {}
                updated = fx.get("time_last_update_utc", "today")
                ngn = rates.get("NGN")
                eur = rates.get("EUR")
                gbp = rates.get("GBP")
                if ngn:
                    results.append(
                        {
                            "title": f"Live USD/NGN Official Market Exchange Rate ({updated})",
                            "url": "https://open.er-api.com/v6/latest/USD",
                            "snippet": (
                                f"1 USD = {ngn:,.2f} NGN | 1 NGN = {1/ngn:.6f} USD"
                                + (f" | 1 EUR = {ngn/eur:,.2f} NGN" if eur else "")
                                + (f" | 1 GBP = {ngn/gbp:,.2f} NGN" if gbp else "")
                                + f" (Updated: {updated})."
                            ),
                        }
                    )
                    return results[:max_results]
        except Exception:
            pass

    # 1b. Real-time Weather (100% free, zero API key: wttr.in primary + Open-Meteo fallback)
    if re.search(r"\b(weather|temperature|forecast|rain|raining)\b", q_low):
        q_clean = re.sub(r"[?.!]+$", "", query.strip())
        m_city = re.search(
            r"(?i)\b(?:weather|temperature|forecast)\s+(?:in|for|at|of)\s+([a-z][a-z\s,.-]{1,40}?)(?:\s+(?:right\s+now|today|now|currently))?$",
            q_clean,
        )
        if not m_city:
            # Handle "<City> weather" (e.g. "London weather", "New York temperature today")
            m_city = re.search(
                r"(?i)^(?:check\s+|what(?:'s|\s+is)\s+)?(?:the\s+|current\s+|live\s+)?([a-z][a-z\s,.-]{1,36}?)\s+(?:weather|temperature|forecast)\b",
                q_clean,
            )
        if not m_city:
            # Handle "weather <City>" (e.g. "weather London")
            m_city = re.search(
                r"(?i)\b(?:weather|temperature|forecast)\s+([a-z][a-z\s,.-]{1,36}?)(?:\s+(?:right\s+now|today|now|currently))?$",
                q_clean,
            )
        raw_city = m_city.group(1).strip().strip(",.") if m_city else ""
        raw_city = re.sub(r"(?i)^(?:the|current|live|today(?:'s)?|check|in|for|at)\s+", "", raw_city).strip()
        city = raw_city if (raw_city and raw_city.lower() not in ("today", "now", "here", "my", "current", "live")) else "London"
        try:
            r_wx = httpx.get(f"https://wttr.in/{quote_plus(city)}?format=j1", timeout=6.0, headers={"User-Agent": "ProjectTiara/1.0"})
            if r_wx.status_code == 200:
                wx = r_wx.json()
                cur = (wx.get("current_condition") or [{}])[0]
                temp_c = cur.get("temp_C", "?")
                feels_c = cur.get("FeelsLikeC", "?")
                hum = cur.get("humidity", "?")
                desc = ((cur.get("weatherDesc") or [{}])[0]).get("value", "")
                wind = cur.get("windspeedKmph", "?")
                results.append(
                    {
                        "title": f"Live Weather in {city}",
                        "url": f"https://wttr.in/{quote_plus(city)}",
                        "snippet": f"Current conditions in {city}: {temp_c}°C (feels like {feels_c}°C), {desc}, humidity {hum}%, wind {wind} km/h.",
                    }
                )
                return results[:max_results]
        except Exception:
            pass
        # Open-Meteo zero-key fallback (resilient on AWS EC2 IPs where wttr.in rate-limits)
        try:
            geo_q = city.split(",")[0].strip() or "Minna"
            r_geo = httpx.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": geo_q, "count": 1, "language": "en", "format": "json"},
                timeout=6.0,
            )
            if r_geo.status_code == 200:
                places = r_geo.json().get("results") or []
                if places:
                    p0 = places[0]
                    lat, lon = p0.get("latitude"), p0.get("longitude")
                    r_om = httpx.get(
                        "https://api.open-meteo.com/v1/forecast",
                        params={"latitude": lat, "longitude": lon, "current": "temperature_2m,relative_humidity_2m,wind_speed_10m"},
                        timeout=6.0,
                    )
                    if r_om.status_code == 200:
                        cur = r_om.json().get("current") or {}
                        place_lbl = f"{p0.get('name', city)}, {p0.get('country', '')}".strip(", ")
                        results.append(
                            {
                                "title": f"Live Weather in {place_lbl}",
                                "url": "https://open-meteo.com/",
                                "snippet": (
                                    f"Current conditions in {place_lbl}: {cur.get('temperature_2m', '?')}°C, "
                                    f"humidity {cur.get('relative_humidity_2m', '?')}%, wind {cur.get('wind_speed_10m', '?')} km/h."
                                ),
                            }
                        )
                        return results[:max_results]
        except Exception:
            pass

    # 2. Google News RSS (en-US, never region-hijacked to Swedish on eu-north-1!)
    try:
        rss_url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
        r_rss = httpx.get(rss_url, timeout=10.0, headers={"User-Agent": "ProjectTiara/1.0"})
        if r_rss.status_code == 200 and r_rss.text.strip().startswith("<"):
            root = ET.fromstring(r_rss.text)
            for item in root.findall(".//item")[:max_results]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if title and link:
                    results.append({"title": title, "url": link, "snippet": f"Published {pub}. {title}"})
    except Exception:
        pass

    # 3. DuckDuckGo (strictly us-en) if we still want more results
    if len(results) < max_results:
        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                raw = list(ddgs.text(query, region="us-en", max_results=max_results))
            for r in raw:
                results.append(
                    {
                        "title": str(r.get("title", "")),
                        "url": str(r.get("href", "")),
                        "snippet": str(r.get("body", "")),
                    }
                )
        except Exception:
            pass

    # 4. Wikipedia REST search fallback for factual/technical lookups
    if len(results) < 2:
        try:
            w_url = f"https://en.wikipedia.org/w/rest.php/v1/search/page?q={quote_plus(query)}&limit=3"
            r_w = httpx.get(w_url, timeout=8.0, headers={"User-Agent": "ProjectTiara/1.0"})
            if r_w.status_code == 200:
                for p in (r_w.json().get("pages") or [])[:3]:
                    key = p.get("key", "")
                    results.append(
                        {
                            "title": str(p.get("title", "")),
                            "url": f"https://en.wikipedia.org/wiki/{key}",
                            "snippet": re.sub(r"<[^>]+>", "", str(p.get("excerpt") or p.get("description") or "")),
                        }
                    )
        except Exception:
            pass

    return results[:max_results]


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
            results = search_res.data.get("results", [])
            bullets = "\n".join(f"- [{r['title']}]({r['url']}): {r['snippet']}" for r in results)
            md = f"## Research Brief: {topic}\n\n{bullets}"
            try:
                synth = await ctx.llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Synthesize the live web search results below into a crisp, cited English Markdown research brief "
                                "with key findings and source links. Report ONLY facts present in the results."
                            ),
                        },
                        {"role": "user", "content": f"Topic: {topic}\n\nResults:\n{bullets}"},
                    ],
                    role="agent",
                    temperature=0.2,
                    max_tokens=450,
                )
                if synth.strip():
                    md = f"{synth.strip()}\n\n### Sources\n" + "\n".join(f"- [{r['title']}]({r['url']})" for r in results if r.get("url"))
            except Exception:
                pass
            emb = ctx.memory.embedder.embed(f"{topic} {md[:1200]}")
            note = Note(title=f"Research: {topic}", markdown_body=md, tags=["sourcing", "research"], source_type="sourcing", embedding=emb)
            ctx.db.add(note)
            await ctx.db.commit()
            await ctx.db.refresh(note)
            return ToolResult(
                ok=True,
                data={"id": note.id, "note_id": note.id, "title": note.title, "markdown_body": note.markdown_body, "tags": note.tags},
                summary=f"Saved cited research brief **{note.title}** to your Vault.",
            )

        return ToolResult(ok=False, error=f"Unknown tool {tool_name!r}")
