"""Regression tests for Sprint 6 fixes (Flaws #48-#51):
1. Truncated-JSON empty reply retries instead of exiting to fallback hallucination (`save ... as a note`)
2. `LocalEmbedder.embed_one` fixes silent `AttributeError` in semantic topic-pivot & duplicate-question guards
3. `daily_briefing` filters `status@broadcast`, hides raw `@lid` JIDs, uses WAT time-of-day greeting, and runs concurrent I/O
4. `sourcing` live weather falls back to Open-Meteo when `wttr.in` fails and skips news pollution
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient

from app.db.models import MessageLog
from app.db.session import get_session_factory
from app.diadems.builtin.sourcing import plugin as sourcing_plugin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_e2e import _auth_headers, _make_test_app


def _parse_sse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def _done(text: str) -> dict[str, Any]:
    return next(e for e in _parse_sse(text) if e.get("type") == "done")


def test_truncated_json_empty_reply_retries_and_executes_save_note(tmp_path: Path) -> None:
    """Reproduces live S6_A T2: Step 1 emits truncated JSON -> `_parse_react_step` returns empty reply ->
    AgentLoop MUST retry on Step 2 and call `notetaker.save_note` instead of breaking to fallback synthesizer."""
    app, _, fake_llm = _make_test_app(tmp_path)
    step = {"n": 0}

    async def scripted(messages, **kwargs):
        step["n"] += 1
        if step["n"] == 1:
            # Truncated JSON respond (never closed) -> _parse_react_step returns {"action": "respond", "reply": ""}
            return '{"action": "respond", "reply": "I saved the top 3 priorities'
        if step["n"] == 2:
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "notetaker.save_note",
                    "args": {"title": "SPARRING_S6_PLAN", "markdown_body": "- Priority 1\n- Priority 2"},
                }
            )
        return json.dumps({"action": "respond", "reply": "Saved **SPARRING_S6_PLAN** to your Vault."})

    fake_llm.chat = scripted

    with TestClient(app) as client:
        headers = _auth_headers(client)
        r = client.post(
            "/v1/chat/stream",
            json={"message": "save the top 3 priorities from that plan as a note titled SPARRING_S6_PLAN"},
            headers=headers,
        )
        assert r.status_code == 200
        d = _done(r.text)
        assert "SPARRING_S6_PLAN" in d["reply"]
        notes = client.get("/v1/notes", headers=headers).json()
        assert any(n["title"] == "SPARRING_S6_PLAN" for n in notes)


def test_local_embedder_embed_one_works_in_agent_loop_and_core(tmp_path: Path) -> None:
    """Verify `embed_one` exists and returns a real vector so topic-pivot & duplicate-question guards work."""
    app, _, _ = _make_test_app(tmp_path)

    with TestClient(app) as client:
        orch = app.state.orchestrator

        async def check():
            v1 = await orch._embed_text_safe("What is my CGPA?")
            v2 = await orch.agent_loop._embed_safe("Which contact do you want to message?")
            assert v1 is not None and len(v1) > 10
            assert v2 is not None and len(v2) > 10

        asyncio.run(check())


def test_daily_briefing_filters_broadcasts_and_sanitizes_lid_senders(tmp_path: Path) -> None:
    """Verify `/briefing` drops `status@broadcast` and never prints raw `@lid` JIDs."""
    app, _, _ = _make_test_app(tmp_path)

    with TestClient(app) as client:
        headers = _auth_headers(client)

        async def seed_wa():
            async with get_session_factory()() as db:
                db.add(MessageLog(channel="waha_personal", direction="inbound", sender="status@broadcast", content="Ignore status story"))
                db.add(MessageLog(channel="waha_personal", direction="inbound", sender="228784619945992@lid", content="Hey Tobi check the robotics lab"))
                await db.commit()

        asyncio.run(seed_wa())

        r = client.post("/v1/chat", json={"message": "/briefing"}, headers=headers)
        assert r.status_code == 200
        reply = r.json()["reply"]
        assert "Tiara Briefing" in reply
        assert "status@broadcast" not in reply
        assert "Ignore status story" not in reply
        assert "228784619945992@lid" not in reply
        assert "robotics lab" in reply


def test_sourcing_weather_open_meteo_fallback_without_news_pollution(monkeypatch) -> None:
    """When `wttr.in` returns 503, `_ddg_search_sync` falls back to Open-Meteo and returns ONLY live weather."""

    class _Resp:
        def __init__(self, status_code: int, payload: Any):
            self.status_code = status_code
            self._payload = payload
            self.text = ""

        def json(self):
            return self._payload

    def fake_get(url: str, **kwargs):
        if "wttr.in" in url:
            return _Resp(503, {})
        if "geocoding-api.open-meteo.com" in url:
            return _Resp(200, {"results": [{"name": "Minna", "country": "Nigeria", "latitude": 9.61, "longitude": 6.55}]})
        if "api.open-meteo.com" in url:
            return _Resp(200, {"current": {"temperature_2m": 31.5, "relative_humidity_2m": 34, "wind_speed_10m": 11.2}})
        raise AssertionError(f"Unexpected fallback call to {url} after live weather succeeded!")

    monkeypatch.setattr(sourcing_plugin.httpx, "get", fake_get)
    res = sourcing_plugin._ddg_search_sync("what's the weather in Minna right now?", max_results=5)
    assert len(res) == 1
    assert "31.5°C" in res[0]["snippet"]
    assert "Minna" in res[0]["title"]
