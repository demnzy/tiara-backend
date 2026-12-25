"""Regression tests for Sprint 7 live fixes (Flaws #52-#54):
1. Inbound `"did anyone message me on whatsapp recently?"` routes to `waha_whatsapp` (NEVER `__message_dispatch__`),
   and conversational draft/edit instructions escape stale `whatsapp_pick_contact` FollowUpSessions cleanly.
2. WAHA `/lids` normalizes `@s.whatsapp.net`/bare digits to merge masked `@lid` duplicates with real `@c.us` contacts,
   filters dummy `0@c.us` accounts, and never prints raw `@lid` strings in `"What would you like me to tell ...?"`.
3. `"brief me on my day"` hits the instant `daily_briefing` fast-path instead of burning 3 ReAct steps.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient

from app.diadems.base import DiademContext
from app.diadems.builtin.waha_whatsapp import plugin as waha_plugin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_e2e import _auth_headers, _make_test_app


def _parse_sse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def _done(text: str) -> dict[str, Any]:
    return next(e for e in _parse_sse(text) if e.get("type") == "done")


def test_inbound_whatsapp_query_and_draft_escape(tmp_path: Path) -> None:
    """Reproduces live S7_2:
    1. 'did anyone message me on whatsapp recently?' must infer `waha_whatsapp` (NEVER `__message_dispatch__`).
    2. Even when an implicit `whatsapp_pick_contact` FollowUpSession is awaiting answer,
       typing 'write a casual WhatsApp text congratulating my friend on graduating, don't send it' or
       'make it shorter and warmer' MUST escape cleanly and NEVER look up contacts for those phrases!
    """
    app, _, fake_llm = _make_test_app(tmp_path)

    async def scripted(messages, **kwargs):
        last_u = str(messages[-1]["content"])
        if "did anyone" in last_u.lower() or "whatsapp" in last_u.lower() and "step" in last_u.lower():
            return json.dumps({"action": "respond", "reply": "Here are your recent WhatsApp messages: none pending."})
        return "Congrats on graduating, big milestone!!"

    fake_llm.chat = scripted

    with TestClient(app) as client:
        orch = app.state.orchestrator
        d, _ = orch._infer_diadem_intent("did anyone message me on whatsapp recently?")
        assert d == "waha_whatsapp"
        d2, _ = orch._infer_diadem_intent("who texted me on whatsapp today?")
        assert d2 == "waha_whatsapp"

        waha = orch.registry.diadems["waha_whatsapp"]

        async def fake_ranked(target: str, ctx, top_k: int = 5):
            return None, [{"name": "Pammy", "chat_id": "2348011112222@c.us", "is_group": "false", "score": 0.45}]

        waha.search_dm_contacts_ranked = fake_ranked
        headers = _auth_headers(client)

        # Open an implicit contact-picker session
        r1 = client.post("/v1/chat/stream", json={"message": "message unknownperson on whatsapp"}, headers=headers)
        assert r1.status_code == 200
        d_pick = _done(r1.text)
        assert d_pick.get("followup_card") and d_pick["followup_card"]["focus_dimension"] == "Pick Contact"

        # Now type a conversational draft WITHOUT passing followup_session_id -> MUST escape & draft (no Pick Contact!)
        r2 = client.post(
            "/v1/chat/stream",
            json={"message": "write a casual WhatsApp text congratulating my friend on graduating, don't send it"},
            headers=headers,
        )
        assert r2.status_code == 200
        d_draft = _done(r2.text)
        assert d_draft.get("followup_card") is None
        assert "couldn't find" not in d_draft["reply"].lower()


def test_waha_lids_s_whatsapp_net_dedup_drops_dummy_zero_and_hides_lid(monkeypatch, tmp_path: Path) -> None:
    """Verify WAHA `/lids` mapping (`252033445675055@lid` -> `2349164073540@s.whatsapp.net`) merges masked `+234∙∙∙∙∙∙∙∙40`
    into `PERRY THE PLATYPUS`, drops dummy `0@c.us`, and never leaks raw `@lid` JIDs in follow-up text."""
    app, _, fake_llm = _make_test_app(tmp_path)

    class _FakeResp:
        def __init__(self, payload: Any):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, **kwargs):
            if "/contacts/all" in url:
                return _FakeResp(
                    [
                        {"id": "0@c.us", "name": "WhatsApp", "number": "0"},
                        {"id": "2349164073540@c.us", "name": "PERRY THE PLATYPUS", "number": "2349164073540"},
                        {"id": "252033445675055@lid", "name": "PERRY THE PLATYPUS", "pushname": "Perry"},
                    ]
                )
            if "/chats/overview" in url:
                return _FakeResp(
                    [
                        {"id": "252033445675055@lid", "name": "+234∙∙∙∙∙∙∙∙40"},
                    ]
                )
            if "/lids" in url:
                return _FakeResp(
                    [
                        {"lid": "252033445675055@lid", "pn": "2349164073540@s.whatsapp.net"},
                    ]
                )
            return _FakeResp([])

    monkeypatch.setattr(waha_plugin.httpx, "AsyncClient", _FakeAsyncClient)

    with TestClient(app) as client:
        orch = app.state.orchestrator
        orch.settings.waha_personal_enabled = True
        orch.settings.waha_tiara_url = "http://mock-waha:3000"
        waha = orch.registry.diadems["waha_whatsapp"]

        async def check_merge():
            from app.db.session import get_session_factory

            async with get_session_factory()() as db:
                ctx = DiademContext(db=db, memory=orch.memory, llm=fake_llm, settings=orch.settings)
                directory = await waha._fetch_all_dm_directory(ctx)
                jids = [d["chat_id"] for d in directory]
                assert "0@c.us" not in jids
                assert "252033445675055@lid" not in jids
                assert "2349164073540@c.us" in jids
                exact, _ = await waha.search_dm_contacts_ranked("perry the platypus", ctx)
                assert exact is not None
                assert exact["chat_id"] == "2349164073540@c.us"
                assert exact["name"] == "PERRY THE PLATYPUS"

        asyncio.run(check_merge())

        # Also verify raw `@lid` never leaks if an explicit `@lid` JID is selected
        async def check_lid_display():
            from app.db.session import get_session_factory

            async with get_session_factory()() as db:
                ctx = DiademContext(db=db, memory=orch.memory, llm=fake_llm, settings=orch.settings)
                res = await orch._handle_message_dispatch(
                    db=db,
                    raw_text="message unknown on whatsapp",
                    ctx=ctx,
                    override_recipient="252033445675055@lid",
                    override_message="",
                    channel_hint="whatsapp",
                )
                assert "@lid" not in res["reply"]

        asyncio.run(check_lid_display())


def test_brief_me_on_my_day_hits_fast_briefing(tmp_path: Path) -> None:
    """Verify 'brief me on my day' routes straight to fast `daily_briefing` (not multi-step AgentLoop)."""
    app, _, _ = _make_test_app(tmp_path)

    with TestClient(app) as client:
        orch = app.state.orchestrator
        d, _ = orch._infer_diadem_intent("brief me on my day")
        assert d == "daily_briefing"

        headers = _auth_headers(client)
        r = client.post("/v1/chat/stream", json={"message": "brief me on my day"}, headers=headers)
        assert r.status_code == 200
        d_done = _done(r.text)
        assert "Tiara Briefing" in d_done["reply"]
