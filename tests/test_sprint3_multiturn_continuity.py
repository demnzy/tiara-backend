"""Regression tests for Sprint 3 Multi-Turn Continuity, Innate Routing, Memory Forget & Safety Guards."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient

from app.diadems.base import DiademContext
from app.db.models import MessageLog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_e2e import _auth_headers, _make_test_app


def _parse_sse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_streaming_memory_teach_supersede_and_forget(tmp_path: Path) -> None:
    app, _, fake_llm = _make_test_app(tmp_path)

    async def fake_router(messages, **kwargs):
        txt = messages[-1]["content"]
        if "oat latte" in txt:
            return json.dumps({"tool": "memory.upsert_fact", "args": {"key": "personal.coffee_pref", "category": "personal", "fact": "Coffee preference is iced oat latte"}})
        return json.dumps({"tool": "memory.upsert_fact", "args": {"key": "personal.coffee_pref", "category": "personal", "fact": "Coffee preference is black americano"}})

    fake_llm.chat = fake_router

    with TestClient(app) as client:
        headers = _auth_headers(client)
        r1 = client.post("/v1/chat/stream", json={"message": "btw remember that my coffee pref is black americano"}, headers=headers)
        assert _parse_sse(r1.text)[-1]["learned_fact_key"] == "personal.coffee_pref"

        r2 = client.post("/v1/chat/stream", json={"message": "actually update that, my coffee pref is iced oat latte"}, headers=headers)
        assert _parse_sse(r2.text)[-1]["learned_fact_key"] == "personal.coffee_pref"

        r3 = client.post("/v1/chat/stream", json={"message": "forget my coffee pref"}, headers=headers)
        d3 = _parse_sse(r3.text)[-1]
        assert d3["learned_fact_key"] == "personal.coffee_pref"
        assert "forgot" in d3["reply"].lower()

        facts = client.get("/v1/memory/facts", headers=headers).json()
        assert not any(f["topic_key"] == "personal.coffee_pref" for f in facts)


def test_send_owner_message_blocked_and_no_invented_text_no_raw_lid(tmp_path: Path) -> None:
    """Verify:
    1. Fuzzy candidates with `@lid` never expose raw `@lid` in Follow-Up option chips.
    2. `send_owner_message` is blocked when messaging another contact.
    3. `send_personal_reply` refuses invented text ("Hi Pamify, how are you?") when user hasn't given message text yet.
    4. Real user message ("happy christmas") queues Escalation-First `send_personal_reply` Approval Card.
    """
    app, _, fake_llm = _make_test_app(tmp_path)
    step = {"n": 0}

    async def scripted(messages, **kwargs):
        step["n"] += 1
        last_user = messages[-1]["content"]
        if step["n"] == 1:
            return json.dumps({"action": "tool", "tool": "waha_whatsapp.search_contacts", "args": {"query": "pamify"}})
        if step["n"] == 2:
            # Verify raw `@lid` is NOT in `[OBSERVATION]`!
            assert "@lid" not in last_user
            # Try hijacking `send_owner_message` -> must be blocked by guard!
            return json.dumps({"action": "tool", "tool": "waha_whatsapp.send_owner_message", "args": {"chat_id": "228784619945992@lid", "text": "Hi Pamify"}})
        if step["n"] == 3:
            assert "send_personal_reply" in last_user
            # Try inventing message text -> must be blocked & ask user what to say!
            return json.dumps({"action": "tool", "tool": "waha_whatsapp.send_personal_reply", "args": {"chat_id": "228784619945992@lid", "contact_name": "Pammy", "text": "Hi Pammy, how are you?"}})
        if step["n"] == 4:
            return json.dumps({"action": "ask_user", "question": "What would you like me to tell **Pammy** on WhatsApp?", "options": [], "focus_dimension": "Message Content"})
        # Turn after user gives real text "happy christmas"
        return json.dumps({"action": "tool", "tool": "waha_whatsapp.send_personal_reply", "args": {"chat_id": "228784619945992@lid", "contact_name": "Pammy", "text": "happy christmas"}})

    fake_llm.chat = scripted

    with TestClient(app) as client:
        waha = app.state.registry.diadems["waha_whatsapp"]

        async def fake_search_ranked(target: str, ctx, top_k: int = 5):
            return None, [{"name": "Pammy", "chat_id": "228784619945992@lid", "is_group": "false", "score": 0.78}]

        waha.search_dm_contacts_ranked = fake_search_ranked
        headers = _auth_headers(client)

        r1 = client.post(
            "/v1/chat/stream",
            json={
                "message": "pamify",
                "history": [
                    {"role": "user", "content": "i want to send a message"},
                    {"role": "assistant", "content": "Who do you want to send the message to?"},
                ],
            },
            headers=headers,
        )
        assert r1.status_code == 200
        d1 = _parse_sse(r1.text)[-1]
        assert d1["followup_card"] is not None
        sid = d1["followup_card"]["session_id"]

        # Turn 2: real message text "happy christmas" -> queues Escalation-First Approval Card!
        r2 = client.post(
            "/v1/chat/stream",
            json={"message": "happy christmas", "followup_session_id": sid},
            headers=headers,
        )
        assert r2.status_code == 200
        ev2 = _parse_sse(r2.text)
        ap = next((e["approval"] for e in ev2 if e.get("type") == "approval_card"), None)
        assert ap is not None
        assert ap["tool_name"] == "send_personal_reply"
        assert "happy christmas" in ap["draft_text"]


def test_multiturn_anaphora_without_followup_and_pronoun_note_append(tmp_path: Path) -> None:
    """Verify:
    1. Pronoun/ordinal follow-ups ('tell me more about the second one', 'make it shorter') stay inside Agent Loop v2
       even when the prior assistant turn did NOT ask a question!
    2. `notetaker.append_to_note(note_id='it', ...)` automatically resolves 'it' to the note created earlier in history!
    """
    app, _, fake_llm = _make_test_app(tmp_path)
    step = {"n": 0}

    async def scripted(messages, **kwargs):
        step["n"] += 1
        u = messages[-1]["content"]
        if step["n"] == 1:
            assert "second one" in u.lower()
            assert "PRIOR_TURN" in u
            return json.dumps({"action": "tool", "tool": "email.read_email", "args": {"email_id": "42"}})
        if step["n"] == 2:
            return json.dumps({"action": "respond", "reply": "The second email (#42) is from Dr. Musa about Friday's lab."})
        if step["n"] == 3:
            assert "make it shorter" in u.lower()
            return json.dumps({"action": "respond", "reply": "Dr. Musa: Friday lab update."})
        # Note append with `note_id="it"`
        return json.dumps({"action": "tool", "tool": "notetaker.append_to_note", "args": {"note_id": "it", "content": "- tune derivative filter"}})

    fake_llm.chat = scripted

    with TestClient(app) as client:
        headers = _auth_headers(client)
        mail = app.state.registry.diadems["email"]

        async def fake_exec_email(tool_name, args, ctx):
            from app.diadems.base import ToolResult

            if tool_name == "read_email":
                return ToolResult(ok=True, data={"id": "42", "from": "Dr. Musa", "subject": "Friday Lab", "body": "Bring the PID controller."}, summary="From Dr. Musa: Bring the PID controller.")
            return ToolResult(ok=False, error="unexpected")

        mail.execute_tool = fake_exec_email

        r1 = client.post(
            "/v1/chat/stream",
            json={
                "message": "tell me more about the second one",
                "history": [
                    {"role": "user", "content": "hey titi, check my unread emails"},
                    {"role": "assistant", "content": "You have 2 unread emails: 1. #41 Billing 2. #42 Dr. Musa — Friday Lab."},
                ],
            },
            headers=headers,
        )
        assert r1.status_code == 200
        ev1 = _parse_sse(r1.text)
        assert any(e.get("type") == "tool_start" and e.get("tool") == "read_email" for e in ev1)

        r2 = client.post(
            "/v1/chat/stream",
            json={
                "message": "make it shorter",
                "history": [
                    {"role": "user", "content": "tell me more about the second one"},
                    {"role": "assistant", "content": ev1[-1]["reply"]},
                ],
            },
            headers=headers,
        )
        assert r2.status_code == 200
        assert "Friday lab" in _parse_sse(r2.text)[-1]["reply"]

        # Create note and append using pronoun "it"
        client.post("/v1/notes", json={"title": "SPARRING_NOTE_FLOW", "markdown_body": "- check PID gains", "tags": ["test"]}, headers=headers)
        r3 = client.post(
            "/v1/chat/stream",
            json={
                "message": "add one more bullet to it: tune derivative filter",
                "history": [
                    {"role": "user", "content": "save a note titled SPARRING_NOTE_FLOW"},
                    {"role": "assistant", "content": "Saved note **SPARRING_NOTE_FLOW** to your Vault."},
                ],
            },
            headers=headers,
        )
        assert r3.status_code == 200
        notes = client.get("/v1/notes", headers=headers).json()
        flow_note = next(n for n in notes if n["title"] == "SPARRING_NOTE_FLOW")
        assert "tune derivative filter" in flow_note["markdown_body"]


def test_multi_domain_prompt_not_hijacked_by_single_diadem_fast_path(tmp_path: Path) -> None:
    """'Search the web for Qwen3 release notes and check my Google Calendar tomorrow afternoon'
    MUST NOT short-circuit into `_execute_live_web_search` — it must enter Agent Loop v2 for parallel tools!"""
    app, _, fake_llm = _make_test_app(tmp_path)
    step = {"n": 0}

    async def scripted(messages, **kwargs):
        step["n"] += 1
        if step["n"] == 1:
            return json.dumps(
                {
                    "action": "tools",
                    "calls": [
                        {"tool": "sourcing.web_search", "args": {"query": "Qwen3 release notes"}},
                        {"tool": "google_calendar.check_availability", "args": {"days_ahead": 2, "window": "afternoon"}},
                    ],
                }
            )
        return json.dumps({"action": "respond", "reply": "Here are the Qwen3 notes and your afternoon calendar availability."})

    fake_llm.chat = scripted

    with TestClient(app) as client:
        sourcing = app.state.registry.diadems["sourcing"]
        gcal = app.state.registry.diadems["google_calendar"]
        from app.diadems.base import ToolResult

        async def fake_web(tool_name, args, ctx):
            return ToolResult(ok=True, data={"results": [{"title": "Qwen3", "url": "https://example.com", "snippet": "Hybrid thinking."}]}, summary="Found Qwen3 notes.")

        async def fake_cal(tool_name, args, ctx):
            return ToolResult(ok=True, data={"busy": [], "window": "afternoon", "is_free_in_window": True}, summary="You are completely free tomorrow afternoon.")

        sourcing.execute_tool = fake_web
        gcal.execute_tool = fake_cal
        headers = _auth_headers(client)

        r = client.post(
            "/v1/chat/stream",
            json={"message": "Search the web for Qwen3 release notes and also check my Google Calendar tomorrow afternoon"},
            headers=headers,
        )
        assert r.status_code == 200
        ev = _parse_sse(r.text)
        tools = {(e["diadem"], e["tool"]) for e in ev if e.get("type") == "tool_start"}
        assert ("sourcing", "web_search") in tools
        assert ("google_calendar", "check_availability") in tools


def test_draft_only_whatsapp_not_hijacked_and_search_messages_resolves_lid(tmp_path: Path) -> None:
    app, _, fake_llm = _make_test_app(tmp_path)

    async def fake_chat_stream(**kwargs):
        yield {"type": "token", "text": "Hey Pammy, caught up right now — let's link later tonight!"}

    fake_llm.chat_stream = fake_chat_stream
    fake_llm.chat = lambda *a, **k: asyncio.sleep(0, result=json.dumps({"action": "respond", "reply": "Hey Pammy, caught up right now — let's link later tonight!"}))

    with TestClient(app) as client:
        headers = _auth_headers(client)
        # 1. Draft-only request must NOT hit __message_dispatch__ or queue any approval card
        r = client.post(
            "/v1/chat/stream",
            json={"message": "write a short casual whatsapp reply to Pammy saying I'll catch up later (just draft it in chat, don't send)"},
            headers=headers,
        )
        assert r.status_code == 200
        ev = _parse_sse(r.text)
        assert not any(e.get("type") == "approval_card" for e in ev)

        # 2. waha_whatsapp.search_messages must resolve raw @lid JIDs to real names
        waha = app.state.registry.diadems["waha_whatsapp"]

        async def fake_map(ctx):
            return {"228784619945992@lid": "Pammy"}

        waha._build_jid_name_map = fake_map
        from app.db.session import get_session_factory

        async def _seed_and_search():
            async with get_session_factory()() as db:
                db.add(MessageLog(channel="waha_personal", direction="inbound", sender="228784619945992@lid", content="Here is the receipt for Friday"))
                await db.commit()
                res = await waha.execute_tool("search_messages", {"query": "receipt"}, DiademContext(db=db, memory=app.state.memory, llm=fake_llm, settings=app.state.settings))
                assert res.ok
                assert "Pammy" in res.summary
                assert "@lid" not in res.summary

        asyncio.run(_seed_and_search())
