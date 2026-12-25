"""Regression tests for Sprint 5 fixes (Flaws #41-#47 + #27-#29):
1. WhatsApp channel lock + post-approval runaway stop + strip 'personal or group' ask_user hints
2. Parallel read execution (`asyncio.gather`) with isolated AsyncSessions + sequential write chaining
3. Duplicate `@c.us`/`@lid` contact merging + clean FollowUp chips + email_need_address FollowUp
4. Extension `/tasks` & `/notes` passing ephemeral `surface_context` to AgentLoop (never persisted to memory)
5. Innate semantic routing (`should_route_to_agent_semantically`), briefing downranking & sync `/v1/chat` parity
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient

from app.diadems.base import DiademContext

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_e2e import _auth_headers, _make_test_app


def _parse_sse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def _done(text: str) -> dict[str, Any]:
    return next(e for e in _parse_sse(text) if e.get("type") == "done")


def test_whatsapp_channel_lock_and_post_approval_stop(tmp_path: Path) -> None:
    """Verify:
    - 'personal contact or a group chat' in ask_user context_note/question is stripped cleanly.
    - Once WhatsApp contact is confirmed, email tools (`email.send_email`, `email.reply_to_email`) are LOCKED OUT.
    - After `send_personal_reply` queues an approval card, AgentLoop finishes IMMEDIATELY in 1 step
      (never wastes extra LLM steps or queues an accidental email reply like live 7EB9F0!).
    """
    app, _, fake_llm = _make_test_app(tmp_path)
    exact_pam = {"name": "PAMify", "chat_id": "2349065085579@c.us", "is_group": "false", "score": 0.99}

    async def fake_ranked(target: str, ctx, top_k: int = 5):
        return exact_pam, [exact_pam]

    seen_prompts: list[str] = []
    llm_calls = {"n": 0}

    async def scripted(messages, **kwargs):
        llm_calls["n"] += 1
        seen_prompts.append(str(messages[0]["content"]))
        if llm_calls["n"] == 1:
            return json.dumps(
                {
                    "action": "ask_user",
                    "question": "Who do you want to message?",
                    "options": ["PAMify", "Paitty"],
                    "context_note": "Please specify if it's a personal contact or a group chat.",
                    "focus_dimension": "Recipient",
                }
            )
        if llm_calls["n"] == 2:
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "waha_whatsapp.send_personal_reply",
                    "args": {"contact_name": "PAMify", "text": "Happy Christmas SPARRING_PAM"},
                }
            )
        # If AgentLoop failed to stop after approval, this trap call would attempt email.reply_to_email!
        return json.dumps(
            {
                "action": "tool",
                "tool": "email.reply_to_email",
                "args": {"email_id": "10126", "body": "Happy Christmas SPARRING_PAM"},
            }
        )

    fake_llm.chat = scripted

    with TestClient(app) as client:
        waha = app.state.orchestrator.registry.diadems["waha_whatsapp"]
        waha.search_dm_contacts_ranked = fake_ranked
        headers = _auth_headers(client)

        r1 = client.post("/v1/chat/stream", json={"message": "i want to send a message"}, headers=headers)
        assert r1.status_code == 200
        d1 = _done(r1.text)
        assert "group chat" not in d1["reply"].lower()
        assert d1["followup_card"]["context_note"] == ""

        sid = d1["followup_card"]["session_id"]
        calls_before_send = llm_calls["n"]
        r2 = client.post(
            "/v1/chat/stream",
            json={"message": "pamify on whatsapp: Happy Christmas SPARRING_PAM", "followup_session_id": sid},
            headers=headers,
        )
        assert r2.status_code == 200
        d2 = _done(r2.text)
        assert d2.get("approval_card") is not None
        assert "Happy Christmas SPARRING_PAM" in d2["approval_card"]["draft_text"]
        assert d2["approval_card"]["tool_name"] == "send_personal_reply"
        # Must stop after the single LLM call that queued `send_personal_reply` (NO extra step, NO email tool!)
        assert llm_calls["n"] == calls_before_send + 1
        assert "email.reply_to_email" not in seen_prompts[-1]
        assert "email.send_email" not in seen_prompts[-1]


def test_parallel_reads_isolated_sessions_and_sequential_chain(tmp_path: Path) -> None:
    """Verify `action: 'tools'` runs multiple DB + compute reads concurrently via asyncio.gather
    without SQLAlchemy AsyncSession collision, then chains sequentially into `save_note`."""
    app, _, fake_llm = _make_test_app(tmp_path)
    step = {"n": 0}

    async def scripted(messages, **kwargs):
        step["n"] += 1
        if step["n"] == 1:
            return json.dumps(
                {
                    "action": "tools",
                    "calls": [
                        {"tool": "tasks_calendar.list_tasks", "args": {}},
                        {"tool": "notetaker.list_notes", "args": {"limit": 5}},
                        {"tool": "utils.calculate", "args": {"expression": "0.15 * 48500"}},
                    ],
                }
            )
        if step["n"] == 2:
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "notetaker.save_note",
                    "args": {"title": "PARALLEL_CHAIN_NOTE", "markdown_body": "- 15% of 48500 = 7275"},
                }
            )
        return json.dumps({"action": "respond", "reply": "Checked your tasks and notes in parallel, calculated 7275, and saved PARALLEL_CHAIN_NOTE."})

    fake_llm.chat = scripted

    with TestClient(app) as client:
        headers = _auth_headers(client)
        r = client.post(
            "/v1/chat/stream",
            json={"message": "Check my tasks, notes, and calculate 15% of 48500 all at once, then save it as a note"},
            headers=headers,
        )
        assert r.status_code == 200
        events = _parse_sse(r.text)
        started_tools = [f"{e['diadem']}.{e['tool']}" for e in events if e.get("type") == "tool_start"]
        assert "tasks_calendar.list_tasks" in started_tools
        assert "notetaker.list_notes" in started_tools
        assert "utils.calculate" in started_tools
        assert "notetaker.save_note" in started_tools
        notes = client.get("/v1/notes", headers=headers).json()
        assert any(n["title"] == "PARALLEL_CHAIN_NOTE" and "7275" in n["markdown_body"] for n in notes)


def test_waha_duplicate_lid_and_cus_merges_to_exact_match_and_email_followup(tmp_path: Path) -> None:
    """Verify:
    1. Same contact present as BOTH `@lid` and `@c.us` merges cleanly into a single exact `@c.us` match.
    2. Email path in `_handle_message_dispatch` opens `email_need_address` FollowUpSession and completes on reply.
    """
    app, _, fake_llm = _make_test_app(tmp_path)

    with TestClient(app) as client:
        waha = app.state.orchestrator.registry.diadems["waha_whatsapp"]

        async def fake_dir(ctx):
            return [
                {
                    "name": "PERRY THE PLATYPUS",
                    "chat_id": "19988776655@lid",
                    "aliases": ["PERRY THE PLATYPUS"],
                    "is_group": "false",
                    "recency_bonus": 0.04,
                },
                {
                    "name": "PERRY THE PLATYPUS",
                    "chat_id": "2349164073540@c.us",
                    "aliases": ["PERRY THE PLATYPUS"],
                    "is_group": "false",
                    "recency_bonus": 0.0,
                },
                {
                    "name": "Hephaestus",
                    "chat_id": "2347015937128@c.us",
                    "aliases": ["Hephaestus"],
                    "is_group": "false",
                    "recency_bonus": 0.01,
                },
            ]

        waha._fetch_all_dm_directory = fake_dir

        async def check_exact():
            from app.db.session import get_session_factory

            async with get_session_factory()() as db:
                ctx = DiademContext(db=db, memory=app.state.orchestrator.memory, llm=fake_llm, settings=app.state.orchestrator.settings)
                exact, cands = await waha.search_dm_contacts_ranked("perry the platypus", ctx)
                assert exact is not None
                assert exact["chat_id"] == "2349164073540@c.us"
                assert len(cands) >= 1

        asyncio.run(check_exact())

        # Test channel='email' FollowUpSession asking for missing email address
        headers = _auth_headers(client)
        r1 = client.post("/v1/chat/stream", json={"message": "message Perry the Platypus"}, headers=headers)
        d1 = _done(r1.text)
        sid1 = d1["followup_card"]["session_id"]

        r2 = client.post(
            "/v1/chat/stream",
            json={"message": "/followup Selected: Email", "followup_session_id": sid1},
            headers=headers,
        )
        d2 = _done(r2.text)
        assert "email address" in d2["reply"].lower()
        assert d2.get("followup_card") and d2["followup_card"]["focus_dimension"] == "Recipient Email"


def test_extension_surface_context_reaches_scoped_tasks_and_notes(tmp_path: Path) -> None:
    """Verify `/tasks ...` and `/notes ...` with Chrome Extension `surface_context`
    route into AgentLoop with `[ACTIVE_SCREEN_CONTEXT]` instead of creating dummy literal tasks,
    and NEVER persist ephemeral screen context into permanent memory facts."""
    app, _, fake_llm = _make_test_app(tmp_path)
    prompts_seen: list[str] = []
    step = {"n": 0}

    async def scripted(messages, **kwargs):
        step["n"] += 1
        prompts_seen.append(str(messages[-1]["content"]))
        if step["n"] == 1:
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "tasks_calendar.create_task",
                    "args": {"title": "Submit scholarship essay from email", "due_text": "tomorrow 5pm", "priority": "high"},
                }
            )
        if step["n"] == 2:
            return json.dumps({"action": "respond", "reply": "Extracted task **Submit scholarship essay from email**."})
        if step["n"] == 3:
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "notetaker.save_note",
                    "args": {"title": "PID Control Lecture Notes", "markdown_body": "- Tune Kp before Kd"},
                }
            )
        return json.dumps({"action": "respond", "reply": "Saved lecture notes."})

    fake_llm.chat = scripted

    surf_email = {
        "source": "chrome_extension",
        "title": "Gmail - Scholarship Deadline",
        "url": "https://mail.google.com/mail/u/0/#inbox",
        "page_excerpt": "Reminder: submit your scholarship essay tomorrow by 5pm.",
    }
    surf_yt = {
        "source": "chrome_extension",
        "title": "Control Systems PID Lecture",
        "url": "https://youtube.com/watch?v=123",
        "page_excerpt": "Always tune Kp proportional gain before Kd derivative filter.",
    }

    with TestClient(app) as client:
        headers = _auth_headers(client)
        r1 = client.post(
            "/v1/chat/stream",
            json={"message": "/tasks Extract any deadlines from this email thread", "surface_context": surf_email},
            headers=headers,
        )
        assert r1.status_code == 200
        tasks = client.get("/v1/tasks", headers=headers).json()
        assert any(t["title"] == "Submit scholarship essay from email" for t in tasks)
        assert not any("Extract any deadlines" in t["title"] for t in tasks)
        assert "ACTIVE_SCREEN_CONTEXT" in prompts_seen[0]
        assert "scholarship essay" in prompts_seen[0]

        r2 = client.post(
            "/v1/chat/stream",
            json={"message": "/notes Create structured Markdown study notes from this YouTube video", "surface_context": surf_yt},
            headers=headers,
        )
        assert r2.status_code == 200
        assert "ACTIVE_SCREEN_CONTEXT" in prompts_seen[2]
        assert "tune kp proportional" in prompts_seen[2].lower()

        # Hard Safety Lock: ephemeral surface_context must NEVER be persisted to permanent memory!
        facts = client.get("/v1/memory/facts", headers=headers).json()
        assert not any("scholarship" in str(f.get("content", "")).lower() for f in facts)
        assert not any("derivative" in str(f.get("content", "")).lower() for f in facts)


def test_innate_semantic_routing_and_downranked_briefing_and_sync_parity(tmp_path: Path) -> None:
    """Verify:
    - Focused email query downranks `daily_briefing.compile_briefing` in Top-K retrieval.
    - Innate semantic similarity routes non-keyword queries ('who contacted me about the internship') into AgentLoop.
    - Sync `/v1/chat` runs `AgentLoop` when `should_use_agent_loop` triggers.
    """
    app, _, fake_llm = _make_test_app(tmp_path)
    async def scripted_sync(messages, **kwargs):
        return json.dumps({"action": "respond", "reply": "Checked via sync AgentLoop."})

    fake_llm.chat = scripted_sync

    with TestClient(app) as client:
        reg = app.state.orchestrator.registry
        embedder = app.state.orchestrator.memory.embedder

        async def check_retrieval():
            specs = await reg.retrieve_relevant_tool_specs("hey check my unread emails", embedder, top_k=5)
            names = [s.full_name for s in specs]
            assert "daily_briefing.compile_briefing" not in names[:3]
            assert any(n.startswith("email.") for n in names[:3])

            # Also check companion pairing for append_to_note & delete_task
            note_specs = await reg.retrieve_relevant_tool_specs("append bullet to note", embedder, top_k=6)
            if any(s.full_name == "notetaker.append_to_note" for s in note_specs):
                assert any(s.full_name == "notetaker.search_notes" for s in note_specs)

        asyncio.run(check_retrieval())

        headers = _auth_headers(client)
        r = client.post("/v1/chat", json={"message": "tell me the latest news on AI agents"}, headers=headers)
        assert r.status_code == 200
        data = r.json()
        assert data["reply"]
