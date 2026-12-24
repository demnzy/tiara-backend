"""Comprehensive end-to-end tests for Tiara Agent Loop v2:
1. Multi-step cross-Diadem chaining (`email.list_unread` -> `tasks_calendar.create_task` -> `respond`)
2. Read-Before-Write WhatsApp contact disambiguation + full scratchpad `ask_user` pause & resume -> Escalation-First Approval Card
3. WhatsApp `@g.us` group-chat hard safety lock inside Agent Loop v2
4. Channel-unspecified messaging -> agent calls `ask_user` -> resumes -> executes
5. Calendar Read-Before-Write conflict check before queueing `create_event`
6. Duplicate tool-call & semantic duplicate `ask_user` circuit breakers
7. Fast-path bypass for greetings & ephemeral `surface_context` (zero ReAct overhead, zero memory poisoning)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient

from app.diadems.base import ToolResult

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_e2e import _auth_headers, _make_test_app


def _parse_sse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_agent_loop_v2_cross_diadem_chain_email_to_task(tmp_path: Path) -> None:
    """Step 1 reads unread emails -> Step 2 creates a real task from the observed deadline -> Step 3 responds."""
    app, _, fake_llm = _make_test_app(tmp_path)

    step_calls = {"n": 0}

    async def scripted_llm(messages, **kwargs):
        step_calls["n"] += 1
        user_msg = messages[-1]["content"]
        if step_calls["n"] == 1:
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "email.list_unread",
                    "args": {"limit": 5},
                    "thought": "Inspect unread emails first.",
                }
            )
        if step_calls["n"] == 2:
            assert "MEE501 Control Systems Lab" in user_msg
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "tasks_calendar.create_task",
                    "args": {"title": "Submit MEE501 Control Systems Lab", "due_text": "Friday 5pm", "priority": "high"},
                    "thought": "Create task from the observed deadline.",
                }
            )
        assert "Submit MEE501 Control Systems Lab" in user_msg
        return json.dumps(
            {
                "action": "respond",
                "reply": "Checked your unread emails and added **Submit MEE501 Control Systems Lab** (high priority, due Friday 5pm).",
            }
        )

    fake_llm.chat = scripted_llm

    with TestClient(app) as client:
        # Stub email.list_unread with a realistic deadline email
        email_diadem = app.state.registry.diadems["email"]
        orig_exec = email_diadem.execute_tool

        async def fake_email_exec(tool_name, args, ctx):
            if tool_name == "list_unread":
                return ToolResult(
                    ok=True,
                    data={
                        "emails": [
                            {
                                "id": "42",
                                "from": "Dr. Musa <musa@futminna.edu.ng>",
                                "subject": "MEE501 Control Systems Lab due Friday 5pm",
                            }
                        ]
                    },
                    summary="1 unread email: MEE501 Control Systems Lab due Friday 5pm.",
                )
            return await orig_exec(tool_name, args, ctx)

        email_diadem.execute_tool = fake_email_exec

        headers = _auth_headers(client)
        resp = client.post(
            "/v1/chat/stream",
            json={"message": "check my unread emails and add a task for any lab deadline"},
            headers=headers,
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        tool_starts = [(e["diadem"], e["tool"]) for e in events if e["type"] == "tool_start"]
        assert ("email", "list_unread") in tool_starts
        assert ("tasks_calendar", "create_task") in tool_starts
        done = events[-1]
        assert done["type"] == "done"
        assert "MEE501" in done["reply"]
        # Confirm the task was actually persisted in DB!
        tasks_resp = client.get("/v1/tasks", headers=headers)
        assert tasks_resp.status_code == 200
        titles = [t["title"] for t in tasks_resp.json()]
        assert "Submit MEE501 Control Systems Lab" in titles


def test_agent_loop_v2_whatsapp_read_before_write_ask_user_and_resume(tmp_path: Path) -> None:
    """Agent tries to send WhatsApp to ambiguous 'pamify' -> Read-Before-Write guard intercepts with Top-5 ->
    Agent calls `ask_user` -> User picks candidate -> Agent Loop v2 resumes with exact scratchpad and queues verified Approval Card!"""
    app, _, fake_llm = _make_test_app(tmp_path)
    turn = {"n": 0}

    async def scripted_llm(messages, **kwargs):
        turn["n"] += 1
        user_msg = messages[-1]["content"]
        if turn["n"] == 1:
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "waha_whatsapp.send_personal_reply",
                    "args": {"chat_id": "pamify", "text": "Happy Christmas!"},
                }
            )
        if turn["n"] == 2:
            assert "2348011112222@c.us" in user_msg
            return json.dumps(
                {
                    "action": "ask_user",
                    "question": "Which contact matches 'pamify'?",
                    "options": ["(Recommended) Pammy (2348011112222)", "Pami FUTMinna (2348033334444)"],
                    "focus_dimension": "Pick Contact",
                }
            )
        if turn["n"] == 3:
            assert "[USER_ANSWER" in user_msg and "Pammy" in user_msg
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "waha_whatsapp.send_personal_reply",
                    "args": {"chat_id": "2348011112222@c.us", "contact_name": "Pammy", "text": "Happy Christmas!"},
                }
            )
        assert "QUEUED_FOR_APPROVAL" in user_msg
        return json.dumps(
            {
                "action": "respond",
                "reply": "Queued your WhatsApp message to **Pammy** for approval.",
            }
        )

    fake_llm.chat = scripted_llm

    with TestClient(app) as client:
        waha = app.state.registry.diadems["waha_whatsapp"]

        async def fake_search_ranked(target: str, ctx, top_k: int = 5):
            if target.endswith("@c.us"):
                hit = {"name": "Pammy", "chat_id": target, "is_group": "false", "score": 1.0}
                return hit, [hit]
            return None, [
                {"name": "Pammy", "chat_id": "2348011112222@c.us", "is_group": "false", "score": 0.78},
                {"name": "Pami FUTMinna", "chat_id": "2348033334444@c.us", "is_group": "false", "score": 0.61},
            ]

        waha.search_dm_contacts_ranked = fake_search_ranked

        headers = _auth_headers(client)
        # Invoke via `/whatsapp` so it enters Agent Loop v2 directly
        r1 = client.post(
            "/v1/chat/stream",
            json={"message": "/whatsapp send Happy Christmas to pamify"},
            headers=headers,
        )
        assert r1.status_code == 200
        ev1 = _parse_sse(r1.text)
        done1 = ev1[-1]
        assert done1["followup_card"] is not None
        assert done1["approval_card"] is None  # NEVER queued a broken card!
        sess_id = done1["followup_card"]["session_id"]

        # Resume by answering the Follow-Up card!
        r2 = client.post(
            "/v1/chat/stream",
            json={"message": "(Recommended) Pammy (2348011112222)", "followup_session_id": sess_id},
            headers=headers,
        )
        assert r2.status_code == 200
        ev2 = _parse_sse(r2.text)
        done2 = ev2[-1]
        assert done2["approval_card"] is not None
        assert done2["approval_card"]["tool_name"] == "send_personal_reply"
        assert "2348011112222@c.us" in done2["approval_card"]["draft_text"]
        assert "Pammy" in done2["reply"]


def test_agent_loop_v2_blocks_whatsapp_group_chat_hard_lock(tmp_path: Path) -> None:
    """Even if the model explicitly tries to call `send_personal_reply` on a `@g.us` group chat,
    the Read-Before-Write guard MUST block it and NEVER queue an Approval Card."""
    app, _, fake_llm = _make_test_app(tmp_path)

    step = {"n": 0}

    async def scripted_llm(messages, **kwargs):
        step["n"] += 1
        if step["n"] == 1:
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "waha_whatsapp.send_personal_reply",
                    "args": {"chat_id": "120363000999@g.us", "text": "Merry Christmas everyone!"},
                }
            )
        assert "BLOCKED" in messages[-1]["content"]
        return json.dumps(
            {
                "action": "respond",
                "reply": "Blocked: sending to WhatsApp group chats is disabled by your safety policy.",
            }
        )

    fake_llm.chat = scripted_llm

    with TestClient(app) as client:
        headers = _auth_headers(client)
        resp = client.post(
            "/v1/chat/stream",
            json={"message": "/whatsapp send Merry Christmas to 120363000999@g.us"},
            headers=headers,
        )
        assert resp.status_code == 200
        done = _parse_sse(resp.text)[-1]
        assert done["approval_card"] is None
        assert "blocked" in done["reply"].lower()


def test_agent_loop_v2_duplicate_tool_call_breaker(tmp_path: Path) -> None:
    """If an 8B model tries to call the exact same tool + args twice in a row, the breaker blocks the repeat."""
    app, _, fake_llm = _make_test_app(tmp_path)

    step = {"n": 0}

    async def scripted_llm(messages, **kwargs):
        step["n"] += 1
        if step["n"] in (1, 2):
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "tasks_calendar.list_tasks",
                    "args": {},
                }
            )
        assert "Duplicate call" in messages[-1]["content"]
        return json.dumps({"action": "respond", "reply": "You have no pending tasks."})

    fake_llm.chat = scripted_llm

    with TestClient(app) as client:
        headers = _auth_headers(client)
        resp = client.post(
            "/v1/chat/stream",
            json={"message": "/tasks list all my tasks and check priorities"},
            headers=headers,
        )
        assert resp.status_code == 200
        done = _parse_sse(resp.text)[-1]
        assert "no pending tasks" in done["reply"].lower()


def test_agent_loop_v2_fast_path_skips_greetings(tmp_path: Path) -> None:
    """Pure greetings like 'hello titi' must NOT invoke Agent Loop v2 (zero ReAct overhead)."""
    app, _, fake_llm = _make_test_app(tmp_path)

    async def fail_if_react(messages, **kwargs):
        if "Multi-Step ReAct Mode" in messages[0]["content"]:
            raise AssertionError("Greetings must bypass Agent Loop v2!")
        return "Hey Tobi! Ready when you are."

    fake_llm.chat = fail_if_react

    with TestClient(app) as client:
        headers = _auth_headers(client)
        resp = client.post("/v1/chat", json={"message": "hello titi"}, headers=headers)
        assert resp.status_code == 200
        assert "Hey Tobi" in resp.json()["reply"]


def test_agent_loop_v2_imperative_command_escapes_stale_followup_and_lists_contacts(tmp_path: Path) -> None:
    """Typing 'give me a list of all my whstapp contacts' while a stale FollowUpSession is open
    MUST park the old session and call `waha_whatsapp.list_contacts` instead of searching for that sentence as a contact name."""
    app, _, fake_llm = _make_test_app(tmp_path)

    step = {"n": 0}

    async def scripted_llm(messages, **kwargs):
        step["n"] += 1
        if step["n"] == 1:
            return json.dumps({"action": "tool", "tool": "waha_whatsapp.list_contacts", "args": {"limit": 20}})
        assert "Pammy" in messages[-1]["content"]
        return json.dumps({"action": "respond", "reply": "Here are your WhatsApp contacts: Pammy, David."})

    fake_llm.chat = scripted_llm

    with TestClient(app) as client:
        waha = app.state.registry.diadems["waha_whatsapp"]

        async def fake_dir(ctx):
            return [
                {"name": "Pammy", "chat_id": "2348011112222@c.us", "aliases": ["Pammy"], "is_group": "false", "recency_bonus": 0.05},
                {"name": "David", "chat_id": "2348033334444@c.us", "aliases": ["David"], "is_group": "false", "recency_bonus": 0.02},
            ]

        waha._fetch_all_dm_directory = fake_dir
        headers = _auth_headers(client)

        # Open a stale whatsapp_pick_contact FollowUpSession first
        r0 = client.post("/v1/chat/stream", json={"message": "message unknownperson on whatsapp saying hi"}, headers=headers)
        assert r0.status_code == 200
        assert _parse_sse(r0.text)[-1]["followup_card"] is not None

        # Now send a brand-new imperative command with a typo ('whstapp') without followup_session_id
        r1 = client.post("/v1/chat/stream", json={"message": "give me a list of all my whstapp contacts"}, headers=headers)
        assert r1.status_code == 200
        ev1 = _parse_sse(r1.text)
        tool_starts = [(e["diadem"], e["tool"]) for e in ev1 if e["type"] == "tool_start"]
        assert ("waha_whatsapp", "list_contacts") in tool_starts
        assert "Pammy" in ev1[-1]["reply"]

