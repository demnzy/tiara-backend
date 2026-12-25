"""E2E tests for Flaws #27, #28, #29:
1. Exact screenshot regression: 'i want to send a message' -> 'Search contacts' -> 1-word 'pamify'
   MUST stay inside Agent Loop v2, search contacts, and NEVER drop into tool-less chat!
2. Parallel tool batching (`action: "tools"` -> concurrent `asyncio.gather` reads) + sequential follow-up step.
3. Auto-promoting an unanswered-question `respond` into an active `FollowUpSession` so 1-word replies resume cleanly.
4. Empty `search_contacts` query auto-falls back to `list_contacts(limit=10)` instead of returning an error.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_e2e import _auth_headers, _make_test_app


def _parse_sse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_multiturn_short_reply_pamify_stays_in_agent_loop_via_auto_followup_and_history(tmp_path: Path) -> None:
    """Reproduces the exact 3-turn screenshot flow:
    T1: 'i want to send a message' -> Agent asks 'Who would you like to send the message to?' (even via `respond`!)
    -> Auto-promoted into active `FollowUpSession`!
    T2: User replies with 1 word 'pamify' (even WITHOUT passing followup_session_id!)
    -> Stays inside Agent Loop v2, calls `waha_whatsapp.search_contacts(query='pamify')`, returns real candidates!"""
    app, _, fake_llm = _make_test_app(tmp_path)
    step = {"n": 0}

    async def scripted(messages, **kwargs):
        step["n"] += 1
        user_msg = messages[-1]["content"]
        # Turn 1: model emits `respond` with a clarifying question (no explicit `ask_user`)
        if step["n"] == 1:
            return json.dumps({"action": "respond", "reply": "Who would you like to send the message to?"})
        # Turn 2 (1-word 'pamify'): MUST still be inside Agent Loop v2 with full scratchpad!
        if step["n"] == 2:
            assert "pamify" in user_msg.lower()
            return json.dumps({"action": "tool", "tool": "waha_whatsapp.search_contacts", "args": {"query": "pamify"}})
        # Step 3: model sees real candidate Pammy from observation and asks user to confirm!
        assert "Pammy" in user_msg
        return json.dumps(
            {
                "action": "ask_user",
                "question": "Did you mean Pammy?",
                "options": ["(Recommended) Pammy (2348011112222)"],
                "focus_dimension": "Pick Contact",
            }
        )

    fake_llm.chat = scripted

    with TestClient(app) as client:
        waha = app.state.registry.diadems["waha_whatsapp"]

        async def fake_search_ranked(target: str, ctx, top_k: int = 5):
            return None, [{"name": "Pammy", "chat_id": "2348011112222@c.us", "is_group": "false", "score": 0.78}]

        waha.search_dm_contacts_ranked = fake_search_ranked
        headers = _auth_headers(client)

        r1 = client.post("/v1/chat/stream", json={"message": "i want to send a message"}, headers=headers)
        assert r1.status_code == 200
        d1 = _parse_sse(r1.text)[-1]
        assert d1["followup_card"] is not None  # Auto-promoted!

        # Turn 2: 1-word reply WITHOUT explicit followup_session_id (just like typing 'pamify' in chat bar!)
        r2 = client.post(
            "/v1/chat/stream",
            json={
                "message": "pamify",
                "history": [
                    {"role": "user", "content": "i want to send a message"},
                    {"role": "assistant", "content": d1["reply"]},
                ],
            },
            headers=headers,
        )
        assert r2.status_code == 200
        ev2 = _parse_sse(r2.text)
        assert any(e.get("type") == "tool_start" and e.get("tool") == "search_contacts" for e in ev2)
        assert "Pammy" in ev2[-1]["reply"]


def test_parallel_tools_batch_executes_concurrent_reads_and_chains_response(tmp_path: Path) -> None:
    """Step 1 emits `action: "tools"` with 2 independent read tools (`tasks_calendar.list_tasks` + `utils.date_info`)
    -> both execute in parallel in Step 1 -> Step 2 synthesizes grounded answer from both observations!"""
    app, _, fake_llm = _make_test_app(tmp_path)
    step = {"n": 0}

    async def scripted(messages, **kwargs):
        step["n"] += 1
        user_msg = messages[-1]["content"]
        if step["n"] == 1:
            return json.dumps(
                {
                    "action": "tools",
                    "calls": [
                        {"tool": "tasks_calendar.list_tasks", "args": {}},
                        {"tool": "utils.date_info", "args": {"target_date": "January 14"}},
                    ],
                    "thought": "Check tasks and date countdown in parallel.",
                }
            )
        assert "tasks_calendar.list_tasks" in user_msg
        assert "utils.date_info" in user_msg
        return json.dumps({"action": "respond", "reply": "Checked your tasks and exact WAT date countdown in parallel."})

    fake_llm.chat = scripted

    with TestClient(app) as client:
        headers = _auth_headers(client)
        r = client.post(
            "/v1/chat/stream",
            json={"message": "check my tasks and tell me how many days until January 14"},
            headers=headers,
        )
        assert r.status_code == 200
        ev = _parse_sse(r.text)
        started = {(e["diadem"], e["tool"]) for e in ev if e.get("type") == "tool_start"}
        assert ("tasks_calendar", "list_tasks") in started
        assert ("utils", "date_info") in started
        assert "parallel" in ev[-1]["reply"].lower()


def test_empty_search_contacts_falls_back_to_list_contacts(tmp_path: Path) -> None:
    """Calling `waha_whatsapp.search_contacts(query='')` must return recent DM contacts instead of erroring."""
    import asyncio
    from app.diadems.base import DiademContext

    app, _, _ = _make_test_app(tmp_path)
    with TestClient(app):
        waha = app.state.registry.diadems["waha_whatsapp"]

        async def fake_dir(ctx):
            return [
                {"name": "Pammy", "chat_id": "2348011112222@c.us", "aliases": ["Pammy"], "is_group": "false", "recency_bonus": 0.05},
            ]

        waha._fetch_all_dm_directory = fake_dir
        res = asyncio.run(waha.execute_tool("search_contacts", {"query": ""}, DiademContext(db=None, memory=None, llm=None, settings=None)))
        assert res.ok is True
        assert "Pammy" in res.summary
