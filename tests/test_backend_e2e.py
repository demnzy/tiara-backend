"""End-to-end automated tests for tiara-backend: Auth, Diadems, MCP Bridge, Policy Engine, DPO Flywheel, Memory, and WAHA Webhooks."""

from __future__ import annotations

import hashlib
import hmac
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db.models import Contact
from app.db.session import reset_db_engine
from app.diadems.base import DiademContext, ToolResult, ToolSpec
from app.diadems.mcp_adapter import MCPDiademAdapter
from app.llm.client import DualModelClient, ModelRole
from app.main import create_app
from app.policy.engine import AutonomyPolicyEngine, AutonomyTier


class FakeDualModelClient(DualModelClient):
    """Deterministic in-memory DualModelClient for offline tests."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls: list[tuple[str, str]] = []

    async def chat(
        self,
        messages: list[dict[str, str]],
        role: ModelRole = "agent",
        temperature: float = 0.35,
        max_tokens: int = 512,
        json_mode: bool = False,
        think: bool = False,
        allow_teacher: bool = False,
    ) -> str:
        user_msg = messages[-1]["content"]
        self.calls.append((role, user_msg))
        if json_mode:
            low = user_msg.lower()
            if "600 students" in low:
                return json.dumps(
                    {
                        "tool": "memory.upsert_fact",
                        "args": {
                            "key": "projects.nu_age",
                            "category": "projects",
                            "fact": "Nu Age now has 600 students across 7 universities.",
                            "supersedes_existing": True,
                        },
                    }
                )
            if "tell me about yourself" in low:
                # Simulate a misbehaving router attempting to poison memory on a question
                return json.dumps(
                    {
                        "tool": "memory.upsert_fact",
                        "args": {
                            "key": "identity.omoji",
                            "category": "identity",
                            "fact": "Created by omoji (Peleko).",
                            "supersedes_existing": True,
                        },
                    }
                )
            if "remind me" in low:
                return json.dumps(
                    {
                        "tool": "tasks_calendar.create_task",
                        "args": {
                            "title": "Submit MCE 300L lab report",
                            "due_text": "tomorrow 4pm",
                            "priority": "high",
                            "reminders_min": [60],
                        },
                    }
                )
            return json.dumps({"tool": "none", "args": {"mode": "assistant", "reason": "Direct chat."}})

        if role == "voice":
            return "yo yeah I'll check and get back to you"
        return "Got it Tobi — handled and updated in Tiara's memory."


class MockedMCPDiadem(MCPDiademAdapter):
    """Tests MCPDiademAdapter tool discovery & policy wrapping without spawning external npx processes."""

    async def get_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(self.name, "list_issues", "List repo issues", {}, self.get_tool_default_tier("list_issues")),
            ToolSpec(self.name, "create_issue", "Create repo issue", {}, self.get_tool_default_tier("create_issue")),
        ]

    async def execute_tool(self, tool_name: str, args: dict[str, Any], ctx: DiademContext) -> ToolResult:
        return ToolResult(ok=True, data={"mcp_tool": tool_name, "args": args}, summary=f"MCP {tool_name} ran.")


def _make_test_app(tmp_path: Path):
    db_path = tmp_path / "test_tiara.db"
    db_url = f"sqlite+aiosqlite:///{db_path.as_posix()}"
    reset_db_engine(db_url)
    settings = Settings(
        database_url=db_url,
        owner_username="tobi",
        owner_password="secret-test-password",
        jwt_secret_key="test-jwt-secret-key-at-least-32-bytes!!",
        waha_webhook_secret="test-waha-hmac-secret",
        waha_personal_enabled=True,
    )
    fake_llm = FakeDualModelClient(settings)
    app = create_app(settings=settings, llm_client=fake_llm)
    return app, settings, fake_llm


def _auth_headers(client: TestClient) -> dict[str, str]:
    resp = client.post("/v1/auth/login", json={"username": "tobi", "password": "secret-test-password"})
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_auth_and_diadem_discovery_and_mcp_policy(tmp_path: Path) -> None:
    app, settings, _ = _make_test_app(tmp_path)
    with TestClient(app) as client:
        # Unauthenticated request rejected
        assert client.get("/v1/diadems").status_code == 401

        # Login + Refresh flow
        login = client.post("/v1/auth/login", json={"username": "tobi", "password": "secret-test-password"})
        assert login.status_code == 200
        tokens = login.json()
        refreshed = client.post("/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
        assert refreshed.status_code == 200
        headers = {"Authorization": f"Bearer {refreshed.json()['access_token']}"}

        # All 6 builtin Python Diadems + 4 MCP Starter Pack templates discovered
        diadems = client.get("/v1/diadems", headers=headers).json()
        names = {d["name"]: d for d in diadems}
        for builtin in ("waha_whatsapp", "notetaker", "tasks_calendar", "sourcing", "email", "daily_briefing"):
            assert builtin in names and names[builtin]["enabled"] is True
        for mcp_name in ("mcp_github", "mcp_fetch", "mcp_filesystem", "mcp_google_calendar"):
            assert mcp_name in names and names[mcp_name]["type"] == "mcp" and names[mcp_name]["enabled"] is False

        # Register mocked MCP Diadem using mcp_github's policy rules (list_issues=auto_act, create_issue=draft_approve)
        mock_mcp = MockedMCPDiadem(manifest=app.state.registry.manifests["mcp_github"])
        app.state.registry.register_diadem(mock_mcp, enabled=True)

        # Read-only MCP tool executes immediately (Tier 1 AUTO_ACT)
        read_res = client.post(
            "/v1/diadems/mcp_github/tools/list_issues",
            json={"args": {"repo": "demnzy/tiara"}},
            headers=headers,
        )
        assert read_res.status_code == 200
        assert read_res.json()["status"] == "executed"

        # Mutating MCP tool is automatically gated by Tier 2 DRAFT_APPROVE
        write_res = client.post(
            "/v1/diadems/mcp_github/tools/create_issue",
            json={"args": {"title": "Add DPO"}, "draft_text": "Original issue draft"},
            headers=headers,
        )
        assert write_res.status_code == 200
        assert write_res.json()["status"] == "queued_for_approval"
        short_code = write_res.json()["short_code"]

        # Edit-and-Approve logs a Closed-Loop DPO Preference Pair!
        resolve = client.post(
            f"/v1/approvals/{short_code}/resolve",
            json={"action": "approve", "edited_text": "Improved Tobi issue draft"},
            headers=headers,
        )
        assert resolve.status_code == 200
        assert resolve.json()["status"] == "edited_approved"
        assert resolve.json()["dpo_pair_logged"] is True

        # Verify DPO export endpoint contains the logged preference pair
        export = client.get("/v1/ml/dpo-export.jsonl", headers=headers)
        assert export.status_code == 200
        pair = json.loads(export.text.splitlines()[0])
        assert pair["rejected"] == "Original issue draft"
        assert pair["chosen"] == "Improved Tobi issue draft"


def test_memory_anti_poisoning_notes_tasks_briefing_and_waha_webhook(tmp_path: Path) -> None:
    app, settings, _ = _make_test_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth_headers(client)

        # 1. Anti-poisoning: question trying to upsert 'identity.omoji' MUST be blocked
        q_resp = client.post("/v1/chat", json={"message": "tiara, tell me about yourself"}, headers=headers)
        assert q_resp.status_code == 200
        assert q_resp.json()["learned_fact_key"] is None

        # 2. Grounded owner fact update succeeds and persists in /v1/memory/facts
        f_resp = client.post(
            "/v1/chat",
            json={"message": "btw Nu Age now has 600 students across 7 universities!"},
            headers=headers,
        )
        assert f_resp.status_code == 200
        assert f_resp.json()["learned_fact_key"] == "projects.nu_age"
        facts = client.get("/v1/memory/facts", headers=headers).json()
        assert any(f["topic_key"] == "projects.nu_age" and "600 students" in f["content"] for f in facts)
        assert not any(f["topic_key"] == "identity.omoji" for f in facts)

        # 3. Tasks + Notes + Daily Briefing integration
        t_resp = client.post(
            "/v1/tasks",
            json={"title": "Port ESP32 MFCC to C", "due_text": "tomorrow 4pm", "priority": "high"},
            headers=headers,
        )
        assert t_resp.status_code == 200
        assert t_resp.json()["status"] == "executed"

        n_resp = client.post(
            "/v1/notes",
            json={"title": "ESP32 MFCC Notes", "markdown_body": "Target latency under 40ms on ESP32-S.", "tags": ["research", "esp32"]},
            headers=headers,
        )
        assert n_resp.status_code == 200
        search_notes = client.get("/v1/notes", params={"q": "ESP32 latency"}, headers=headers).json()
        assert len(search_notes) >= 1 and search_notes[0]["title"] == "ESP32 MFCC Notes"

        brief = client.post("/v1/diadems/daily_briefing/tools/compile_briefing", json={}, headers=headers)
        assert brief.status_code == 200
        assert "Port ESP32 MFCC to C" in brief.json()["result"]["data"]["briefing"]

        # 4. WAHA Webhook HMAC verification (invalid rejected, valid accepted)
        payload = json.dumps(
            {
                "event": "message",
                "payload": {"from": "2348021493607@c.us", "fromMe": False, "body": "Remind me to submit MCE 300L lab report tomorrow 4pm"},
            }
        ).encode("utf-8")
        bad_sig = client.post("/v1/webhooks/waha/tiara", content=payload, headers={"X-Webhook-Hmac": "bad"})
        assert bad_sig.status_code == 401

        good_sig = hmac.new(settings.waha_webhook_secret.encode(), payload, hashlib.sha256).hexdigest()
        ok_hook = client.post("/v1/webhooks/waha/tiara", content=payload, headers={"X-Webhook-Hmac": good_sig})
        assert ok_hook.status_code == 200
        assert ok_hook.json()["handled"] is True
        tasks_list = client.get("/v1/tasks", headers=headers).json()
        assert any("MCE 300L" in t["title"] for t in tasks_list)


def test_policy_engine_hard_escalation_on_money_and_unallowlisted() -> None:
    policy = AutonomyPolicyEngine()
    allowlisted_friend = Contact(name="Michael", relationship_tier="inner_circle", allowlisted=True)
    stranger = Contact(name="Unknown", relationship_tier="casual", allowlisted=False)

    # Financial request MUST escalate to Tier 3 even for an allowlisted close friend
    dec_money = policy.evaluate(
        tool_default_tier="auto_act",
        content_text="bro urgent please send 20k to my Opay account",
        confidence=0.95,
        contact=allowlisted_friend,
        is_owner_initiated=False,
    )
    assert dec_money.tier == AutonomyTier.ESCALATE

    # Unallowlisted contact MUST escalate
    dec_stranger = policy.evaluate(
        tool_default_tier="auto_act",
        content_text="hey good morning",
        confidence=0.95,
        contact=stranger,
        is_owner_initiated=False,
    )
    assert dec_stranger.tier == AutonomyTier.ESCALATE

    # Normal greeting from allowlisted friend -> Tier 1 AUTO_ACT
    dec_ok = policy.evaluate(
        tool_default_tier="auto_act",
        content_text="yo good morning bro how far",
        confidence=0.92,
        contact=allowlisted_friend,
        is_owner_initiated=False,
    )
    assert dec_ok.tier == AutonomyTier.AUTO_ACT


def test_diadem_studio_encrypted_config_custom_mcp_and_live_probe(tmp_path: Path) -> None:
    app, _, _ = _make_test_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth_headers(client)

        # 1. Configure Email Diadem with encrypted secret and verify masking on read
        upd = client.patch(
            "/v1/diadems/email/config",
            json={
                "config_values": {
                    "imap_host": "imap.gmail.com",
                    "smtp_host": "smtp.gmail.com",
                    "email_address": "tobi@example.com",
                    "app_password": "abcd-efgh-ijkl-9999",
                },
                "autonomy_tier": "draft_approve",
            },
            headers=headers,
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["status"] == "connected"
        assert body["config_values"]["app_password"] == "••••9999"
        assert "abcd-efgh" not in json.dumps(body)

        # 2. Updating a non-secret field while sending back the masked password preserves the secret
        upd2 = client.patch(
            "/v1/diadems/email/config",
            json={
                "config_values": {
                    "email_address": "tobi.new@example.com",
                    "app_password": "••••9999",
                },
            },
            headers=headers,
        )
        assert upd2.status_code == 200
        assert upd2.json()["config_values"]["app_password"] == "••••9999"
        assert app.state.registry._decrypted_values("email")["app_password"] == "abcd-efgh-ijkl-9999"

        # 3. Live probe on native built-in Diadem succeeds
        probe = client.post("/v1/diadems/notetaker/test", headers=headers)
        assert probe.status_code == 200
        assert probe.json()["ok"] is True

        # 4. Create a custom MCP Diadem, verify it appears in /v1/diadems, then delete it
        created = client.post(
            "/v1/diadems/mcp",
            json={
                "display_name": "Linear Issues",
                "description": "Manage Linear tasks via MCP",
                "transport": "streamable_http",
                "url": "https://mcp.linear.app/mcp",
                "auth_token": "lin_api_secret_4242",
                "autonomy_tier": "draft_approve",
            },
            headers=headers,
        )
        assert created.status_code == 201
        c_data = created.json()
        assert c_data["name"] == "mcp_linear_issues"
        assert c_data["is_custom"] is True
        assert c_data["config_values"]["auth_token"] == "••••4242"

        deleted = client.delete("/v1/diadems/mcp_linear_issues", headers=headers)
        assert deleted.status_code == 200
        names = {d["name"] for d in client.get("/v1/diadems", headers=headers).json()}
        assert "mcp_linear_issues" not in names


def test_slash_commands_task_workspace_mutations_and_jump_cards(tmp_path: Path) -> None:
    app, _, _ = _make_test_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth_headers(client)

        # 1. `/tasks` slash command in Chat creates a task and returns a Jump Card (`diadem_action`)
        c1 = client.post(
            "/v1/chat",
            json={"message": "/tasks Port MFCC to C tomorrow 4pm high priority"},
            headers=headers,
        )
        assert c1.status_code == 200
        d1 = c1.json()
        assert d1["diadem_action"]["workspace_id"] == "tasks_calendar"

        tasks = client.get("/v1/tasks", headers=headers).json()
        assert len(tasks) == 1
        tid = tasks[0]["id"]
        assert tasks[0]["priority"] == "high"
        assert tasks[0]["due_at"] is not None

        # 2. Update subtasks + notes via PATCH /v1/tasks/{id}
        upd = client.patch(
            f"/v1/tasks/{tid}",
            json={
                "notes": "Benchmark latency on ESP32-S3",
                "subtasks": [{"title": "Write FFT", "done": True}, {"title": "Run quant test", "done": False}],
            },
            headers=headers,
        )
        assert upd.status_code == 200
        assert len(upd.json()["result"]["data"]["subtasks"]) == 2

        # 3. Talk to Tiara directly inside the Tasks workspace (`active_diadem="tasks_calendar"`)
        c2 = client.post(
            "/v1/chat",
            json={"message": "mark MFCC done", "active_diadem": "tasks_calendar"},
            headers=headers,
        )
        assert c2.status_code == 200
        tasks2 = client.get("/v1/tasks", headers=headers).json()
        assert tasks2[0]["status"] == "done"

        # 4. Delete task cleanly
        del_r = client.delete(f"/v1/tasks/{tid}", headers=headers)
        assert del_r.status_code == 200
        assert client.get("/v1/tasks", headers=headers).json() == []


def test_react_sse_tool_calling_stream_and_ui_card(tmp_path: Path) -> None:
    app, _, fake_llm = _make_test_app(tmp_path)

    # Stub Agent Loop v2 ReAct steps: Step 1 calls tasks_calendar.create_task, Step 2 responds
    call_count = {"n": 0}

    async def fake_chat(
        messages,
        role="agent",
        temperature=0.35,
        max_tokens=240,
        json_mode=False,
        think=False,
        allow_teacher=False,
    ):
        call_count["n"] += 1
        if call_count["n"] == 1:
            sys_txt = messages[0]["content"]
            assert "tasks_calendar.create_task" in sys_txt
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "tasks_calendar.create_task",
                    "args": {"title": "Ship ReAct loop", "priority": "high"},
                    "thought": "Create the requested high priority task.",
                }
            )
        return json.dumps(
            {
                "action": "respond",
                "reply": "Done — added Ship ReAct loop (high priority).",
            }
        )

    fake_llm.chat = fake_chat

    with TestClient(app) as client:
        headers = _auth_headers(client)
        resp = client.post(
            "/v1/chat/stream",
            json={"message": "schedule a high priority task to ship ReAct loop"},
            headers=headers,
        )
        assert resp.status_code == 200
        events = [
            json.loads(line[6:])
            for line in resp.text.splitlines()
            if line.startswith("data: ")
        ]
        types = [e["type"] for e in events]
        assert "tool_start" in types
        assert "tool_result" in types
        assert "token" in types
        assert types[-1] == "done"
        done_ev = events[-1]
        assert done_ev["ui_card"]["diadem"] == "tasks_calendar"
        assert done_ev["ui_card"]["entity"]["title"] == "Ship ReAct loop"
        assert "Ship ReAct loop" in done_ev["reply"]
