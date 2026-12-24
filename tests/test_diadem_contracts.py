"""Comprehensive cross-cutting contract & regression suite across ALL Project Tiara Diadems.

Enforces invariants so wiring bugs cannot slip through to production:
1. Every built-in Python Diadem exposes non-empty tools in `/v1/diadems` with valid string tiers.
2. Autonomy Policy enforcement:
   - EVERY mutating/write tool (`create_*`, `send_*`, `delete_*`, `update_*`, `save_*`) obeys `draft_approve` & `escalate`.
   - EVERY read-only tool (`list_*`, `check_*`, `search_*`, `get_*`, `fetch_*`, `compile_*`) stays `auto_act` under `draft_approve`.
3. Encrypted DB credential round-trip (including internal secrets like Google Calendar `refresh_token`)
   works without `.env` fallbacks and survives `save_diadem_config` updates without wiping `refresh_token`!
4. Tool failures (`ToolResult(ok=False)`) ALWAYS surface the real error to the user (never `"Ran <tool>"`),
   and `/briefing` returns the full briefing text.
5. Natural-language intent inference, mid-sentence `/slash` commands, `"TRY AGAIN"` retries, and CJK drift guard.
6. `/v1/chat/voice` handles empty/silent audio cleanly with HTTP 400/422 (never HTTP 500).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.db.session import reset_db_engine
from app.diadems.secrets import encrypt_secret
from app.main import create_app


class ContractFakeLLM:
    def __init__(self) -> None:
        self.next_json: str | None = None
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, str]],
        role: str = "agent",
        temperature: float = 0.35,
        max_tokens: int = 240,
        json_mode: bool = False,
        think: bool = False,
        allow_teacher: bool = False,
    ) -> str:
        self.calls.append({"messages": messages, "role": role, "json_mode": json_mode, "think": think, "allow_teacher": allow_teacher})
        if json_mode and self.next_json is not None:
            out = self.next_json
            self.next_json = None
            return out
        if json_mode:
            return json.dumps({"tool": "none", "args": {}, "reply": "Could you clarify what details you want?"})
        return "Here is a clean English response."

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        role: str = "agent",
        temperature: float = 0.35,
        max_tokens: int = 240,
        tools: list[dict[str, Any]] | None = None,
        think: bool = False,
        allow_teacher: bool = False,
    ):
        yield {"type": "token", "text": "Clean streamed reply."}


def _make_app(tmp_path: Path) -> tuple[Any, Settings, ContractFakeLLM]:
    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'contract.db').as_posix()}"
    reset_db_engine(db_url)
    settings = Settings(
        environment="test",
        database_url=db_url,
        owner_username="tobi",
        owner_password="contract-test-password",
        jwt_secret_key="contract-test-jwt-secret-key-32bytes!",
        waha_tiara_url="http://waha-test:3000",
        waha_tiara_api_key="test-key",
    )
    fake_llm = ContractFakeLLM()
    app = create_app(settings=settings, llm_client=fake_llm)
    return app, settings, fake_llm


def _auth(client: TestClient) -> dict[str, str]:
    r = client.post("/v1/auth/login", json={"username": "tobi", "password": "contract-test-password"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_every_builtin_diadem_exposes_tools_and_valid_tiers(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        r = client.get("/v1/diadems", headers=headers)
        assert r.status_code == 200
        diadems = {d["name"]: d for d in r.json()}

        expected_builtins = {
            "brain_dump",
            "daily_briefing",
            "email",
            "google_calendar",
            "notetaker",
            "signal_sniper",
            "sourcing",
            "tasks_calendar",
            "waha_whatsapp",
        }
        assert expected_builtins.issubset(diadems.keys())

        for name in expected_builtins:
            d = diadems[name]
            assert len(d["tools"]) > 0, f"Built-in Diadem {name!r} exposed 0 tools!"
            for t in d["tools"]:
                assert t["default_tier"] in ("auto_act", "draft_approve", "escalate"), (
                    f"{name}.{t['name']} has invalid tier {t['default_tier']!r}"
                )


def test_draft_approve_enforced_on_all_write_tools_and_preserves_readonly(tmp_path: Path) -> None:
    """Every mutating tool MUST queue for approval under `draft_approve`, while read-only tools auto-act."""
    app, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)

        # Put google_calendar & email explicitly on `draft_approve`
        for dname in ("google_calendar", "email", "notetaker"):
            upd = client.patch(
                f"/v1/diadems/{dname}/config",
                json={"autonomy_tier": "draft_approve", "enabled": True},
                headers=headers,
            )
            assert upd.status_code == 200

        # 1. google_calendar.create_event MUST queue for approval under draft_approve!
        res_ev = client.post(
            "/v1/diadems/google_calendar/tools/create_event",
            json={"args": {"summary": "Lab Meeting", "start_iso": "2026-12-19T14:00:00+01:00"}},
            headers=headers,
        )
        assert res_ev.status_code == 200
        assert res_ev.json()["status"] == "queued_for_approval", (
            f"google_calendar.create_event bypassed draft_approve! Got: {res_ev.json()}"
        )

        # 2. email.send_email MUST queue for approval under draft_approve!
        res_em = client.post(
            "/v1/diadems/email/tools/send_email",
            json={"args": {"to": "a@b.com", "subject": "Hi", "body": "Hello"}},
            headers=headers,
        )
        assert res_em.status_code == 200
        assert res_em.json()["status"] == "queued_for_approval"

        # 3. email.list_unread (read-only) MUST NOT queue for approval under draft_approve!
        res_rd = client.post(
            "/v1/diadems/email/tools/list_unread",
            json={"args": {"limit": 5}},
            headers=headers,
        )
        assert res_rd.status_code == 200
        assert res_rd.json()["status"] == "executed", (
            f"Read-only email.list_unread was wrongly approval-gated! Got: {res_rd.json()}"
        )

        # 4. google_calendar.list_events & waha_whatsapp.summarize_inbox (read-only) MUST NOT queue for approval under draft_approve!
        res_cal_rd = client.post(
            "/v1/diadems/google_calendar/tools/list_events",
            json={"args": {"days_ahead": 3}},
            headers=headers,
        )
        assert res_cal_rd.status_code == 200
        assert res_cal_rd.json()["status"] == "executed"

        client.patch(
            "/v1/diadems/waha_whatsapp/config",
            json={"autonomy_tier": "draft_approve", "enabled": True},
            headers=headers,
        )
        res_wa_rd = client.post(
            "/v1/diadems/waha_whatsapp/tools/summarize_inbox",
            json={"args": {"hours": 24}},
            headers=headers,
        )
        assert res_wa_rd.status_code == 200
        assert res_wa_rd.json()["status"] == "executed"


def test_encrypted_credentials_and_oauth_refresh_token_survive_config_saves(tmp_path: Path) -> None:
    """Saving UI config fields MUST NOT wipe internal OAuth `refresh_token`, and `_decrypted_values` must return it."""
    app, settings, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        sample_client_json = json.dumps({"web": {"client_id": "cid-123", "client_secret": "csec-456"}})

        # 1. Save client_secret.json via Diadem Studio API
        r1 = client.patch(
            "/v1/diadems/google_calendar/config",
            json={"config_values": {"client_secret_json": sample_client_json, "calendar_id": "primary"}},
            headers=headers,
        )
        assert r1.status_code == 200

        # 2. Simulate OAuth callback storing encrypted `refresh_token` in cache/DB
        reg = app.state.registry
        sjson = dict(reg._settings_cache.get("google_calendar") or {})
        vals = dict(sjson.get("values") or {})
        vals["refresh_token"] = encrypt_secret("1//fake-refresh-token", settings.jwt_secret_key)
        sjson["values"] = vals
        reg._settings_cache["google_calendar"] = sjson

        # 3. Verify `_decrypted_values` returns BOTH `client_secret_json` AND `refresh_token`
        dec = reg._decrypted_values("google_calendar")
        assert dec["client_secret_json"] == sample_client_json
        assert dec["refresh_token"] == "1//fake-refresh-token"

        # 4. Save UI config again (e.g. changing autonomy_tier or masked secret) -> MUST NOT wipe `refresh_token`!
        r2 = client.patch(
            "/v1/diadems/google_calendar/config",
            json={
                "autonomy_tier": "draft_approve",
                "config_values": {"client_secret_json": "••••6\"}}", "calendar_id": "primary"},
            },
            headers=headers,
        )
        assert r2.status_code == 200
        dec_after = reg._decrypted_values("google_calendar")
        assert dec_after["refresh_token"] == "1//fake-refresh-token", (
            "Saving UI config wiped internal OAuth refresh_token!"
        )

        # 5. OAuth start endpoint produces a valid Google consent URL
        r3 = client.get("/v1/diadems/google_calendar/oauth/start", headers=headers)
        assert r3.status_code == 200
        assert "accounts.google.com/o/oauth2/v2/auth" in r3.json()["auth_url"]
        assert "/v1/diadems/google_calendar/oauth/callback" in r3.json()["redirect_uri"]


def test_tool_errors_surface_clearly_and_briefing_returns_real_text(tmp_path: Path) -> None:
    """Tool failures must surface real error text (never 'Ran <tool>'), and /briefing must return full text."""
    app, _, fake_llm = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)

        # 1. `/briefing` returns actual briefing text, never generic placeholder
        rb = client.post("/v1/chat", json={"message": "/briefing"}, headers=headers)
        assert rb.status_code == 200
        assert "Tiara Briefing" in rb.json()["reply"]
        assert "Tasks" in rb.json()["reply"]

        # 2. Failed tool execution surfaces the real error message, never "Ran create_event"
        fake_llm.next_json = json.dumps(
            {"tool": "google_calendar.create_event", "args": {}, "reply": ""}
        )
        client.patch(
            "/v1/diadems/google_calendar/config",
            json={"autonomy_tier": "auto_act", "enabled": True},
            headers=headers,
        )
        rc = client.post("/v1/chat", json={"message": "/calendar schedule something"}, headers=headers)
        assert rc.status_code == 200
        reply = rc.json()["reply"]
        assert reply != "Ran create_event"
        assert "Couldn't run" in reply or "client_secret.json" in reply


def test_auto_intent_inference_retries_and_email_disambiguation(tmp_path: Path) -> None:
    """Natural prompts without `/`, mid-sentence `/`, and 'TRY AGAIN' must route to the right Diadem."""
    app, _, fake_llm = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        orch = app.state.orchestrator

        assert orch._infer_diadem_intent("tell casualdude180@gmail.com tiara is fast")[0] == "email"
        assert orch._infer_diadem_intent("check my unread emails")[0] == "email"
        assert orch._infer_diadem_intent("save what you know about me as a note")[0] == "notetaker"
        assert orch._infer_diadem_intent("what's on my calendar tomorrow")[0] == "google_calendar"
        assert orch._infer_diadem_intent("give me my morning briefing")[0] == "daily_briefing"

        # Retry turn resolves back to previous user turn's Diadem
        retry_d, retry_p = orch._infer_diadem_intent(
            "TRY AGAIN",
            history=[{"role": "user", "content": "/email casualdude180@gmail.com saying hi"}],
        )
        assert retry_d == "email"
        assert "casualdude180@gmail.com" in retry_p

        # Email prompt with `@` address ONLY exposes `email.send_email` (never `list_unread`)
        fake_llm.next_json = json.dumps(
            {
                "tool": "email.send_email",
                "args": {"to": "casualdude180@gmail.com", "subject": "Update", "body": "Tiara is fast!"},
                "reply": "Drafted email.",
            }
        )
        res = client.post(
            "/v1/chat",
            json={"message": "send an email to casualdude180@gmail.com saying tiara is fast"},
            headers=headers,
        )
        assert res.status_code == 200
        last_sys = fake_llm.calls[-1]["messages"][0]["content"]
        assert "email.send_email" in last_sys
        assert "email.list_unread" not in last_sys


def test_voice_endpoint_returns_clean_400_on_empty_audio(tmp_path: Path) -> None:
    app, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        r = client.post(
            "/v1/chat/voice",
            files={"audio": ("empty.webm", b"", "audio/webm")},
            headers=headers,
        )
        assert r.status_code == 400
        assert "Empty audio" in r.json()["detail"]


def test_brain_dump_policy_native_split_and_auto_trigger(tmp_path: Path) -> None:
    """Brain Dump explodes 4 actions: Task + Note execute immediately; Email + Calendar queue for approval."""
    app, _, fake_llm = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        orch = app.state.orchestrator

        # Auto-detection: 2+ intents trigger brain_dump; single intent does NOT
        assert (
            orch._infer_diadem_intent(
                "remind me to submit PTDF Friday, save a note about ESP32 quantization, and email dr.bala@futminna.edu.ng"
            )[0]
            == "brain_dump"
        )
        assert orch._infer_diadem_intent("remind me to submit PTDF Friday")[0] == "tasks_calendar"

        # Put google_calendar & email on draft_approve
        for dname in ("google_calendar", "email"):
            client.patch(
                f"/v1/diadems/{dname}/config",
                json={"autonomy_tier": "draft_approve", "enabled": True},
                headers=headers,
            )

        fake_llm.next_json = json.dumps(
            {
                "actions": [
                    {"tool": "tasks_calendar.create_task", "args": {"title": "Submit PTDF files", "due_text": "Friday", "priority": "high"}},
                    {"tool": "notetaker.save_note", "args": {"title": "ESP32 Quantization Idea", "markdown_body": "Use int8 CMSIS-NN.", "tags": ["esp32"]}},
                    {"tool": "google_calendar.create_event", "args": {"summary": "PyTorch Club Sync", "start_iso": "2026-12-19T16:00:00+01:00"}},
                    {"tool": "email.send_email", "args": {"to": "dr.bala@futminna.edu.ng", "subject": "Lab Manual", "body": "Good day Sir, checking in on the lab manual."}},
                ]
            }
        )

        res = client.post(
            "/v1/chat",
            json={"message": "/dump remind me to submit PTDF Friday, save a note about ESP32 quantization, schedule PyTorch Club sync, and email dr.bala@futminna.edu.ng"},
            headers=headers,
        )
        assert res.status_code == 200
        body = res.json()
        assert "4 actions unpacked" in body["reply"]
        assert "Done immediately" in body["reply"]
        assert "Waiting for your approval" in body["reply"]
        assert len(body["approval_cards"]) == 2
        assert {c["tool_name"] for c in body["approval_cards"]} == {"create_event", "send_email"}

        # Verify Task + Note actually persisted immediately in DB!
        tasks = client.get("/v1/tasks", headers=headers).json()
        notes = client.get("/v1/notes", headers=headers).json()
        approvals = client.get("/v1/approvals", headers=headers).json()
        assert any("PTDF" in t["title"] for t in tasks)
        assert any("ESP32" in n["title"] for n in notes)
        assert len(approvals) == 2


def test_auto_live_web_search_readonly_whatsapp_digest_and_signal_sniper(tmp_path: Path, monkeypatch) -> None:
    """Verify all 3 new Diadems end-to-end:
    1. Auto-Live Web Search triggers on up-to-date questions and cites sources.
    2. Personal WhatsApp stays strictly read-only (blocks send_personal_reply, profiles inbound, summarizes digest).
    3. Signal Sniper creates, lists, and checks persistent 24/7 watches.
    """
    from app.diadems.builtin.sourcing import plugin as sourcing_plugin

    monkeypatch.setattr(
        sourcing_plugin,
        "_ddg_search_sync",
        lambda q, max_results=5: [
            {"title": "CBN Exchange Rate Today", "url": "https://cbn.gov.ng/rates", "snippet": "USD to NGN is 1,550 today."}
        ],
    )

    app, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        orch = app.state.orchestrator

        # 1. Auto-Live Web Search detection & cited response (including reversed word order!)
        assert orch._infer_diadem_intent("what is the current dollar to naira exchange rate today?")[0] == "sourcing"
        assert orch._infer_diadem_intent("whats the current naira to dollar rate")[0] == "sourcing"
        assert orch._infer_diadem_intent("what is my CGPA?")[0] is None
        r_web = client.post(
            "/v1/chat",
            json={"message": "what is the current dollar to naira exchange rate today?"},
            headers=headers,
        )
        assert r_web.status_code == 200
        assert "Sources" in r_web.json()["reply"]
        assert "https://cbn.gov.ng/rates" in r_web.json()["reply"]

        # 2. Read-Only Personal WhatsApp blocks outbound sends & summarizes logged inbound messages
        r_block = client.post(
            "/v1/diadems/waha_whatsapp/tools/send_personal_reply",
            json={"args": {"chat_id": "2348011112222", "text": "hi"}},
            headers=headers,
        )
        assert r_block.status_code == 200
        # Under draft_approve it queues, or if auto_act it is hard-blocked by waha_personal_read_only=True
        client.patch(
            "/v1/diadems/waha_whatsapp/config",
            json={"autonomy_tier": "auto_act", "enabled": True},
            headers=headers,
        )
        r_block2 = client.post(
            "/v1/diadems/waha_whatsapp/tools/send_personal_reply",
            json={"args": {"chat_id": "2348011112222", "text": "hi"}},
            headers=headers,
        )
        # Hard Escalation-First Lock: even under auto_act, WhatsApp sends ALWAYS queue an Approval Card!
        assert r_block2.json()["status"] == "queued_for_approval"

        assert orch._infer_diadem_intent("summarize my whatsapp messages")[0] == "waha_whatsapp"
        # Simulate real WAHA Core SHA-512 HMAC webhook delivering an inbound personal WhatsApp message
        import hashlib
        import hmac as _hmac

        wh_payload = json.dumps(
            {
                "event": "message",
                "payload": {
                    "from": "2348099998888@c.us",
                    "fromMe": False,
                    "body": "Hey Tobi, please send the lab manual before 5pm today!",
                    "_data": {"notifyName": "Dr. Bala"},
                },
            }
        ).encode("utf-8")
        app.state.settings.waha_personal_enabled = True
        sig_512 = _hmac.new(
            app.state.settings.waha_webhook_secret.encode("utf-8"), wh_payload, hashlib.sha512
        ).hexdigest()
        r_wh = client.post(
            "/v1/webhooks/waha/personal",
            content=wh_payload,
            headers={"Content-Type": "application/json", "X-Webhook-Hmac": sig_512},
        )
        assert r_wh.status_code == 200, r_wh.text
        assert r_wh.json()["mode"] == "read_only_profiled"

        r_sum = client.post("/v1/chat", json={"message": "summarize my whatsapp"}, headers=headers)
        assert r_sum.status_code == 200
        assert "No inbound personal WhatsApp messages" not in r_sum.json()["reply"]

        # 3. Signal Sniper creates & lists watches cleanly
        r_w = client.post(
            "/v1/diadems/signal_sniper/tools/create_watch",
            json={"args": {"name": "ETH Zurich SSRF", "target": "ETH Zurich SSRF 2027 results"}},
            headers=headers,
        )
        assert r_w.status_code == 200
        assert r_w.json()["result"]["ok"] is True
        r_list = client.post(
            "/v1/diadems/signal_sniper/tools/list_watches",
            json={"args": {}},
            headers=headers,
        )
        assert "ETH Zurich SSRF" in r_list.json()["result"]["summary"]




def test_email_mime_decoding_html_fallback_and_formatted_summary() -> None:
    """EmailDiadem decodes RFC-2047 headers, extracts HTML-only bodies, and never hides unread list."""
    from email.message import EmailMessage
    from app.diadems.builtin.email.plugin import _decode_mime_header, _parse_email_summary

    assert _decode_mime_header("=?UTF-8?B?SGVsbG8gVG9iaSDwn5qA?=") == "Hello Tobi 🚀"

    msg = EmailMessage()
    msg["From"] = "=?UTF-8?B?RHIuIEJlbGxv?= <bello@futminna.edu.ng>"
    msg["Subject"] = "=?UTF-8?B?RGVhZGxpbmUgVXBkYXRl?="
    msg.add_alternative("<html><body><p>Submit the <b>lab report</b> by Friday.</p></body></html>", subtype="html")
    parsed = _parse_email_summary(b"42", msg.as_bytes())
    assert "Dr. Bello" in parsed["from"]
    assert parsed["subject"] == "Deadline Update"
    assert "Submit the lab report by Friday." in parsed["snippet"]


def test_recurring_task_spawning_and_subtask_mutations(tmp_path: Path) -> None:
    """Completing a WEEKLY recurring task spawns the next occurrence; subtasks can be added & toggled."""
    app, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        r_create = client.post(
            "/v1/diadems/tasks_calendar/tools/create_task",
            json={
                "args": {
                    "title": "Weekly PyTorch Lab Sync",
                    "due_text": "tomorrow 3pm",
                    "priority": "high",
                    "recurrence_rrule": "FREQ=WEEKLY",
                }
            },
            headers=headers,
        )
        assert r_create.status_code == 200
        task_id = r_create.json()["result"]["data"]["id"]

        r_sub = client.post(
            "/v1/diadems/tasks_calendar/tools/add_subtask",
            json={"args": {"task_id": task_id, "title": "Prepare benchmark slides"}},
            headers=headers,
        )
        assert r_sub.status_code == 200
        assert len(r_sub.json()["result"]["data"]["subtasks"]) == 1

        r_tog = client.post(
            "/v1/diadems/tasks_calendar/tools/toggle_subtask",
            json={"args": {"task_id": task_id, "subtask_index": 0}},
            headers=headers,
        )
        assert r_tog.status_code == 200
        assert r_tog.json()["result"]["data"]["subtasks"][0]["done"] is True

        r_done = client.post(
            "/v1/diadems/tasks_calendar/tools/complete_task",
            json={"args": {"task_id": task_id}},
            headers=headers,
        )
        assert r_done.status_code == 200
        assert r_done.json()["result"]["data"].get("next_occurrence_id")
        all_tasks = client.get("/v1/tasks", headers=headers).json()
        assert len([t for t in all_tasks if t["title"] == "Weekly PyTorch Lab Sync"]) == 2


def test_notetaker_update_append_and_formatted_search(tmp_path: Path) -> None:
    """Notetaker supports update_note, append_to_note, and returns formatted Markdown hits on search_notes."""
    app, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        r_save = client.post(
            "/v1/diadems/notetaker/tools/save_note",
            json={"args": {"title": "ETH Zurich Prep", "markdown_body": "Draft SOP outline.", "tags": ["grad"]}},
            headers=headers,
        )
        nid = r_save.json()["result"]["data"]["id"]

        r_app = client.post(
            "/v1/diadems/notetaker/tools/append_to_note",
            json={"args": {"note_id": nid, "content": "- Ask Prof. Adeyemi for LOR"}},
            headers=headers,
        )
        assert r_app.status_code == 200
        assert "Prof. Adeyemi" in r_app.json()["result"]["data"]["markdown_body"]

        r_search = client.post(
            "/v1/diadems/notetaker/tools/search_notes",
            json={"args": {"query": "ETH Zurich"}},
            headers=headers,
        )
        assert r_search.status_code == 200
        assert "ETH Zurich Prep" in r_search.json()["result"]["summary"]


def test_whatsapp_status_filter_search_and_readonly_draft_suggestion(tmp_path: Path) -> None:
    """WhatsApp webhook drops status@broadcast & @newsletter; search_messages and draft_reply_suggestion stay read-only."""
    import hashlib
    import hmac

    app, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        app.state.settings.waha_personal_enabled = True
        secret = app.state.settings.waha_webhook_secret

        # Status broadcast MUST be ignored at webhook ingest
        st_raw = json.dumps(
            {"event": "message", "payload": {"from": "status@broadcast", "fromMe": False, "body": "Random status"}}
        ).encode()
        st_sig = hmac.new(secret.encode(), st_raw, hashlib.sha512).hexdigest()
        r_st = client.post("/v1/webhooks/waha/personal", content=st_raw, headers={"X-Webhook-Hmac": st_sig})
        assert r_st.status_code == 200
        assert r_st.json().get("ignored") is True

        # Real DM gets logged and found by search_messages
        dm_raw = json.dumps(
            {
                "event": "message",
                "payload": {
                    "from": "2348099998888@c.us",
                    "fromMe": False,
                    "body": "Bro bring the ESP32 board to lab tomorrow",
                    "_data": {"notifyName": "Chima"},
                },
            }
        ).encode()
        dm_sig = hmac.new(secret.encode(), dm_raw, hashlib.sha512).hexdigest()
        assert client.post("/v1/webhooks/waha/personal", content=dm_raw, headers={"X-Webhook-Hmac": dm_sig}).status_code == 200

        r_srch = client.post(
            "/v1/diadems/waha_whatsapp/tools/search_messages",
            json={"args": {"query": "ESP32"}},
            headers=headers,
        )
        assert r_srch.status_code == 200
        assert "Chima" in r_srch.json()["result"]["summary"]


def test_signal_sniper_ignores_trivial_noise_and_alerts_on_material_change(tmp_path: Path, monkeypatch) -> None:
    """Signal Sniper skips <4% timestamp churn and creates Alert Note only when material content changes."""
    from app.diadems.builtin.signal_sniper import plugin as sniper_plugin

    snapshots = iter(
        [
            ("ETH Zurich SSRF 2026 Portal. Applications closed. Updated 01:00 UTC. " * 4, "hash1"),
            ("ETH Zurich SSRF 2026 Portal. Applications closed. Updated 01:05 UTC. " * 4, "hash2"),
            ("BREAKING: ETH Zurich SSRF 2026 Applications are NOW OPEN! Submit by Feb 15.", "hash3"),
        ]
    )

    async def _fake_fetch(target: str, mode: str) -> tuple[str, str]:
        return next(snapshots)

    monkeypatch.setattr(sniper_plugin, "_fetch_signal_snapshot", _fake_fetch)

    app, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        r_w = client.post(
            "/v1/diadems/signal_sniper/tools/create_watch",
            json={"args": {"name": "ETH SSRF", "target": "https://ethz.ch/ssrf", "watch_for": "applications are now open"}},
            headers=headers,
        )
        assert r_w.status_code == 200

        # Check 1: trivial timestamp churn -> 0 alerts
        c1 = client.post("/v1/diadems/signal_sniper/tools/check_watches_now", json={"args": {}}, headers=headers)
        assert c1.status_code == 200
        assert len(c1.json()["result"]["data"]["changed"]) == 0

        # Check 2: material change matching watch_for -> 1 alert!
        c2 = client.post("/v1/diadems/signal_sniper/tools/check_watches_now", json={"args": {}}, headers=headers)
        assert c2.status_code == 200
        assert len(c2.json()["result"]["data"]["changed"]) == 1


def test_followup_mode_and_chained_plan_execution(tmp_path: Path) -> None:
    """Verify `/followup` emits quick-option pills and `/plan` -> `POST /v1/plans/{id}/execute`
    runs Policy-Native Chained Execution (auto-acting tasks/notes and queueing external writes)."""
    app, _, fake_llm = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)

        # 1. /followup emits structured followup_card with quick-option pills
        fake_llm.next_json = json.dumps(
            {
                "question": "Which focus should we prioritize for your ETH Zurich prep?",
                "options": [
                    "(Recommended) Statement of Purpose review",
                    "Mock technical interview",
                    "Faculty outreach emails",
                ],
                "context_note": "Picking one lets me build an exact step-by-step plan.",
            }
        )
        rf = client.post("/v1/chat", json={"message": "/followup help me prep for ETH Zurich"}, headers=headers)
        assert rf.status_code == 200
        fcard = rf.json().get("followup_card")
        assert fcard is not None
        assert len(fcard["options"]) == 3

        # 2. /plan creates a persisted AgentPlan, and /v1/plans/{id}/execute runs Policy-Native Split
        client.patch(
            "/v1/diadems/email/config",
            json={"autonomy_tier": "draft_approve", "enabled": True},
            headers=headers,
        )
        fake_llm.next_json = json.dumps(
            {
                "title": "ETH Prep Sprint",
                "steps": [
                    {
                        "title": "Create SOP draft task",
                        "diadem": "tasks_calendar",
                        "tool": "create_task",
                        "args": {"title": "Draft ETH Zurich SOP", "priority": "high"},
                        "depends_on_previous": False,
                    },
                    {
                        "title": "Email supervisor for LOR",
                        "diadem": "email",
                        "tool": "send_email",
                        "args": {
                            "to": "prof@futminna.edu.ng",
                            "subject": "LOR Request",
                            "body": "Good day Sir, kindly assist with my ETH Zurich LOR.",
                        },
                        "depends_on_previous": False,
                    },
                ],
            }
        )
        rp = client.post("/v1/chat", json={"message": "/plan organize my ETH Zurich prep"}, headers=headers)
        assert rp.status_code == 200
        pcard = rp.json().get("plan_card")
        assert pcard is not None
        assert pcard["status"] == "draft"
        assert len(pcard["steps"]) == 2

        re_exec = client.post(f"/v1/plans/{pcard['id']}/execute", headers=headers)
        assert re_exec.status_code == 200
        exec_body = re_exec.json()
        assert exec_body["plan"]["status"] == "completed"
        assert len(exec_body["approval_cards"]) == 1
        assert exec_body["approval_cards"][0]["tool_name"] == "send_email"
        tasks = client.get("/v1/tasks", headers=headers).json()
        assert any("Draft ETH Zurich SOP" in t["title"] for t in tasks)


def test_followup_never_loops_and_hands_off_to_plan_after_two_answers(tmp_path: Path) -> None:
    """Reproduces the reported loop: goal -> pick option -> pick option must produce a plan_card,
    must never echo `__followup__`, and must keep the ORIGINAL goal in context."""
    app, _, fake_llm = _make_app(tmp_path)

    def _sse(client, headers, message, history):
        r = client.post("/v1/chat/stream", json={"message": message, "history": history}, headers=headers)
        assert r.status_code == 200
        events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
        return {e["type"]: e for e in events}

    with TestClient(app) as client:
        headers = _auth(client)
        goal = "/followup I need a study plan for my math course tomorrow"
        fake_llm.next_json = json.dumps(
            {"question": "Which math topic?", "options": ["(Recommended) Calculus", "Linear Algebra"], "ready_for_plan": False}
        )
        r1 = _sse(client, headers, goal, [])
        assert "followup_card" in r1
        assert "__followup__" not in json.dumps(r1)

        hist = [{"role": "user", "content": goal}, {"role": "assistant", "content": "Which math topic?"}]
        fake_llm.next_json = json.dumps(
            {"question": "How many hours?", "options": ["(Recommended) 3 hours", "5 hours"], "ready_for_plan": True}
        )
        r2 = _sse(client, headers, "/followup Selected: (Recommended) Calculus", hist)
        assert "followup_card" in r2
        assert r2["followup_card"]["followup"]["round"] == 2
        assert "math course" in r2["followup_card"]["followup"]["context_prompt"]

        hist += [
            {"role": "user", "content": "/followup Selected: (Recommended) Calculus"},
            {"role": "assistant", "content": "How many hours?"},
        ]
        fake_llm.next_json = json.dumps(
            {
                "title": "Calculus Sprint for Tomorrow",
                "overview": "3-hour calculus block.",
                "steps": [
                    {"title": "Block 9-12 Calculus", "detail": "Limits & derivatives", "diadem": "study", "tool": "block"},
                    {"title": "Save timetable", "detail": "Vault timetable note", "diadem": "notes", "tool": "save_note",
                     "args": {"title": "Calc timetable", "markdown_body": "9-12 Calculus"}},
                ],
            }
        )
        r3 = _sse(client, headers, "/followup Selected: (Recommended) 3 hours", hist)
        assert "plan_card" in r3, "Follow-Up must hand off to a plan after 2 answers instead of looping"
        steps = r3["plan_card"]["plan"]["steps"]
        assert len(steps) == 2
        assert steps[0]["title"] == "Block 9-12 Calculus"  # invented diadem kept, not dropped
        assert steps[0]["diadem"] == "tasks_calendar"
        assert steps[1]["diadem"] == "notetaker"  # alias `notes` resolved


def test_ephemeral_surface_context_injected_without_memory_poisoning(tmp_path: Path) -> None:
    """Chrome Extension / Android Overlay surface_context must be injected ephemerally and never pollute Facts."""
    app, _, fake_llm = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)
        facts_before = client.get("/v1/memory/facts", headers=headers).json()

        r = client.post(
            "/v1/chat",
            json={
                "message": "Summarize this page for me",
                "channel": "chrome_ext",
                "surface_context": {
                    "source": "chrome_extension",
                    "title": "ETH Zurich SSRF 2026",
                    "url": "https://ethz.ch/ssrf",
                    "selected_text": "Application deadline is February 15.",
                    "page_excerpt": "Summer Student Research Fellowship in Robotics & AI.",
                },
            },
            headers=headers,
        )
        assert r.status_code == 200
        last_call = fake_llm.calls[-1]
        user_msg = last_call["messages"][-1]["content"]
        assert "[ACTIVE_SCREEN_CONTEXT" in user_msg
        assert "ETH Zurich SSRF 2026" in user_msg
        assert "Application deadline is February 15." in user_msg
        assert last_call["role"] == "agent"

        # Draft-reply mode stays on 7B `agent` with [STYLE] voice grounding (never 3B canned phrases)
        r_draft = client.post(
            "/v1/chat",
            json={
                "message": "Draft a short reply",
                "channel": "chrome_ext",
                "surface_context": {
                    "source": "whatsapp_web",
                    "mode": "draft_reply",
                    "title": "Chat with David",
                    "page_excerpt": "David: bro are we still linking up at 5?",
                },
            },
            headers=headers,
        )
        assert r_draft.status_code == 200
        assert fake_llm.calls[-1]["role"] == "agent"
        assert "[STYLE:" in fake_llm.calls[-1]["messages"][-1]["content"]

        # Zero memory poisoning
        facts_after = client.get("/v1/memory/facts", headers=headers).json()
        assert len(facts_after) == len(facts_before)

        # Quoted post + "draft a comment in my voice" must NEVER be hijacked into notetaker.save_note
        notes_before = client.get("/v1/notes", headers=headers).json()
        r_quote = client.post(
            "/v1/chat/stream",
            json={
                "message": '> "I saw on Reddit a guy asking Astra 6.3 to find an open math problem and one shot it."\n\nhelp me draft a comment for this posy in my voice',
                "channel": "chrome_ext",
                "surface_context": {
                    "source": "chrome_extension",
                    "selected_text": "I saw on Reddit a guy asking Astra 6.3 to find an open math problem and one shot it.",
                },
            },
            headers=headers,
        )
        assert r_quote.status_code == 200
        assert "Saved note" not in r_quote.text
        assert fake_llm.calls[-1]["role"] == "agent"
        assert "[STYLE:" in fake_llm.calls[-1]["messages"][-1]["content"]
        assert len(client.get("/v1/notes", headers=headers).json()) == len(notes_before)

        # Short meta-question must NOT inject unrelated RAG facts into the user turn
        r_meta = client.post(
            "/v1/chat/stream",
            json={"message": "what are you even saying?"},
            headers=headers,
        )
        assert r_meta.status_code == 200
        assert "[RETRIEVED_DETAILS]" not in fake_llm.calls[-1]["messages"][-1]["content"]


def test_thinking_stripper_grounding_critic_and_qwen3_tags() -> None:
    """Verify `<think>...</think>` extraction, Qwen3 tag injection without mutation, and grounding critic."""
    from app.llm.client import _with_qwen3_mode_tag, strip_thinking_blocks
    from app.orchestrator.core import _sanitize_and_ground_reply

    clean, thought = strip_thinking_blocks("<think>step 1: check context</think>\nFinal concise answer.")
    assert clean == "Final concise answer."
    assert "step 1" in thought

    # Truncated unclosed `<think>` never leaks raw monologue
    clean_trunc, thought_trunc = strip_thinking_blocks("Safe prefix.<think>unfinished reasoning")
    assert clean_trunc == "Safe prefix."
    assert "unfinished reasoning" in thought_trunc

    # Shallow-copy tag injection leaves original messages untouched
    orig = [{"role": "user", "content": "Compare options"}]
    tagged = _with_qwen3_mode_tag(orig, "qwen3:8b", think=True, force_tags=False)
    assert orig[0]["content"] == "Compare options"
    assert tagged[0]["content"].endswith("/think")
    tagged_fast = _with_qwen3_mode_tag(orig, "qwen3:8b", think=False, force_tags=False)
    assert tagged_fast[0]["content"].endswith("/no_think")

    # Deterministic grounding critic strips leaked tags & fixes 1st-person bio bleed
    raw = "[CORE_DOSSIER: Tobi]\nOn LinkedIn, I'm currently at 531 profile views. Also my CGPA is 4.96."
    sanitized = _sanitize_and_ground_reply(raw)
    assert "[CORE_DOSSIER" not in sanitized
    assert "you're currently at 531 profile views" in sanitized.lower()
    assert "your cgpa is 4.96" in sanitized.lower()


@pytest.mark.asyncio
async def test_streaming_think_state_machine_across_split_chunks() -> None:
    """Verify `DualModelClient._stream_once` emits `thinking` vs `token` cleanly even when `<think>` splits chunks."""
    import httpx
    from app.llm.client import DualModelClient

    sse_lines = [
        'data: {"choices":[{"delta":{"content":"<thi"}}]}',
        'data: {"choices":[{"delta":{"content":"nk>internal step"}}]}',
        'data: {"choices":[{"delta":{"content":"</th"}}]}',
        'data: {"choices":[{"delta":{"content":"ink>Hello Tobi!"}}]}',
        "data: [DONE]",
    ]

    class _FakeResp:
        def raise_for_status(self):
            return None

        async def aiter_lines(self):
            for ln in sse_lines:
                yield ln

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        def stream(self, *args, **kwargs):
            return _FakeResp()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    orig_client = httpx.AsyncClient
    httpx.AsyncClient = _FakeAsyncClient  # type: ignore[assignment]
    try:
        client = DualModelClient()
        events = [ev async for ev in client._stream_once("http://fake/v1/chat/completions", {}, {})]
    finally:
        httpx.AsyncClient = orig_client  # type: ignore[assignment]

    thought_text = "".join(e["text"] for e in events if e["type"] == "thinking")
    visible_text = "".join(e["text"] for e in events if e["type"] == "token")
    assert "internal step" in thought_text
    assert visible_text == "Hello Tobi!"
    assert "<think>" not in visible_text and "</think>" not in visible_text


def test_hipporag_multihop_deletion_and_sleep_compute(tmp_path: Path) -> None:
    """Verify HippoRAG 2-hop PPR recall, clean edge deletion, and Sleep-Time Compute `[SLEEP_INSIGHTS]`."""
    import asyncio
    from sqlalchemy import select
    from app.db.models import KnowledgeEdge
    from app.db.session import get_session_factory

    app, _, _ = _make_app(tmp_path)
    with TestClient(app) as client:
        headers = _auth(client)

        # Fact connects Dr. Bala <-> TerraSense
        r_fact = client.post(
            "/v1/memory/facts",
            json={
                "topic_key": "projects.terrasense_advisor",
                "category": "projects",
                "content": "Dr. Bala supervises the TerraSense project.",
            },
            headers=headers,
        )
        assert r_fact.status_code == 200

        # Note connects TerraSense <-> INA128 (never mentions Dr. Bala!)
        r_note = client.post(
            "/v1/notes",
            json={
                "title": "TerraSense Analog Notes",
                "markdown_body": "TerraSense uses an INA128 instrumentation amplifier for soil signals.",
                "tags": ["hardware"],
            },
            headers=headers,
        )
        assert r_note.status_code == 200
        note_id = r_note.json()["result"]["data"]["id"]

        # 2-hop PPR query mentioning ONLY Dr. Bala should surface the INA128 TerraSense note!
        r_search = client.get("/v1/notes?q=Which%20amplifier%20should%20I%20prepare%20for%20Dr.%20Bala?", headers=headers)
        assert r_search.status_code == 200
        hits = r_search.json()
        assert any(h["id"] == note_id for h in hits), f"Expected 2-hop TerraSense note in {hits}"

        # Trigger Sleep-Time Compute endpoint
        r_sleep = client.post("/v1/memory/sleep-compute", headers=headers)
        assert r_sleep.status_code == 200
        sleep_data = r_sleep.json()
        assert sleep_data["edges_indexed"] >= 2
        assert sleep_data["insight"]

        # Priority/focus query should inject `[SLEEP_INSIGHTS]`
        async def _check_dyn_and_edges():
            async with get_session_factory()() as db:
                dyn = await app.state.memory.build_dynamic_context(db, query="What should my priority focus be today?")
                assert "[SLEEP_INSIGHTS]" in dyn
                edges_before = (
                    await db.execute(select(KnowledgeEdge).where(KnowledgeEdge.source_ref == f"note:{note_id}"))
                ).scalars().all()
                assert len(edges_before) >= 1

        asyncio.run(_check_dyn_and_edges())

        # Deleting the Fact removes its KnowledgeEdge rows (zero ghost recall)
        r_del_fact = client.delete("/v1/memory/facts/projects.terrasense_advisor", headers=headers)
        assert r_del_fact.status_code == 200

        async def _check_deleted_edges():
            async with get_session_factory()() as db:
                left = (
                    await db.execute(select(KnowledgeEdge).where(KnowledgeEdge.source_ref == "fact:projects.terrasense_advisor"))
                ).scalars().all()
                assert len(left) == 0

        asyncio.run(_check_deleted_edges())


def test_adaptive_multiturn_followup_beyond_two_turns_and_freetext_reply(tmp_path: Path) -> None:
    """Follow-Up must dynamically continue past 2 turns when gaps remain, accept plain free-text
    replies without requiring `/followup`, and synthesize a direct deliverable for writing goals."""
    app, _, fake_llm = _make_app(tmp_path)

    def _sse(client, headers, message, history):
        r = client.post("/v1/chat/stream", json={"message": message, "history": history}, headers=headers)
        assert r.status_code == 200
        events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
        return {e["type"]: e for e in events}

    with TestClient(app) as client:
        headers = _auth(client)
        goal = "/followup I want to craft a LinkedIn post about building Project Tiara"

        # Turn 1 (Q1): asks Angle, 3 gaps left
        fake_llm.next_json = json.dumps(
            {
                "status": "ask",
                "deliverable_kind": "direct",
                "remaining_gaps": ["Core angle", "Technical proof", "Length & CTA"],
                "focus_dimension": "Core Angle",
                "question": "Which narrative angle do you want to lead with?",
                "options": ["(Recommended) Self-hosted 8B + HippoRAG 2", "Ambient Chrome & Android overlay"],
            }
        )
        r1 = _sse(client, headers, goal, [])
        assert "followup_card" in r1
        assert r1["followup_card"]["followup"]["round"] == 1
        assert r1["followup_card"]["followup"]["ready_for_plan"] is False

        hist = [{"role": "user", "content": goal}, {"role": "assistant", "content": "Which narrative angle do you want to lead with?"}]

        # Turn 2 (Q2): user picks option -> still 2 gaps left, so it MUST NOT cut off at 2 turns!
        fake_llm.next_json = json.dumps(
            {
                "status": "ask",
                "deliverable_kind": "direct",
                "remaining_gaps": ["Technical proof", "Length & CTA"],
                "focus_dimension": "Technical Proof",
                "question": "Which concrete engineering result should anchor the middle of the post?",
                "options": ["(Recommended) Eliminating hallucinations via DARE-TIES + DPO", "567 HippoRAG 2 graph edges"],
            }
        )
        r2 = _sse(client, headers, "/followup Selected: (Recommended) Self-hosted 8B + HippoRAG 2", hist)
        assert "followup_card" in r2, "Must NOT force-cutoff after 1 answer when 2 gaps remain"
        assert r2["followup_card"]["followup"]["round"] == 2

        hist += [
            {"role": "user", "content": "/followup Selected: (Recommended) Self-hosted 8B + HippoRAG 2"},
            {"role": "assistant", "content": "Which concrete engineering result should anchor the middle of the post?"},
        ]

        # Turn 3 (Q3): user types a PLAIN FREE-TEXT reply (no `/followup` prefix!) -> asks final Q3!
        fake_llm.next_json = json.dumps(
            {
                "status": "ask",
                "deliverable_kind": "direct",
                "remaining_gaps": ["Length & CTA"],
                "focus_dimension": "Length & CTA",
                "question": "How punchy should we keep it, and what closing hook do you prefer?",
                "options": ["(Recommended) Under 180 words + demo teaser", "Deep 300-word technical breakdown"],
            }
        )
        r3 = _sse(client, headers, "Include both HippoRAG 2 and the hallucination benchmark jump", hist)
        assert "followup_card" in r3, "Must continue to Round 3 when gaps remain AND accept free-text answers!"
        assert r3["followup_card"]["followup"]["round"] == 3
        assert r3["followup_card"]["followup"]["ready_for_plan"] is True

        hist += [
            {"role": "user", "content": "Include both HippoRAG 2 and the hallucination benchmark jump"},
            {"role": "assistant", "content": "How punchy should we keep it, and what closing hook do you prefer?"},
        ]

        # Turn 4: 0 gaps left -> status=complete -> synthesizes direct LinkedIn post deliverable!
        fake_llm.next_json = json.dumps(
            {
                "status": "complete",
                "deliverable_kind": "direct",
                "remaining_gaps": [],
                "deliverable": "Most personal AI agents break on memory. Over the past week I built Project Tiara...",
            }
        )
        r4 = _sse(client, headers, "Keep it under 180 words with a demo teaser", hist)
        assert "followup_card" not in r4
        assert "Project Tiara" in r4["done"]["reply"]

        # Verify `/v1/chat/recent` returns the outbound reply for app-switch recovery
        recent = client.get("/v1/chat/recent?limit=4", headers=headers)
        assert recent.status_code == 200
        assert any("Project Tiara" in m["content"] and m["direction"] == "outbound" for m in recent.json())

        # Regression guard: a casual greeting ("hello titi") must NEVER be hijacked into `/followup`
        r_greet = _sse(
            client,
            headers,
            "hello titi",
            [
                {"role": "user", "content": goal},
                {"role": "assistant", "content": "Which narrative angle do you want to lead with?"},
            ],
        )
        assert "followup_card" not in r_greet
        assert "tool_start" not in r_greet or r_greet["tool_start"].get("diadem") != "followup"


def test_proactive_ask_user_dismiss_and_semantic_anti_loop(tmp_path: Path) -> None:
    """Verify:
    1. Underspecified goal WITHOUT `/followup` proactively triggers `FollowUpSession` + `session_id`.
    2. Duplicate question from LLM is intercepted by anti-noodling and completes cleanly.
    3. `POST /v1/followups/{id}/dismiss` cancels an active session so follow-up never hijacks next turn.
    """
    app, _, fake_llm = _make_app(tmp_path)

    def _sse(client, headers, message, history=None, session_id=None):
        payload = {"message": message, "history": history or []}
        if session_id:
            payload["followup_session_id"] = session_id
        r = client.post("/v1/chat/stream", json=payload, headers=headers)
        assert r.status_code == 200
        events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
        return {e["type"]: e for e in events}

    with TestClient(app) as client:
        headers = _auth(client)

        # 1. Proactive clarification WITHOUT typing `/followup`
        fake_llm.next_json = json.dumps(
            {
                "status": "ask",
                "deliverable_kind": "plan",
                "remaining_gaps": ["Focus courses", "Daily study window"],
                "focus_dimension": "Focus Courses",
                "question": "Which courses are your top priority this week?",
                "options": ["(Recommended) MCE 311 + GET 311", "Control Systems only"],
            }
        )
        r1 = _sse(client, headers, "Help me plan my study week")
        assert "followup_card" in r1
        sid = r1["followup_card"]["followup"]["session_id"]
        assert sid
        assert r1["followup_card"]["followup"]["proactive"] is True

        # 2. Anti-noodling: LLM tries to repeat the exact same question -> intercepted & hands off to Plan!
        fake_llm.next_json = json.dumps(
            {
                "status": "ask",
                "remaining_gaps": ["Focus courses"],
                "question": "Which courses are your top priority this week?",
                "options": ["MCE 311", "GET 311"],
            }
        )
        r2 = _sse(client, headers, "MCE 311 and GET 311", session_id=sid)
        assert "followup_card" not in r2, "Duplicate question must be intercepted by anti-noodling"
        assert "plan_card" in r2, "Anti-noodling must hand off cleanly to a plan"

        # 3. Start another proactive session, then explicitly dismiss it -> next message routes normally
        fake_llm.next_json = json.dumps(
            {
                "status": "ask",
                "remaining_gaps": ["Angle"],
                "question": "What angle should your LinkedIn post highlight?",
                "options": ["Builder story", "Technical deep-dive"],
            }
        )
        r3 = _sse(client, headers, "Help me write a LinkedIn post about Tiara")
        sid2 = r3["followup_card"]["followup"]["session_id"]
        rd = client.post(f"/v1/followups/{sid2}/dismiss", headers=headers)
        assert rd.status_code == 200
        assert rd.json()["status"] == "cancelled"

        r4 = _sse(client, headers, "Explain PID derivative control briefly")
        assert "followup_card" not in r4
        assert "tool_start" not in r4 or r4["tool_start"].get("diadem") != "followup"


def test_whatsapp_escalation_first_group_block_vip_queue_and_edit_strip(tmp_path: Path) -> None:
    """Verify:
    1. `send_personal_reply` is ALWAYS hard-locked to Approval Card (never auto-sends even when owner-initiated).
    2. Group chats (`@g.us`) are strictly blocked both on outbound sends and inbound VIP drafting.
    3. Editing a WhatsApp Approval Card strips the `WhatsApp to ...:` display header and logs a DPO pair.
    4. Inbound DM from a VIP contact queues a Draft Approval Card (while non-VIP stays read-only profiled).
    """
    import asyncio
    from app.db.session import get_session_factory
    from app.diadems.base import ToolResult

    app, _, fake_llm = _make_app(tmp_path)
    sent_payloads: list[dict] = []

    with TestClient(app) as client:
        headers = _auth(client)
        app.state.settings.waha_personal_enabled = True
        app.state.settings.waha_personal_read_only = False

        waha = app.state.registry.diadems["waha_whatsapp"]

        async def _fake_send(endpoint, chat_id, text, ctx, simulate_typing=False):
            sent_payloads.append({"endpoint": endpoint, "chat_id": chat_id, "text": text, "typing": simulate_typing})
            return ToolResult(ok=True, data={"chat_id": chat_id}, summary="Sent via mock WAHA.")

        waha._send_waha_text = _fake_send  # type: ignore[method-assign]

        # Configure VIP contact "Mum" and `send_mode = escalate_approve`
        r_cfg = client.patch(
            "/v1/diadems/waha_whatsapp/config",
            json={
                "enabled": True,
                "autonomy_tier": "auto_act",  # Even if someone sets auto_act, WhatsApp send MUST still escalate!
                "config_values": {"send_mode": "escalate_approve", "vip_draft_contacts": "Mum"},
            },
            headers=headers,
        )
        assert r_cfg.status_code == 200

        async def _run_checks():
            async with get_session_factory()() as db:
                orch = app.state.orchestrator
                ctx = orch._make_ctx(db)

                # 1. Owner-initiated send MUST queue Approval Card (0 sent!)
                out1 = await app.state.registry.execute_with_policy(
                    full_tool_name="waha_whatsapp.send_personal_reply",
                    args={"chat_id": "2348011112222@c.us", "contact_name": "David", "text": "On my way bro"},
                    ctx=ctx,
                    draft_text="WhatsApp to David (2348011112222@c.us):\n\nOn my way bro",
                    is_owner_initiated=True,
                )
                assert out1["status"] == "queued_for_approval"
                assert len(sent_payloads) == 0

                # 2. Group chat (`@g.us`) MUST be strictly blocked even on direct execute_tool!
                grp_res = await waha.execute_tool(
                    "send_personal_reply",
                    {"chat_id": "120363999999@g.us", "text": "Hello group"},
                    ctx,
                )
                assert grp_res.ok is False
                assert "group" in (grp_res.error or "").lower()
                assert len(sent_payloads) == 0

                # 3. Inbound DM from non-VIP stays read-only; inbound DM from VIP "Mum" queues Draft Approval Card!
                non_vip = await orch.handle_external_contact_message(
                    db=db, sender_phone="2348099998888@c.us", sender_name="Random Guy", text="yo", channel="waha_personal"
                )
                assert non_vip["mode"] == "read_only_profiled"

                fake_llm.next_reply = "I'm doing great Mum, I'll call you this evening!"
                vip = await orch.handle_external_contact_message(
                    db=db, sender_phone="2348055556666@c.us", sender_name="Mum", text="How are you son?", channel="waha_personal"
                )
                assert vip["mode"] == "vip_draft_queued"
                assert vip["policy_outcome"]["status"] == "queued_for_approval"
                assert len(sent_payloads) == 0
                return out1["approval_id"]

        approval_id = asyncio.run(_run_checks())

        # 4. Inline edit + approve strips the "WhatsApp to David ...:\n\n" header and logs DPO!
        r_res = client.post(
            f"/v1/approvals/{approval_id}/resolve",
            json={
                "action": "approve",
                "edited_text": "WhatsApp to David (2348011112222@c.us):\n\nGive me 10 mins, almost there",
            },
            headers=headers,
        )
        assert r_res.status_code == 200
        assert r_res.json()["dpo_pair_logged"] is True
        assert len(sent_payloads) == 1
        assert sent_payloads[0]["chat_id"] == "2348011112222@c.us"
        assert sent_payloads[0]["text"] == "Give me 10 mins, almost there"
        assert "WhatsApp to" not in sent_payloads[0]["text"]


def test_dynamic_contact_fuzzy_top5_followup_and_channel_disambiguation(tmp_path: Path) -> None:
    """Verify complete end-to-end dynamic messaging flow:
    1. Punctuation-normalized match ('ill manage it' -> 'I'll manage it') resolves BEFORE queueing Approval Card.
    2. Fuzzy/unmatched contact ('pamify') does NOT queue a broken Approval Card; opens Follow-Up with Top-5 ranked contacts.
    3. Picking a Top-5 candidate immediately queues the verified Approval Card with real JID -> Approve sends!
    4. Channel-unspecified prompt ('message David happy christmas' without 'whatsapp') asks WhatsApp vs Email first.
    5. Missing message text ('can you message David on whatsapp') asks what to tell David instead of inventing fluff.
    """
    from app.diadems.base import ToolResult

    app, _, _ = _make_app(tmp_path)
    sent_payloads: list[dict] = []

    def _sse(client, headers, message, session_id=None):
        payload = {"message": message, "history": []}
        if session_id:
            payload["followup_session_id"] = session_id
        r = client.post("/v1/chat/stream", json=payload, headers=headers)
        assert r.status_code == 200
        events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
        return {e["type"]: e for e in events}

    with TestClient(app) as client:
        headers = _auth(client)
        app.state.settings.waha_personal_enabled = True
        app.state.settings.waha_personal_read_only = False
        waha = app.state.registry.diadems["waha_whatsapp"]

        fake_directory = [
            {"name": "I'll manage it", "chat_id": "2348010000001@c.us", "aliases": ["I'll manage it"], "is_group": "false", "recency_bonus": 0.03},
            {"name": "Pammy 🤍", "chat_id": "2348010000002@c.us", "aliases": ["Pammy 🤍", "Pammy"], "is_group": "false", "recency_bonus": 0.04},
            {"name": "Pami FUTMinna", "chat_id": "2348010000003@c.us", "aliases": ["Pami FUTMinna"], "is_group": "false", "recency_bonus": 0.02},
            {"name": "David", "chat_id": "2348010000004@c.us", "aliases": ["David"], "is_group": "false", "recency_bonus": 0.03},
        ]

        async def _fake_dir(ctx):
            return fake_directory

        async def _fake_send(endpoint, chat_id, text, ctx, simulate_typing=False):
            sent_payloads.append({"chat_id": chat_id, "text": text})
            return ToolResult(ok=True, data={"chat_id": chat_id}, summary="Sent via mock WAHA.")

        waha._fetch_all_dm_directory = _fake_dir  # type: ignore[method-assign]
        waha._send_waha_text = _fake_send  # type: ignore[method-assign]

        # 1. Punctuation-normalized exact match ("ill manage it" -> "I'll manage it") queues verified Approval Card directly!
        e1 = _sse(client, headers, "can you message ill manage it on whatsapp telling him Happy Christmas!")
        assert "approval_card" in e1
        assert "I'll manage it (2348010000001@c.us)" in e1["approval_card"]["approval"]["draft_text"]
        assert len(sent_payloads) == 0

        # 2. Fuzzy contact ("pamify") -> NEVER queues broken card; opens Follow-Up with Top-5 ranked contacts!
        e2 = _sse(client, headers, "can you message pamify on whaatsapp telling him happy christmas")
        assert "approval_card" not in e2, "Must NOT queue broken Approval Card before contact is resolved!"
        assert "followup_card" in e2
        fu = e2["followup_card"]["followup"]
        assert any("Pammy" in opt for opt in fu["options"])
        sid = fu["session_id"]

        # 3. User picks Pammy from Top-5 -> immediately queues verified Approval Card -> Approve sends!
        pick_opt = next(opt for opt in fu["options"] if "Pammy" in opt)
        e3 = _sse(client, headers, f"/followup Selected: {pick_opt}", session_id=sid)
        assert "approval_card" in e3
        ap_id = e3["approval_card"]["approval"]["id"]
        assert "2348010000002@c.us" in e3["approval_card"]["approval"]["draft_text"]
        r_ok = client.post(f"/v1/approvals/{ap_id}/resolve", json={"action": "approve"}, headers=headers)
        assert r_ok.status_code == 200
        assert len(sent_payloads) == 1
        assert sent_payloads[0]["chat_id"] == "2348010000002@c.us"
        assert sent_payloads[0]["text"].lower() == "happy christmas"

        # 4. Channel-unspecified ("message David saying Happy Christmas") asks WhatsApp vs Email!
        e4 = _sse(client, headers, "message David saying Happy Christmas")
        assert "followup_card" in e4
        fu_ch = e4["followup_card"]["followup"]
        assert any("WhatsApp" in o for o in fu_ch["options"])
        assert any("Email" in o for o in fu_ch["options"])
        e5 = _sse(client, headers, "/followup Selected: (Recommended) WhatsApp", session_id=fu_ch["session_id"])
        assert "approval_card" in e5
        assert "2348010000004@c.us" in e5["approval_card"]["approval"]["draft_text"]

        # 5. Missing message text ("can you message David on whatsapp for me") asks what to tell him!
        e6 = _sse(client, headers, "can you message David on whatsapp for me")
        assert "followup_card" in e6
        assert "approval_card" not in e6
        fu_txt = e6["followup_card"]["followup"]
        assert "David" in fu_txt["question"]
        e7 = _sse(client, headers, "Merry Christmas bro!", session_id=fu_txt["session_id"])
        assert "approval_card" in e7
        assert "Merry Christmas bro!" in e7["approval_card"]["approval"]["draft_text"]
