"""E2E tests for Tiara's 100% Automated Self-Learning & Independent Post-Turn Evaluator:
1. Deterministic hallucinated-action & format-leak audit -> auto-creates `AgentLesson` & reinforces duplicates.
2. Implicit user-correction detector ('no, I meant...') -> independent LLM Critic distills rule + harvests `DPOFeedbackPair`.
3. Active `[LEARNED_LESSONS]` injection on the very next turn (`times_applied` incremented).
4. `/v1/learning/lessons`, `/v1/learning/stats`, and `DELETE /v1/learning/lessons/{id}` REST endpoints.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient

from app.db.session import get_session_factory
from app.learning.evaluator import audit_turn_deterministically, detect_implicit_correction

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_backend_e2e import _auth_headers, _make_test_app


def test_deterministic_auditor_and_implicit_correction_detector() -> None:
    # 1. Hallucinated action caught at 0ms
    issue = audit_turn_deterministically(
        "remind me tomorrow at 4pm to study",
        "I've set a reminder for you tomorrow at 4pm.",
        tools_called=[],
    )
    assert issue is not None and issue["failure_type"] == "hallucinated_action"

    # 2. Clean turn when tool actually ran
    clean = audit_turn_deterministically(
        "remind me tomorrow at 4pm to study",
        "I've set a reminder for you tomorrow at 4pm.",
        tools_called=["tasks_calendar.create_task"],
    )
    assert clean is None

    # 3. Format leak caught at 0ms
    leak = audit_turn_deterministically("check email", "Step 1 `email.list_unread`({}) -> [OBSERVATION] ...", tools_called=["email.list_unread"])
    assert leak is not None and leak["failure_type"] == "format_leak"

    # 4. Implicit user correction detected from history
    corr = detect_implicit_correction(
        "what are you even saying? I asked for WhatsApp, not an email",
        [
            {"role": "user", "content": "pamify"},
            {"role": "assistant", "content": "Subject: Skill Learning Plan for Christmas..."},
        ],
    )
    assert corr is not None
    assert corr["prior_user"] == "pamify"
    assert "Skill Learning Plan" in corr["prior_reply"]


def test_self_learning_loop_critic_reinforcement_dpo_and_live_injection(tmp_path: Path) -> None:
    app, _, fake_llm = _make_test_app(tmp_path)

    async def fake_critic(messages, **kwargs):
        sys_txt = messages[0]["content"]
        if "QA Critic" in sys_txt:
            return json.dumps(
                {
                    "verdict": "mistake",
                    "failure_type": "missed_context",
                    "trigger_pattern": "short contact name reply after messaging request",
                    "lesson_rule": "When Tobi replies with a short contact name like 'pamify' after asking to send a message, ALWAYS call waha_whatsapp.search_contacts instead of drafting an unrelated email.",
                    "better_reply": "Let me search your WhatsApp contacts for 'pamify' right now.",
                }
            )
        # Verify `[LEARNED_LESSONS]` was actively injected into the next turn's system prompt!
        if "[LEARNED_LESSONS" in sys_txt:
            return "Applied learned lesson — searching WhatsApp contacts for pamify!"
        return "Normal reply."

    fake_llm.chat = fake_critic

    with TestClient(app) as client:
        headers = _auth_headers(client)
        orch = app.state.orchestrator

        async def _run_eval():
            async with get_session_factory()() as db:
                # 1. Evaluate a user-corrected mistake -> creates lesson + harvests DPO pair
                l1 = await orch.evaluator.evaluate_and_learn(
                    db,
                    user_msg="pamify",
                    reply="Subject: Skill Learning Plan for Christmas...",
                    tools_called=[],
                    user_correction="what are you even saying? I wanted to message pamify on whatsapp",
                    run_llm_critic=True,
                )
                assert l1 is not None
                assert l1.times_reinforced == 1

                # 2. Same mistake again -> reinforces existing lesson (times_reinforced == 2) instead of duplicating!
                l2 = await orch.evaluator.evaluate_and_learn(
                    db,
                    user_msg="pamify",
                    reply="Subject: Another random email...",
                    tools_called=[],
                    user_correction="wrong again, search whatsapp contacts",
                    run_llm_critic=True,
                )
                assert l2 is not None and l2.id == l1.id and l2.times_reinforced == 2

                # 3. Verify semantic retrieval injects `[LEARNED_LESSONS]` on a future similar query
                block = await orch.evaluator.retrieve_lessons_block(db, query="message pamify on whatsapp", top_k=3)
                assert "[LEARNED_LESSONS" in block
                assert "waha_whatsapp.search_contacts" in block
                return l1.id

        lesson_id = asyncio.run(_run_eval())

        # 4. Verify REST endpoints `/v1/learning/lessons`, `/v1/learning/stats`, and DELETE
        lessons = client.get("/v1/learning/lessons", headers=headers).json()
        assert len(lessons) == 1
        assert lessons[0]["times_reinforced"] == 2
        assert lessons[0]["times_applied"] >= 1

        stats = client.get("/v1/learning/stats", headers=headers).json()
        assert stats["active_lessons"] == 1
        assert stats["total_dpo_pairs"] >= 2

        del_r = client.delete(f"/v1/learning/lessons/{lesson_id}", headers=headers)
        assert del_r.status_code == 200 and del_r.json()["deleted"] is True
        assert client.get("/v1/learning/lessons", headers=headers).json() == []
