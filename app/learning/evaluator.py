"""100% Automated Reflexion + Procedural Lesson Memory + Online Auto-DPO Engine.

Runs asynchronously after every Tiara turn (0ms added to live response latency):
1. Deterministic Fast Auditor: catches hallucinated actions (claiming 'I set/sent/saved' with 0 tools),
   raw JSON/scratchpad leaks, leaked internal tags, raw `@lid` JIDs, and 3rd-person persona bleed.
2. Implicit User-Correction Detector: when Tobi pushes back on Turn N+1 ('what are you even saying',
   'no, I meant...', 'that's wrong', 'you didn't...'), automatically attributes the mistake to Turn N.
3. Independent LLM Critic: evaluates the mistake independently (`think=False`) to distill a crisp
   1-sentence procedural `lesson_rule` and `better_reply`.
4. Semantic Lesson Store (`AgentLesson`): deduplicates/reinforces via `fastembed` (`cosine >= 0.85`),
   auto-harvests `DPOFeedbackPair` rows for future fine-tuning, and retrieves top-3 relevant lessons
   (`< 2ms`) into `[LEARNED_LESSONS]` on future turns so Tiara actively learns from mistakes immediately!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AgentLesson, DPOFeedbackPair
from app.llm.client import DualModelClient

_IMPLICIT_CORRECTION_RE = re.compile(
    r"(?i)(?:^|\b)(?:"
    r"what\s+are\s+you\s+(?:even\s+)?saying|that'?s\s+(?:wrong|not\s+what\s+i|incorrect)|"
    r"no[,\s]+i\s+(?:meant|asked|wanted|said)|you\s+didn'?t\s+(?:actually|even|create|send|save|update|move|check)|"
    r"you(?:'re|\s+are)\s+(?:lying|hallucinating|making\s+(?:stuff|things)\s+up)|"
    r"why\s+did\s+you\s+(?:do|say|create|delete|send)|i\s+already\s+told\s+you|"
    r"that\s+wasn'?t\s+what|wrong\s+(?:contact|person|task|note|answer)"
    r")\b"
)

_HALLUCINATED_CLAIM_RE = re.compile(
    r"(?i)\b(?:i(?:'ve|\s+have)?\s+(?:set|created|added|saved|sent|scheduled|moved|updated|deleted|marked|queued|set\s+up)|"
    r"i\s+(?:sent|created|saved|added|scheduled|moved|updated|deleted|marked|set\s+up))\b"
)

_FORMAT_LEAK_RE = re.compile(
    r'(?:^\s*\{"action"\s*:|Step\s+\d+\s+`[a-z_]+\.[a-z_]+`.*?->\s*\[OBSERVATION\]|'
    r'\[/?(?:CORE_DOSSIER|RETRIEVED_DETAILS|ACTIVE_SCREEN_CONTEXT|SLEEP_INSIGHTS)\]|'
    r'\b\d{10,}@lid\b)'
)

_THIRD_PERSON_BLEED_RE = re.compile(
    r"(?i)\b(?:the\s+user\s+(?:is|has|mentioned|wants)|tobi\s+has\s+several|help\s+tobi\s+with\s+their|assist\s+them\s+today)\b"
)


def _cosine(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0


def detect_implicit_correction(user_msg: str, history: list[dict[str, str]] | None) -> dict[str, str] | None:
    """Detect when Tobi's new message is correcting or expressing frustration at Tiara's previous turn.
    Returns `{prior_user, prior_reply, correction}` or None."""
    if not user_msg or not history or len(history) < 2:
        return None
    if not _IMPLICIT_CORRECTION_RE.search(user_msg.strip()):
        return None
    prior_reply = ""
    prior_user = ""
    for m in reversed(history):
        if not prior_reply and m.get("role") == "assistant":
            prior_reply = str(m.get("content") or "").strip()
        elif prior_reply and not prior_user and m.get("role") == "user":
            prior_user = str(m.get("content") or "").strip()
            break
    if not prior_user or not prior_reply:
        return None
    return {"prior_user": prior_user, "prior_reply": prior_reply, "correction": user_msg.strip()}


def audit_turn_deterministically(
    user_msg: str,
    reply: str,
    tools_called: list[str],
) -> dict[str, str] | None:
    """0ms high-precision deterministic mistake detector."""
    r = (reply or "").strip()
    if not r:
        return {
            "failure_type": "empty_reply",
            "reason": "Returned an empty reply.",
            "default_rule": "Always return a concise, grounded natural-language reply after completing a turn.",
        }
    if not tools_called and _HALLUCINATED_CLAIM_RE.search(r):
        return {
            "failure_type": "hallucinated_action",
            "reason": f"Claimed an action was executed ('{r[:100]}') while ZERO tools were called.",
            "default_rule": f"For requests like '{user_msg[:70]}', NEVER claim you created, set, sent, saved, or moved anything without actually calling the tool first.",
        }
    if _FORMAT_LEAK_RE.search(r):
        return {
            "failure_type": "format_leak",
            "reason": "Leaked raw JSON, internal scratchpad, bracketed prompt tags, or raw @lid JIDs to the user.",
            "default_rule": "Never output raw JSON, internal scratchpad lines, bracketed tags, or raw @lid IDs — always synthesize clean natural English with real contact names.",
        }
    if _THIRD_PERSON_BLEED_RE.search(r):
        return {
            "failure_type": "persona_bleed",
            "reason": "Referred to Tobi in third person ('The user', 'Tobi has', 'help Tobi with their').",
            "default_rule": "Always address Tobi directly in second person ('you' / 'your') — never refer to him as 'the user' or in third person.",
        }
    return None


class SelfLearningEvaluator:
    """Independent post-turn critic, procedural lesson store, and automatic DPO pair harvester."""

    def __init__(self, llm: DualModelClient, embedder: Any, owner_name: str = "Tobi") -> None:
        self.llm = llm
        self.embedder = embedder
        self.owner_name = owner_name

    def _embed_sync(self, text: str) -> list[float] | None:
        try:
            vec = self.embedder.embed(text)
            return list(vec) if vec else None
        except Exception:
            return None

    async def upsert_lesson(
        self,
        db: AsyncSession,
        *,
        trigger_pattern: str,
        failure_type: str,
        lesson_rule: str,
        example_user_msg: str,
        bad_reply: str,
        better_reply: str = "",
    ) -> AgentLesson:
        """Persist a new procedural lesson, or reinforce an existing semantically identical one (`cosine >= 0.85`).
        Also automatically harvests a `DPOFeedbackPair` when `bad_reply` and `better_reply` are both present!"""
        rule_clean = " ".join(lesson_rule.split()).strip()[:360]
        trig_clean = " ".join(trigger_pattern.split()).strip()[:220] or example_user_msg[:120]
        emb = self._embed_sync(f"{trig_clean} | {rule_clean}")

        existing_rows = (
            await db.execute(select(AgentLesson).where(AgentLesson.active.is_(True)).order_by(AgentLesson.updated_at.desc()).limit(100))
        ).scalars().all()

        matched: AgentLesson | None = None
        if emb:
            for row in existing_rows:
                if row.embedding and _cosine(emb, row.embedding) >= 0.85:
                    matched = row
                    break
        if matched is None:
            norm_new = re.sub(r"\W+", " ", rule_clean.lower()).strip()
            for row in existing_rows:
                if re.sub(r"\W+", " ", row.lesson_rule.lower()).strip() == norm_new:
                    matched = row
                    break

        if matched is not None:
            matched.times_reinforced = int(matched.times_reinforced or 1) + 1
            matched.updated_at = datetime.now(timezone.utc)
            if better_reply and not matched.better_reply:
                matched.better_reply = better_reply[:1200]
            lesson = matched
        else:
            lesson = AgentLesson(
                trigger_pattern=trig_clean,
                failure_type=failure_type[:48],
                lesson_rule=rule_clean,
                example_user_msg=example_user_msg[:600],
                bad_reply=bad_reply[:1200],
                better_reply=better_reply[:1200],
                embedding=emb,
                times_applied=0,
                times_reinforced=1,
                active=True,
            )
            db.add(lesson)

        # Auto-harvest a DPO preference pair for future v7/v8 fine-tuning!
        if bad_reply and better_reply and bad_reply.strip() != better_reply.strip():
            db.add(
                DPOFeedbackPair(
                    approval_id=None,
                    prompt_messages=[{"role": "user", "content": example_user_msg[:800]}],
                    rejected_draft=bad_reply[:1200],
                    chosen_edited_reply=better_reply[:1200],
                    adapter_target="tiara-agent",
                )
            )

        await db.commit()
        await db.refresh(lesson)
        return lesson

    async def evaluate_and_learn(
        self,
        db: AsyncSession,
        *,
        user_msg: str,
        reply: str,
        tools_called: list[str] | None = None,
        user_correction: str | None = None,
        run_llm_critic: bool = True,
    ) -> AgentLesson | None:
        """Independently evaluate a completed turn (or user-corrected prior turn).
        If a mistake is found, extracts a crisp procedural lesson + ideal `better_reply` and stores both."""
        tools_list = list(tools_called or [])
        det_issue = audit_turn_deterministically(user_msg, reply, tools_list)

        if det_issue is None and not user_correction:
            # Skip LLM critic on tiny trivial acknowledgments to avoid unnecessary CPU burn
            if len(user_msg.split()) < 4 or len(reply.split()) < 6 or not run_llm_critic:
                return None

        failure_type = det_issue["failure_type"] if det_issue else ("user_correction" if user_correction else "quality_gap")
        lesson_rule = det_issue["default_rule"] if det_issue else ""
        trigger_pattern = user_msg[:140]
        better_reply = ""

        if run_llm_critic:
            critic_sys = (
                f"You are an independent QA Critic auditing Tiara (an AI Chief of Staff for {self.owner_name}).\n"
                "Evaluate the turn below strictly for REAL mistakes: hallucinated actions (claiming done without calling tools), "
                "wrong tool choice, ignoring multi-turn context, persona/3rd-person bleed, generic fluff, or failing a user correction.\n"
                "Output ONLY valid JSON:\n"
                '{"verdict": "pass"|"mistake", '
                '"failure_type": "hallucinated_action"|"wrong_tool"|"missed_context"|"persona_bleed"|"format_leak"|"user_correction", '
                '"trigger_pattern": "<short 4-10 word description of the situation>", '
                '"lesson_rule": "<1 crisp imperative rule Tiara MUST follow next time>", '
                '"better_reply": "<concise ideal reply or action Tiara should have produced>"}'
            )
            critic_user = (
                f"User message: {user_msg[:600]}\n"
                f"Tools actually called: {tools_list or 'NONE'}\n"
                f"Tiara reply: {reply[:800]}\n"
                + (f"Deterministic audit flag: {det_issue['reason']}\n" if det_issue else "")
                + (f"User's immediate pushback/correction on next turn: {user_correction[:400]}\n" if user_correction else "")
            )
            try:
                raw = await self.llm.chat(
                    messages=[{"role": "system", "content": critic_sys}, {"role": "user", "content": critic_user}],
                    role="agent",
                    temperature=0.1,
                    max_tokens=280,
                    json_mode=True,
                    think=False,
                    allow_teacher=False,
                )
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    verdict = str(parsed.get("verdict") or "").strip().lower()
                    # Only skip if BOTH deterministic auditor AND user_correction were clean AND critic says pass
                    if verdict == "pass" and det_issue is None and not user_correction:
                        return None
                    if parsed.get("lesson_rule"):
                        lesson_rule = str(parsed["lesson_rule"]).strip()
                    if parsed.get("trigger_pattern"):
                        trigger_pattern = str(parsed["trigger_pattern"]).strip()
                    if parsed.get("failure_type"):
                        failure_type = str(parsed["failure_type"]).strip()
                    if parsed.get("better_reply"):
                        better_reply = str(parsed["better_reply"]).strip()
            except Exception:
                # If LLM critic is offline or fails, still persist deterministic / user-correction mistakes!
                if det_issue is None and not user_correction:
                    return None

        if not lesson_rule:
            if user_correction:
                lesson_rule = f"When asked '{user_msg[:70]}', avoid repeating the mistake Tobi flagged ('{user_correction[:80]}')."
            else:
                return None

        return await self.upsert_lesson(
            db,
            trigger_pattern=trigger_pattern,
            failure_type=failure_type,
            lesson_rule=lesson_rule,
            example_user_msg=user_msg,
            bad_reply=reply,
            better_reply=better_reply,
        )

    async def retrieve_lessons_block(
        self,
        db: AsyncSession,
        query: str,
        *,
        top_k: int = 3,
        min_sim: float = 0.48,
    ) -> str:
        """Retrieve the top-K semantically relevant procedural lessons (`< 2ms`) for live prompt injection."""
        if not query or len(query.strip()) < 2:
            return ""
        rows = (
            await db.execute(select(AgentLesson).where(AgentLesson.active.is_(True)).order_by(AgentLesson.times_reinforced.desc()).limit(80))
        ).scalars().all()
        if not rows:
            return ""

        q_emb = self._embed_sync(query)
        q_tokens = set(re.findall(r"[a-z]{3,}", query.lower()))
        scored: list[tuple[float, AgentLesson]] = []
        for r in rows:
            sim = _cosine(q_emb, r.embedding) if (q_emb and r.embedding) else 0.0
            doc_low = f"{r.trigger_pattern} {r.lesson_rule}".lower()
            kw = min(0.25, 0.10 * sum(1 for t in q_tokens if t in doc_low))
            reinforce_boost = min(0.08, 0.02 * max(0, int(r.times_reinforced or 1) - 1))
            total = sim + kw + reinforce_boost
            if total >= min_sim:
                scored.append((total, r))

        if not scored:
            return ""
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [r for _, r in scored[:top_k]]
        for r in chosen:
            r.times_applied = int(r.times_applied or 0) + 1
        try:
            await db.commit()
        except Exception:
            pass

        lines = [f"- [{r.failure_type}] {r.lesson_rule}" for r in chosen]
        return "[LEARNED_LESSONS — APPLY THESE PAST MISTAKE FIXES]\n" + "\n".join(lines) + "\n[/LEARNED_LESSONS]"
