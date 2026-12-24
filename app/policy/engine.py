"""3-Tier Autonomy Policy Engine & Closed-Loop Edit-to-DPO Flywheel."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Awaitable, Callable

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ApprovalItem, Contact, DPOFeedbackPair


class AutonomyTier(str, Enum):
    AUTO_ACT = "auto_act"
    DRAFT_APPROVE = "draft_approve"
    ESCALATE = "escalate"


_HARD_ESCALATE_RE = re.compile(
    r"(?i)\b(transfer|send\s+\d+k|opay|palmpay|kuda|bank\s+account|account\s+number|"
    r"payment|wire\s+money|invoice|contract|legal|lawyer|sue|hospital|emergency|"
    r"accident|died|police|otp|password|pin\s+code|bvn|nin)\b"
)


@dataclass(frozen=True)
class PolicyDecision:
    tier: AutonomyTier
    reason: str
    confidence: float


class AutonomyPolicyEngine:
    """Central safety gate governing ALL native Python Diadems and external MCP tools."""

    def __init__(self, confidence_auto_threshold: float = 0.80) -> None:
        self.confidence_auto_threshold = confidence_auto_threshold

    def evaluate(
        self,
        tool_default_tier: str = "draft_approve",
        content_text: str = "",
        confidence: float = 0.90,
        contact: Contact | None = None,
        is_owner_initiated: bool = True,
        tool_name: str = "",
    ) -> PolicyDecision:
        # 0. Hard Escalation-First Lock: Personal WhatsApp sends can NEVER auto-act without owner Approval Card tap!
        if tool_name in ("send_personal_reply", "waha_whatsapp.send_personal_reply"):
            if content_text and _HARD_ESCALATE_RE.search(content_text):
                return PolicyDecision(
                    tier=AutonomyTier.ESCALATE,
                    reason="Mandatory Tier 3 WhatsApp escalation: sensitive/financial keyword detected.",
                    confidence=0.99,
                )
            return PolicyDecision(
                tier=AutonomyTier.DRAFT_APPROVE,
                reason="WhatsApp send privileges are hard-locked to Escalate & Approve (never auto-send).",
                confidence=confidence,
            )

        # 1. Hard escalation keywords ALWAYS trigger Tier 3 on non-owner external triggers
        if not is_owner_initiated and content_text and _HARD_ESCALATE_RE.search(content_text):
            return PolicyDecision(
                tier=AutonomyTier.ESCALATE,
                reason="Mandatory Tier 3 escalation: financial, legal, security, or emergency keyword detected.",
                confidence=0.99,
            )

        # 2. Contact-level guardrails for external inbound messages (e.g. personal WhatsApp)
        if not is_owner_initiated:
            if contact is None or not contact.allowlisted:
                return PolicyDecision(
                    tier=AutonomyTier.ESCALATE,
                    reason="Contact is not allowlisted for autonomous replies.",
                    confidence=confidence,
                )
            if contact.autonomy_override == "escalate":
                return PolicyDecision(
                    tier=AutonomyTier.ESCALATE,
                    reason="Contact autonomy override is set to escalate.",
                    confidence=confidence,
                )
            if contact.autonomy_override == "draft_approve":
                return PolicyDecision(
                    tier=AutonomyTier.DRAFT_APPROVE,
                    reason="Contact autonomy override requires draft approval.",
                    confidence=confidence,
                )

        # 3. Tool manifest default tier
        try:
            base_tier = AutonomyTier(tool_default_tier)
        except ValueError:
            base_tier = AutonomyTier.DRAFT_APPROVE

        if base_tier == AutonomyTier.ESCALATE:
            return PolicyDecision(
                tier=AutonomyTier.ESCALATE,
                reason="Tool policy requires immediate escalation.",
                confidence=confidence,
            )

        # 4. Confidence gate: downgrade AUTO_ACT -> DRAFT_APPROVE when confidence is low
        if base_tier == AutonomyTier.AUTO_ACT and confidence < self.confidence_auto_threshold:
            return PolicyDecision(
                tier=AutonomyTier.DRAFT_APPROVE,
                reason=f"Confidence {confidence:.2f} below auto-act threshold ({self.confidence_auto_threshold:.2f}).",
                confidence=confidence,
            )

        return PolicyDecision(
            tier=base_tier,
            reason=f"Approved under tool policy ({base_tier.value}).",
            confidence=confidence,
        )

    async def queue_approval(
        self,
        db: AsyncSession,
        diadem_name: str,
        tool_name: str,
        tool_args: dict,
        draft_text: str,
        context_messages: list[dict],
        decision: PolicyDecision,
    ) -> ApprovalItem:
        short_code = secrets.token_hex(3).upper()
        item = ApprovalItem(
            short_code=short_code,
            diadem_name=diadem_name,
            tool_name=tool_name,
            tool_args=tool_args,
            draft_text=draft_text,
            context_messages=context_messages,
            risk_tier=decision.tier.value,
            reason=decision.reason,
            confidence=decision.confidence,
            status="pending",
        )
        db.add(item)
        await db.commit()
        await db.refresh(item)
        return item

    async def resolve_approval(
        self,
        db: AsyncSession,
        id_or_code: str,
        action: str,  # approve | reject
        edited_text: str | None = None,
        execute_callback: Callable[[ApprovalItem], Awaitable[dict]] | None = None,
        adapter_target: str = "tobi-voice",
    ) -> tuple[ApprovalItem, dict | None, DPOFeedbackPair | None]:
        """Approve (optionally with inline edit -> logs DPO pair!) or reject a pending item."""
        res = await db.execute(
            select(ApprovalItem).where(
                or_(ApprovalItem.id == id_or_code, ApprovalItem.short_code == id_or_code.upper())
            )
        )
        item = res.scalar_one_or_none()
        if item is None:
            raise LookupError(f"Approval item {id_or_code!r} not found.")
        if item.status != "pending":
            raise ValueError(f"Approval item {item.short_code} already resolved ({item.status}).")

        now = datetime.now(timezone.utc)
        dpo_pair: DPOFeedbackPair | None = None
        exec_result: dict | None = None

        if action == "reject":
            item.status = "rejected"
            item.resolved_at = now
            await db.commit()
            await db.refresh(item)
            return item, None, None

        original_draft = item.draft_text or ""
        final_text = edited_text.strip() if (edited_text and edited_text.strip()) else original_draft

        if edited_text and edited_text.strip() and final_text != original_draft and original_draft:
            item.status = "edited_approved"
            item.draft_text = final_text
            # Update text field in tool_args if present (and parse To:/Subject: headers for emails)
            updated_args = dict(item.tool_args or {})
            if item.tool_name in ("send_email", "reply_to_email") and (
                final_text.startswith("To:") or final_text.startswith("Subject:")
            ):
                header_part, _, body_part = final_text.partition("\n\n")
                for hline in header_part.splitlines():
                    if hline.lower().startswith("to:"):
                        updated_args["to"] = hline.split(":", 1)[1].strip()
                    elif hline.lower().startswith("subject:"):
                        updated_args["subject"] = hline.split(":", 1)[1].strip()
                if body_part.strip():
                    updated_args["body"] = body_part.strip()
            elif item.tool_name == "send_personal_reply":
                # Strip the display header ("WhatsApp to <Name> (<JID>):\n\n") so only clean message text is sent!
                clean_wa_body = final_text
                if re.match(r"(?i)^whatsapp\s+(?:reply\s+)?to\s+.+?:\s*\n\n", final_text):
                    clean_wa_body = final_text.split("\n\n", 1)[1].strip()
                elif re.match(r"(?i)^whatsapp\s+(?:reply\s+)?to\s+.+?:\s*\n", final_text):
                    clean_wa_body = final_text.split("\n", 1)[1].strip()
                updated_args["text"] = clean_wa_body
                final_text = clean_wa_body
            else:
                for text_key in ("text", "body", "message", "reply_text"):
                    if text_key in updated_args:
                        updated_args[text_key] = final_text
            item.tool_args = updated_args

            # Closed-Loop Edit-to-DPO Flywheel: capture (context, rejected_draft, chosen_edit)
            dpo_pair = DPOFeedbackPair(
                approval_id=item.id,
                prompt_messages=item.context_messages or [],
                rejected_draft=original_draft,
                chosen_edited_reply=final_text,
                adapter_target=adapter_target,
            )
            db.add(dpo_pair)
        else:
            item.status = "approved"

        item.resolved_at = now
        if execute_callback is not None:
            exec_result = await execute_callback(item)

        await db.commit()
        await db.refresh(item)
        if dpo_pair is not None:
            await db.refresh(dpo_pair)
        return item, exec_result, dpo_pair
