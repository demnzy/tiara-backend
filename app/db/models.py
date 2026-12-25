"""Async SQLAlchemy 2.0 ORM models with pgvector (Postgres) + JSON fallback (SQLite tests)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    TypeDecorator,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

try:
    from pgvector.sqlalchemy import Vector as PGVector
except ImportError:  # pragma: no cover
    PGVector = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EmbeddingVector(TypeDecorator):
    """Stores native pgvector Vector(dim) on PostgreSQL and JSON float list on SQLite."""

    impl = Text
    cache_ok = True

    def __init__(self, dim: int = 384) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql" and PGVector is not None:
            return dialect.type_descriptor(PGVector(self.dim))
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value: list[float] | None, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql" and PGVector is not None:
            return value
        return json.dumps([float(x) for x in value])

    def process_result_value(self, value: Any, dialect) -> list[float] | None:
        if value is None:
            return None
        if isinstance(value, str):
            return json.loads(value)
        return [float(x) for x in value]


class Base(DeclarativeBase):
    pass


class Contact(Base):
    __tablename__ = "contacts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(180), index=True)
    phone_e164: Mapped[str | None] = mapped_column(String(40), unique=True, nullable=True, index=True)
    email: Mapped[str | None] = mapped_column(String(200), nullable=True, index=True)
    relationship_tier: Mapped[str] = mapped_column(String(32), default="casual")
    autonomy_override: Mapped[str | None] = mapped_column(String(32), nullable=True)  # auto_act | draft_approve | escalate | ignore
    allowlisted: Mapped[bool] = mapped_column(Boolean, default=False)
    style_notes: Mapped[dict] = mapped_column(JSON, default=dict)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Fact(Base):
    __tablename__ = "facts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    topic_key: Mapped[str] = mapped_column(String(120), unique=True, index=True)
    category: Mapped[str] = mapped_column(String(64), default="general", index=True)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector(384), nullable=True)
    previous_versions: Mapped[list] = mapped_column(JSON, default=list)
    source: Mapped[str] = mapped_column(String(64), default="owner_message")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class Note(Base):
    __tablename__ = "notes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    title: Mapped[str] = mapped_column(String(240))
    markdown_body: Mapped[str] = mapped_column(Text)
    tags: Mapped[list] = mapped_column(JSON, default=list)
    source_type: Mapped[str] = mapped_column(String(48), default="text")  # text | voice | whatsapp | url | sourcing
    source_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector(384), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Episode(Base):
    __tablename__ = "episodes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    contact_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("contacts.id"), nullable=True, index=True)
    summary: Mapped[str] = mapped_column(Text)
    source_channel: Mapped[str] = mapped_column(String(48), default="whatsapp")
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector(384), nullable=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    title: Mapped[str] = mapped_column(String(280))
    notes: Mapped[str] = mapped_column(Text, default="")
    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    priority: Mapped[str] = mapped_column(String(16), default="medium")  # low | medium | high
    recurrence_rrule: Mapped[str | None] = mapped_column(String(200), nullable=True)
    reminder_offsets_min: Mapped[list] = mapped_column(JSON, default=lambda: [60])
    reminded_offsets: Mapped[list] = mapped_column(JSON, default=list)
    subtasks: Mapped[list] = mapped_column(JSON, default=list)
    gcal_event_id: Mapped[str | None] = mapped_column(String(160), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)  # pending | done | cancelled
    source_channel: Mapped[str] = mapped_column(String(48), default="api")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ApprovalItem(Base):
    __tablename__ = "approval_queue"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    short_code: Mapped[str] = mapped_column(String(12), unique=True, index=True)
    diadem_name: Mapped[str] = mapped_column(String(80), index=True)
    tool_name: Mapped[str] = mapped_column(String(120))
    tool_args: Mapped[dict] = mapped_column(JSON, default=dict)
    draft_text: Mapped[str] = mapped_column(Text, default="")
    context_messages: Mapped[list] = mapped_column(JSON, default=list)
    risk_tier: Mapped[str] = mapped_column(String(24), default="draft_approve")  # draft_approve | escalate
    reason: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.75)
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)  # pending | approved | edited_approved | rejected
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DPOFeedbackPair(Base):
    """Closed-loop Edit-to-DPO preference pair logged whenever Tobi edits a draft."""

    __tablename__ = "dpo_feedback_pairs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    approval_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("approval_queue.id"), nullable=True)
    prompt_messages: Mapped[list] = mapped_column(JSON, default=list)
    rejected_draft: Mapped[str] = mapped_column(Text)
    chosen_edited_reply: Mapped[str] = mapped_column(Text)
    adapter_target: Mapped[str] = mapped_column(String(32), default="tobi-voice")  # tobi-voice | tiara-agent
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class DiademConfig(Base):
    __tablename__ = "diadem_configs"

    name: Mapped[str] = mapped_column(String(80), primary_key=True)
    diadem_type: Mapped[str] = mapped_column(String(24), default="python")  # python | mcp
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    settings_json: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class SignalWatch(Base):
    """Persistent 24/7 Signal Sniper watch targets (URLs or live web search queries)."""

    __tablename__ = "signal_watches"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(180))
    target: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(String(16), default="url")  # url | search
    watch_for: Mapped[str] = mapped_column(Text, default="")
    last_hash: Mapped[str] = mapped_column(String(64), default="")
    last_snapshot: Mapped[str] = mapped_column(Text, default="")
    last_checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AgentPlan(Base):
    """Persistent executable multi-step plan built by Tiara's `/plan` mode."""

    __tablename__ = "agent_plans"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    short_code: Mapped[str] = mapped_column(String(12), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(240))
    goal: Mapped[str] = mapped_column(Text)
    steps_json: Mapped[list] = mapped_column(JSON, default=list)
    results_json: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(24), default="draft", index=True)  # draft | running | completed | cancelled
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class MessageLog(Base):
    __tablename__ = "messages_log"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    contact_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("contacts.id"), nullable=True, index=True)
    channel: Mapped[str] = mapped_column(String(48), index=True)
    direction: Mapped[str] = mapped_column(String(16))  # inbound | outbound
    sender: Mapped[str] = mapped_column(String(120))
    content: Mapped[str] = mapped_column(Text)
    consolidated: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class KnowledgeNode(Base):
    """HippoRAG 2 entity node indexed from Facts, Notes, Tasks, and OpenIE Sleep-Time extraction."""

    __tablename__ = "knowledge_nodes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    entity_key: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(180))
    entity_type: Mapped[str] = mapped_column(String(48), default="entity")
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector(384), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class KnowledgeEdge(Base):
    """HippoRAG 2 associative edge linking entities back to their originating `source_ref`."""

    __tablename__ = "knowledge_edges"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    src_key: Mapped[str] = mapped_column(String(160), index=True)
    relation: Mapped[str] = mapped_column(String(120), default="associated_with")
    dst_key: Mapped[str] = mapped_column(String(160), index=True)
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    source_ref: Mapped[str] = mapped_column(String(160), index=True)  # fact:<key> | note:<id> | task:<id>
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class SleepInsight(Base):
    """Sleep-Time Compute pre-reasoned executive state block ready for 0ms query-time injection."""

    __tablename__ = "sleep_insights"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    insight_type: Mapped[str] = mapped_column(String(48), default="executive_state", index=True)
    content: Mapped[str] = mapped_column(Text)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class FollowUpSession(Base):
    """Explicit persisted state machine for Tiara's adaptive clarification / proactive `ask_user` interviews."""

    __tablename__ = "followup_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    goal: Mapped[str] = mapped_column(Text)
    qa_pairs_json: Mapped[list] = mapped_column(JSON, default=list)
    asked_questions_json: Mapped[list] = mapped_column(JSON, default=list)
    deliverable_kind: Mapped[str] = mapped_column(String(24), default="auto")  # auto | plan | direct
    status: Mapped[str] = mapped_column(String(24), default="awaiting_answer", index=True)  # awaiting_answer | completed | cancelled | parked
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class AgentLesson(Base):
    """Reflexion / Procedural Lesson Memory: mistakes automatically caught by the independent
    post-turn evaluator and semantically injected into future turns to prevent repeat errors."""

    __tablename__ = "agent_lessons"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    trigger_pattern: Mapped[str] = mapped_column(String(240))
    failure_type: Mapped[str] = mapped_column(String(48), index=True)  # hallucinated_action | wrong_tool | missed_context | persona_bleed | format_leak | user_correction
    lesson_rule: Mapped[str] = mapped_column(Text)
    example_user_msg: Mapped[str] = mapped_column(Text, default="")
    bad_reply: Mapped[str] = mapped_column(Text, default="")
    better_reply: Mapped[str] = mapped_column(Text, default="")
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector(384), nullable=True)
    times_applied: Mapped[int] = mapped_column(Integer, default=0)
    times_reinforced: Mapped[int] = mapped_column(Integer, default=1)
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
