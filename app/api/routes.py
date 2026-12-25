"""Versioned UI-agnostic REST & WebSocket API routes (`/v1/*`)."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import (
    create_token_pair,
    require_owner,
    verify_owner_credentials,
    verify_token,
    verify_waha_hmac,
)
from app.config import Settings, get_settings
from app.db.models import AgentLesson, AgentPlan, ApprovalItem, Contact, DPOFeedbackPair, Episode, Fact, FollowUpSession, MessageLog, Note, SignalWatch, Task
from app.db.session import get_db

router = APIRouter(prefix="/v1")


# --- Pydantic Schemas ---

class LoginRequest(BaseModel):
    username: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str


class ChatRequest(BaseModel):
    message: str
    channel: str = "api"
    history: list[dict[str, str]] = []
    active_diadem: str | None = None
    surface_context: dict[str, Any] | None = None
    followup_session_id: str | None = None


class ApprovalResolveRequest(BaseModel):
    action: str  # approve | reject
    edited_text: str | None = None


class TaskCreateRequest(BaseModel):
    title: str
    notes: str = ""
    due_iso: str | None = None
    due_text: str | None = None
    priority: str = "medium"
    subtasks: list[dict[str, Any]] = []
    reminders_min: list[int] = [60]
    recurrence_rrule: str | None = None


class TaskUpdateRequest(BaseModel):
    title: str | None = None
    notes: str | None = None
    due_iso: str | None = None
    due_text: str | None = None
    priority: str | None = None
    status: str | None = None
    subtasks: list[dict[str, Any]] | None = None


class NoteCreateRequest(BaseModel):
    title: str
    markdown_body: str
    tags: list[str] = []
    source_type: str = "text"
    source_url: str | None = None


class FactUpsertRequest(BaseModel):
    topic_key: str
    category: str = "personal"
    content: str


class DiademToggleRequest(BaseModel):
    enabled: bool


class DiademConfigUpdateRequest(BaseModel):
    config_values: dict[str, str] | None = None
    autonomy_tier: str | None = None
    enabled: bool | None = None


class CustomMCPCreateRequest(BaseModel):
    display_name: str
    description: str = ""
    transport: str = "streamable_http"  # streamable_http | sse | stdio
    url: str = ""
    command: str = ""
    args: str = ""
    auth_token: str = ""
    category: str = "MCP Bridges"
    icon_key: str = "plug"
    autonomy_tier: str = "draft_approve"


class DiademToolCallRequest(BaseModel):
    args: dict[str, Any] = {}
    draft_text: str = ""


class PlanUpdateRequest(BaseModel):
    title: str | None = None
    steps: list[dict[str, Any]] | None = None


# --- Auth Routes ---

@router.post("/auth/login")
async def login(body: LoginRequest, settings: Settings = Depends(get_settings)):
    if not verify_owner_credentials(body.username, body.password, settings):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials.")
    return create_token_pair(body.username, settings)


@router.post("/auth/refresh")
async def refresh(body: RefreshRequest, settings: Settings = Depends(get_settings)):
    sub = verify_token(body.refresh_token, expected_type="refresh", settings=settings)
    return create_token_pair(sub, settings)


# --- Chat & Voice Routes ---

@router.post("/chat")
async def chat_with_tiara(
    body: ChatRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    orch = request.app.state.orchestrator
    return await orch.handle_owner_message(
        db=db,
        text=body.message,
        channel=body.channel,
        history=body.history,
        active_diadem=body.active_diadem,
        surface_context=body.surface_context,
        followup_session_id=body.followup_session_id,
    )


@router.post("/chat/stream")
async def stream_chat_with_tiara(
    body: ChatRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    orch = request.app.state.orchestrator
    return StreamingResponse(
        orch.stream_owner_message(
            db=db,
            text=body.message,
            channel=body.channel,
            history=body.history,
            active_diadem=body.active_diadem,
            surface_context=body.surface_context,
            followup_session_id=body.followup_session_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/followups/{session_id}/dismiss")
async def dismiss_followup_session(
    session_id: str,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    """Explicitly cancel an active Follow-Up interview session so it never intercepts subsequent messages."""
    row = (
        await db.execute(select(FollowUpSession).where(FollowUpSession.id == session_id))
    ).scalar_one_or_none()
    if row is None:
        return {"ok": True, "id": session_id, "status": "not_found"}
    row.status = "cancelled"
    await db.commit()
    return {"ok": True, "id": row.id, "status": row.status}


@router.get("/chat/recent")
async def recent_chat_messages(
    limit: int = 12,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    """Return recent owner inbound/outbound MessageLog rows ordered by created_at so mobile clients can recover replies after app-switch socket drops."""
    capped = max(1, min(limit, 40))
    owner_channels = ("flutter_app", "voice_api", "api", "chrome_ext", "android_overlay")
    stmt = (
        select(MessageLog)
        .where(MessageLog.contact_id.is_(None), MessageLog.channel.in_(owner_channels))
        .order_by(MessageLog.created_at.desc())
        .limit(capped)
    )
    rows = list(reversed((await db.execute(stmt)).scalars().all()))
    return [
        {
            "id": r.id,
            "channel": r.channel,
            "direction": r.direction,
            "sender": r.sender,
            "content": r.content,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@router.post("/stt/transcribe")
async def transcribe_voice_only(
    request: Request,
    audio: UploadFile = File(...),
    _owner: str = Depends(require_owner),
):
    """Fast (2-8s) Whisper-only STT endpoint so mobile & browser clients get the transcript immediately
    without risking a 60s reverse-proxy read timeout while 8B LLM inference runs."""
    stt = request.app.state.stt
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio recording received.")
    ext = audio.filename.rsplit(".", 1)[-1].lower() if audio.filename and "." in audio.filename else "m4a"
    suffix = "." + "".join(ch for ch in ext if ch.isalnum())[:8]
    if suffix == ".":
        suffix = ".m4a"
    try:
        transcript = await stt.transcribe_bytes(raw, suffix=suffix)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Voice transcription failed: {exc}") from exc
    if not transcript.strip():
        raise HTTPException(
            status_code=422,
            detail="No speech detected in that recording — try speaking closer to the mic.",
        )
    return {"transcript": transcript.strip()}


@router.post("/chat/voice/stream")
async def stream_voice_chat_with_tiara(
    request: Request,
    audio: UploadFile = File(...),
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    """SSE-streamed voice turn: emits `status` -> `transcript` -> `stream_owner_message` chunks
    so bytes flow continuously and reverse proxies never drop long 8B responses with HTTP 500/502."""
    stt = request.app.state.stt
    orch = request.app.state.orchestrator
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio recording received.")
    ext = audio.filename.rsplit(".", 1)[-1].lower() if audio.filename and "." in audio.filename else "webm"
    suffix = "." + ("".join(ch for ch in ext if ch.isalnum())[:8] or "webm")

    async def _gen():
        yield f"data: {json.dumps({'type': 'status', 'text': 'Transcribing voice…'}, ensure_ascii=False)}\n\n"
        try:
            transcript = (await stt.transcribe_bytes(raw, suffix=suffix)).strip()
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': f'Voice transcription failed: {exc}'}, ensure_ascii=False)}\n\n"
            return
        if not transcript:
            yield f"data: {json.dumps({'type': 'error', 'detail': 'No speech detected in that recording — try speaking closer to the mic.'}, ensure_ascii=False)}\n\n"
            return
        yield f"data: {json.dumps({'type': 'transcript', 'text': transcript}, ensure_ascii=False)}\n\n"
        async for chunk in orch.stream_owner_message(db=db, text=transcript, channel="voice_api"):
            yield chunk

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/voice")
async def voice_chat_with_tiara(
    request: Request,
    audio: UploadFile = File(...),
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    stt = request.app.state.stt
    orch = request.app.state.orchestrator
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio recording received.")
    ext = audio.filename.rsplit(".", 1)[-1].lower() if audio.filename and "." in audio.filename else "webm"
    suffix = "." + ("".join(ch for ch in ext if ch.isalnum())[:8] or "webm")
    try:
        transcript = await stt.transcribe_bytes(raw, suffix=suffix)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Voice transcription failed: {exc}") from exc
    if not transcript.strip():
        raise HTTPException(status_code=422, detail="No speech detected in that recording — try speaking closer to the mic.")
    try:
        result = await orch.handle_owner_message(db=db, text=transcript.strip(), channel="voice_api")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Tiara voice reply interrupted: {exc}") from exc
    return {"transcript": transcript.strip(), **result}


# --- Approvals & Edit-to-DPO Flywheel ---

@router.get("/approvals")
async def list_approvals(
    status_filter: str = "pending",
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(ApprovalItem).order_by(ApprovalItem.created_at.desc())
    if status_filter != "all":
        stmt = stmt.where(ApprovalItem.status == status_filter)
    rows = (await db.execute(stmt)).scalars().all()
    return [
        {
            "id": a.id,
            "short_code": a.short_code,
            "diadem_name": a.diadem_name,
            "tool_name": a.tool_name,
            "draft_text": a.draft_text,
            "risk_tier": a.risk_tier,
            "reason": a.reason,
            "status": a.status,
            "created_at": a.created_at.isoformat() if a.created_at else None,
        }
        for a in rows
    ]


@router.post("/approvals/{id_or_code}/resolve")
async def resolve_approval(
    id_or_code: str,
    body: ApprovalResolveRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    orch = request.app.state.orchestrator
    try:
        item, exec_res, dpo = await orch.registry.policy.resolve_approval(
            db=db,
            id_or_code=id_or_code,
            action=body.action,
            edited_text=body.edited_text,
            execute_callback=lambda ap: orch.execute_approved_item(db, ap),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": item.id,
        "short_code": item.short_code,
        "status": item.status,
        "execution": exec_res,
        "dpo_pair_logged": dpo is not None,
    }


@router.get("/ml/dpo-export.jsonl", response_class=PlainTextResponse)
async def export_dpo_pairs(
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    """Export closed-loop Edit-to-DPO feedback pairs ready for `tiara-ml` re-tuning."""
    rows = (await db.execute(select(DPOFeedbackPair).order_by(DPOFeedbackPair.created_at.asc()))).scalars().all()
    lines = [
        json.dumps(
            {
                "prompt_messages": r.prompt_messages,
                "chosen": r.chosen_edited_reply,
                "rejected": r.rejected_draft,
                "adapter_target": r.adapter_target,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            },
            ensure_ascii=False,
        )
        for r in rows
    ]
    return "\n".join(lines)


# --- Tasks, Notes & Memory Routes ---

@router.get("/tasks")
async def list_tasks(
    status_filter: str = "all",
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Task).order_by(Task.due_at.asc())
    if status_filter != "all":
        stmt = stmt.where(Task.status == status_filter)
    rows = (await db.execute(stmt)).scalars().all()
    return [
        {
            "id": t.id,
            "title": t.title,
            "notes": t.notes or "",
            "priority": t.priority,
            "status": t.status,
            "due_at": t.due_at.isoformat() if t.due_at else None,
            "subtasks": list(t.subtasks or []),
        }
        for t in rows
    ]


@router.post("/tasks")
async def create_task(
    body: TaskCreateRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    orch = request.app.state.orchestrator
    return await orch.registry.execute_with_policy(
        full_tool_name="tasks_calendar.create_task",
        args=body.model_dump(),
        ctx=orch._make_ctx(db),
        is_owner_initiated=True,
    )


@router.patch("/tasks/{task_id}")
async def update_task(
    task_id: str,
    body: TaskUpdateRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    orch = request.app.state.orchestrator
    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    payload["task_id"] = task_id
    return await orch.registry.execute_with_policy(
        full_tool_name="tasks_calendar.update_task",
        args=payload,
        ctx=orch._make_ctx(db),
        is_owner_initiated=True,
    )


@router.delete("/tasks/{task_id}")
async def delete_task(
    task_id: str,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    orch = request.app.state.orchestrator
    diadem = orch.registry.diadems.get("tasks_calendar")
    if diadem is None:
        raise HTTPException(status_code=404, detail="tasks_calendar Diadem not registered.")
    res = await diadem.execute_tool("delete_task", {"task_id": task_id}, orch._make_ctx(db))
    return res.__dict__


@router.get("/notes")
async def search_or_list_notes(
    q: str | None = None,
    request: Request = None,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    if q:
        hits = await request.app.state.memory.semantic_search(db, query=q, top_k_notes=10)
        rows = hits["notes"]
    else:
        rows = (await db.execute(select(Note).order_by(Note.created_at.desc()).limit(30))).scalars().all()
    return [{"id": n.id, "title": n.title, "markdown_body": n.markdown_body, "tags": n.tags, "source_type": n.source_type} for n in rows]


@router.post("/notes")
async def create_note(
    body: NoteCreateRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    orch = request.app.state.orchestrator
    return await orch.registry.execute_with_policy(
        full_tool_name="notetaker.save_note",
        args=body.model_dump(),
        ctx=orch._make_ctx(db),
        is_owner_initiated=True,
    )


@router.delete("/notes/{note_id}")
async def delete_note_endpoint(
    note_id: str,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    row = (await db.execute(select(Note).where(Note.id == note_id))).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Note {note_id!r} not found.")
    await request.app.state.memory.hippo.remove_source(db, f"note:{row.id}")
    await db.delete(row)
    await db.commit()
    return {"deleted": True, "id": note_id}


@router.get("/watches")
async def list_watches_endpoint(
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    rows = (await db.execute(select(SignalWatch).where(SignalWatch.active.is_(True)).order_by(SignalWatch.created_at.desc()))).scalars().all()
    return [
        {
            "id": w.id,
            "name": w.name,
            "target": w.target,
            "mode": w.mode,
            "watch_for": w.watch_for,
            "last_checked_at": w.last_checked_at.isoformat() if w.last_checked_at else None,
        }
        for w in rows
    ]


@router.delete("/watches/{watch_id}")
async def delete_watch_endpoint(
    watch_id: str,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    row = (await db.execute(select(SignalWatch).where(SignalWatch.id == watch_id))).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Watch {watch_id!r} not found.")
    row.active = False
    await db.commit()
    return {"deleted": True, "id": watch_id}


@router.get("/memory/facts")
async def list_facts(
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    rows = (await db.execute(select(Fact).order_by(Fact.updated_at.desc()))).scalars().all()
    return [
        {
            "id": f.id,
            "topic_key": f.topic_key,
            "category": f.category,
            "content": f.content,
            "source": f.source,
            "previous_versions": f.previous_versions,
        }
        for f in rows
    ]


@router.post("/memory/facts")
async def upsert_fact_endpoint(
    body: FactUpsertRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    fact = await request.app.state.memory.upsert_fact(
        db=db, topic_key=body.topic_key, category=body.category, content=body.content, source="owner_message"
    )
    return {"id": fact.id, "topic_key": fact.topic_key, "content": fact.content, "previous_versions": fact.previous_versions}


@router.delete("/memory/facts/{key_or_id:path}")
async def delete_fact_endpoint(
    key_or_id: str,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    row = (
        await db.execute(select(Fact).where((Fact.id == key_or_id) | (Fact.topic_key == key_or_id)))
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Fact {key_or_id!r} not found.")
    await request.app.state.memory.hippo.remove_source(db, f"fact:{row.topic_key}")
    await db.delete(row)
    await db.commit()
    return {"deleted": True, "topic_key": row.topic_key}


@router.delete("/memory/episodes")
async def clear_episodes_endpoint(
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    res = await db.execute(delete(Episode))
    await db.commit()
    return {"deleted_episodes": res.rowcount or 0}


@router.post("/memory/sleep-compute")
async def trigger_sleep_compute_endpoint(
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    """Run an on-demand Sleep-Time Compute pass (HippoRAG 2 backfill + `[SLEEP_INSIGHTS]` synthesis)."""
    return await request.app.state.memory.run_sleep_time_compute(db=db, llm=request.app.state.llm)


# --- Automated Self-Learning & Procedural Lesson Memory ---

@router.get("/learning/lessons")
async def list_agent_lessons(
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    rows = (
        await db.execute(select(AgentLesson).where(AgentLesson.active.is_(True)).order_by(AgentLesson.times_reinforced.desc(), AgentLesson.updated_at.desc()).limit(50))
    ).scalars().all()
    return [
        {
            "id": r.id,
            "trigger_pattern": r.trigger_pattern,
            "failure_type": r.failure_type,
            "lesson_rule": r.lesson_rule,
            "times_applied": r.times_applied,
            "times_reinforced": r.times_reinforced,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
        }
        for r in rows
    ]


@router.delete("/learning/lessons/{lesson_id}")
async def delete_agent_lesson(
    lesson_id: str,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    row = (await db.execute(select(AgentLesson).where(AgentLesson.id == lesson_id))).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Lesson {lesson_id!r} not found.")
    row.active = False
    await db.commit()
    return {"deleted": True, "id": lesson_id}


@router.get("/learning/stats")
async def learning_stats(
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    lessons = (await db.execute(select(AgentLesson).where(AgentLesson.active.is_(True)))).scalars().all()
    dpo_rows = (await db.execute(select(DPOFeedbackPair))).scalars().all()
    return {
        "active_lessons": len(lessons),
        "total_reinforcements": sum(int(r.times_reinforced or 1) for r in lessons),
        "total_applications": sum(int(r.times_applied or 0) for r in lessons),
        "total_dpo_pairs": len(dpo_rows),
    }


@router.get("/health/llm")
async def llm_health(
    _owner: str = Depends(require_owner),
    settings: Settings = Depends(get_settings),
):
    """Report which Ollama models (`tobi-voice`, `tiara-agent`) are registered on the server."""
    import httpx

    base = settings.ollama_base_url.rstrip("/")
    tags_url = base[:-3] + "/api/tags" if base.endswith("/v1") else f"{base}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(tags_url)
            r.raise_for_status()
            models = [m.get("name") for m in (r.json().get("models") or [])]
        return {"ok": True, "models": models, "voice_model": settings.voice_model_name, "agent_model": settings.agent_model_name}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "models": []}


# --- Diadems & MCP Management ---

@router.get("/diadems")
async def list_diadems(
    request: Request,
    _owner: str = Depends(require_owner),
):
    return await request.app.state.registry.list_diadems()


@router.patch("/diadems/{name}")
async def toggle_diadem(
    name: str,
    body: DiademToggleRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    try:
        await request.app.state.registry.set_enabled(db, name=name, enabled=body.enabled)
        return await request.app.state.registry.describe_diadem(name)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/diadems/{name}/config")
async def update_diadem_config(
    name: str,
    body: DiademConfigUpdateRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await request.app.state.registry.update_config(
            db,
            name,
            config_values=body.config_values,
            autonomy_tier=body.autonomy_tier,
            enabled=body.enabled,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/diadems/{name}/test")
async def test_diadem(
    name: str,
    request: Request,
    _owner: str = Depends(require_owner),
):
    try:
        return await request.app.state.registry.test_diadem(name)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/diadems/waha_whatsapp/qr")
async def get_waha_qr(
    request: Request,
    _owner: str = Depends(require_owner),
):
    return await request.app.state.registry.get_waha_qr()


@router.post("/diadems/mcp", status_code=201)
async def create_custom_mcp(
    body: CustomMCPCreateRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await request.app.state.registry.create_custom_mcp(db, **body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/diadems/{name}")
async def delete_custom_diadem(
    name: str,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    try:
        await request.app.state.registry.delete_custom_diadem(db, name)
        return {"deleted": True, "name": name}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/diadems/google_calendar/oauth/start")
async def google_calendar_oauth_start(
    request: Request,
    _owner: str = Depends(require_owner),
):
    """Build the Google OAuth2 consent URL using the saved encrypted client_secret.json."""
    from urllib.parse import urlencode
    import jwt

    from app.diadems.builtin.google_calendar.plugin import (
        GOOGLE_AUTH_URL,
        GOOGLE_CALENDAR_SCOPE,
        parse_google_client_secret,
    )

    registry = request.app.state.registry
    settings = request.app.state.settings
    vals = registry._decrypted_values("google_calendar")
    raw_secret = (vals.get("client_secret_json") or "").strip()
    if not raw_secret:
        raise HTTPException(
            status_code=400,
            detail="Paste and save your Google OAuth client_secret.json in Google Calendar setup first.",
        )
    try:
        client_id, _ = parse_google_client_secret(raw_secret)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Respect X-Forwarded-Proto behind Coolify/Traefik HTTPS proxy
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    redirect_uri = f"{proto}://{host}/v1/diadems/google_calendar/oauth/callback"

    state = jwt.encode(
        {"purpose": "gcal_oauth", "redirect_uri": redirect_uri},
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": GOOGLE_CALENDAR_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    }
    return {"auth_url": f"{GOOGLE_AUTH_URL}?{urlencode(params)}", "redirect_uri": redirect_uri}


@router.get("/diadems/google_calendar/oauth/callback", response_class=HTMLResponse)
async def google_calendar_oauth_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """Exchange Google OAuth authorization code for a refresh_token and persist encrypted in Postgres."""
    import httpx
    import jwt

    from app.diadems.builtin.google_calendar.plugin import (
        GOOGLE_TOKEN_URL,
        parse_google_client_secret,
    )

    if error:
        return HTMLResponse(f"<h2>Google Calendar authorization cancelled: {error}</h2>", status_code=400)
    if not code or not state:
        return HTMLResponse("<h2>Missing authorization code or state.</h2>", status_code=400)

    settings = request.app.state.settings
    registry = request.app.state.registry
    try:
        claims = jwt.decode(state, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
        if claims.get("purpose") != "gcal_oauth":
            raise ValueError("Invalid OAuth state")
        redirect_uri = str(claims["redirect_uri"])
    except Exception as exc:
        return HTMLResponse(f"<h2>Invalid OAuth state: {exc}</h2>", status_code=400)

    vals = registry._decrypted_values("google_calendar")
    raw_secret = (vals.get("client_secret_json") or "").strip()
    try:
        client_id, client_secret = parse_google_client_secret(raw_secret)
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "code": code,
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
            if resp.status_code >= 400:
                return HTMLResponse(f"<h2>Token exchange failed: {resp.text}</h2>", status_code=400)
            tok_data = resp.json()
            refresh_token = str(tok_data.get("refresh_token") or "").strip()
            if not refresh_token:
                return HTMLResponse(
                    "<h2>Google did not return a refresh_token. Try disconnecting Tiara in your Google Account permissions and re-authorizing.</h2>",
                    status_code=400,
                )
        # Persist encrypted refresh_token alongside existing google_calendar config
        from app.diadems.secrets import encrypt_secret
        from app.db.models import DiademConfig

        res = await db.execute(select(DiademConfig).where(DiademConfig.name == "google_calendar"))
        row = res.scalar_one_or_none()
        sjson = dict(row.settings_json or {}) if row else {}
        stored_vals = dict(sjson.get("values") or {})
        stored_vals["refresh_token"] = encrypt_secret(refresh_token, settings.jwt_secret_key)
        sjson["values"] = stored_vals
        if row is None:
            row = DiademConfig(name="google_calendar", diadem_type="python", enabled=True, settings_json=sjson)
            db.add(row)
        else:
            row.settings_json = sjson
        registry._settings_cache["google_calendar"] = sjson
        await db.commit()
    except Exception as exc:
        return HTMLResponse(f"<h2>Google Calendar setup error: {exc}</h2>", status_code=500)

    return HTMLResponse(
        """<!doctype html><html><body style="font-family:system-ui;background:#0D0A0C;color:#FAF6F8;display:flex;align-items:center;justify-content:center;height:100vh;margin:0;">
        <div style="text-align:center;max-width:420px;padding:32px;border:1px solid #3A202D;border-radius:18px;background:#160F14;">
          <h2 style="color:#E94B7F;margin:0 0 12px;">Google Calendar Connected</h2>
          <p style="opacity:0.8;line-height:1.5;">Your encrypted refresh token is saved in Tiara's database. You can close this tab and tap <b>Test Connection</b> in Diadem Studio.</p>
        </div></body></html>"""
    )


@router.post("/diadems/{diadem_name}/tools/{tool_name}")
async def invoke_diadem_tool(
    diadem_name: str,
    tool_name: str,
    body: DiademToolCallRequest,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    orch = request.app.state.orchestrator
    try:
        return await orch.registry.execute_with_policy(
            full_tool_name=f"{diadem_name}.{tool_name}",
            args=body.args,
            ctx=orch._make_ctx(db),
            draft_text=body.draft_text,
            is_owner_initiated=True,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- Executable Multi-Step Agent Plans (`/v1/plans/*`) ---

@router.post("/plans/{plan_id}/execute")
async def execute_agent_plan(
    plan_id: str,
    request: Request,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    orch = request.app.state.orchestrator
    try:
        return await orch.execute_plan(db=db, plan_id=plan_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/plans/{plan_id}")
async def update_agent_plan(
    plan_id: str,
    body: PlanUpdateRequest,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    row = (
        await db.execute(select(AgentPlan).where((AgentPlan.id == plan_id) | (AgentPlan.short_code == plan_id.upper())))
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Plan {plan_id!r} not found.")
    if body.title is not None and body.title.strip():
        row.title = body.title.strip()
    if body.steps is not None:
        row.steps_json = body.steps
    await db.commit()
    await db.refresh(row)
    return {
        "id": row.id,
        "short_code": row.short_code,
        "title": row.title,
        "goal": row.goal,
        "steps": row.steps_json,
        "status": row.status,
    }


@router.post("/plans/{plan_id}/cancel")
async def cancel_agent_plan(
    plan_id: str,
    _owner: str = Depends(require_owner),
    db: AsyncSession = Depends(get_db),
):
    row = (
        await db.execute(select(AgentPlan).where((AgentPlan.id == plan_id) | (AgentPlan.short_code == plan_id.upper())))
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Plan {plan_id!r} not found.")
    row.status = "cancelled"
    await db.commit()
    return {"id": row.id, "short_code": row.short_code, "status": "cancelled"}


# --- WAHA Core Multi-Endpoint Webhook (`tiara` or `personal`) ---

@router.post("/webhooks/waha/{endpoint}")
async def waha_webhook(
    endpoint: str,
    request: Request,
    x_webhook_hmac: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
    db: AsyncSession = Depends(get_db),
):
    raw_body = await request.body()
    if not verify_waha_hmac(raw_body, x_webhook_hmac, settings.waha_webhook_secret):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid WAHA HMAC signature.")

    payload = json.loads(raw_body.decode("utf-8"))
    if payload.get("event") not in ("message", "message.any"):
        return {"ignored": True, "reason": "non-message event"}

    msg = payload.get("payload", {})
    if msg.get("fromMe"):
        return {"ignored": True, "reason": "self-sent message"}

    sender_id = str(msg.get("from", ""))
    # Ignore WhatsApp Statuses and Channels/Newsletters — only profile real DMs & Groups
    if sender_id == "status@broadcast" or sender_id.endswith("@broadcast") or sender_id.endswith("@newsletter"):
        return {"ignored": True, "reason": "status or newsletter broadcast"}
    sender_name = str(msg.get("_data", {}).get("notifyName") or sender_id)
    text = str(msg.get("body", "")).strip()
    if not text:
        return {"ignored": True, "reason": "empty body"}

    orch = request.app.state.orchestrator
    if endpoint == "tiara":
        # Safety lock: never execute group messages (@g.us), non-owner numbers, or personal read-only
        # WhatsApp messages as owner commands — route them strictly to read-only profiling!
        owner_digits = "".join(ch for ch in (settings.owner_phone_e164 or "") if ch.isdigit())
        sender_digits = "".join(ch for ch in sender_id.split("@", 1)[0] if ch.isdigit())
        is_owner_dm = (not sender_id.endswith("@g.us")) and (not owner_digits or sender_digits == owner_digits)
        if not is_owner_dm:
            result = await orch.handle_external_contact_message(
                db=db, sender_phone=sender_id, sender_name=sender_name, text=text, channel="waha_personal"
            )
            return {"endpoint": endpoint, "handled": True, "mode": "read_only_profiled", **result}
        result = await orch.handle_owner_message(db=db, text=text, channel="waha_tiara")
        return {"endpoint": endpoint, "handled": True, "reply": result.get("reply"), "tool_result": result.get("tool_result")}

    if endpoint == "personal":
        if not settings.waha_personal_enabled:
            return {"ignored": True, "reason": "waha_personal disabled"}
        result = await orch.handle_external_contact_message(
            db=db, sender_phone=sender_id, sender_name=sender_name, text=text, channel="waha_personal"
        )
        return {"endpoint": endpoint, "handled": True, **result}

    raise HTTPException(status_code=404, detail=f"Unknown WAHA endpoint {endpoint!r}")


# --- Real-Time WebSocket Event Stream ---

@router.websocket("/ws/events")
async def ws_events(websocket: WebSocket):
    bus = websocket.app.state.event_bus
    await bus.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await bus.disconnect(websocket)
