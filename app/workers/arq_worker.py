"""ARQ async background worker for timed WAHA reminders, email triage, morning briefing, and nightly memory consolidation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from arq.connections import RedisSettings
from arq.cron import cron
from sqlalchemy import select

from app.config import get_settings
from app.db.models import Episode, MessageLog, Task
from app.db.session import get_session_factory, init_db
from app.diadems.base import DiademContext
from app.diadems.registry import DiademRegistry
from app.events.bus import EventBus
from app.llm.client import DualModelClient
from app.memory.service import MemoryService


async def send_due_task_reminders(ctx: dict) -> int:
    """Poll pending tasks whose reminder window is due and send WAHA WhatsApp reminders."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    sent = 0
    async with get_session_factory()() as db:
        tasks = (await db.execute(select(Task).where(Task.status == "pending", Task.due_at.is_not(None)))).scalars().all()
        waha = ctx["registry"].diadems.get("waha_whatsapp")
        if waha is None or not settings.owner_phone_e164:
            return 0
        for t in tasks:
            due = t.due_at if t.due_at.tzinfo else t.due_at.replace(tzinfo=timezone.utc)
            delta_min = (due - now).total_seconds() / 60.0
            already = set(int(x) for x in (t.reminded_offsets or []))
            changed = False
            for offset in (t.reminder_offsets_min or [60]):
                off_int = int(offset)
                if off_int in already:
                    continue
                if (off_int - 5) <= delta_min <= (off_int + 5):
                    await waha.execute_tool(
                        "send_owner_message",
                        {"text": f"Reminder ({off_int}m left): {t.title} [{t.priority.upper()}]"},
                        DiademContext(db=db, memory=ctx["memory"], llm=ctx["llm"], settings=settings),
                    )
                    already.add(off_int)
                    changed = True
                    sent += 1
            if changed:
                t.reminded_offsets = sorted(already)
        if sent:
            await db.commit()
    return sent


async def run_daily_briefing(ctx: dict) -> str:
    """Compile morning Chief-of-Staff briefing and send to Tobi via WAHA."""
    settings = get_settings()
    async with get_session_factory()() as db:
        dctx = DiademContext(db=db, memory=ctx["memory"], llm=ctx["llm"], settings=settings)
        brief_diadem = ctx["registry"].diadems.get("daily_briefing")
        waha = ctx["registry"].diadems.get("waha_whatsapp")
        if brief_diadem is None:
            return ""
        res = await brief_diadem.execute_tool("compile_briefing", {}, dctx)
        if res.ok and waha is not None and settings.owner_phone_e164:
            await waha.execute_tool("send_owner_message", {"text": res.summary}, dctx)
        return res.summary


async def nightly_memory_consolidation(ctx: dict) -> int:
    """Consolidate unconsolidated daily chat logs into embedded episodic memory summaries."""
    settings = get_settings()
    created = 0
    async with get_session_factory()() as db:
        rows = (
            await db.execute(
                select(MessageLog)
                .where(
                    MessageLog.consolidated.is_(False),
                    MessageLog.channel.in_(("api", "flutter_app", "chrome_ext", "android_overlay", "voice_api")),
                )
                .order_by(MessageLog.created_at.asc())
                .limit(100)
            )
        ).scalars().all()
        if not rows:
            return 0
        transcript = "\n".join(f"{r.sender}: {r.content}" for r in rows)
        summary = await ctx["llm"].chat(
            messages=[
                {"role": "system", "content": "Summarize the key events, decisions, and commitments in 2-4 crisp bullet points."},
                {"role": "user", "content": transcript[:4000]},
            ],
            role="agent",
            temperature=0.2,
            max_tokens=220,
        )
        emb = ctx["memory"].embedder.embed(summary)
        db.add(Episode(summary=summary, source_channel="nightly_consolidation", embedding=emb))
        for r in rows:
            r.consolidated = True
        await db.commit()
        created = 1
    return created


async def run_signal_sniper_checks(ctx: dict) -> int:
    """Poll all active 24/7 Signal Sniper watches and alert Tobi on WAHA if any page/query changed."""
    settings = get_settings()
    async with get_session_factory()() as db:
        dctx = DiademContext(db=db, memory=ctx["memory"], llm=ctx["llm"], settings=settings)
        sniper = ctx["registry"].diadems.get("signal_sniper")
        waha = ctx["registry"].diadems.get("waha_whatsapp")
        if sniper is None:
            return 0
        res = await sniper.execute_tool("check_watches_now", {}, dctx)
        changed = (res.data or {}).get("changed") or []
        if changed and waha is not None and settings.owner_phone_e164:
            await waha.execute_tool("send_owner_message", {"text": res.summary}, dctx)
        return len(changed)


async def run_sleep_time_consolidation(ctx: dict) -> dict:
    """Periodic Sleep-Time Compute pass: refresh HippoRAG 2 graph & `[SLEEP_INSIGHTS]`."""
    async with get_session_factory()() as db:
        return await ctx["memory"].run_sleep_time_compute(db=db, llm=ctx["llm"])


async def startup(ctx: dict) -> None:
    await init_db()
    settings = get_settings()
    ctx["llm"] = DualModelClient(settings)
    ctx["memory"] = MemoryService(settings)
    ctx["registry"] = DiademRegistry(settings)
    ctx["registry"].discover_all()
    ctx["event_bus"] = EventBus()


class WorkerSettings:
    functions = [
        send_due_task_reminders,
        run_daily_briefing,
        nightly_memory_consolidation,
        run_signal_sniper_checks,
        run_sleep_time_consolidation,
    ]
    cron_jobs = [
        cron(send_due_task_reminders, minute={0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55}),
        cron(run_daily_briefing, hour={6}, minute={30}),  # 07:30 Africa/Lagos (WAT = UTC+1)
        cron(nightly_memory_consolidation, hour={2}, minute={0}),
        cron(run_signal_sniper_checks, hour={0, 6, 12, 18}, minute={10}),
        cron(run_sleep_time_consolidation, hour={1, 5, 9, 13, 17, 21}, minute={20}),
    ]
    on_startup = startup
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
