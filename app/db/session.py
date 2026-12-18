"""Async SQLAlchemy engine, session factory, and schema initializer."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.db.models import Base

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(settings.database_url, echo=False, future=True)
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(get_engine(), expire_on_commit=False, class_=AsyncSession)
    return _session_factory


def reset_db_engine(database_url: str | None = None) -> AsyncEngine:
    """Reset cached engine (used by tests to swap in isolated SQLite databases)."""
    global _engine, _session_factory
    url = database_url or get_settings().database_url
    _engine = create_async_engine(url, echo=False, future=True)
    _session_factory = async_sessionmaker(_engine, expire_on_commit=False, class_=AsyncSession)
    return _engine


async def init_db() -> None:
    engine = get_engine()
    async with engine.begin() as conn:
        if engine.dialect.name == "postgresql":
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        # Lightweight idempotent additive migrations for existing PostgreSQL & SQLite DBs
        if engine.dialect.name == "postgresql":
            await conn.execute(text("ALTER TABLE tasks ADD COLUMN IF NOT EXISTS reminded_offsets JSON DEFAULT '[]'"))
            await conn.execute(text("ALTER TABLE signal_watches ADD COLUMN IF NOT EXISTS watch_for TEXT DEFAULT ''"))
        elif engine.dialect.name == "sqlite":
            task_cols = [row[1] for row in (await conn.execute(text("PRAGMA table_info(tasks)"))).fetchall()]
            if "subtasks" not in task_cols:
                await conn.execute(text("ALTER TABLE tasks ADD COLUMN subtasks JSON DEFAULT '[]'"))
            if "reminded_offsets" not in task_cols:
                await conn.execute(text("ALTER TABLE tasks ADD COLUMN reminded_offsets JSON DEFAULT '[]'"))
            sw_cols = [row[1] for row in (await conn.execute(text("PRAGMA table_info(signal_watches)"))).fetchall()]
            if "watch_for" not in sw_cols:
                await conn.execute(text("ALTER TABLE signal_watches ADD COLUMN watch_for TEXT DEFAULT ''"))


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    factory = get_session_factory()
    async with factory() as session:
        yield session
