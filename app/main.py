"""FastAPI application factory & lifespan initialization."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.demo import demo_router
from app.api.routes import router as v1_router
from app.config import Settings, get_settings
from app.db.session import get_session_factory, init_db
from app.diadems.registry import DiademRegistry
from app.events.bus import EventBus
from app.llm.client import DualModelClient
from app.memory.service import MemoryService
from app.orchestrator.core import TiaraOrchestrator
from app.stt.transcriber import LazyWhisperTranscriber


def create_app(
    settings: Settings | None = None,
    llm_client: DualModelClient | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await init_db()
        app.state.settings = cfg
        app.state.event_bus = EventBus()
        app.state.llm = llm_client or DualModelClient(cfg)
        app.state.stt = LazyWhisperTranscriber(cfg)
        app.state.memory = MemoryService(cfg)
        app.state.registry = DiademRegistry(cfg)
        app.state.registry.discover_all()
        app.state.orchestrator = TiaraOrchestrator(
            llm=app.state.llm,
            memory=app.state.memory,
            registry=app.state.registry,
            event_bus=app.state.event_bus,
            settings=cfg,
        )

        async with get_session_factory()() as db:
            await app.state.registry.sync_configs_to_db(db)
            facts_p = Path(cfg.seed_profile_facts_path) if cfg.seed_profile_facts_path else None
            tiers_p = Path(cfg.seed_contacts_tiers_path) if cfg.seed_contacts_tiers_path else None
            await app.state.memory.seed_from_files(db, facts_path=facts_p, tiers_path=tiers_p)
        yield

    app = FastAPI(title=cfg.app_name, version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: cfg
    app.include_router(v1_router)
    app.include_router(demo_router)

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "tiara-backend"}

    return app


app = create_app()
