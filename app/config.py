"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Core App
    app_name: str = "Project Tiara Backend"
    environment: str = "development"
    owner_name: str = "Tobi"
    owner_phone_e164: str = ""
    owner_email: str = ""
    timezone: str = "Africa/Lagos"

    # Security / Single-Owner Auth
    jwt_secret_key: str = "dev-change-me-in-production-32bytes!"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24
    refresh_token_expire_days: int = 30
    owner_username: str = "tobi"
    owner_password: str = "change-me-tiara-password"

    # Database & Redis
    database_url: str = "sqlite+aiosqlite:///./tiara_dev.db"
    redis_url: str = "redis://localhost:6379/0"

    # Local Ollama Dual-Model Inference (100% self-hosted, OLLAMA_MAX_LOADED_MODELS=1)
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_api_key: str = "ollama"
    voice_model_name: str = "tobi-voice"
    agent_model_name: str = "tiara-agent"
    llm_timeout_seconds: float = 180.0

    # Adaptive System-1/System-2 Hybrid Thinking & Optional Teacher Cascade
    enable_hybrid_thinking: bool = True
    qwen3_control_tags: bool = False
    teacher_base_url: str = ""
    teacher_api_key: str = ""
    teacher_model_name: str = ""
    teacher_cascade_mode: str = "off"  # off | hard_only

    # Local Embeddings & Lazy STT (16GB m7i.xlarge comfortably runs Whisper `small` int8 ~280MB)
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    whisper_model_size: str = "small"
    whisper_idle_unload_seconds: int = 300

    # Multi-Endpoint Free WAHA Core WhatsApp Gateway
    waha_tiara_url: str = "http://waha-tiara:3000"
    waha_tiara_api_key: str = ""
    waha_tiara_session: str = "default"
    waha_webhook_secret: str = "dev-waha-hmac-secret"

    # Optional Personal WhatsApp WAHA Core endpoint (strictly listen-only by default — zero outbound sending)
    waha_personal_enabled: bool = False
    waha_personal_read_only: bool = True
    waha_personal_url: str = ""
    waha_personal_api_key: str = ""
    waha_personal_session: str = "default"
    waha_personal_max_replies_per_hour: int = 12

    # Free IMAP / SMTP Email Diadem
    imap_host: str = ""
    imap_port: int = 993
    smtp_host: str = ""
    smtp_port: int = 587
    email_username: str = ""
    email_password: str = ""

    # Daily Briefing
    daily_briefing_hour: int = 7
    daily_briefing_minute: int = 30

    # Diadem Discovery & Seeding
    extra_diadems_dir: str = ""
    seed_profile_facts_path: str = ""
    seed_contacts_tiers_path: str = ""

    # Public Domain Demo Isolation (comma-separated hostnames that ONLY expose `/` + `/demo` + `/v1/demo/*`)
    public_demo_hosts: str = "demo.tiara-ai.xyz"
    demo_only_mode: bool = False

    # Dedicated Judge Demo Live Delivery Channels (strictly separate from owner personal WhatsApp/Email)
    demo_waha_url: str = ""
    demo_waha_api_key: str = ""
    demo_waha_session: str = "default"
    demo_waha_max_per_ip: int = 5
    demo_smtp_host: str = ""
    demo_smtp_port: int = 587
    demo_smtp_username: str = ""
    demo_smtp_password: str = ""
    demo_smtp_from: str = ""
    demo_email_max_per_ip: int = 5

    @property
    def builtin_diadems_dir(self) -> Path:
        return Path(__file__).resolve().parent / "diadems" / "builtin"

    @property
    def mcp_starter_pack_dir(self) -> Path:
        return Path(__file__).resolve().parent / "diadems" / "mcp_starter_pack"


@lru_cache
def get_settings() -> Settings:
    return Settings()
