"""Async Dual-Model OpenAI-compatible LLM client targeting local Ollama.

Routes:
- `voice` -> `tobi-voice` (`tobi-voice-v4-q5_k_m.gguf`) for authentic Tobi proxy replies
- `agent` -> `tiara-agent` (`tiara-agent-v4-q5_k_m.gguf`) for Diadem JSON tool routing,
             3-tier risk scoring, long-form research, and assistant answers
"""

from __future__ import annotations

from typing import Literal

import httpx

from app.config import Settings, get_settings

ModelRole = Literal["voice", "agent"]


class DualModelClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def resolve_model(self, role: ModelRole) -> str:
        if role == "voice":
            return self.settings.voice_model_name
        return self.settings.agent_model_name

    async def chat(
        self,
        messages: list[dict[str, str]],
        role: ModelRole = "agent",
        temperature: float = 0.35,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> str:
        model_name = self.resolve_model(role)
        url = f"{self.settings.ollama_base_url.rstrip('/')}/chat/completions"
        payload: dict = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.ollama_api_key}",
        }
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
