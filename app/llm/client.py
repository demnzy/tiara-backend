"""Async Dual-Model OpenAI-compatible LLM client targeting local Ollama.

Routes:
- `voice` -> `tobi-voice` (`tobi-voice-v4-q5_k_m.gguf`) for authentic Tobi proxy replies
- `agent` -> `tiara-agent` (`tiara-agent-v4-q5_k_m.gguf`) for Diadem JSON tool routing,
             3-tier risk scoring, long-form research, and assistant answers
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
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
        max_tokens: int = 240,
        json_mode: bool = False,
    ) -> str:
        model_name = self.resolve_model(role)
        url = f"{self.settings.ollama_base_url.rstrip('/')}/chat/completions"
        payload: dict = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "options": {"num_ctx": 4096, "num_thread": 4},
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

    async def chat_stream(
        self,
        messages: list[dict],
        role: ModelRole = "agent",
        temperature: float = 0.35,
        max_tokens: int = 240,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[dict]:
        """Yield typed chunks (`token` or `tool_calls`) live from Ollama's OpenAI-compatible SSE stream."""
        model_name = self.resolve_model(role)
        url = f"{self.settings.ollama_base_url.rstrip('/')}/chat/completions"
        payload: dict = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "options": {"num_ctx": 4096, "num_thread": 4},
        }
        if tools:
            payload["tools"] = tools

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.ollama_api_key}",
        }
        accumulated_calls: dict[int, dict] = {}
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    chunk = line[6:].strip()
                    if not chunk or chunk == "[DONE]":
                        break
                    try:
                        obj = json.loads(chunk)
                        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                        token = delta.get("content")
                        if token:
                            yield {"type": "token", "text": str(token)}
                        for tc in delta.get("tool_calls") or []:
                            idx = int(tc.get("index", 0))
                            slot = accumulated_calls.setdefault(
                                idx,
                                {"id": tc.get("id") or f"call_{idx}", "name": "", "arguments": ""},
                            )
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["arguments"] += str(fn["arguments"])
                    except json.JSONDecodeError:
                        continue

        if accumulated_calls:
            calls = [accumulated_calls[i] for i in sorted(accumulated_calls)]
            yield {"type": "tool_calls", "calls": calls}
