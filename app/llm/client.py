"""Async Dual-Model OpenAI-compatible LLM client targeting local Ollama.

Supports:
- Local Dual-Model routing (`voice` -> `tobi-voice`, `agent` -> `tiara-agent`)
- Adaptive System-1 / System-2 thinking (`<think>...</think>` stripping + Qwen3 `/think` & `/no_think` tags)
- Optional RouteLLM-style Teacher Cascade (`teacher_cascade_mode == "hard_only"`) with automatic local fallback
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
import re
from typing import Literal

import httpx

from app.config import Settings, get_settings

ModelRole = Literal["voice", "agent"]

_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def strip_thinking_blocks(text: str) -> tuple[str, str]:
    """Extract `<think>...</think>` reasoning traces and return `(clean_answer, thought_trace)`."""
    if not text:
        return "", ""
    thoughts: list[str] = [m.group(1).strip() for m in _THINK_BLOCK_RE.finditer(text) if m.group(1).strip()]
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle truncated unclosed `<think>` gracefully (never leak raw reasoning monologue)
    lower = cleaned.lower()
    open_idx = lower.find(_THINK_OPEN)
    if open_idx != -1:
        trailing = cleaned[open_idx + len(_THINK_OPEN) :].strip()
        if trailing:
            thoughts.append(trailing)
        cleaned = cleaned[:open_idx]
    return cleaned.strip(), "\n\n".join(thoughts)


def _with_qwen3_mode_tag(messages: list[dict], model_name: str, think: bool, force_tags: bool) -> list[dict]:
    """Return a shallow copy of `messages` with Qwen3 `/think` or `/no_think` control tag appended."""
    if not messages:
        return messages
    if "qwen3" not in model_name.lower() and not force_tags:
        return messages
    tag = "/think" if think else "/no_think"
    out = [dict(m) for m in messages]
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") == "user" and isinstance(out[i].get("content"), str):
            content = out[i]["content"].rstrip()
            if not content.endswith(("/think", "/no_think")):
                out[i]["content"] = f"{content}\n{tag}"
            break
    return out


class DualModelClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def resolve_model(self, role: ModelRole) -> str:
        if role == "voice":
            return self.settings.voice_model_name
        return self.settings.agent_model_name

    def _teacher_enabled(self, allow_teacher: bool) -> bool:
        return bool(
            allow_teacher
            and self.settings.teacher_cascade_mode == "hard_only"
            and self.settings.teacher_base_url.strip()
            and self.settings.teacher_api_key.strip()
            and self.settings.teacher_model_name.strip()
        )

    def _build_request(
        self,
        messages: list[dict],
        role: ModelRole,
        temperature: float,
        max_tokens: int,
        think: bool,
        use_teacher: bool,
        json_mode: bool = False,
        stream: bool = False,
        tools: list[dict] | None = None,
    ) -> tuple[str, dict, dict]:
        eff_think = bool(think and self.settings.enable_hybrid_thinking)
        eff_max_tokens = max_tokens + (600 if eff_think else 0)
        if use_teacher:
            base = self.settings.teacher_base_url.rstrip("/")
            url = f"{base}/chat/completions"
            model_name = self.settings.teacher_model_name.strip()
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.teacher_api_key.strip()}",
            }
            payload: dict = {
                "model": model_name,
                "messages": [dict(m) for m in messages],
                "temperature": temperature,
                "max_tokens": eff_max_tokens,
            }
        else:
            model_name = self.resolve_model(role)
            url = f"{self.settings.ollama_base_url.rstrip('/')}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.ollama_api_key}",
            }
            adj_messages = _with_qwen3_mode_tag(
                messages, model_name, eff_think, self.settings.qwen3_control_tags
            )
            payload = {
                "model": model_name,
                "messages": adj_messages,
                "temperature": temperature,
                "max_tokens": eff_max_tokens,
                # Ollama /v1/chat/completions maps `reasoning_effort: "none"` -> `think: false`
                # (prevents Qwen3 from burning max_tokens inside `message.reasoning` and returning empty content!)
                "reasoning_effort": "low" if eff_think else "none",
                "think": eff_think,
                "options": {"num_ctx": 4096, "num_thread": 4},
            }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if stream:
            payload["stream"] = True
        if tools:
            payload["tools"] = tools
        return url, payload, headers

    async def chat(
        self,
        messages: list[dict[str, str]],
        role: ModelRole = "agent",
        temperature: float = 0.35,
        max_tokens: int = 240,
        json_mode: bool = False,
        think: bool = False,
        allow_teacher: bool = False,
    ) -> str:
        use_teacher = self._teacher_enabled(allow_teacher)
        attempts = [True, False] if use_teacher else [False]
        last_exc: Exception | None = None

        for attempt_teacher in attempts:
            url, payload, headers = self._build_request(
                messages=messages,
                role=role,
                temperature=temperature,
                max_tokens=max_tokens,
                think=think,
                use_teacher=attempt_teacher,
                json_mode=json_mode,
            )
            try:
                async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                    resp = await client.post(url, json=payload, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                raw = str(data["choices"][0]["message"]["content"] or "")
                cleaned, _ = strip_thinking_blocks(raw)
                return cleaned.strip()
            except Exception as exc:
                last_exc = exc
                if attempt_teacher:
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        return ""

    async def _stream_once(
        self,
        url: str,
        payload: dict,
        headers: dict,
    ) -> AsyncIterator[dict]:
        """Stream SSE chunks with a `<think>...</think>` state machine separating reasoning from prose."""
        accumulated_calls: dict[int, dict] = {}
        in_think = False
        pending = ""

        async def _flush_text(chunk_text: str, final: bool = False) -> AsyncIterator[dict]:
            nonlocal in_think, pending
            pending += chunk_text
            while pending:
                low = pending.lower()
                if in_think:
                    close_idx = low.find(_THINK_CLOSE)
                    if close_idx != -1:
                        thought = pending[:close_idx]
                        if thought:
                            yield {"type": "thinking", "text": thought}
                        pending = pending[close_idx + len(_THINK_CLOSE) :]
                        in_think = False
                        continue
                    if not final:
                        keep = len(_THINK_CLOSE) - 1
                        if len(pending) > keep:
                            yield {"type": "thinking", "text": pending[:-keep]}
                            pending = pending[-keep:]
                        break
                    yield {"type": "thinking", "text": pending}
                    pending = ""
                else:
                    open_idx = low.find(_THINK_OPEN)
                    if open_idx != -1:
                        before = pending[:open_idx]
                        if before:
                            yield {"type": "token", "text": before}
                        pending = pending[open_idx + len(_THINK_OPEN) :]
                        in_think = True
                        continue
                    if not final:
                        # Hold back potential partial `<think>` prefix at chunk boundary
                        partial = False
                        for k in range(len(_THINK_OPEN) - 1, 0, -1):
                            if low.endswith(_THINK_OPEN[:k]):
                                emit = pending[:-k]
                                if emit:
                                    yield {"type": "token", "text": emit}
                                pending = pending[-k:]
                                partial = True
                                break
                        if partial:
                            break
                    yield {"type": "token", "text": pending}
                    pending = ""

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
                        reasoning = delta.get("reasoning") or delta.get("reasoning_content")
                        if reasoning:
                            yield {"type": "thinking", "text": str(reasoning)}
                        token = delta.get("content")
                        if token:
                            async for ev in _flush_text(str(token)):
                                yield ev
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

        async for ev in _flush_text("", final=True):
            yield ev

        if accumulated_calls:
            calls = [accumulated_calls[i] for i in sorted(accumulated_calls)]
            yield {"type": "tool_calls", "calls": calls}

    async def chat_stream(
        self,
        messages: list[dict],
        role: ModelRole = "agent",
        temperature: float = 0.35,
        max_tokens: int = 240,
        tools: list[dict] | None = None,
        think: bool = False,
        allow_teacher: bool = False,
    ) -> AsyncIterator[dict]:
        """Yield typed chunks (`token`, `thinking`, or `tool_calls`) live from Ollama or optional teacher."""
        use_teacher = self._teacher_enabled(allow_teacher)
        if use_teacher:
            url, payload, headers = self._build_request(
                messages=messages,
                role=role,
                temperature=temperature,
                max_tokens=max_tokens,
                think=think,
                use_teacher=True,
                stream=True,
                tools=tools,
            )
            emitted_any = False
            try:
                async for ev in self._stream_once(url, payload, headers):
                    emitted_any = True
                    yield ev
                return
            except Exception:
                if emitted_any:
                    raise

        url, payload, headers = self._build_request(
            messages=messages,
            role=role,
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
            use_teacher=False,
            stream=True,
            tools=tools,
        )
        async for ev in self._stream_once(url, payload, headers):
            yield ev
