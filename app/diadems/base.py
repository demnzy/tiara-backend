"""Core abstract contracts for Project Tiara Diadems (both native Python and MCP-backed)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class ToolSpec:
    """A single callable capability exposed by a Diadem or external MCP server."""

    diadem_name: str
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    default_tier: str = "draft_approve"  # auto_act | draft_approve | escalate

    @property
    def full_name(self) -> str:
        return f"{self.diadem_name}.{self.name}"


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    error: str | None = None


@dataclass
class DiademContext:
    db: AsyncSession
    memory: Any
    llm: Any
    settings: Any
    event_bus: Any = None


class BaseDiadem(ABC):
    """Abstract base class implemented by all native Python Diadems and MCP adapters."""

    name: str = "unnamed"
    version: str = "1.0.0"
    description: str = ""
    diadem_type: str = "python"  # python | mcp

    def __init__(self, manifest: dict[str, Any] | None = None) -> None:
        self.manifest = manifest or {}
        if "name" in self.manifest:
            self.name = str(self.manifest["name"])
        if "version" in self.manifest:
            self.version = str(self.manifest["version"])
        if "description" in self.manifest:
            self.description = str(self.manifest["description"])

    @abstractmethod
    async def get_tools(self) -> list[ToolSpec]:
        """Return tool specifications exposed by this Diadem."""

    @abstractmethod
    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        """Execute a named tool belonging to this Diadem."""

    def get_tool_default_tier(self, tool_name: str) -> str:
        """Resolve per-tool policy tier from diadem.yaml manifest."""
        tools_cfg = self.manifest.get("tools", {})
        if isinstance(tools_cfg, dict) and tool_name in tools_cfg:
            entry = tools_cfg[tool_name]
            if isinstance(entry, dict) and "default_tier" in entry:
                return str(entry["default_tier"])
        policy_cfg = self.manifest.get("policy", {})
        overrides = policy_cfg.get("tool_overrides", {}) if isinstance(policy_cfg, dict) else {}
        if tool_name in overrides:
            return str(overrides[tool_name])
        return str(policy_cfg.get("default_tier", "draft_approve"))
