"""Generic MCP (Model Context Protocol) Client Bridge Adapter for Project Tiara Diadems.

Allows ANY free community or custom MCP server (`stdio`, `sse`, `streamable_http`)
to plug directly into Tiara via a `diadem.yaml` manifest, with every discovered tool
automatically wrapped by Tiara's 3-Tier Autonomy Policy Engine.
"""

from __future__ import annotations

import os
from typing import Any

from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec


class MCPDiademAdapter(BaseDiadem):
    """Wraps an external MCP server as a first-class Tiara Diadem."""

    diadem_type = "mcp"

    def __init__(self, manifest: dict[str, Any]) -> None:
        super().__init__(manifest=manifest)
        self.mcp_cfg: dict[str, Any] = manifest.get("mcp", {})
        self._cached_tools: list[ToolSpec] | None = None

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for var in self.mcp_cfg.get("env_passthrough", []):
            if var in os.environ:
                env[var] = os.environ[var]
        for k, v in self.mcp_cfg.get("env", {}).items():
            env[str(k)] = str(v)
        return env

    async def _with_session(self, fn):
        """Open a scoped MCP client session using the transport declared in diadem.yaml."""
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:
            raise RuntimeError(
                "The `mcp` Python SDK is not installed. Run `pip install -e .[mcp]` to enable MCP Diadems."
            ) from exc

        transport = str(self.mcp_cfg.get("transport", "stdio")).lower()

        if transport == "stdio":
            command = str(self.mcp_cfg.get("command", ""))
            args = [str(a) for a in self.mcp_cfg.get("args", [])]
            if not command:
                raise ValueError(f"MCP Diadem {self.name!r} missing `mcp.command` for stdio transport.")
            params = StdioServerParameters(command=command, args=args, env=self._build_env())
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    return await fn(session)

        if transport in ("sse", "streamable_http"):
            url = str(self.mcp_cfg.get("url", ""))
            if not url:
                raise ValueError(f"MCP Diadem {self.name!r} missing `mcp.url` for {transport} transport.")
            if transport == "sse":
                from mcp.client.sse import sse_client

                async with sse_client(url=url, headers=self.mcp_cfg.get("headers")) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        return await fn(session)
            else:
                from mcp.client.streamable_http import streamablehttp_client

                async with streamablehttp_client(url=url, headers=self.mcp_cfg.get("headers")) as (
                    read_stream,
                    write_stream,
                    _,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        return await fn(session)

        raise ValueError(f"Unsupported MCP transport {transport!r} for Diadem {self.name!r}.")

    async def get_tools(self) -> list[ToolSpec]:
        if self._cached_tools is not None:
            return self._cached_tools

        async def _discover(session):
            resp = await session.list_tools()
            specs: list[ToolSpec] = []
            for t in resp.tools:
                specs.append(
                    ToolSpec(
                        diadem_name=self.name,
                        name=t.name,
                        description=getattr(t, "description", "") or "",
                        input_schema=getattr(t, "inputSchema", {}) or {},
                        default_tier=self.get_tool_default_tier(t.name),
                    )
                )
            return specs

        self._cached_tools = await self._with_session(_discover)
        return self._cached_tools

    async def execute_tool(
        self, tool_name: str, args: dict[str, Any], ctx: DiademContext
    ) -> ToolResult:
        async def _call(session):
            res = await session.call_tool(tool_name, arguments=args)
            blocks = []
            for item in getattr(res, "content", []) or []:
                txt = getattr(item, "text", None)
                if txt is not None:
                    blocks.append(txt)
                else:
                    blocks.append(str(item))
            joined = "\n".join(blocks).strip()
            is_err = bool(getattr(res, "isError", False))
            return ToolResult(
                ok=not is_err,
                data={"raw_output": joined},
                summary=joined[:400],
                error=joined if is_err else None,
            )

        try:
            return await self._with_session(_call)
        except Exception as exc:
            return ToolResult(ok=False, error=str(exc))
