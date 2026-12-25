"""Unified Diadem Registry: discovers `diadem.yaml` manifests (native Python + MCP),
manages encrypted per-Diadem config, live connection tests, WAHA QR pairing, and custom MCPs."""

from __future__ import annotations

import base64
import importlib
import re
import shlex
import shutil
import socket
import time
from pathlib import Path
from typing import Any

import httpx
import yaml
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db.models import Contact, DiademConfig
from app.diadems.base import BaseDiadem, DiademContext, ToolResult, ToolSpec
from app.diadems.mcp_adapter import MCPDiademAdapter
from app.diadems.schemas import DIADEM_CATALOG, build_custom_mcp_schema
from app.diadems.secrets import decrypt_secret, encrypt_secret, is_masked, mask_secret
from app.policy.engine import AutonomyPolicyEngine, AutonomyTier

_SLUG_RE = re.compile(r"[^a-z0-9_]+")


class DiademRegistry:
    """Discovers, configures, tests, and executes native Python & MCP Diadems under 3-Tier Policy."""

    def __init__(
        self,
        settings: Settings | None = None,
        policy: AutonomyPolicyEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or AutonomyPolicyEngine()
        self.diadems: dict[str, BaseDiadem] = {}
        self.manifests: dict[str, dict[str, Any]] = {}
        self._enabled_cache: dict[str, bool] = {}
        self._settings_cache: dict[str, dict[str, Any]] = {}
        self._custom_names: set[str] = set()

    def discover_all(self, extra_dirs: list[Path] | None = None) -> list[str]:
        """Scan builtin, MCP starter pack, and optional extra directories for `diadem.yaml` manifests."""
        search_roots = [
            self.settings.builtin_diadems_dir,
            self.settings.mcp_starter_pack_dir,
        ]
        if self.settings.extra_diadems_dir:
            search_roots.append(Path(self.settings.extra_diadems_dir))
        if extra_dirs:
            search_roots.extend(extra_dirs)

        loaded: list[str] = []
        for root in search_roots:
            if not root.exists():
                continue
            for manifest_path in sorted(root.rglob("diadem.yaml")):
                manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
                name = str(manifest.get("name") or manifest_path.parent.name)
                manifest["name"] = name
                dtype = str(manifest.get("type", "python")).lower()

                if dtype == "python":
                    entrypoint = manifest.get("entrypoint", "")
                    module_path, cls_name = entrypoint.split(":", 1)
                    mod = importlib.import_module(module_path)
                    cls = getattr(mod, cls_name)
                    instance: BaseDiadem = cls(manifest=manifest)
                elif dtype == "mcp":
                    instance = MCPDiademAdapter(manifest=manifest)
                else:
                    raise ValueError(f"Unknown Diadem type {dtype!r} in {manifest_path}")

                self.diadems[name] = instance
                self.manifests[name] = manifest
                self._enabled_cache[name] = bool(manifest.get("enabled_by_default", True))
                loaded.append(name)

        return loaded

    def register_diadem(self, diadem: BaseDiadem, enabled: bool = True, is_custom: bool = False) -> None:
        """Programmatically register a Diadem instance."""
        self.diadems[diadem.name] = diadem
        self.manifests[diadem.name] = diadem.manifest
        self._enabled_cache[diadem.name] = enabled
        if is_custom:
            self._custom_names.add(diadem.name)

    async def sync_configs_to_db(self, db: AsyncSession) -> None:
        """Sync discovered Diadems with DB and rehydrate any user-created custom MCP Diadems."""
        all_rows = (await db.execute(select(DiademConfig))).scalars().all()
        rows_by_name = {r.name: r for r in all_rows}

        # 1. Rehydrate custom MCP Diadems persisted in DB
        for row in all_rows:
            sjson = dict(row.settings_json or {})
            custom_manifest = sjson.get("__custom_manifest__")
            if custom_manifest and row.name not in self.diadems:
                adapter = MCPDiademAdapter(manifest=custom_manifest)
                self.register_diadem(adapter, enabled=row.enabled, is_custom=True)
                self._settings_cache[row.name] = sjson

        # 2. Ensure all discovered Diadems exist in DB & cache their saved settings
        for name, diadem in self.diadems.items():
            row = rows_by_name.get(name)
            if row is None:
                enabled = self._enabled_cache.get(name, True)
                db.add(DiademConfig(name=name, diadem_type=diadem.diadem_type, enabled=enabled, settings_json={}))
                self._settings_cache[name] = {}
            else:
                self._enabled_cache[name] = row.enabled
                self._settings_cache[name] = dict(row.settings_json or {})
        await db.commit()

    def is_enabled(self, name: str) -> bool:
        return self._enabled_cache.get(name, False)

    def _meta_for(self, name: str) -> dict[str, Any]:
        if name in DIADEM_CATALOG:
            return DIADEM_CATALOG[name]
        manifest = self.manifests.get(name, {})
        transport = str(manifest.get("transport") or "streamable_http")
        return {
            "display_name": manifest.get("display_name") or name.replace("_", " ").title(),
            "category": manifest.get("category") or ("MCP Bridges" if manifest.get("type") == "mcp" else "Custom"),
            "icon_key": manifest.get("icon_key") or "plug",
            "accent_hex": manifest.get("accent_hex") or "#9E1B42",
            "default_autonomy": manifest.get("default_autonomy") or "draft_approve",
            "supports_qr": False,
            "config_schema": build_custom_mcp_schema(transport),
        }

    def _env_fallback(self, name: str, key: str) -> str:
        """Pull non-empty default from server Settings so pre-configured .env services show ready."""
        if name == "waha_whatsapp":
            mapping = {
                "waha_tiara_url": self.settings.waha_tiara_url,
                "waha_tiara_api_key": self.settings.waha_tiara_api_key,
                "waha_personal_url": self.settings.waha_personal_url if self.settings.waha_personal_enabled else "",
            }
            return str(mapping.get(key) or "")
        return ""

    def _decrypted_values(self, name: str) -> dict[str, str]:
        meta = self._meta_for(name)
        stored = dict((self._settings_cache.get(name) or {}).get("values") or {})
        master = self.settings.jwt_secret_key
        out: dict[str, str] = {}
        for spec in meta.get("config_schema", []):
            key = spec["key"]
            raw = stored.get(key)
            if raw is None or raw == "":
                raw = self._env_fallback(name, key) or str(spec.get("default") or "")
            elif spec.get("secret"):
                raw = decrypt_secret(str(raw), master)
            out[key] = str(raw)
        # Also include internal OAuth secrets (e.g. `refresh_token`) stored outside UI config_schema
        for key, raw in stored.items():
            if key not in out and raw:
                out[key] = decrypt_secret(str(raw), master)
        return out

    def _masked_values(self, name: str) -> dict[str, str]:
        meta = self._meta_for(name)
        plain = self._decrypted_values(name)
        out: dict[str, str] = {}
        for spec in meta.get("config_schema", []):
            key = spec["key"]
            val = plain.get(key, "")
            out[key] = mask_secret(val) if (spec.get("secret") and val) else val
        return out

    def _compute_status(self, name: str) -> tuple[str, str]:
        if not self.is_enabled(name):
            return ("disabled", "Turned off")
        meta = self._meta_for(name)
        vals = self._decrypted_values(name)
        missing = [
            spec["label"]
            for spec in meta.get("config_schema", [])
            if spec.get("required") and not vals.get(spec["key"], "").strip()
        ]
        if missing:
            return ("needs_setup", f"Needs {missing[0]}")
        diadem = self.diadems[name]
        if diadem.diadem_type == "python" and not any(s.get("required") for s in meta.get("config_schema", [])):
            return ("connected", "Built-in · Ready")
        return ("connected", "Configured")

    async def set_enabled(self, db: AsyncSession, name: str, enabled: bool) -> DiademConfig:
        if name not in self.diadems:
            raise LookupError(f"Diadem {name!r} is not registered.")
        self._enabled_cache[name] = enabled
        res = await db.execute(select(DiademConfig).where(DiademConfig.name == name))
        row = res.scalar_one_or_none()
        if row is None:
            row = DiademConfig(name=name, diadem_type=self.diadems[name].diadem_type, enabled=enabled)
            db.add(row)
        else:
            row.enabled = enabled
        await db.commit()
        await db.refresh(row)
        return row

    async def update_config(
        self,
        db: AsyncSession,
        name: str,
        *,
        config_values: dict[str, str] | None = None,
        autonomy_tier: str | None = None,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Persist encrypted per-Diadem config, preserving untouched masked secrets."""
        if name not in self.diadems:
            raise LookupError(f"Diadem {name!r} is not registered.")

        meta = self._meta_for(name)
        secret_keys = {s["key"] for s in meta.get("config_schema", []) if s.get("secret")}
        master = self.settings.jwt_secret_key

        sjson = dict(self._settings_cache.get(name) or {})
        existing_vals = dict(sjson.get("values") or {})

        if config_values is not None:
            for key, raw_val in config_values.items():
                val = str(raw_val).strip()
                if key in secret_keys:
                    if is_masked(val):
                        continue  # Keep existing encrypted secret unchanged
                    existing_vals[key] = encrypt_secret(val, master) if val else ""
                else:
                    existing_vals[key] = val
            sjson["values"] = existing_vals

        if autonomy_tier in ("auto_act", "draft_approve", "escalate"):
            sjson["autonomy_tier"] = autonomy_tier

        # Keep custom MCP adapter manifest synchronized with updated URL/command
        if name in self._custom_names and isinstance(self.diadems[name], MCPDiademAdapter):
            manifest = dict(self.manifests[name])
            plain = {
                k: (decrypt_secret(v, master) if k in secret_keys else v)
                for k, v in existing_vals.items()
            }
            if plain.get("url"):
                manifest["url"] = plain["url"]
            if plain.get("command"):
                manifest["command"] = plain["command"]
            if "args" in plain:
                manifest["args"] = shlex.split(plain["args"]) if plain["args"] else []
            sjson["__custom_manifest__"] = manifest
            self.manifests[name] = manifest
            self.diadems[name] = MCPDiademAdapter(manifest=manifest)

        if enabled is not None:
            self._enabled_cache[name] = enabled

        res = await db.execute(select(DiademConfig).where(DiademConfig.name == name))
        row = res.scalar_one_or_none()
        if row is None:
            row = DiademConfig(
                name=name,
                diadem_type=self.diadems[name].diadem_type,
                enabled=self._enabled_cache.get(name, True),
                settings_json=sjson,
            )
            db.add(row)
        else:
            row.settings_json = sjson
            if enabled is not None:
                row.enabled = enabled
        self._settings_cache[name] = sjson
        await db.commit()
        return await self.describe_diadem(name)

    async def create_custom_mcp(
        self,
        db: AsyncSession,
        *,
        display_name: str,
        description: str,
        transport: str,
        url: str = "",
        command: str = "",
        args: str = "",
        auth_token: str = "",
        category: str = "MCP Bridges",
        icon_key: str = "plug",
        autonomy_tier: str = "draft_approve",
    ) -> dict[str, Any]:
        """Dynamically register and persist a user-created MCP Bridge Diadem."""
        clean_slug = _SLUG_RE.sub("_", display_name.strip().lower()).strip("_")
        if not clean_slug:
            raise ValueError("Diadem name must contain letters or numbers.")
        name = clean_slug if clean_slug.startswith("mcp_") else f"mcp_{clean_slug}"
        if name in self.diadems:
            raise ValueError(f"A Diadem named {name!r} already exists.")
        if transport not in ("streamable_http", "sse", "stdio"):
            raise ValueError("Transport must be 'streamable_http', 'sse', or 'stdio'.")
        if transport in ("streamable_http", "sse") and not url.strip():
            raise ValueError("Server URL is required for HTTP/SSE MCP bridges.")
        if transport == "stdio" and not command.strip():
            raise ValueError("Command is required for stdio MCP bridges.")

        manifest: dict[str, Any] = {
            "name": name,
            "display_name": display_name.strip(),
            "version": "1.0.0",
            "type": "mcp",
            "transport": transport,
            "description": description.strip() or f"Custom {transport} MCP bridge",
            "category": category or "MCP Bridges",
            "icon_key": icon_key or "plug",
            "accent_hex": "#9E1B42",
            "default_autonomy": autonomy_tier,
            "url": url.strip(),
            "command": command.strip(),
            "args": shlex.split(args) if args.strip() else [],
            "enabled_by_default": True,
        }
        adapter = MCPDiademAdapter(manifest=manifest)
        self.register_diadem(adapter, enabled=True, is_custom=True)

        master = self.settings.jwt_secret_key
        enc_token = encrypt_secret(auth_token.strip(), master) if auth_token.strip() else ""
        values = (
            {"command": command.strip(), "args": args.strip(), "api_key": enc_token}
            if transport == "stdio"
            else {"url": url.strip(), "auth_token": enc_token}
        )
        sjson = {
            "__custom_manifest__": manifest,
            "autonomy_tier": autonomy_tier,
            "values": values,
        }
        self._settings_cache[name] = sjson
        db.add(DiademConfig(name=name, diadem_type="mcp", enabled=True, settings_json=sjson))
        await db.commit()
        return await self.describe_diadem(name)

    async def delete_custom_diadem(self, db: AsyncSession, name: str) -> None:
        if name not in self._custom_names:
            raise ValueError("Only custom user-added MCP Diadems can be deleted.")
        self.diadems.pop(name, None)
        self.manifests.pop(name, None)
        self._enabled_cache.pop(name, None)
        self._settings_cache.pop(name, None)
        self._custom_names.discard(name)
        res = await db.execute(select(DiademConfig).where(DiademConfig.name == name))
        row = res.scalar_one_or_none()
        if row is not None:
            await db.delete(row)
            await db.commit()

    async def test_diadem(self, name: str) -> dict[str, Any]:
        """Run a real live health / connectivity probe for a Diadem."""
        if name not in self.diadems:
            raise LookupError(f"Diadem {name!r} is not registered.")

        t0 = time.perf_counter()
        vals = self._decrypted_values(name)
        diadem = self.diadems[name]

        def done(ok: bool, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
            return {
                "ok": ok,
                "diadem": name,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": message,
                "details": details or {},
            }

        # 1. WhatsApp WAHA live probe
        if name == "waha_whatsapp":
            url = vals.get("waha_tiara_url", "").rstrip("/")
            if not url:
                return done(False, "Set your Tiara WAHA Server URL first.")
            headers = {"X-Api-Key": vals["waha_tiara_api_key"]} if vals.get("waha_tiara_api_key") else {}
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.get(f"{url}/api/sessions", headers=headers)
                if resp.status_code < 400:
                    sessions = resp.json() if resp.content else []
                    return done(True, f"WAHA reachable ({len(sessions)} session(s)).", {"sessions": len(sessions)})
                return done(False, f"WAHA returned HTTP {resp.status_code}. Check API key.")
            except Exception as exc:
                return done(False, f"Cannot reach WAHA at {url} ({exc.__class__.__name__}).")

        # 2. Email IMAP TCP probe
        if name == "email":
            host = vals.get("imap_host", "").strip()
            if not host:
                return done(False, "Enter IMAP Host and credentials first.")
            try:
                socket.create_connection((host, 993), timeout=3.5).close()
                return done(True, f"IMAP TLS port 993 reachable on {host}.")
            except Exception as exc:
                return done(False, f"Could not reach {host}:993 ({exc.__class__.__name__}).")

        # 2b. Google Calendar live OAuth2 + Calendar API v3 probe
        if name == "google_calendar":
            raw_secret = vals.get("client_secret_json", "").strip()
            refresh_tok = vals.get("refresh_token", "").strip()
            cal_id = vals.get("calendar_id", "").strip() or "primary"
            if not raw_secret:
                return done(False, "Paste your Google OAuth client_secret.json first.")
            if not refresh_tok:
                return done(False, "Saved client_secret.json — now click 'Connect Google Calendar' to sign in once.")
            try:
                from app.diadems.builtin.google_calendar.plugin import (
                    GOOGLE_CALENDAR_API,
                    fetch_access_token,
                )

                access_tok = await fetch_access_token(raw_secret, refresh_tok)
                async with httpx.AsyncClient(timeout=8.0) as client:
                    resp = await client.get(
                        f"{GOOGLE_CALENDAR_API}/calendars/{cal_id}",
                        headers={"Authorization": f"Bearer {access_tok}"},
                    )
                if resp.status_code < 400:
                    cal_summary = resp.json().get("summary") or cal_id
                    return done(True, f"Google Calendar connected ({cal_summary}).")
                return done(False, f"Google Calendar API returned HTTP {resp.status_code}.")
            except Exception as exc:
                return done(False, f"Google Calendar auth failed: {exc}")

        # 3. MCP Bridges (HTTP/SSE or stdio)
        if diadem.diadem_type == "mcp":
            manifest = self.manifests.get(name, {})
            transport = str(manifest.get("transport") or "streamable_http")
            if transport == "stdio":
                cmd = vals.get("command") or str(manifest.get("command") or "")
                resolved = shutil.which(cmd) if cmd else None
                if resolved:
                    return done(True, f"Local stdio binary found: {cmd}", {"binary": resolved})
                return done(False, f"Binary {cmd!r} not found in PATH on this server.")
            url = (vals.get("url") or str(manifest.get("url") or "")).strip()
            if not url:
                return done(False, "Set the MCP Server URL first.")
            headers = {"Authorization": f"Bearer {vals['auth_token']}"} if vals.get("auth_token") else {}
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.get(url, headers=headers)
                if resp.status_code < 500:
                    return done(True, f"MCP endpoint reachable (HTTP {resp.status_code}).")
                return done(False, f"MCP endpoint error (HTTP {resp.status_code}).")
            except Exception as exc:
                return done(False, f"Cannot reach MCP endpoint ({exc.__class__.__name__}).")

        # 4. Built-in native Python Diadems
        tools = await diadem.get_tools()
        return done(True, f"Native Diadem ready ({len(tools)} tool(s) loaded).", {"tools": len(tools)})

    async def get_waha_qr(self) -> dict[str, Any]:
        """Inspect WAHA Tiara session status and fetch QR PNG (base64) if awaiting phone scan."""
        vals = self._decrypted_values("waha_whatsapp")
        url = vals.get("waha_tiara_url", "").rstrip("/")
        session = vals.get("waha_session") or "default"
        if not url:
            return {"reachable": False, "session_status": "UNCONFIGURED", "message": "Enter your WAHA Server URL first."}
        headers = {"X-Api-Key": vals["waha_tiara_api_key"]} if vals.get("waha_tiara_api_key") else {}
        try:
            import asyncio

            async with httpx.AsyncClient(timeout=12.0) as client:
                s_resp = await client.get(f"{url}/api/sessions/{session}", headers=headers)
                if s_resp.status_code == 404:
                    await client.post(
                        f"{url}/api/sessions/start",
                        json={"name": session},
                        headers=headers,
                    )
                    await asyncio.sleep(2.0)
                    s_resp = await client.get(f"{url}/api/sessions/{session}", headers=headers)
                if s_resp.status_code >= 400:
                    return {
                        "reachable": True,
                        "session_status": "NOT_STARTED",
                        "qr_base64": None,
                        "message": f"WAHA is online, but session '{session}' returned HTTP {s_resp.status_code}.",
                    }
                data = s_resp.json() if s_resp.content else {}
                st = str(data.get("status") or "UNKNOWN")
                if st in ("STOPPED", "FAILED"):
                    # If session failed (e.g. unlinked from phone or stale creds), logout/reset & start fresh with NOWEB full_sync
                    if st == "FAILED":
                        await client.post(f"{url}/api/sessions/{session}/logout", headers=headers)
                        await asyncio.sleep(1.0)
                    start_cfg: dict[str, Any] = {
                        "name": session,
                        "config": {
                            "noweb": {"store": {"enabled": True, "full_sync": True}},
                            "webhooks": [
                                {
                                    "url": "http://backend:8000/v1/webhooks/waha/personal",
                                    "events": ["message"],
                                    **(
                                        {"hmac": {"key": self.settings.waha_webhook_secret}}
                                        if self.settings.waha_webhook_secret
                                        else {}
                                    ),
                                }
                            ],
                        },
                    }
                    await client.put(f"{url}/api/sessions/{session}", json={"config": start_cfg["config"]}, headers=headers)
                    await client.post(f"{url}/api/sessions/{session}/restart", headers=headers)
                    for _ in range(6):
                        await asyncio.sleep(1.5)
                        s_resp = await client.get(f"{url}/api/sessions/{session}", headers=headers)
                        data = s_resp.json() if s_resp.content else {}
                        st = str(data.get("status") or "UNKNOWN")
                        if st in ("SCAN_QR_CODE", "WORKING"):
                            break
                qr_b64 = None
                if st == "SCAN_QR_CODE":
                    qr_resp = await client.get(
                        f"{url}/api/{session}/auth/qr",
                        headers={**headers, "Accept": "image/png"},
                    )
                    if qr_resp.status_code == 200 and qr_resp.content:
                        qr_b64 = base64.b64encode(qr_resp.content).decode("ascii")
                return {
                    "reachable": True,
                    "session_status": st,
                    "qr_base64": qr_b64,
                    "message": "Scan QR in WhatsApp -> Linked Devices" if qr_b64 else f"Session status: {st}",
                }
        except Exception as exc:
            return {
                "reachable": False,
                "session_status": "OFFLINE",
                "message": f"WAHA container not reachable at {url} ({exc.__class__.__name__}). Start docker-compose to pair.",
            }

    async def describe_diadem(self, name: str) -> dict[str, Any]:
        diadem = self.diadems[name]
        meta = self._meta_for(name)
        status_code, status_detail = self._compute_status(name)
        sjson = self._settings_cache.get(name) or {}
        autonomy = str(sjson.get("autonomy_tier") or meta.get("default_autonomy") or "draft_approve")
        tools_list: list[dict[str, str]] = []
        if diadem.diadem_type == "python":
            try:
                tools_list = [
                    {
                        "name": t.name,
                        "description": t.description,
                        "default_tier": getattr(t.default_tier, "value", str(t.default_tier)),
                    }
                    for t in await diadem.get_tools()
                ]
            except Exception:
                tools_list = []
        return {
            "name": name,
            "display_name": meta["display_name"],
            "version": diadem.version,
            "type": diadem.diadem_type,
            "category": meta["category"],
            "icon_key": meta["icon_key"],
            "accent_hex": meta["accent_hex"],
            "description": diadem.description,
            "enabled": self.is_enabled(name),
            "status": status_code,
            "status_detail": status_detail,
            "autonomy_tier": autonomy,
            "supports_qr": bool(meta.get("supports_qr", False)),
            "is_custom": name in self._custom_names,
            "config_schema": meta.get("config_schema", []),
            "config_values": self._masked_values(name),
            "tools": tools_list,
        }

    async def list_diadems(self) -> list[dict[str, Any]]:
        return [await self.describe_diadem(name) for name in self.diadems]

    async def list_active_tools(self) -> list[ToolSpec]:
        tools: list[ToolSpec] = []
        for name, diadem in self.diadems.items():
            if not self.is_enabled(name):
                continue
            try:
                tools.extend(await diadem.get_tools())
            except Exception:
                continue
        return tools

    async def infer_diadem_semantically(
        self, query: str, embedder: Any, threshold: float = 0.62, margin: float = 0.03
    ) -> str | None:
        """Zero-hardcoding neural semantic router over every enabled Diadem's live manifest & tools.
        Generalizes naturally to any phrasing AND automatically routes to newly installed custom MCP Diadems."""
        import math

        if not query or len(query.split()) < 3:
            return None

        def _cos(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(y * y for y in b)) or 1.0
            return dot / (na * nb)

        cache: dict[str, list[float]] = getattr(self, "_diadem_vec_cache", {})
        q_vec = embedder.embed(query)
        scored: list[tuple[float, str]] = []

        for name, diadem in self.diadems.items():
            if not self.is_enabled(name) or name == "brain_dump":
                continue
            vec = cache.get(name)
            if vec is None:
                try:
                    tools = await diadem.get_tools()
                except Exception:
                    tools = []
                doc = f"{name.replace('_', ' ')}: {diadem.description}. " + " ".join(
                    f"{t.name.replace('_', ' ')}: {t.description}" for t in tools
                )
                vec = embedder.embed(doc)
                cache[name] = vec
            scored.append((_cos(q_vec, vec), name))

        self._diadem_vec_cache = cache
        if not scored:
            return None
        scored.sort(key=lambda x: x[0], reverse=True)
        top_score, top_name = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        if top_score >= threshold and (top_score - second_score) >= margin:
            return top_name
        return None

    async def retrieve_relevant_tool_specs(
        self,
        query: str,
        embedder: Any,
        *,
        top_k: int = 8,
        diadem_filter: str | None = None,
        exclude_diadems: set[str] | None = None,
    ) -> list[ToolSpec]:
        """Cached semantic + lexical Top-K tool retriever across all enabled Diadems.
        Automatically includes companion Read-Before-Write tools (e.g. `search_contacts` with `send_personal_reply`,
        `list_events` with `create_event`) so an 8B ReAct agent always has the verification tools it needs."""
        all_tools = await self.list_active_tools()
        if diadem_filter:
            all_tools = [t for t in all_tools if t.diadem_name == diadem_filter]
        if exclude_diadems:
            all_tools = [t for t in all_tools if t.diadem_name not in exclude_diadems]
        if not all_tools:
            return []

        import math

        def _cos(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(y * y for y in b)) or 1.0
            return dot / (na * nb)

        cache: dict[str, list[float]] = getattr(self, "_tool_vec_cache", {})
        q_low = query.lower()
        q_tokens = set(re.findall(r"[a-z]{3,}", q_low))
        q_emb = embedder.embed(query)
        scored: list[tuple[float, ToolSpec]] = []
        by_full: dict[str, ToolSpec] = {t.full_name: t for t in all_tools}

        for tool in all_tools:
            key = tool.full_name
            vec = cache.get(key)
            doc = f"{tool.diadem_name.replace('_', ' ')} {tool.name.replace('_', ' ')} {tool.description}"
            if vec is None:
                vec = embedder.embed(doc)
                cache[key] = vec
            sim = _cos(q_emb, vec)
            doc_low = doc.lower()
            hits = sum(1 for tok in q_tokens if tok in doc_low)
            kw_bonus = min(0.35, 0.14 * hits)
            scored.append((sim + kw_bonus, tool))

        self._tool_vec_cache = cache
        scored.sort(key=lambda x: x[0], reverse=True)
        # Do not let daily_briefing.compile_briefing crowd out focused single-Diadem reads unless explicitly asked
        wants_briefing = bool(
            re.search(r"\b(brief(?:ing)?|my\s+day|overview|morning|summary\s+of\s+(?:my\s+)?day|prioritized\s+plan|all\s+at\s+once)\b", q_low)
        )
        if not wants_briefing and not diadem_filter:
            adjusted: list[tuple[float, ToolSpec]] = []
            for sc, tool in scored:
                adjusted.append((sc - (0.28 if tool.full_name == "daily_briefing.compile_briefing" else 0.0), tool))
            adjusted.sort(key=lambda x: x[0], reverse=True)
            scored = adjusted
        chosen: list[ToolSpec] = [t for _, t in scored[:top_k]]
        chosen_names = {t.full_name for t in chosen}

        # Companion Read-Before-Write pairing so the ReAct agent can always verify before mutating
        companions: dict[str, list[str]] = {
            "waha_whatsapp.send_personal_reply": ["waha_whatsapp.search_contacts", "waha_whatsapp.read_chat_history"],
            "google_calendar.create_event": ["google_calendar.list_events"],
            "google_calendar.update_event": ["google_calendar.list_events"],
            "google_calendar.delete_event": ["google_calendar.list_events"],
            "email.reply_to_email": ["email.list_unread", "email.search_emails"],
            "email.send_email": ["email.search_emails"],
            "tasks_calendar.update_task": ["tasks_calendar.list_tasks"],
            "tasks_calendar.complete_task": ["tasks_calendar.list_tasks"],
            "tasks_calendar.delete_task": ["tasks_calendar.list_tasks"],
            "notetaker.delete_note": ["notetaker.search_notes"],
            "notetaker.append_to_note": ["notetaker.search_notes"],
            "notetaker.update_note": ["notetaker.search_notes"],
        }
        for name in list(chosen_names):
            for comp in companions.get(name, ()):
                if comp not in chosen_names and comp in by_full:
                    chosen.append(by_full[comp])
                    chosen_names.add(comp)

        return chosen[: max(top_k + 2, 10)]

    async def should_route_to_agent_semantically(
        self,
        query: str,
        embedder: Any,
        *,
        threshold: float = 0.56,
    ) -> bool:
        """Fast (<2ms cached) semantic check: does `query` align strongly with ANY active tool?
        Enables innate natural-language intent detection across single OR multi-domain prompts
        without depending on rigid keywords or slash commands."""
        q = (query or "").strip()
        if not q or len(q.split()) < 3:
            return False
        all_tools = [t for t in await self.list_active_tools() if t.diadem_name != "brain_dump"]
        if not all_tools:
            return False

        import math

        def _cos(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(y * y for y in b)) or 1.0
            return dot / (na * nb)

        cache: dict[str, list[float]] = getattr(self, "_tool_vec_cache", {})
        q_emb = embedder.embed(q)
        best = 0.0
        for tool in all_tools:
            vec = cache.get(tool.full_name)
            if vec is None:
                doc = f"{tool.diadem_name.replace('_', ' ')} {tool.name.replace('_', ' ')} {tool.description}"
                vec = embedder.embed(doc)
                cache[tool.full_name] = vec
            sim = _cos(q_emb, vec)
            if sim > best:
                best = sim
        self._tool_vec_cache = cache
        return best >= threshold

    async def retrieve_relevant_tools(
        self,
        query: str,
        embedder: Any,
        *,
        top_k: int = 4,
        diadem_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic + lexical tool retriever returning OpenAI/Ollama `tools` schemas for top-K Diadem tools."""
        chosen = await self.retrieve_relevant_tool_specs(
            query=query,
            embedder=embedder,
            top_k=top_k,
            diadem_filter=diadem_filter,
        )
        return [
            {
                "type": "function",
                "function": {
                    "name": f"{t.diadem_name}__{t.name}",
                    "description": t.description,
                    "parameters": t.input_schema or {"type": "object", "properties": {}},
                },
            }
            for t in chosen
        ]

    async def execute_with_policy(
        self,
        full_tool_name: str,
        args: dict[str, Any],
        ctx: DiademContext,
        draft_text: str = "",
        context_messages: list[dict] | None = None,
        confidence: float = 0.92,
        contact: Contact | None = None,
        is_owner_initiated: bool = True,
    ) -> dict[str, Any]:
        """Run any native Python or MCP tool through the 3-Tier Autonomy Policy Engine."""
        if "." not in full_tool_name:
            raise ValueError(f"Tool name must be '<diadem>.<tool>', got {full_tool_name!r}")
        diadem_name, tool_name = full_tool_name.split(".", 1)
        if diadem_name not in self.diadems:
            raise LookupError(f"Unknown Diadem {diadem_name!r}")
        if not self.is_enabled(diadem_name):
            return {"status": "disabled", "error": f"Diadem {diadem_name!r} is disabled."}

        diadem = self.diadems[diadem_name]
        tool_manifest_tier = diadem.get_tool_default_tier(tool_name)
        sjson = self._settings_cache.get(diadem_name) or {}
        override_tier = sjson.get("autonomy_tier")
        is_read_only = (
            tool_name.startswith(("list_", "get_", "search_", "check_", "fetch_", "compile_", "summarize_", "read_"))
            or tool_name in ("draft_reply_suggestion", "web_search", "calculate", "date_info")
        )
        # Read-only tools stay auto_act unless Escalate; mutating/write tools ALWAYS obey user's Autonomy Policy
        if is_read_only and tool_manifest_tier == "auto_act" and override_tier != "escalate":
            default_tier = AutonomyTier.AUTO_ACT
        elif override_tier in ("auto_act", "draft_approve", "escalate"):
            default_tier = AutonomyTier(override_tier)
        else:
            default_tier = tool_manifest_tier
        decision = self.policy.evaluate(
            tool_default_tier=default_tier,
            content_text=draft_text or str(args),
            confidence=confidence,
            contact=contact,
            is_owner_initiated=is_owner_initiated,
            tool_name=full_tool_name,
        )

        if decision.tier == AutonomyTier.AUTO_ACT:
            result: ToolResult = await diadem.execute_tool(tool_name, args, ctx)
            return {
                "status": "executed",
                "tier": decision.tier.value,
                "result": result.__dict__,
            }

        approval = await self.policy.queue_approval(
            db=ctx.db,
            diadem_name=diadem_name,
            tool_name=tool_name,
            tool_args=args,
            draft_text=draft_text,
            context_messages=context_messages or [],
            decision=decision,
        )
        if ctx.event_bus is not None:
            await ctx.event_bus.broadcast(
                {
                    "type": "approval_required",
                    "approval_id": approval.id,
                    "short_code": approval.short_code,
                    "diadem": diadem_name,
                    "tool": tool_name,
                    "risk_tier": approval.risk_tier,
                    "draft_text": approval.draft_text,
                    "reason": approval.reason,
                }
            )
        return {
            "status": "queued_for_approval",
            "tier": decision.tier.value,
            "approval_id": approval.id,
            "short_code": approval.short_code,
            "reason": decision.reason,
        }
