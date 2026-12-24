"""Rich metadata, category grouping, and setup field schemas for Diadems & MCP Bridges."""

from __future__ import annotations

from typing import Any


def field(
    key: str,
    label: str,
    *,
    kind: str = "text",
    placeholder: str = "",
    secret: bool = False,
    required: bool = False,
    default: str = "",
    helper: str = "",
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "kind": kind,
        "placeholder": placeholder,
        "secret": secret,
        "required": required,
        "default": default,
        "helper": helper,
    }


DIADEM_CATALOG: dict[str, dict[str, Any]] = {
    "waha_whatsapp": {
        "display_name": "WhatsApp (WAHA)",
        "category": "Messaging",
        "icon_key": "whatsapp",
        "accent_hex": "#16A34A",
        "default_autonomy": "draft_approve",
        "supports_qr": True,
        "config_schema": [
            field(
                "waha_tiara_url",
                "Tiara WAHA Server URL",
                kind="url",
                placeholder="http://waha-tiara:3000",
                required=True,
                helper="Dedicated self-hosted WAHA Core container for Tiara's WhatsApp line.",
            ),
            field(
                "waha_tiara_api_key",
                "Tiara WAHA API Key",
                secret=True,
                placeholder="Enter WAHA X-Api-Key",
                required=True,
            ),
            field(
                "waha_session",
                "Session Name",
                placeholder="default",
                default="default",
            ),
            field(
                "waha_personal_url",
                "Personal WAHA URL (Optional)",
                kind="url",
                placeholder="Leave blank to reuse Tiara WAHA container",
                helper="Reuses your paired Tiara WAHA session automatically if left blank.",
            ),
            field(
                "send_mode",
                "Send Privileges (Kill Switch)",
                placeholder="escalate_approve or read_only",
                default="escalate_approve",
                helper="escalate_approve = always require your Approval Card tap before sending (groups strictly blocked). read_only = block all sends.",
            ),
            field(
                "vip_draft_contacts",
                "VIP Inbound Draft Contacts (comma-separated)",
                placeholder="Mum, David, Dr. Bala",
                default="",
                helper="Inbound 1-on-1 DMs from these contacts queue an editable Draft Approval Card in your Inbox (never auto-sent).",
            ),
            field(
                "max_sends_per_hour",
                "Max Approved Sends / Hour",
                placeholder="10",
                default="10",
                helper="Anti-ban rolling hourly rate cap (daily cap is fixed at 35/day).",
            ),
        ],
    },
    "email": {
        "display_name": "Email (IMAP / SMTP)",
        "category": "Messaging",
        "icon_key": "mail",
        "accent_hex": "#C2185B",
        "default_autonomy": "draft_approve",
        "config_schema": [
            field("imap_host", "IMAP Host", placeholder="imap.gmail.com", required=True),
            field("smtp_host", "SMTP Host", placeholder="smtp.gmail.com", required=True),
            field("email_address", "Email Address", placeholder="tobi@example.com", required=True),
            field(
                "app_password",
                "App Password",
                secret=True,
                placeholder="16-char Gmail / mail app password",
                required=True,
                helper="Stored encrypted in Tiara's database; never returned in plaintext.",
            ),
        ],
    },
    "tasks_calendar": {
        "display_name": "Tasks & Deadlines",
        "category": "Productivity",
        "icon_key": "calendar",
        "accent_hex": "#D97706",
        "default_autonomy": "auto_act",
        "config_schema": [
            field("default_reminder_min", "Default Reminder (mins)", placeholder="60", default="60"),
            field("timezone", "Timezone", placeholder="Africa/Lagos", default="Africa/Lagos"),
        ],
    },
    "notetaker": {
        "display_name": "Notetaker & Vault",
        "category": "Productivity",
        "icon_key": "notebook",
        "accent_hex": "#7C3AED",
        "default_autonomy": "auto_act",
        "config_schema": [
            field("default_tag", "Default Tag", placeholder="capture", default="capture"),
        ],
    },
    "sourcing": {
        "display_name": "Web & Research Sourcing",
        "category": "Research",
        "icon_key": "globe",
        "accent_hex": "#0284C7",
        "default_autonomy": "auto_act",
        "config_schema": [
            field("max_results", "Max Sources per Query", placeholder="5", default="5"),
        ],
    },
    "signal_sniper": {
        "display_name": "Signal Sniper",
        "category": "Research",
        "icon_key": "globe",
        "accent_hex": "#A81C4B",
        "default_autonomy": "auto_act",
        "config_schema": [],
    },
    "brain_dump": {
        "display_name": "Brain Dump",
        "category": "Productivity",
        "icon_key": "layers",
        "accent_hex": "#A81C4B",
        "default_autonomy": "auto_act",
        "config_schema": [],
    },
    "google_calendar": {
        "display_name": "Google Calendar",
        "category": "Productivity",
        "icon_key": "calendar_sync",
        "accent_hex": "#A81C4B",
        "default_autonomy": "auto_act",
        "config_schema": [
            field(
                "client_secret_json",
                "Google OAuth client_secret.json",
                secret=True,
                placeholder='{"web":{"client_id":"...","client_secret":"..."}}',
                required=True,
                helper="Paste your Google Cloud OAuth Client JSON, save, then click Connect Google Calendar.",
            ),
            field(
                "calendar_id",
                "Calendar ID",
                placeholder="primary",
                default="primary",
                helper="Leave as 'primary' for your main Google Calendar.",
            ),
        ],
    },
    "daily_briefing": {
        "display_name": "Morning Briefing",
        "category": "Productivity",
        "icon_key": "sunrise",
        "accent_hex": "#EA580C",
        "default_autonomy": "auto_act",
        "config_schema": [
            field("briefing_time", "Daily Send Time (24h)", placeholder="07:30", default="07:30"),
            field("delivery_channel", "Delivery Channel", placeholder="app", default="app"),
        ],
    },
    "mcp_github": {
        "display_name": "GitHub MCP",
        "category": "MCP Bridges",
        "icon_key": "github",
        "accent_hex": "#334155",
        "default_autonomy": "draft_approve",
        "config_schema": [
            field(
                "GITHUB_PERSONAL_ACCESS_TOKEN",
                "Personal Access Token",
                secret=True,
                placeholder="ghp_...",
                required=True,
            ),
            field("default_owner", "Default GitHub Username", placeholder="demnzy", default="demnzy"),
        ],
    },
    "mcp_fetch": {
        "display_name": "Web Fetch MCP",
        "category": "MCP Bridges",
        "icon_key": "globe",
        "accent_hex": "#0284C7",
        "default_autonomy": "auto_act",
        "config_schema": [
            field("user_agent", "Custom User-Agent (Optional)", placeholder="TiaraAgent/1.0"),
        ],
    },
    "mcp_notion": {
        "display_name": "Notion MCP",
        "category": "MCP Bridges",
        "icon_key": "notion",
        "accent_hex": "#0F172A",
        "default_autonomy": "draft_approve",
        "config_schema": [
            field(
                "NOTION_API_KEY",
                "Notion Integration Token",
                secret=True,
                placeholder="ntn_...",
                required=True,
            ),
        ],
    },
    "mcp_filesystem": {
        "display_name": "Workspace Files MCP",
        "category": "MCP Bridges",
        "icon_key": "folder",
        "accent_hex": "#0D9488",
        "default_autonomy": "draft_approve",
        "config_schema": [
            field(
                "allowed_root",
                "Allowed Directory",
                placeholder="/data/notes",
                default="/data/notes",
                required=True,
            ),
        ],
    },
    "mcp_google_calendar": {
        "display_name": "Google Calendar MCP",
        "category": "MCP Bridges",
        "icon_key": "calendar_sync",
        "accent_hex": "#2563EB",
        "default_autonomy": "draft_approve",
        "config_schema": [
            field(
                "GOOGLE_CALENDAR_CREDENTIALS",
                "OAuth Credentials Path / JSON",
                secret=True,
                placeholder="/secrets/gcal_oauth.json",
                required=True,
            ),
        ],
    },
}


def build_custom_mcp_schema(transport: str) -> list[dict[str, Any]]:
    if transport == "stdio":
        return [
            field("command", "Command", placeholder="npx", required=True),
            field("args", "Arguments (space-separated)", placeholder="-y @modelcontextprotocol/server-memory"),
            field("api_key", "API Key / Env Token (Optional)", secret=True, placeholder="Optional secret token"),
        ]
    return [
        field("url", "MCP Server URL", kind="url", placeholder="https://mcp.example.com/mcp", required=True),
        field("auth_token", "Bearer / API Token (Optional)", secret=True, placeholder="Optional auth header token"),
    ]
