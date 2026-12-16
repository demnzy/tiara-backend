# tiara-backend

100% free, self-hosted, UI-agnostic **FastAPI** personal AI agent runtime for **Project Tiara**—engineered for an **8GB RAM (CPU-only)** cloud server.

## Architecture Highlights
- **Unified `diadem.yaml` Registry + MCP Bridge:** Native Python Diadems (`BaseDiadem`) and external **Model Context Protocol (MCP)** servers (`stdio`, `sse`, `streamable_http`) share one registry and one **3-Tier Autonomy Policy Engine** (`auto_act`, `draft_approve`, `escalate`).
- **Dual-Model Local Ollama Routing:** Routes personal proxy replies to `tobi-voice` (`tobi-voice-v4-q5_k_m.gguf`) and tool-calling/research/assistant tasks to `tiara-agent` (`tiara-agent-v4-q5_k_m.gguf`).
- **Unified `pgvector` Memory & Anti-Poisoning Live Fact Learner:** `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim, ~65 MB RAM) across `facts`, `notes`, `contacts`, and `episodes`, plus lazy-loaded `faster-whisper` (`tiny` int8) for voice notes.
- **Closed-Loop Edit-to-DPO Flywheel:** Every edited Tier 2 approval draft is automatically logged to `dpo_feedback_pairs` and exportable via `GET /v1/ml/dpo-export.jsonl`.
- **Six Built-in v1 Diadems + 4 MCP Starter Pack Templates:**
  - `waha_whatsapp` (multi-endpoint free WAHA Core `NOWEB`), `notetaker`, `tasks_calendar`, `sourcing`, `email`, `daily_briefing`
  - `mcp_github`, `mcp_fetch`, `mcp_filesystem`, `mcp_google_calendar`

## Quickstart (Local Dev & Tests)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest -v
uvicorn app.main:app --reload
```
