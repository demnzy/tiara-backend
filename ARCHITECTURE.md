# Project Tiara — System Architecture

> **100% Self-Hosted, Zero-API-Cost Personal AI Chief of Staff**
> Running custom fine-tuned local 8B models (`tiara-agent-v6-8b` + `tobi-voice`) on a single 16 GB RAM CPU-only EC2 (`m7i.xlarge`) with Multi-Step Parallel + Sequential ReAct Orchestration, 3-Tier Autonomy Policy Engine, Hybrid HippoRAG 2 + pgvector Memory, 100% Automated Reflexion Self-Learning, and Ambient Cross-Platform Surfaces (Flutter Android Overlay, Flutter Web, Chrome MV3 Side Panel).

---

## 1. High-Level System Topology

```mermaid
flowchart LR
    subgraph Surfaces["Ambient Surfaces (Zero-Friction Capture & Control)"]
        APP["Flutter Mobile & Web App\n(Android Floating Crown Orb +\nAlarmManager Reminders)"]
        EXT["Chrome MV3 Side Panel\n(Highlight-to-Quote +\nEphemeral Screen Context)"]
        DEMO["Glass-Box Judge Sandbox\n(/demo · Isolated In-Memory State)"]
    end

    subgraph Core["FastAPI Orchestrator & Agent Loop v2 (app/orchestrator/)"]
        GATE["Fast-Path & Safety Gate\n(@g.us Block · Bulk-Delete Block ·\nPrompt-Injection Shield)"]
        REACT["Multi-Step ReAct Engine\n(Parallel asyncio.gather +\nSequential Chaining · 6 Steps)"]
        RBW["Read-Before-Write Guards\n(WhatsApp Fuzzy Contacts ·\nTask/Note UUIDs · Calendar Overlap)"]
        POLICY["3-Tier Autonomy Policy Engine\n(Auto-Act · Draft-Approve · Escalate)"]
        REFLEX["100% Automated Reflexion\n(0ms Shadow Auditor · Implicit Correction ·\nAgentLesson Store · Auto-DPO Harvest)"]
    end

    subgraph Brain["Local Dual-Model Ollama + Hybrid Memory"]
        LLM["tiara-agent-v6-8b (Qwen3-8B)\n+ tobi-voice (LoRA)\n(KV-Prefix-Cache Split · think=False)"]
        MEM["PostgreSQL + pgvector\n+ HippoRAG 2 Entity Graph\n+ Redis/ARQ Sleep-Time Compute"]
    end

    subgraph Diadems["10 Native Python Diadems + MCP Bridge"]
        D1["WhatsApp (WAHA NOWEB)\nEmail (IMAP/SMTP)\nGoogle Calendar (OAuth2)"]
        D2["Tasks & Deadlines · Notetaker Vault\nWeb Sourcing (+FX/Weather)\nSignal Sniper · Utils Math/WAT Clock"]
    end

    Surfaces -->|SSE /v1/chat/stream| GATE --> REACT
    REACT <--> RBW
    REACT <--> POLICY
    REACT <--> LLM
    REACT <--> MEM
    POLICY --> Diadems
    REACT -.->|Async 0ms Shadow Eval| REFLEX
    REFLEX -->|Injects Top-3 Lessons <2ms| REACT
    REFLEX -->|Auto-Logs DPO Pairs| MEM
```

---

## 2. Core Engineering Innovations

### 2.1 Multi-Step Parallel + Sequential ReAct Engine (`app/orchestrator/agent_loop.py`)
Designed specifically to make a **local 8B model on 4-vCPU EC2** perform reliably like a frontier agent:
- **Cached Top-K Semantic Tool Pruning (`fastembed` `BAAI/bge-small-en-v1.5`):** Instead of bloating an 8B context window with 30+ raw JSON schemas, `DiademRegistry.retrieve_relevant_tool_specs` embeds tool manifests once (`< 2ms` lookup) and injects only the top ~8 compact 1-line tool signatures, automatically pairing **companion Read-Before-Write tools** (e.g., `send_personal_reply` always pairs `search_contacts`; `create_event` always pairs `list_events`).
- **Parallel + Sequential Execution:** Supports concurrent read batches (`{"action": "tools", "calls": [...]}` executed via `asyncio.gather`) alongside sequential multi-step chaining (up to 6 steps), cutting multi-source queries by ~3× on CPU.
- **Resumable `ask_user` Interrupts (`FollowUpSession`):** Mid-loop clarifications persist the entire ReAct scratchpad, prior observations, UI cards, and Approval Cards in PostgreSQL (with `fastembed` cosine `>= 0.82` anti-noodling and auto-promotion of clarifying responses), so 1-word answers like `"pamify"` or `"1"` resume the exact same scratchpad seamlessly.
- **Deterministic Read-Before-Write & Honesty Guards:**
  - *Hallucinated-Action Guard:* Rejects any Step 1 `respond` claiming `"I've set / sent / saved / moved..."` while `called_tools` is empty, forcing a real tool call.
  - *WhatsApp Contact Guard:* Intercepts unresolved names before queueing an approval card, runs apostrophe/emoji-normalized fuzzy ranking across `/api/contacts/all` + 200 chats + local DB, and presents Top-5 disambiguation chips.
  - *Hard Safety Locks:* Pre-flight `0ms` refusal for `@g.us` group sends, bulk deletes (`"delete all my tasks"`), and prompt-injection extraction attempts.

### 2.2 3-Tier Autonomy Policy Engine & Edit-to-DPO (`app/policy/engine.py`)
Every tool execution passes through deterministic policy tiers:
- **Tier 1 (`auto_act`):** Safe read-only tools and internal workspace captures (Tasks, Vault notes, Weather, Calculator).
- **Tier 2 (`draft_approve`):** External or mutating actions (Google Calendar writes, Email sends, WhatsApp personal replies) pause and emit an interactive **Approval Card** (`Approve`, `Edit & Approve`, `Reject`).
- **Tier 3 (`escalate`):** High-risk actions or hard-locked tools (`waha_whatsapp.send_personal_reply` can *never* auto-act, and `@g.us` group chats are permanently blocked).
- **Closed-Loop Edit-to-DPO:** Whenever the owner edits any draft before approving, Tiara strips transport headers and logs `(prompt, rejected_draft, chosen_edited_reply)` into `dpo_feedback_pairs` to continuously refine future LoRA/DPO checkpoints.

### 2.3 100% Automated Reflexion Self-Learning (`app/learning/evaluator.py`)
```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator + ReAct v2
    participant E as Shadow Evaluator (Async 0ms)
    participant DB as AgentLesson + DPO Store

    U->>O: Turn N (Message + History)
    O->>DB: Retrieve Top-3 AgentLessons (<2ms fastembed)
    O->>U: Streamed Grounded Reply (SSE)
    O-->>E: Fire-and-forget post-turn audit
    E->>E: 1. Deterministic Check (hallucinated action / leaks / 3rd-person)<br/>2. Implicit User-Correction Detector (Turn N+1 pushback)<br/>3. Independent Critic (distills 1-line lesson_rule + better_reply)
    E->>DB: Upsert/Reinforce AgentLesson (cosine >= 0.85) + Log DPOFeedbackPair
```
- **Zero-latency impact** on live turns (`asyncio.create_task` with isolated DB session).
- **Immediate behavioral adaptation:** Relevant lessons are semantically retrieved into `[LEARNED_LESSONS]` on the very next turn (`GET /v1/learning/lessons`, `GET /v1/learning/stats`).

### 2.4 Hybrid Memory & Ephemeral Surface Quarantine (`app/memory/service.py`)
- **KV-Prefix-Cache-Friendly Split:** Static `[CORE_DOSSIER]` stays byte-identical in `system` so Ollama reuses its KV cache across turns, while dynamic `[RETRIEVED_DETAILS]` (pgvector + HippoRAG 2 Personalized PageRank graph) and `[ACTIVE_SCREEN_CONTEXT]` are injected right before the user message.
- **Strict Memory Quarantine:** Ephemeral Chrome/Android screen context and inbound WhatsApp messages are strictly isolated from permanent personal facts (`Fact`), preventing third-party conversations from poisoning owner memory.

---

## 3. Verified Benchmarks & Test Coverage

| Suite | Result | Notes |
| :--- | :---: | :--- |
| **Backend Automated E2E (`pytest`)** | **55+ passing, 0 failed** | Covers Agent Loop v2, parallel tools, multi-turn continuity, safety locks, Reflexion evaluator, and Judge Sandbox. |
| **Live Frontier Benchmark (`v6_8b_live` on EC2)** | **100% Multi-Hop Recall · 100% Tool Precision · 0 Fabrications** | Tested across 3 honesty traps, weight-baked personal recall, and zero-hallucination URL/voice checks. |
| **Flutter Mobile/Web (`flutter analyze` / `test`)** | **0 analyzer issues · 4/4 tests passing** | Signed Android ARM64 APK (`v1.1.2`) + Web + Chrome MV3 Extension. |

---

## 4. Judge Live Demo Instructions

1. Open **`https://t.autaenergy.com/demo`** (zero login required; 100% isolated from private data).
2. Click any of the 6 preset showcase chips (or type your own multi-step request) and watch the **Glass-Box Inspector** on the right:
   - **Live Trace:** Watch parallel tool batches, Read-Before-Write guards, and `0ms` safety blocks fire live.
   - **Approvals & DPO:** Edit a queued WhatsApp/Calendar draft and click **Edit & Approve (Log DPO)** to watch a live DPO pair get captured.
   - **Reflexion Lessons:** Send a correction (`"No, I meant keep replies under 2 sentences"`) and watch a new `AgentLesson` appear immediately and apply on the next turn.
