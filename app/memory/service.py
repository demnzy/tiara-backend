"""Unified Memory Engine: fastembed (bge-small-en-v1.5), pgvector RAG, Core Dossier, and Anti-Poisoning Live Fact Upsert."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db.models import Contact, Episode, Fact, Note, SleepInsight, Task
from app.memory.hipporag import HippoGraphService

_SLEEP_INTENT_RE = re.compile(
    r"(?i)\b(priorit|focus|status|deadlines?|upcoming|working\s+on|today|this\s+week|overview|catch\s+me\s+up)\b"
)

_QUESTION_OR_COMMAND_RE = re.compile(
    r"(?i)^(?:tiara[,:\s]+)?(?:who|what|when|where|why|how|which|can\s+you|could\s+you|would\s+you|"
    r"tell\s+me|explain|describe|summarize|list|write|draft|help\s+me|search|source|find|do\s+you)\b"
)
_EXPLICIT_TEACH_RE = re.compile(
    r"(?i)^(?:hey\s+tiara[,:\s]+)?(?:remember\s+that|update\s+(?:my\s+)?(?:fact|facts|profile|memory)\s*[:,-]?|"
    r"new\s+fact\s*[:,-]?|note\s+that|btw|by\s+the\s+way|fyi|heads\s+up)\b"
)
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had", "not",
    "are", "was", "were", "been", "currently", "now", "today", "just", "about", "tobi",
    "tiara", "user", "owner", "updated", "new", "fact", "profile",
}


def is_question_or_command(message: str) -> bool:
    s = message.strip()
    if not s:
        return True
    if _EXPLICIT_TEACH_RE.match(s):
        return False
    if s.endswith("?"):
        return True
    return bool(_QUESTION_OR_COMMAND_RE.match(s))


def is_fact_grounded_in_message(fact: str, source_message: str) -> bool:
    """Anti-self-poisoning check: extracted fact MUST share content tokens & all digits with Tobi's message."""
    src_low = source_message.lower()
    for num in re.findall(r"\d+(?:\.\d+)?", fact):
        if num not in src_low:
            return False
    toks = [t for t in re.findall(r"[a-z0-9]{3,}", fact.lower()) if t not in _STOPWORDS]
    if not toks:
        return False
    matched = sum(1 for t in toks if t in src_low)
    return matched >= 1 and (matched / len(toks)) >= 0.30


class LocalEmbedder:
    """Runs `fastembed` (BAAI/bge-small-en-v1.5, 384-dim, ~65MB RAM) with a lightweight deterministic fallback."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        self.model_name = model_name
        self.dim = dim
        self._fastembed = None
        self._tried_fastembed = False

    def _get_fastembed(self):
        if not self._tried_fastembed:
            self._tried_fastembed = True
            try:
                from fastembed import TextEmbedding

                self._fastembed = TextEmbedding(model_name=self.model_name)
            except Exception:
                self._fastembed = None
        return self._fastembed

    def embed(self, text: str) -> list[float]:
        fe = self._get_fastembed()
        if fe is not None:
            vec = next(fe.embed([text]))
            return [float(x) for x in vec]
        return self._hash_embed(text)

    async def embed_one(self, text: str) -> list[float]:
        """Async wrapper around `embed` used by semantic topic-pivot & duplicate-question guards."""
        return self.embed(text)

    def _hash_embed(self, text: str) -> list[float]:
        """Deterministic 384-dim bag-of-tokens + char-trigrams fallback (zero external downloads)."""
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
        for tok in tokens:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def cosine_similarity(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class MemoryService:
    """Unified semantic + structured memory over Facts, Notes, Contacts, and Episodes."""

    def __init__(self, settings: Settings | None = None, embedder: LocalEmbedder | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or LocalEmbedder(
            model_name=self.settings.embedding_model_name,
            dim=self.settings.embedding_dim,
        )
        self.hippo = HippoGraphService()

    async def upsert_fact(
        self,
        db: AsyncSession,
        topic_key: str,
        category: str,
        content: str,
        source: str = "owner_message",
        source_message: str | None = None,
    ) -> Fact | None:
        """Upsert a fact by topic_key with version history and optional anti-poisoning check."""
        cleaned = content.strip()
        if not cleaned:
            return None
        if source_message is not None:
            if is_question_or_command(source_message) or not is_fact_grounded_in_message(cleaned, source_message):
                return None

        emb = self.embedder.embed(f"{topic_key} {category} {cleaned}")
        res = await db.execute(select(Fact).where(Fact.topic_key == topic_key))
        existing = res.scalar_one_or_none()
        now = datetime.now(timezone.utc)

        if existing is not None:
            history = list(existing.previous_versions or [])
            if existing.content.strip() != cleaned:
                ts = existing.updated_at.strftime("%Y-%m-%d") if existing.updated_at else "prev"
                history.append(f"{ts}: {existing.content}")
            existing.category = category
            existing.content = cleaned
            existing.embedding = emb
            existing.previous_versions = history[-5:]
            existing.source = source
            existing.updated_at = now
            await self.hippo.index_item(db, f"fact:{existing.topic_key}", existing.topic_key, cleaned, self.embedder)
            await db.commit()
            await db.refresh(existing)
            return existing

        fact = Fact(
            topic_key=topic_key,
            category=category,
            content=cleaned,
            embedding=emb,
            previous_versions=[],
            source=source,
            updated_at=now,
        )
        db.add(fact)
        await self.hippo.index_item(db, f"fact:{topic_key}", topic_key, cleaned, self.embedder)
        await db.commit()
        await db.refresh(fact)
        return fact

    async def forget_fact(self, db: AsyncSession, query_or_key: str) -> Fact | None:
        """Delete a stored Fact by topic_key, slug, or best semantic/keyword match (and purge HippoGraph edges)."""
        raw = (query_or_key or "").strip()
        if not raw:
            return None
        rows = (await db.execute(select(Fact).order_by(Fact.updated_at.desc()))).scalars().all()
        if not rows:
            return None

        low = raw.lower()
        slug = re.sub(r"[^a-z0-9]+", "_", re.sub(r"(?i)^(?:my|the|about)\s+", "", low)).strip("_")
        matched = next(
            (
                f
                for f in rows
                if f.topic_key.lower() == low
                or (slug and (f.topic_key.lower() == f"personal.{slug}" or f.topic_key.lower().endswith(f".{slug}")))
            ),
            None,
        )
        if matched is None:
            q_emb = self.embedder.embed(raw)
            q_toks = [t for t in re.findall(r"[a-z0-9]{3,}", low) if t not in _STOPWORDS]
            best_score = 0.0
            for f in rows:
                doc = f"{f.topic_key} {f.content}".lower()
                sim = cosine_similarity(q_emb, getattr(f, "embedding", None))
                kw_hits = sum(1 for t in q_toks if t in doc)
                kw_ratio = (kw_hits / len(q_toks)) if q_toks else 0.0
                score = sim + 0.35 * kw_ratio
                if score > best_score and (kw_hits >= 1 or sim >= 0.55):
                    best_score = score
                    matched = f

        if matched is None:
            return None
        await self.hippo.remove_source(db, f"fact:{matched.topic_key}")
        await db.delete(matched)
        await db.commit()
        return matched

    async def seed_from_files(
        self,
        db: AsyncSession,
        facts_path: Path | None = None,
        tiers_path: Path | None = None,
    ) -> dict[str, int]:
        """Idempotently seed baseline facts & contact tiers from tiara-ml JSON exports."""
        seeded_facts = 0
        seeded_contacts = 0

        if facts_path and facts_path.exists():
            data = json.loads(facts_path.read_text(encoding="utf-8"))
            for idx, item in enumerate(data.get("facts", [])):
                key = item["key"] if isinstance(item, dict) else f"seed.{idx}"
                cat = item.get("category", "general") if isinstance(item, dict) else "general"
                txt = item["fact"] if isinstance(item, dict) else str(item)
                res = await db.execute(select(Fact).where(Fact.topic_key == key))
                if res.scalar_one_or_none() is None:
                    await self.upsert_fact(db, key, cat, txt, source="seed_profile")
                    seeded_facts += 1

        if tiers_path and tiers_path.exists():
            tiers = json.loads(tiers_path.read_text(encoding="utf-8"))
            for name, tier in tiers.items():
                res = await db.execute(select(Contact).where(Contact.name == name))
                if res.scalar_one_or_none() is None:
                    db.add(Contact(name=name, relationship_tier=str(tier), allowlisted=False))
                    seeded_contacts += 1
            await db.commit()

        return {"seeded_facts": seeded_facts, "seeded_contacts": seeded_contacts}

    async def semantic_search(
        self,
        db: AsyncSession,
        query: str,
        top_k_facts: int = 5,
        top_k_notes: int = 3,
        top_k_episodes: int = 3,
        contact_id: str | None = None,
    ) -> dict[str, list]:
        """Hybrid vector + keyword search over Facts, Notes, and Episodes."""
        q_emb = self.embedder.embed(query)
        q_toks = set(re.findall(r"[a-z0-9]{3,}", query.lower()))

        using_dense = self.embedder._get_fastembed() is not None
        min_score = 0.48 if using_dense else 0.18
        ppr_sources = await self.hippo.personalized_pagerank_sources(db, query, self.embedder)

        def _rank(rows, text_fn, k: int, ref_fn=None):
            scored = []
            for row in rows:
                txt = text_fn(row)
                sim = cosine_similarity(q_emb, getattr(row, "embedding", None))
                kw_hits = sum(1 for t in q_toks if t in txt.lower())
                ppr_boost = 0.40 * ppr_sources.get(ref_fn(row), 0.0) if (ref_fn and ppr_sources) else 0.0
                score = sim + 0.08 * kw_hits + ppr_boost
                scored.append((score, row))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [r for sc, r in scored[:k] if sc >= min_score]

        facts = (await db.execute(select(Fact))).scalars().all()
        notes = (await db.execute(select(Note))).scalars().all()
        ep_stmt = select(Episode)
        if contact_id:
            ep_stmt = ep_stmt.where(Episode.contact_id == contact_id)
        episodes = (await db.execute(ep_stmt)).scalars().all()

        return {
            "facts": _rank(facts, lambda f: f"{f.topic_key} {f.content}", top_k_facts, ref_fn=lambda f: f"fact:{f.topic_key}"),
            "notes": _rank(notes, lambda n: f"{n.title} {n.markdown_body}", top_k_notes, ref_fn=lambda n: f"note:{n.id}"),
            "episodes": _rank(episodes, lambda e: e.summary, top_k_episodes),
        }

    async def build_static_dossier(self, db: AsyncSession, max_facts: int = 6) -> str:
        """Compact, deterministic `[CORE_DOSSIER]` (~220 tokens) for Ollama KV prefix caching."""
        rows = (
            await db.execute(select(Fact).order_by(Fact.topic_key.asc()))
        ).scalars().all()
        if not rows:
            return ""
        # Prioritize core identity/academic/epistemic facts first, sorted deterministically
        priority_cats = ("identity", "education", "academics", "epistemic")
        ordered = sorted(
            rows,
            key=lambda f: (
                0 if (f.category or "").lower() in priority_cats else 1,
                f.topic_key,
            ),
        )[:max_facts]
        lines = [f"[CORE_DOSSIER: {self.settings.owner_name} — background reference only; mention only when relevant]"]
        for f in ordered:
            snippet = f.content.strip()
            if len(snippet) > 165:
                snippet = snippet[:162].rstrip() + "..."
            lines.append(f"- {snippet}")
        return "\n".join(lines)

    async def build_dynamic_context(
        self, db: AsyncSession, query: str, contact_id: str | None = None
    ) -> str:
        """Query-specific semantic details placed in the user turn (skipped on short meta-questions)."""
        q_clean = (query or "").strip()
        # Never inject random resume facts on greetings or conversational meta-questions
        if not q_clean or re.match(
            r"(?i)^(?:hi|hey|hello|yo|hmm+|huh|ok|okay|thanks|cool|nice|lol|bro|"
            r"what\s+are\s+you\s+(?:even\s+)?saying|what\s+post\s+is\s+this|why\??|explain\??)\b",
            q_clean,
        ):
            return ""
        hits = await self.semantic_search(
            db, query=q_clean, contact_id=contact_id, top_k_facts=3, top_k_notes=1, top_k_episodes=1
        )
        blocks: list[str] = []
        if _SLEEP_INTENT_RE.search(q_clean):
            insight = (
                await db.execute(
                    select(SleepInsight)
                    .where(SleepInsight.insight_type == "executive_state", SleepInsight.active.is_(True))
                    .order_by(SleepInsight.created_at.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            if insight and insight.content.strip():
                blocks.append(f"[SLEEP_INSIGHTS]\n{insight.content.strip()}")
        if hits["facts"]:
            lines = ["[RETRIEVED_DETAILS]"]
            for f in hits["facts"]:
                lines.append(f"- {f.content}")
            blocks.append("\n".join(lines))
        if hits["notes"]:
            lines = ["[RELEVANT_NOTES]"]
            for n in hits["notes"]:
                lines.append(f"- {n.title}: {n.markdown_body[:220]}")
            blocks.append("\n".join(lines))
        if hits["episodes"]:
            lines = ["[RECENT_EPISODES]"]
            for ep in hits["episodes"]:
                lines.append(f"- {ep.summary}")
            blocks.append("\n".join(lines))
        return "\n".join(blocks)

    async def build_context_block(
        self, db: AsyncSession, query: str, contact_id: str | None = None
    ) -> str:
        """Backwards-compatible combined context block."""
        static_part = await self.build_static_dossier(db)
        dynamic_part = await self.build_dynamic_context(db, query=query, contact_id=contact_id)
        return "\n".join(p for p in (static_part, dynamic_part) if p)

    async def run_sleep_time_compute(self, db: AsyncSession, llm=None) -> dict:
        """Offline Sleep-Time Compute pass:
        1. Re-indexes HippoRAG 2 knowledge graph across Facts, Notes, and pending Tasks.
        2. Optionally extracts LLM OpenIE triples on recent items.
        3. Synthesizes a compact `<160`-word `[SLEEP_INSIGHTS]` executive state brief.
        """
        facts = (await db.execute(select(Fact).order_by(Fact.updated_at.desc()))).scalars().all()
        notes = (await db.execute(select(Note).order_by(Note.created_at.desc()).limit(25))).scalars().all()
        tasks = (await db.execute(select(Task).where(Task.status == "pending").order_by(Task.due_at.asc()).limit(20))).scalars().all()

        edges_indexed = 0
        # Backfill HippoRAG graph deterministically across all items
        for f in facts:
            edges_indexed += await self.hippo.index_item(db, f"fact:{f.topic_key}", f.topic_key, f.content, self.embedder)
        for n in notes:
            extra_triples: list[tuple[str, str, str]] = []
            edges_indexed += await self.hippo.index_item(db, f"note:{n.id}", n.title, n.markdown_body, self.embedder, extra_triples=extra_triples)
        for t in tasks:
            edges_indexed += await self.hippo.index_item(db, f"task:{t.id}", t.title, f"{t.title} {t.notes or ''}", self.embedder)

        # Optional LLM OpenIE triple enrichment on up to 3 recent notes (best-effort)
        openie_added = 0
        if llm is not None:
            for n in notes[:3]:
                try:
                    raw = await llm.chat(
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Extract up to 4 factual entity-relation triples from the note. "
                                    'Output ONLY JSON: {"triples": [["EntityA", "relation", "EntityB"]]}'
                                ),
                            },
                            {"role": "user", "content": f"Title: {n.title}\n{n.markdown_body[:1000]}"},
                        ],
                        role="agent",
                        temperature=0.1,
                        max_tokens=180,
                        json_mode=True,
                        think=False,
                    )
                    parsed = json.loads(raw)
                    triples = [
                        (str(t[0]), str(t[1]), str(t[2]))
                        for t in (parsed.get("triples") or [])
                        if isinstance(t, list) and len(t) == 3
                    ]
                    if triples:
                        await self.hippo.index_item(db, f"note:{n.id}", n.title, n.markdown_body, self.embedder, extra_triples=triples)
                        openie_added += len(triples)
                except Exception:
                    continue

        # Synthesize compact executive state brief (`[SLEEP_INSIGHTS]`)
        task_lines = [f"- [{t.priority.upper()}] {t.title}" + (f" (due {t.due_at.strftime('%Y-%m-%d')})" if t.due_at else "") for t in tasks[:8]]
        note_lines = [f"- {n.title}" for n in notes[:6]]
        fact_lines = [f"- {f.content[:140]}" for f in facts[:6]]

        context_digest = (
            "Pending Tasks:\n" + ("\n".join(task_lines) or "- None")
            + "\n\nRecent Notes:\n" + ("\n".join(note_lines) or "- None")
            + "\n\nCore Facts:\n" + ("\n".join(fact_lines) or "- None")
        )

        insight_text = ""
        if llm is not None:
            try:
                insight_text = await llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are Tiara's Sleep-Time Compute module. Synthesize the owner's current operational state "
                                "in under 140 words as crisp bullet points: top priorities, potential deadline collisions, "
                                "and links between open tasks and notes. Address Tobi as 'you'. Report ONLY provided facts."
                            ),
                        },
                        {"role": "user", "content": context_digest[:3000]},
                    ],
                    role="agent",
                    temperature=0.2,
                    max_tokens=220,
                    think=True,
                )
            except Exception:
                insight_text = ""

        if not insight_text.strip():
            top_tasks = ", ".join(t.title for t in tasks[:3]) or "no pending tasks"
            top_notes = ", ".join(n.title for n in notes[:3]) or "no recent notes"
            insight_text = (
                f"- Open tasks ({len(tasks)}): {top_tasks}.\n"
                f"- Recent Vault notes ({len(notes)}): {top_notes}.\n"
                f"- Indexed graph connections: {edges_indexed} associative edges across {len(facts)} core facts."
            )

        # Deactivate prior executive_state insights and persist the fresh one
        prev_rows = (
            await db.execute(
                select(SleepInsight).where(SleepInsight.insight_type == "executive_state", SleepInsight.active.is_(True))
            )
        ).scalars().all()
        for prev in prev_rows:
            prev.active = False

        new_insight = SleepInsight(
            insight_type="executive_state",
            content=insight_text.strip(),
            metadata_json={
                "facts_indexed": len(facts),
                "notes_indexed": len(notes),
                "tasks_indexed": len(tasks),
                "edges_indexed": edges_indexed,
                "openie_triples_added": openie_added,
            },
            active=True,
        )
        db.add(new_insight)
        await db.commit()
        await db.refresh(new_insight)

        return {
            "id": new_insight.id,
            "insight": new_insight.content,
            "facts_indexed": len(facts),
            "notes_indexed": len(notes),
            "tasks_indexed": len(tasks),
            "edges_indexed": edges_indexed,
            "openie_triples_added": openie_added,
        }
