"""HippoRAG 2-lite associative memory graph using OpenIE/entity triples + Personalized PageRank (PPR).

Inspired by hippocampal indexing theory: maps query entity cues onto `KnowledgeNode`s and
runs sparse power-iteration PPR over `KnowledgeEdge`s in <15ms to surface 2-hop & 3-hop
connections (e.g., `Dr. Bala -> TerraSense -> INA128`) missed by flat cosine vector search.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import math
import re
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeEdge, KnowledgeNode

_ENTITY_STOPWORDS = {
    "the", "this", "that", "these", "those", "when", "where", "which", "while", "with",
    "from", "into", "over", "under", "after", "before", "about", "across", "using", "used",
    "strict", "currently", "worked", "built", "also", "core", "note", "notes", "task", "tasks",
    "fact", "facts", "personal", "general", "update", "project", "projects", "awards", "skills",
    "work", "leadership", "education", "academics", "identity", "epistemic", "rule", "honesty",
    "does", "not", "are", "was", "were", "have", "has", "had", "for", "and", "but", "you", "your",
    "summary", "details", "source", "here", "there", "then", "than", "some", "more", "most",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "january", "february", "march", "april", "june", "july", "august", "september", "october", "november", "december",
    "present", "global", "remote", "student", "students", "state", "challenge", "team",
}

# Match titled names (Dr. Bala, Prof. Adeyemi), multi-word proper nouns (ETH Zurich, PyTorch Nigeria),
# hyphenated/uppercase technical tokens (ARES-MAP, INA128, ESP32, FUTMinna, CGPA), or CamelCase names (TerraSense, BuildHub).
_ENTITY_PATTERN = re.compile(
    r"\b(?:(?:Dr|Prof|Mr|Mrs|Ms)\.\s+[A-Z][a-z]{2,}"
    r"|[A-Z][A-Za-z0-9]+(?:[-_][A-Z0-9][A-Za-z0-9]+)+"
    r"|[A-Z][a-z]+[A-Z][A-Za-z0-9]*"
    r"|[A-Z]{2,}[0-9]+[A-Za-z0-9]*"
    r"|[A-Z]{3,}"
    r"|[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,2})\b"
)


def _normalize_key(entity: str) -> str:
    clean = re.sub(r"\s+", " ", entity.strip().lower())
    clean = re.sub(r"[^a-z0-9.\- ]+", "", clean).strip(" .-")
    return clean[:150]


def _cosine(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class HippoGraphService:
    """Lightweight PostgreSQL/SQLite-backed HippoRAG 2 knowledge graph with in-memory PPR."""

    def extract_entities(self, text: str) -> list[str]:
        if not text:
            return []
        seen: dict[str, str] = {}
        for m in _ENTITY_PATTERN.finditer(text):
            raw = m.group(0).strip(" .,-:;()[]")
            # Drop single-word leading stopwords
            parts = raw.split()
            if len(parts) == 1 and parts[0].lower() in _ENTITY_STOPWORDS:
                continue
            # Trim leading stopword from multi-word matches like "When TerraSense"
            while parts and parts[0].lower() in _ENTITY_STOPWORDS:
                parts.pop(0)
            if not parts:
                continue
            cleaned = " ".join(parts)
            key = _normalize_key(cleaned)
            if len(key) < 3 or key in _ENTITY_STOPWORDS:
                continue
            if key not in seen:
                seen[key] = cleaned
        return list(seen.values())[:24]

    def extract_entities_and_triples_fast(self, title: str, text: str) -> list[tuple[str, str, str]]:
        """Extract deterministic associative triples from a Fact, Note, or Task."""
        title_clean = (title or "").replace("_", " ").replace(".", " ").strip()
        anchor_entities = self.extract_entities(title_clean)
        body_entities = self.extract_entities(text or "")

        all_ents: list[str] = []
        seen_keys: set[str] = set()
        for e in anchor_entities + body_entities:
            k = _normalize_key(e)
            if k and k not in seen_keys:
                seen_keys.add(k)
                all_ents.append(e)

        if len(all_ents) < 2:
            return []

        triples: list[tuple[str, str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()

        def _add(a: str, rel: str, b: str) -> None:
            ka, kb = _normalize_key(a), _normalize_key(b)
            if not ka or not kb or ka == kb:
                return
            pair = (min(ka, kb), max(ka, kb))
            if pair in seen_pairs:
                return
            seen_pairs.add(pair)
            triples.append((a, rel, b))

        # Anchor title entities to body entities
        for anchor in anchor_entities[:2]:
            for ent in all_ents:
                _add(anchor, "associated_with", ent)

        # Sentence-level co-occurrence triples (connects `Dr. Bala -> TerraSense` and `TerraSense -> INA128`)
        for sent in re.split(r"(?<=[.!?;\n])\s+", text or ""):
            s_ents = self.extract_entities(sent)
            for i in range(len(s_ents)):
                for j in range(i + 1, min(len(s_ents), i + 5)):
                    _add(s_ents[i], "associated_with", s_ents[j])

        # Fallback: connect first entity across document to peers if nothing co-occurred
        if not triples and len(all_ents) >= 2:
            lead = all_ents[0]
            for peer in all_ents[1:8]:
                _add(lead, "associated_with", peer)

        return triples[:32]

    async def index_item(
        self,
        db: AsyncSession,
        source_ref: str,
        title: str,
        text: str,
        embedder: Any,
        extra_triples: list[tuple[str, str, str]] | None = None,
    ) -> int:
        """Replace all graph edges owned by `source_ref` with freshly extracted triples."""
        await db.execute(delete(KnowledgeEdge).where(KnowledgeEdge.source_ref == source_ref))

        triples = self.extract_entities_and_triples_fast(title, text)
        if extra_triples:
            for t in extra_triples:
                if len(t) == 3 and all(isinstance(x, str) and x.strip() for x in t):
                    triples.append((t[0].strip(), t[1].strip()[:80], t[2].strip()))

        if not triples:
            return 0

        now = datetime.now(timezone.utc)
        needed_nodes: dict[str, str] = {}
        for src, _rel, dst in triples:
            sk, dk = _normalize_key(src), _normalize_key(dst)
            if sk and dk and sk != dk:
                needed_nodes.setdefault(sk, src)
                needed_nodes.setdefault(dk, dst)

        if not needed_nodes:
            return 0

        existing_rows = (
            await db.execute(select(KnowledgeNode).where(KnowledgeNode.entity_key.in_(list(needed_nodes.keys()))))
        ).scalars().all()
        existing_keys = {r.entity_key for r in existing_rows}

        for key, display in needed_nodes.items():
            if key not in existing_keys:
                emb = embedder.embed(display) if embedder is not None else None
                db.add(
                    KnowledgeNode(
                        entity_key=key,
                        display_name=display[:180],
                        entity_type="entity",
                        embedding=emb,
                        updated_at=now,
                    )
                )

        added = 0
        seen_edge_keys: set[tuple[str, str, str]] = set()
        for src, rel, dst in triples:
            sk, dk = _normalize_key(src), _normalize_key(dst)
            if not sk or not dk or sk == dk:
                continue
            ek = (sk, rel[:120], dk)
            if ek in seen_edge_keys:
                continue
            seen_edge_keys.add(ek)
            db.add(
                KnowledgeEdge(
                    src_key=sk,
                    relation=rel[:120] or "associated_with",
                    dst_key=dk,
                    weight=1.0,
                    source_ref=source_ref,
                    updated_at=now,
                )
            )
            added += 1
        return added

    async def remove_source(self, db: AsyncSession, source_ref: str) -> None:
        """Remove all associative edges belonging to a deleted Fact, Note, or Task."""
        await db.execute(delete(KnowledgeEdge).where(KnowledgeEdge.source_ref == source_ref))

    async def personalized_pagerank_sources(
        self,
        db: AsyncSession,
        query: str,
        embedder: Any,
        damping: float = 0.85,
        iterations: int = 12,
    ) -> dict[str, float]:
        """Run Personalized PageRank from query entities and return normalized `source_ref -> score`."""
        if not query or not query.strip():
            return {}

        edges = (await db.execute(select(KnowledgeEdge))).scalars().all()
        if not edges:
            return {}

        adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
        all_nodes: set[str] = set()
        for e in edges:
            w = max(0.1, float(e.weight or 1.0))
            adj[e.src_key].append((e.dst_key, w))
            adj[e.dst_key].append((e.src_key, w))
            all_nodes.add(e.src_key)
            all_nodes.add(e.dst_key)

        if not all_nodes:
            return {}

        q_low = query.lower()
        q_emb = embedder.embed(query) if embedder is not None else None
        q_nodes = (await db.execute(select(KnowledgeNode).where(KnowledgeNode.entity_key.in_(list(all_nodes))))).scalars().all()

        # Seed personalization vector on exact lexical matches (strongest) or high dense similarity
        seed_weights: dict[str, float] = {}
        for node in q_nodes:
            ek = node.entity_key
            if len(ek) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(ek)}(?![a-z0-9])", q_low):
                seed_weights[ek] = seed_weights.get(ek, 0.0) + 1.0
            elif q_emb is not None and node.embedding:
                sim = _cosine(q_emb, node.embedding)
                if sim >= 0.62:
                    seed_weights[ek] = max(seed_weights.get(ek, 0.0), sim * 0.6)

        if not seed_weights:
            return {}

        total_seed = sum(seed_weights.values()) or 1.0
        pers = {k: v / total_seed for k, v in seed_weights.items()}
        seed_set = set(pers.keys())

        # Power iteration
        rank = dict(pers)
        out_weight = {u: sum(w for _, w in nbrs) for u, nbrs in adj.items()}
        for _ in range(iterations):
            next_rank: dict[str, float] = {k: (1.0 - damping) * v for k, v in pers.items()}
            for u, r_u in rank.items():
                nbrs = adj.get(u)
                if not nbrs:
                    continue
                ow = out_weight[u] or 1.0
                mass = damping * r_u / ow
                for v, w in nbrs:
                    next_rank[v] = next_rank.get(v, 0.0) + mass * w
            rank = next_rank

        # Aggregate rank mass onto `source_ref`, boosting multi-hop neighbor edges!
        src_scores: dict[str, float] = defaultdict(float)
        for e in edges:
            r_src = rank.get(e.src_key, 0.0)
            r_dst = rank.get(e.dst_key, 0.0)
            edge_mass = r_src + r_dst
            if edge_mass <= 0.0:
                continue
            # Slight boost when an edge reaches beyond the seed entity (true multi-hop bridge)
            is_hop = (e.src_key not in seed_set) or (e.dst_key not in seed_set)
            mult = 1.25 if is_hop else 0.9
            src_scores[e.source_ref] += edge_mass * mult

        if not src_scores:
            return {}

        max_sc = max(src_scores.values()) or 1.0
        return {k: v / max_sc for k, v in src_scores.items()}
