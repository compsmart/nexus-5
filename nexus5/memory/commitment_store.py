"""Commitment Store — typed hard-slot memory with enhanced title indexing.

Nexus-5 bridge recovery enhancements:
- A1: Title-aware page index with alias normalization
- A3: BM25 title scoring for fuzzy matches, multi-token title lookup

Key findings from Nexus-4:
- L-362: Soft gating plateaus at 1/n accuracy; hard assignment avoids this.
- D-422: Semantic descriptors as retrieval keys +15.8pp over exact entity names.
- Nexus-3 D-377: dedup_threshold=0.98 prevents fact merging at high k.
"""

import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Slot:
    """A single hard-assigned memory slot."""
    text: str
    slot_type: str  # identity, fact, relation, rule, correction
    semantic_key: str  # D-422: descriptive key, not just entity name
    embedding: Optional[np.ndarray] = None
    ptc_tags: Dict[str, str] = field(default_factory=dict)  # subj, pred, obj
    timestamp: float = 0.0
    access_count: int = 0
    last_accessed: float = 0.0


# Patterns for PTC (predicate-tagged content) extraction.
_PTC_PATTERNS = [
    (re.compile(r'^(\S+)\s+KNOWS\s+(.+)$', re.IGNORECASE), 'KNOWS'),
    (re.compile(r'^(\S+)\s+LIKES\s+(.+)$', re.IGNORECASE), 'LIKES'),
    (re.compile(r'^(\S+)\s+OWNS\s+(.+)$', re.IGNORECASE), 'OWNS'),
    (re.compile(r'^(\S+)\s+HATES\s+(.+)$', re.IGNORECASE), 'HATES'),
    (re.compile(r'^(\S+)\s+lives?\s+in\s+(.+)$', re.IGNORECASE), 'LIVES_IN'),
    (re.compile(r'^(\S+)\s+works?\s+(?:at|for)\s+(.+)$', re.IGNORECASE), 'WORKS_AT'),
    (re.compile(r'^(\S+)\s+is\s+(?:a\s+)?(.+)$', re.IGNORECASE), 'IS_A'),
    (re.compile(r'^(\S+)\s+has\s+(.+)$', re.IGNORECASE), 'HAS'),
    (re.compile(r'^(\S+)\s+born\s+in\s+(.+)$', re.IGNORECASE), 'BORN_IN'),
    (re.compile(r'^(\S+)\s+(?:favorite|favourite)\s+\w+\s+is\s+(.+)$', re.IGNORECASE), 'FAVORITE'),
    (re.compile(r'^(\S+)\s+LINKS\s+(.+)$', re.IGNORECASE), 'LINKS'),
    (re.compile(r'^(\S+)\s+TRUSTS\s+(.+)$', re.IGNORECASE), 'TRUSTS'),
    (re.compile(r'^(\S+)\s+BEFRIENDS\s+(.+)$', re.IGNORECASE), 'BEFRIENDS'),
    (re.compile(r'^(\S+)\s+plays?\s+(?:the\s+)?(.+)$', re.IGNORECASE), 'PLAYS'),
    (re.compile(r'^(\S+)\s+owns?\s+(?:a\s+)?(.+)$', re.IGNORECASE), 'OWNS'),
    (re.compile(r'^(\S+)\s+likes?\s+(.+)$', re.IGNORECASE), 'LIKES'),
]


def extract_ptc_tags(text: str) -> Dict[str, str]:
    """Extract subject-predicate-object tags from structured text."""
    for pattern, pred in _PTC_PATTERNS:
        m = pattern.match(text.strip())
        if m:
            return {
                'subj': m.group(1).strip(),
                'pred': pred,
                'obj': m.group(2).strip().rstrip('.'),
            }
    return {}


def build_semantic_key(text: str, ptc_tags: Dict[str, str]) -> str:
    """Build a semantic descriptor for retrieval (D-422)."""
    if ptc_tags:
        return f"{ptc_tags.get('subj', '')} {ptc_tags.get('pred', '')} {ptc_tags.get('obj', '')}"
    return text


def extract_title(text: str) -> Optional[str]:
    """Extract bracketed title prefix from Wikipedia-style paragraphs.

    "[Dwarka] Dwarka () is a small city..." → "Dwarka"
    "Alpha KNOWS Beta" → None
    """
    m = re.match(r'^\[([^\]]+)\]\s*', text)
    return m.group(1).strip() if m else None


def _normalize_title(title: str) -> str:
    """Normalize a title for matching: lowercase, strip parens, collapse whitespace."""
    t = title.lower().strip()
    # Remove parenthetical disambiguators for matching
    t = re.sub(r'\s*\([^)]*\)\s*', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def _tokenize(text: str) -> List[str]:
    """Simple word tokenization for BM25."""
    return re.findall(r'\w+', text.lower())


class CommitmentStore:
    """Hard-slot memory with typed assignment, semantic keys, and enhanced title index."""

    def __init__(
        self,
        encoder,
        max_slots: int = 10000,
        dedup_threshold: float = 0.98,
        bm25_title_threshold: float = 0.5,
    ):
        self.encoder = encoder
        self.max_slots = max_slots
        self.dedup_threshold = dedup_threshold
        self.bm25_title_threshold = bm25_title_threshold
        self.slots: List[Slot] = []
        self._embeddings: Optional[np.ndarray] = None
        # Title index: maps normalized title → list of slot indices
        self.title_index: Dict[str, List[int]] = {}
        # Alias index: maps alternative normalized forms → canonical title
        self.alias_index: Dict[str, str] = {}

    def store(self, text: str, slot_type: str = "fact") -> int:
        """Store a fact in a hard-assigned slot."""
        now = time.time()
        ptc_tags = extract_ptc_tags(text)
        semantic_key = build_semantic_key(text, ptc_tags)
        emb = self.encoder.encode(semantic_key)

        # Dedup check
        if self.slots and self._embeddings is not None and len(self._embeddings) > 0:
            sims = (emb @ self._embeddings.T)[0]
            max_sim = float(sims.max())
            if max_sim >= self.dedup_threshold:
                idx = int(sims.argmax())
                existing = self.slots[idx]
                new_subj = ptc_tags.get('subj', '').lower()
                old_subj = existing.ptc_tags.get('subj', '').lower()
                subjects_match = (
                    (not new_subj and not old_subj)
                    or new_subj == old_subj
                    or text.lower() == existing.text.lower()
                )
                if subjects_match:
                    if slot_type == "correction" or len(text) > len(existing.text):
                        existing.text = text
                        existing.slot_type = slot_type
                        existing.semantic_key = semantic_key
                        existing.ptc_tags = ptc_tags
                        existing.embedding = emb[0]
                        self._embeddings[idx] = emb[0]
                    existing.timestamp = now
                    existing.access_count += 1
                    existing.last_accessed = now
                    return idx

        slot = Slot(
            text=text,
            slot_type=slot_type,
            semantic_key=semantic_key,
            embedding=emb[0],
            ptc_tags=ptc_tags,
            timestamp=now,
            access_count=0,
            last_accessed=now,
        )

        if len(self.slots) >= self.max_slots:
            oldest_idx = min(range(len(self.slots)), key=lambda i: self.slots[i].last_accessed)
            self._remove_from_title_index(oldest_idx)
            self.slots[oldest_idx] = slot
            self._embeddings[oldest_idx] = emb[0]
            self._add_to_title_index(text, oldest_idx)
            return oldest_idx

        idx = len(self.slots)
        self.slots.append(slot)
        if self._embeddings is None:
            self._embeddings = emb.copy()
        else:
            self._embeddings = np.vstack([self._embeddings, emb])
        self._add_to_title_index(text, idx)
        return idx

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        type_filter: Optional[set] = None,
        min_score: float = 0.0,
    ) -> List[Tuple[Slot, float]]:
        """Retrieve top-k slots by hybrid cosine+keyword+subject scoring."""
        if not self.slots or self._embeddings is None:
            return []

        q_emb = self.encoder.encode(query)
        sims = (q_emb @ self._embeddings.T)[0]

        now = time.time()
        query_tokens = set(query.lower().split())

        scored = []
        for i, sim in enumerate(sims):
            slot = self.slots[i]
            if type_filter and slot.slot_type not in type_filter:
                continue
            if sim < min_score:
                continue

            entry_tokens = set(slot.text.lower().split())
            overlap = len(query_tokens & entry_tokens) / max(len(query_tokens), 1)

            subj = slot.ptc_tags.get('subj', '').lower()
            subj_match = any(qt == subj for qt in query_tokens) if subj else False

            starts_with = any(
                len(qt) > 1 and slot.text.lower().startswith(qt)
                for qt in query_tokens
            )

            age_hours = (now - slot.timestamp) / 3600.0
            recency = 1.0 / (1.0 + 0.01 * age_hours)

            score = (float(sim) * 0.55
                     + overlap * 0.15
                     + (0.20 if subj_match else 0.0)
                     + (0.05 if starts_with and not subj_match else 0.0)
                     + recency * 0.05)
            scored.append((i, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for i, sc in scored[:top_k]:
            slot = self.slots[i]
            slot.access_count += 1
            slot.last_accessed = now
            results.append((slot, sc))

        return results

    def retrieve_typed(
        self,
        query: str,
        relation_type: str,
        top_k: int = 3,
    ) -> List[Tuple[Slot, float]]:
        """Retrieve slots filtered by PTC predicate tag."""
        if not self.slots or self._embeddings is None:
            return []

        q_emb = self.encoder.encode(query)
        sims = (q_emb @ self._embeddings.T)[0]
        now = time.time()

        scored = []
        for i, sim in enumerate(sims):
            slot = self.slots[i]
            if slot.ptc_tags.get('pred', '').upper() != relation_type.upper():
                continue
            scored.append((i, float(sim)))

        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for i, sc in scored[:top_k]:
            slot = self.slots[i]
            slot.access_count += 1
            slot.last_accessed = now
            results.append((slot, sc))

        return results

    def _add_to_title_index(self, text: str, idx: int):
        """Index a slot by its bracketed title and aliases."""
        title = extract_title(text)
        if title:
            key = title.lower().strip()
            self.title_index.setdefault(key, []).append(idx)

            # Also index normalized form (without parens) as alias
            norm = _normalize_title(title)
            if norm != key:
                self.alias_index[norm] = key

            # Index individual words of multi-word titles for partial matching
            words = key.split()
            if len(words) > 1:
                for word in words:
                    if len(word) > 2:  # skip short words
                        self.alias_index.setdefault(word, key)

    def _remove_from_title_index(self, idx: int):
        """Remove a slot index from the title index (for eviction)."""
        to_remove = []
        for key, indices in self.title_index.items():
            if idx in indices:
                indices.remove(idx)
                if not indices:
                    to_remove.append(key)
        for key in to_remove:
            del self.title_index[key]

    def title_lookup(self, title: str) -> List[Tuple[Slot, float]]:
        """Enhanced title lookup with exact → alias → fuzzy → BM25 fallback chain.

        Nexus-5 A3: multi-step lookup for bridge recovery.
        """
        title_lower = title.lower().strip()
        now = time.time()
        results = []

        # Step 1: exact title match (O(1))
        indices = self.title_index.get(title_lower, [])
        for idx in indices:
            slot = self.slots[idx]
            slot.access_count += 1
            slot.last_accessed = now
            results.append((slot, 1.0))

        if results:
            return results

        # Step 2: normalized alias match
        norm = _normalize_title(title)
        canonical = self.alias_index.get(norm)
        if canonical and canonical in self.title_index:
            for idx in self.title_index[canonical]:
                slot = self.slots[idx]
                slot.access_count += 1
                slot.last_accessed = now
                results.append((slot, 0.97))
            if results:
                return results

        # Step 3: alias lookup (individual words of multi-word query)
        canonical = self.alias_index.get(title_lower)
        if canonical and canonical in self.title_index:
            for idx in self.title_index[canonical]:
                slot = self.slots[idx]
                slot.access_count += 1
                slot.last_accessed = now
                results.append((slot, 0.95))
            if results:
                return results

        # Step 4: substring containment (title in indexed key or vice versa)
        for key, indices in self.title_index.items():
            if title_lower in key or key in title_lower:
                for idx in indices:
                    slot = self.slots[idx]
                    slot.access_count += 1
                    slot.last_accessed = now
                    results.append((slot, 0.90))

        if results:
            return results

        # Step 5: BM25-style token overlap on titles
        query_tokens = _tokenize(title)
        if not query_tokens:
            return []

        n_docs = len(self.title_index)
        if n_docs == 0:
            return []

        # Compute IDF for query tokens
        doc_freq = Counter()
        for key in self.title_index:
            key_tokens = set(_tokenize(key))
            for qt in query_tokens:
                if qt in key_tokens:
                    doc_freq[qt] += 1

        bm25_scores = []
        k1, b = 1.5, 0.75
        avg_dl = sum(len(_tokenize(k)) for k in self.title_index) / max(n_docs, 1)

        for key, indices in self.title_index.items():
            key_tokens = _tokenize(key)
            dl = len(key_tokens)
            key_tf = Counter(key_tokens)
            score = 0.0

            for qt in query_tokens:
                tf = key_tf.get(qt, 0)
                if tf == 0:
                    continue
                df = doc_freq.get(qt, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)
                tf_norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(avg_dl, 1)))
                score += idf * tf_norm

            if score > self.bm25_title_threshold:
                bm25_scores.append((key, indices, score))

        if bm25_scores:
            bm25_scores.sort(key=lambda x: x[2], reverse=True)
            best_key, best_indices, best_score = bm25_scores[0]
            # Normalize score to 0-0.85 range
            norm_score = min(0.85, 0.5 + best_score * 0.1)
            for idx in best_indices:
                slot = self.slots[idx]
                slot.access_count += 1
                slot.last_accessed = now
                results.append((slot, norm_score))

        return results

    def get_all_titles(self) -> List[str]:
        """Return all indexed titles (for constrained bridge extraction)."""
        return list(self.title_index.keys())

    def text_search(self, entity: str, top_k: int = 5) -> List[Tuple[Slot, float]]:
        """Exact text-based search by entity name.

        Search priority:
        1. Title index (O(1) — for Wikipedia paragraphs)
        2. PTC subject exact match (for structured facts)
        3. Text starts-with (fallback)
        4. Substring containment
        """
        entity_lower = entity.lower().strip()
        now = time.time()
        results = []

        # Priority 1: Title index lookup (bridge recovery — A1/A3)
        title_results = self.title_lookup(entity)
        if title_results:
            return title_results[:top_k]

        # Priority 2: PTC subject exact match
        for slot in self.slots:
            subj = slot.ptc_tags.get('subj', '').lower()
            if subj == entity_lower:
                results.append((slot, 1.0))

        # Priority 3: text starts with entity name
        if not results:
            for slot in self.slots:
                if slot.text.lower().startswith(entity_lower):
                    results.append((slot, 0.9))

        # Priority 4: entity name appears anywhere in text (for natural language)
        if not results and len(entity_lower) > 2:
            for slot in self.slots:
                if entity_lower in slot.text.lower():
                    results.append((slot, 0.8))

        for slot, _ in results[:top_k]:
            slot.access_count += 1
            slot.last_accessed = now

        return results[:top_k]

    def update_slot(self, title: str, slot_idx: int, new_text: str) -> bool:
        """Update a slot's text in-place, re-encoding the embedding."""
        if slot_idx < 0 or slot_idx >= len(self.slots):
            return False
        slot = self.slots[slot_idx]
        self._remove_from_title_index(slot_idx)
        ptc_tags = extract_ptc_tags(new_text)
        semantic_key = build_semantic_key(new_text, ptc_tags)
        emb = self.encoder.encode(semantic_key)
        slot.text = new_text
        slot.semantic_key = semantic_key
        slot.ptc_tags = ptc_tags
        slot.embedding = emb[0]
        slot.timestamp = time.time()
        self._embeddings[slot_idx] = emb[0]
        self._add_to_title_index(new_text, slot_idx)
        return True

    def delete_slot(self, title: str, slot_idx: int) -> bool:
        """Remove a slot and compact remaining slots."""
        if slot_idx < 0 or slot_idx >= len(self.slots):
            return False
        self._remove_from_title_index(slot_idx)
        self.slots.pop(slot_idx)
        if self._embeddings is not None:
            import numpy as np
            self._embeddings = np.delete(self._embeddings, slot_idx, axis=0)
            if len(self._embeddings) == 0:
                self._embeddings = None
        # Rebuild title index since indices shifted
        self.title_index.clear()
        self.alias_index.clear()
        for i, s in enumerate(self.slots):
            self._add_to_title_index(s.text, i)
        return True

    def clear(self):
        """Reset all slots."""
        self.slots.clear()
        self._embeddings = None
        self.title_index.clear()
        self.alias_index.clear()

    def __len__(self):
        return len(self.slots)
