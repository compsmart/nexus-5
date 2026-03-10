"""Chain-of-Memory Reasoner — multi-hop reasoning with bridge recovery.

Nexus-5 enhancements over Nexus-4:
- A4: Paragraph-pair reranking — verify hop-1 and hop-2 form a coherent chain
- A5: Enhanced full-context fallback with higher threshold (15 paragraphs)
- Improved bridge lookup priority with BM25 title matching

Key findings:
- D-316: Narrative accumulation +33pp EM over entity lists at k=10.
- D-329: K=3 ceiling is architecture-intrinsic → dynamic depth needed.
- Nexus-3 Run 7: Original question + chain-so-far at each hop prevents re-extraction.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

from .bridge_extractor import BridgeExtractor

log = logging.getLogger(__name__)


class ChainOfMemoryReasoner:
    """Multi-hop reasoning with narrative accumulation, bridge recovery, and pair reranking."""

    def __init__(
        self,
        memory,
        bridge_extractor: BridgeExtractor,
        max_hops: int = 7,
        top_k_per_hop: int = 8,
        pair_rerank: bool = True,
        full_context_max: int = 15,
    ):
        self.memory = memory
        self.bridge_extractor = bridge_extractor
        self.max_hops = max_hops
        self.top_k_per_hop = top_k_per_hop
        self.pair_rerank = pair_rerank
        self.full_context_max = full_context_max

    def reason(
        self,
        question: str,
        initial_results: Optional[List[Tuple[str, float]]] = None,
    ) -> Dict[str, object]:
        """Perform multi-hop chain-of-memory reasoning."""
        chain_result = self._try_chain_traversal(question)
        if chain_result is not None:
            return chain_result

        return self._semantic_multihop(question, initial_results)

    def _try_chain_traversal(self, question: str) -> Optional[Dict[str, object]]:
        """Try to handle as a structured chain traversal query."""
        q_lower = question.lower()

        # Pattern 1: "Starting from X, following VERB links N times"
        m = re.search(
            r'(?:starting\s+from|from)\s+(\S+).*?(?:follow\w*)\s+(\w+)\s+(?:links?\s+)?(\d+)\s+(?:times?|hops?|steps?)',
            q_lower,
        )
        if m:
            start_entity = m.group(1).rstrip(',')
            relation = m.group(2).upper()
            n_hops = int(m.group(3))
            return self._follow_chain(start_entity, relation, n_hops, question)

        # Pattern 2: "Following N links from X"
        m = re.search(
            r'follow\w*\s+(\d+)\s+(?:links?\s+)?(?:from)\s+(\S+)',
            q_lower,
        )
        if m:
            n_hops = int(m.group(1))
            start_entity = m.group(2).rstrip('?,.')
            return self._follow_chain(start_entity, None, n_hops, question)

        # Pattern 3: "X knows someone. Who does that person know?"
        m = re.search(
            r'(\w+)\s+(knows|trusts|links|befriends)\s+(\w+).*?(?:follow|reach|who)',
            q_lower,
        )
        if m:
            start_entity = m.group(1)
            relation = m.group(2).upper()
            hop_m = re.search(r'(\d+)\s+(?:links?|hops?|steps?|times?)', q_lower)
            n_hops = int(hop_m.group(1)) if hop_m else 2
            return self._follow_chain(start_entity, relation, n_hops, question)

        # Pattern 4: "X=..., Y=..., W=..." type mapping chains
        m = re.search(r'x\s*=\s*(\w+)', q_lower)
        if m:
            start_entity = m.group(1)
            rel_m = re.search(r'(\w+)\s+(\w+)\s+y', q_lower)
            relation = rel_m.group(2).upper() if rel_m else None
            hop_m = re.search(r'(\d+)\s+(?:steps?|hops?|links?|times?)', q_lower)
            n_hops = int(hop_m.group(1)) if hop_m else 3
            return self._follow_chain(start_entity, relation, n_hops, question)

        return None

    def _follow_chain(
        self,
        start_entity: str,
        relation: Optional[str],
        n_hops: int,
        question: str,
    ) -> Dict[str, object]:
        """Follow a chain of relations from start_entity for n_hops."""
        start = self._resolve_entity(start_entity)
        chain = []
        bridge_entities = [start]
        per_hop_scores = []
        current = start

        for hop in range(n_hops):
            results = self.memory.text_search(current, top_k=10)

            if not results:
                results = self.memory.retrieve(current, top_k=self.top_k_per_hop)

            if not results:
                break

            next_entity = None
            best_fact = None

            for text, score in results:
                chain.append(text)
                per_hop_scores.append(score)

                from ..memory.commitment_store import extract_ptc_tags
                tags = extract_ptc_tags(text)

                if tags and tags.get('subj', '').lower() == current.lower():
                    if relation is None or tags.get('pred', '').upper() == relation:
                        next_entity = tags['obj']
                        best_fact = text
                        break
                    pred = tags.get('pred', '').upper()
                    if relation and relation.rstrip('S') in pred:
                        next_entity = tags['obj']
                        best_fact = text
                        break

            if next_entity is None:
                for text, score in results:
                    pattern = re.compile(
                        rf'^{re.escape(current)}\s+\w+\s+(.+?)\.?\s*$',
                        re.IGNORECASE,
                    )
                    m = pattern.match(text)
                    if m:
                        next_entity = m.group(1).strip()
                        best_fact = text
                        break

            if next_entity is None:
                break

            bridge_entities.append(next_entity)
            current = next_entity

        narrative = self._build_narrative(chain)

        return {
            "narrative": narrative,
            "chain": chain,
            "hops_used": len(per_hop_scores),
            "bridge_entities": bridge_entities,
            "per_hop_scores": per_hop_scores,
        }

    def _resolve_entity(self, name: str) -> str:
        """Resolve entity name casing from memory."""
        name_lower = name.lower()
        for slot in self.memory.commitment.slots:
            subj = slot.ptc_tags.get('subj', '')
            if subj.lower() == name_lower:
                return subj
        for slot in self.memory.commitment.slots:
            first_word = slot.text.split()[0] if slot.text else ''
            if first_word.lower() == name_lower:
                return first_word
        return name[0].upper() + name[1:] if name else name

    def _semantic_multihop(
        self,
        question: str,
        initial_results: Optional[List[Tuple[str, float]]] = None,
    ) -> Dict[str, object]:
        """Semantic multi-hop retrieval with title-aware bridge recovery.

        Nexus-5 enhancements:
        - A4: Paragraph-pair reranking after hop-2
        - A5: Higher full-context fallback threshold (15 paragraphs)
        """
        # Hop 1: initial retrieval
        if initial_results:
            hop1_results = initial_results
        else:
            hop1_results = self.memory.retrieve(question, top_k=self.top_k_per_hop)

        if not hop1_results:
            return self._full_context_fallback(question)

        chain = []
        seen_texts = set()
        bridge_entities = []
        per_hop_scores = []

        # Process hop 1
        hop1_texts = []
        hop1_scores = []
        for text, score in hop1_results:
            if text not in seen_texts:
                seen_texts.add(text)
                chain.append(text)
                hop1_texts.append(text)
                hop1_scores.append(score)

        per_hop_scores.append(max(hop1_scores) if hop1_scores else 0.0)
        current_texts = hop1_texts
        chain_so_far = []

        # Get known titles for constrained bridge extraction
        known_titles = self.memory.get_all_titles()

        # Multi-hop: extract bridge → title lookup → retrieve → accumulate
        for hop in range(1, self.max_hops):
            bridge = self.bridge_extractor.extract_bridge(
                question=question,
                retrieved_texts=current_texts,
                chain_so_far=chain_so_far,
                known_titles=known_titles if known_titles else None,
            )

            if not bridge:
                break

            bridge_entities.append(bridge)
            chain_so_far.append(bridge)

            # Bridge recovery: title lookup → text_search → semantic
            hop_results = self._bridge_lookup(bridge, question, chain_so_far)

            new_texts = []
            hop_scores = []
            for text, score in hop_results:
                if text not in seen_texts:
                    seen_texts.add(text)
                    chain.append(text)
                    new_texts.append(text)
                    hop_scores.append(score)

            if not new_texts:
                break

            per_hop_scores.append(max(hop_scores) if hop_scores else 0.0)

            # A4: Paragraph-pair reranking — verify hop texts form coherent chain
            if self.pair_rerank and hop == 1 and len(hop1_texts) > 0 and len(new_texts) > 0:
                reranked = self._pair_rerank(question, hop1_texts, new_texts, bridge)
                if reranked:
                    # Rebuild chain with reranked order
                    chain = list(reranked)
                    seen_texts = set(reranked)

            current_texts = new_texts

        # If multi-hop produced thin results, try full-context fallback
        if len(chain) <= 1 and len(per_hop_scores) <= 1:
            fallback = self._full_context_fallback(question)
            if fallback["chain"]:
                return fallback

        # Order chain: chain subjects first
        ordered_chain = self._order_chain(chain, bridge_entities)
        narrative = self._build_narrative(ordered_chain)

        return {
            "narrative": narrative,
            "chain": ordered_chain,
            "hops_used": len(per_hop_scores),
            "bridge_entities": bridge_entities,
            "per_hop_scores": per_hop_scores,
        }

    def _bridge_lookup(
        self,
        bridge: str,
        question: str,
        chain_so_far: List[str],
    ) -> List[Tuple[str, float]]:
        """Look up a bridge entity using the title→text→semantic fallback chain."""
        # Priority 1: title lookup (enhanced in Nexus-5 with BM25)
        results = self.memory.title_lookup(bridge)
        if results:
            log.info("Bridge '%s' found via title lookup (%d results)", bridge, len(results))
            return results

        # Priority 2: text search
        results = self.memory.text_search(bridge, top_k=self.top_k_per_hop)
        if results:
            log.info("Bridge '%s' found via text search (%d results)", bridge, len(results))
            return results

        # Priority 3: semantic search with chain context
        hop_query = f"{question}\n[Chain so far: {' → '.join(chain_so_far)}]"
        results = self.memory.retrieve(hop_query, top_k=self.top_k_per_hop)
        if results:
            log.info("Bridge '%s' found via semantic search (%d results)", bridge, len(results))
        return results

    def _pair_rerank(
        self,
        question: str,
        hop1_texts: List[str],
        hop2_texts: List[str],
        bridge: str,
    ) -> Optional[List[str]]:
        """A4: Paragraph-pair reranking — verify that hop-1 and hop-2 form a coherent chain.

        Score each (hop1, hop2) pair by shared entity overlap, preferring pairs
        where the bridge entity appears in both paragraphs.
        """
        if not hop1_texts or not hop2_texts:
            return None

        bridge_lower = bridge.lower()
        best_pair = None
        best_score = -1.0

        for h1 in hop1_texts[:3]:
            h1_entities = self.memory.extract_entities(h1)

            for h2 in hop2_texts[:3]:
                h2_entities = self.memory.extract_entities(h2)
                shared = h1_entities & h2_entities

                # Base score: shared entity count
                score = len(shared) * 0.3

                # Bonus: bridge entity appears in both texts
                if bridge_lower in h1.lower() and bridge_lower in h2.lower():
                    score += 1.0
                elif bridge_lower in h1.lower() or bridge_lower in h2.lower():
                    score += 0.5

                # Bonus: question terms overlap with both texts
                q_tokens = set(question.lower().split())
                h1_tokens = set(h1.lower().split())
                h2_tokens = set(h2.lower().split())
                q_in_h1 = len(q_tokens & h1_tokens)
                q_in_h2 = len(q_tokens & h2_tokens)
                score += min(q_in_h1, q_in_h2) * 0.1

                if score > best_score:
                    best_score = score
                    best_pair = (h1, h2)

        if best_pair and best_score > 0.5:
            log.info("Pair reranking: best score=%.2f, bridge='%s'", best_score, bridge)
            # Return reranked: best pair first, then remaining unique texts
            result = list(best_pair)
            seen = set(result)
            for t in hop1_texts + hop2_texts:
                if t not in seen:
                    seen.add(t)
                    result.append(t)
            return result

        return None

    def _full_context_fallback(self, question: str) -> Dict[str, object]:
        """A5: Feed ALL stored texts to the LLM when bridge confidence is low.

        Nexus-5: increased threshold from 20 to full_context_max (default 15).
        """
        all_texts = self.memory.get_all_texts()
        if not all_texts or len(all_texts) > self.full_context_max:
            return {
                "narrative": "",
                "chain": [],
                "hops_used": 0,
                "bridge_entities": [],
                "per_hop_scores": [],
            }

        log.info("Full-context fallback: feeding %d texts to LLM", len(all_texts))
        narrative = self._build_narrative(all_texts)
        return {
            "narrative": narrative,
            "chain": all_texts,
            "hops_used": 1,
            "bridge_entities": [],
            "per_hop_scores": [0.5],
        }

    def _order_chain(self, chain: List[str], bridge_entities: List[str]) -> List[str]:
        """Order chain texts: chain-relevant first, then distractors."""
        if not bridge_entities or len(chain) <= 1:
            return chain

        chain_entities = set()
        if chain:
            first_word = chain[0].split()[0].lower() if chain[0] else ""
            chain_entities.add(first_word)
        for be in bridge_entities:
            chain_entities.add(be.lower())

        def chain_score(text):
            first_word = text.split()[0].lower() if text else ""
            if first_word in chain_entities:
                try:
                    entities_list = [chain[0].split()[0].lower()] + [e.lower() for e in bridge_entities]
                    return entities_list.index(first_word)
                except ValueError:
                    pass
            return len(bridge_entities) + 1

        chain_texts = sorted([t for t in chain if chain_score(t) <= len(bridge_entities)], key=chain_score)
        other_texts = [t for t in chain if chain_score(t) > len(bridge_entities)]
        return chain_texts + other_texts

    def _build_narrative(self, chain: List[str]) -> str:
        """Build narrative context from chain texts (D-316 format)."""
        if not chain:
            return ""
        parts = []
        for i, text in enumerate(chain):
            if i == 0:
                parts.append(text)
            else:
                parts.append(f"Furthermore, {text}")
        return " ".join(parts)
