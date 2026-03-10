# Nexus-5: Bridge QA Recovery Plan

## The Problem

HotpotQA bridge questions score 44% (comparison questions: 78%). The failure is narrow and well-diagnosed:

**The second gold paragraph is buried below distractors in retrieval.**

Example (from nexus-4 ARCHITECTURE.md):
```
Q: "What was Iqbal F. Qadir on when he attacked a radar station on the Okhamandal Peninsula?"

Gold [Iqbal F. Qadir]: cosine 0.47  ← rank 1 (found)
Distractor [Mukachevo]:  cosine 0.40
Distractor [Radar B-71]: cosine 0.38
... 5 more distractors at 0.25-0.38 ...
Gold [Dwarka]:           cosine 0.17  ← rank 10 (buried)
```

The hop-1 paragraph is found. The bridge entity "Dwarka" is mentioned in it.
But hop-2 retrieval for "Dwarka" fails because cosine similarity between the
query and the Dwarka paragraph is lower than 8 radar-station distractors.

## Root Cause Analysis

The problem is NOT:
- Fixed reasoning depth (K=3 ceiling) — we only need 2 hops
- Soft gating plateau — not a training issue
- Lack of curriculum/aux losses — inference-only agent
- Dynamic stop-head — we know we need exactly 2 hops

The problem IS:
1. **No title-aware indexing**: Wikipedia paragraphs have titles (`[Dwarka]`) but they're stored as flat text. The title is the primary retrieval key for bridge entities.
2. **Bridge entity → paragraph lookup is pure cosine**: After extracting "Dwarka" from hop-1, we search by embedding similarity. "Dwarka" as a 384d vector doesn't uniquely identify the Dwarka paragraph among 10 competitors.
3. **No alias/exact-match fallback**: If bridge extraction yields "Dwarka", we should do exact string match on paragraph titles first, cosine second.
4. **No paragraph-pair reranking**: Even if both paragraphs are retrieved, we don't verify they form a coherent reasoning chain.

## Phase A: Fix the Bridge Pipeline (Implementation Plan)

### A1. Title-Aware Page Index

At `teach()` time, extract the title from bracketed prefix `[Title Name]`:
```python
# Current: store entire paragraph as one slot
memory.store("[Dwarka] Dwarka () is a small city in Gujarat...")

# New: also index by title
title = extract_title(text)  # "Dwarka"
title_index[normalize(title)] = slot_id
```

**Retrieval change**: When searching for "Dwarka", first check `title_index["dwarka"]` for O(1) exact match before falling back to cosine.

### A2. Candidate-Based Bridge Extraction

Current bridge extractor: LLM free-generates a bridge entity name (~60% accuracy).

Better approach: **constrained extraction from known titles**.

```python
def extract_bridge(question, hop1_text, known_titles):
    # 1. Find all entity mentions in hop1_text that match a known title
    candidates = [t for t in known_titles if t.lower() in hop1_text.lower()]

    # 2. Filter out entities already in the question
    candidates = [c for c in candidates if c.lower() not in question.lower()]

    # 3. If exactly one candidate, use it (no LLM needed)
    if len(candidates) == 1:
        return candidates[0]

    # 4. If multiple candidates, ask LLM to choose among them (not free-generate)
    if len(candidates) > 1:
        return llm_choose(question, hop1_text, candidates)

    # 5. Fallback: LLM free-generation (current behavior)
    return llm_extract(question, hop1_text)
```

This changes bridge extraction from open-ended generation to constrained selection among known titles. The title index provides the candidate set.

### A3. Exact/Alias Title Lookup

After bridge entity extraction, lookup is a two-step process:

```python
def hop2_retrieval(bridge_entity, title_index, memory):
    # Step 1: Exact title match (O(1))
    normalized = normalize(bridge_entity)
    if normalized in title_index:
        return title_index[normalized]

    # Step 2: Fuzzy title match (handles aliases, partial matches)
    for title, slot_id in title_index.items():
        if normalized in title or title in normalized:
            return slot_id

    # Step 3: BM25/token overlap on titles only
    title_scores = bm25_score(bridge_entity, list(title_index.keys()))
    if max(title_scores) > threshold:
        return title_index[best_title]

    # Step 4: Fall back to semantic search (current behavior)
    return memory.retrieve(bridge_entity, top_k=3)
```

### A4. Paragraph-Pair Reranking

After retrieving hop-1 and hop-2 paragraphs, verify they form a coherent pair:

```python
def rerank_pairs(question, hop1_candidates, hop2_candidates, llm):
    pairs = [(h1, h2) for h1 in hop1_candidates[:3] for h2 in hop2_candidates[:3]]

    # Score each pair: does this pair contain enough info to answer the question?
    scored = []
    for h1, h2 in pairs:
        # Quick heuristic: do h1 and h2 share a bridge entity?
        shared = entities_in(h1) & entities_in(h2)
        if shared:
            score = 1.0  # strong signal
        else:
            score = cosine_sim(encode(h1), encode(h2)) * 0.5
        scored.append((score, h1, h2))

    return sorted(scored, reverse=True)[0]
```

### A5. Low-Confidence Fallback: Full Context

When bridge confidence is low (no title match found, bridge extraction uncertain):

```python
if bridge_confidence < 0.3 and total_paragraphs <= 15:
    # Feed ALL paragraphs to LLM (within 4096 token budget)
    context = "\n\n".join(all_paragraphs)  # ~2000 tokens for 10 paras
    return llm.generate(question, context)
```

This is the safety net. For HotpotQA's 10 paragraphs (~2000 tokens), this fits within the 4096 context window and lets the LLM do its own reasoning.

## Expected Impact

| Component | Failure it fixes | Expected lift |
|-----------|-----------------|---------------|
| A1: Title index | Dwarka paragraph buried at rank 10 | +15-20pp bridge accuracy |
| A2: Constrained extraction | LLM generates wrong entity | +10pp bridge extraction |
| A3: Exact title lookup | Cosine search misses known entities | +5-10pp hop-2 recall |
| A4: Pair reranking | Wrong paragraph pair selected | +3-5pp EM |
| A5: Full context fallback | Low-confidence misses | +5pp safety net |

Conservative estimate: bridge accuracy 44% → 65-75%.

## Implementation Order

1. **A1 + A3** together (title index + exact lookup) — highest impact, simplest change
2. **A2** (constrained bridge extraction) — depends on A1 for candidate set
3. **A5** (full context fallback) — independent safety net
4. **A4** (pair reranking) — refinement after basics work

## Relevant Lab Findings (Directly Applicable)

| Finding | What it says | How it applies |
|---------|-------------|---------------|
| **D-422** (5★) | Medium-quality bridge descriptors +15.8pp over exact names | Title-based lookup IS a form of descriptor enrichment |
| **D-807** (4★) | Expanding hop-1 k from 3→5 hurts hop-2 by -12pp | Keep hop-1 narrow (k=3), improve hop-2 lookup instead |
| **D-316** | Narrative accumulation +33pp over entity lists | Keep narrative context format for LLM generation |
| **D-108/D-109** | Memory attention 15x better than output softmax for routing | Use retrieval score entropy for confidence gating |
| **D-220** | Synthetic-real mismatch — validate on real data | Test title index on actual HotpotQA, not synthetic chains |
| **L-299** | LLM reasoning is bottleneck after retrieval solved (oracle: 37.5% EM) | Even perfect retrieval has a ceiling — don't over-invest in retrieval |

## What This Plan Does NOT Include

These are deferred to Phase B (architecture evolution), not Phase A:

- Curriculum training, handicapped backbones, aux losses
- Dynamic reasoning depth (1-7 hops) — we need 2 hops, not 7
- LSTM→Conv1D distillation
- Full dual-stream memory redesign
- Training-time intermediate supervision
- Gumbel-softmax hard slot assignment (already have hard slots in nexus-4)

## Success Criteria

- HotpotQA bridge accuracy: 44% → 65%+
- HotpotQA overall: 50% → 70%+
- No regression on synthetic benchmark (must stay ≥0.98)
- No regression on comparison questions (must stay ≥78%)
