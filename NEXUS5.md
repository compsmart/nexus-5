# Nexus-5: A Memory-Native Multi-Hop Reasoning Agent

## What Is It?

Nexus-5 is an AI agent that can **learn facts, remember them, and answer questions that require chaining multiple facts together** — even when the relevant information is buried among distractors.

Think of it like this: you give it 10 Wikipedia paragraphs and ask a question. The answer requires combining information from paragraph 2 and paragraph 9. A basic search engine would find paragraph 2 (it matches the question words) but miss paragraph 9 (it doesn't match the question at all — it matches something *mentioned in* paragraph 2). Nexus-5 solves this by reading paragraph 2, identifying the *bridge entity* that connects to the answer, then looking up that entity's paragraph by title.

It runs on a single GPU using a 7B-parameter language model (Qwen2.5-7B-Instruct, 4-bit quantized, ~5GB VRAM).

---

## How It Works — The Simple Version

1. **You teach it facts.** Feed in paragraphs, sentences, structured data — anything text-based.
2. **It stores them in two parallel memory systems.** One is precise (typed slots with subject-predicate-object tags). The other is broad (semantic similarity search across three tiers).
3. **You ask a question.** The agent searches memory, follows chains of reasoning across multiple hops, and generates a concise answer.

The key innovation is the **bridge recovery pipeline**: when the agent finds one relevant paragraph but needs a second one to answer the question, it extracts the connecting entity (the "bridge") and looks it up by title — a deterministic O(1) operation — rather than relying on embedding similarity, which fails when distractors are semantically similar to the target.

---

## How It Works — The Technical Version

### Architecture Overview

```
User Query
    │
    ▼
┌─────────────────┐
│  Frozen Encoder  │  all-MiniLM-L6-v2, 384d, L2-normalized
│  (no training)   │  Converts text → vectors for similarity search
└────────┬────────┘
         │
    ▼               ▼
┌──────────────┐  ┌───────────────────┐
│  Commitment  │  │ Contextual Pyramid │
│    Store     │  │  (3-tier latent)   │
│  (typed slots│  │                   │
│  + title idx)│  │  Recent → Mid →   │
│              │  │  Long-term        │
└──────┬───────┘  └────────┬──────────┘
       │                   │
       └─────────┬─────────┘
                 │
    ▼                        ▼
┌──────────────┐    ┌──────────────────────┐
│ Entropy Gate │    │ Chain-of-Memory      │
│ (routing     │    │ Reasoner             │
│  decisions)  │    │                      │
│              │    │ PTC chain traversal  │
│ low entropy  │    │ OR                   │
│ = confident  │    │ Semantic multi-hop   │
│ high entropy │    │ with bridge recovery │
│ = uncertain  │    │ + pair reranking     │
└──────┬───────┘    └──────────┬───────────┘
       │                       │
       └───────────┬───────────┘
                   │
                   ▼
          ┌────────────────┐
          │   LLM Engine   │  Qwen2.5-7B-Instruct, 4-bit
          │                │  Greedy decoding (temp < 0.15)
          │  Two-pass:     │  4096 token context window
          │  1. Generate   │
          │  2. Extract    │
          └────────────────┘
                   │
                   ▼
              Answer
```

### Component Details

#### 1. Frozen Encoder (`memory/encoder.py`)

- Model: `all-MiniLM-L6-v2` from sentence-transformers
- Output: 384-dimensional L2-normalized vectors
- No training, no gradients — pure inference
- Converts both stored facts and queries into the same vector space for cosine similarity comparison

**Why frozen?** Nexus-5 is an inference-only agent. It never trains. The encoder is "good enough" for broad similarity — the precision comes from the structured retrieval layers above it.

#### 2. Dual-Stream Memory (`memory/dual_stream.py`)

Two parallel memory systems that serve complementary purposes:

**Stream A — Commitment Store** (`memory/commitment_store.py`)
- **What it is:** A flat array of typed memory slots (up to 10,000)
- **How facts are stored:** Each fact gets exactly one slot with:
  - The raw text
  - A slot type (`identity`, `fact`, `relation`, `rule`, `correction`)
  - PTC tags (subject-predicate-object) extracted by 16 regex patterns
  - A semantic descriptor key (for embedding-based retrieval)
  - A 384d embedding vector
  - Timestamps and access counts
- **Deduplication:** If a new fact's embedding is ≥0.98 cosine similar to an existing slot AND the PTC subjects match, it updates the existing slot. The subject check is critical — without it, "Entity_176 LIKES red" and "Entity_131 LIKES red" would be merged because they embed nearly identically.
- **Title Index (Nexus-5 addition):** Wikipedia-style paragraphs prefixed with `[Title]` are indexed by title for O(1) lookup. The index also stores normalized aliases (without parenthetical disambiguators) and individual words of multi-word titles.
- **Retrieval scoring (hybrid):**
  ```
  score = cosine_similarity × 0.55
        + keyword_overlap × 0.15
        + subject_match × 0.20
        + starts_with_bonus × 0.05
        + recency × 0.05
  ```

**Stream B — Contextual Pyramid** (`memory/contextual_pyramid.py`)
- Three tiers: Recent (100 slots), Mid (500), Long-term (2000)
- New facts enter the Recent tier
- Promoted to Mid after 2 accesses, to Long-term after 5
- Retrieval searches all tiers, with a small bonus for higher-tier entries
- Purpose: broad coverage via pure semantic similarity. Catches facts that don't have PTC tags.

**Merge on read:** Both streams return their top results, which are deduplicated by text and sorted by score.

#### 3. Entropy-Adaptive Gate (`routing/entropy_gate.py`)

The routing brain. Given retrieval scores, it computes Shannon entropy to decide:
- **Low entropy (< 0.3):** Scores are concentrated → the agent is confident → stop searching
- **High entropy (> 1.5):** Scores are spread → the agent is uncertain → keep searching, widen the net

Routing decisions:
| Condition | Route | Meaning |
|-----------|-------|---------|
| max_score ≥ 0.40, low entropy | `INJECT_FULL` | Trust memory completely |
| max_score ≥ 0.25, low entropy | `INJECT_TOP1` | Trust the top result |
| max_score ≥ 0.25, high entropy | `HEDGE` | Inject with uncertainty caveat |
| max_score ≥ 0.10 | `SKIP` | Low confidence |
| max_score < 0.10 | `REJECT` | Don't inject anything |

Also controls **adaptive k**: when entropy is high, retrieval widens from k=3 to up to k=10 to cast a wider net.

#### 4. Meta Router (`routing/meta_router.py`)

Dynamic-depth routing with **per-hop projection layers**. Each hop applies its own learned linear transformation to the query embedding before retrieval. This is critical for chains of 3+ hops — shared projections collapse at depth ≥ 3 (finding L-036).

The projections are initialized as identity matrices for stable behavior.

In practice, the ChainOfMemoryReasoner handles most routing through text-level operations. The MetaRouter operates at the embedding level and provides a complementary signal.

#### 5. Chain-of-Memory Reasoner (`reasoning/chain_of_memory.py`)

The core reasoning engine. Two strategies:

**Strategy 1: PTC Chain Traversal (fast path)**
For structured queries like "Starting from Alpha, following KNOWS links 3 times, who do you reach?":
```
text_search("Alpha") → "Alpha KNOWS Bravo"
text_search("Bravo") → "Bravo KNOWS Charlie"
text_search("Charlie") → "Charlie KNOWS Delta"
→ Answer: Delta (no LLM calls needed)
```
Detected by regex pattern matching on the question. Deterministic and instant.

**Strategy 2: Semantic Multi-Hop with Bridge Recovery (general path)**
For natural language questions like "What country was the painter of the Mona Lisa born in?":
1. **Hop 1:** Retrieve by semantic similarity → finds "The Mona Lisa was painted by Leonardo da Vinci"
2. **Bridge extraction:** Identify "Leonardo da Vinci" as the connecting entity (constrained to known titles when available, LLM tiebreak if ambiguous)
3. **Bridge lookup:** Title index → text search → semantic search (priority cascade)
4. **Hop 2:** Finds "Leonardo da Vinci was born in Vinci, a town in the Republic of Florence"
5. **Pair reranking (A4, Nexus-5):** Verify that hop-1 and hop-2 paragraphs share entities and form a coherent chain
6. Repeat up to 7 hops, stopping when entropy drops (confident) or no new information is found

**Narrative accumulation (D-316):** Chain results are formatted as "Fact A. Furthermore, Fact B. Furthermore, Fact C." — this format gives +33 percentage points on exact match over flat entity lists.

**Full-context fallback (A5):** When bridge confidence is low and there are ≤15 stored paragraphs, feed everything to the LLM and let it reason over the full context. This is the safety net.

#### 6. Bridge Extractor (`reasoning/bridge_extractor.py`)

The component that identifies which entity connects one paragraph to the next. Pipeline:

1. **Candidate generation:** Find all known page titles mentioned in the hop-1 evidence text
2. **Filter:** Remove titles already in the question or already traversed
3. **Heuristic scoring:** Score each candidate by:
   - Title compactness (1-2 words preferred: +0.20)
   - Canonical entity prior (person/place/org: +0.15; event/album: -0.05)
   - Event/work penalty (titles with "vs.", years, "episode": -0.20)
   - Relation proximity (near "directed by", "born in", etc.: +0.05 to +0.25)
   - Name pattern (2-3 capitalized words, no disambiguator: +0.10)
4. **Prune:** Keep candidates within 0.15 of the top score, maximum 3
5. **LLM tiebreak:** If 2-3 survivors remain, ask the LLM to choose among them (not the full candidate set — this is much more reliable than open-ended generation)
6. **Fallback:** If no constrained candidates, use LLM free extraction, then pattern-based proper noun extraction

#### 7. LLM Engine (`generation/llm_engine.py`)

- Model: Qwen2.5-7B-Instruct
- Quantization: 4-bit NF4 via bitsandbytes (~5GB VRAM)
- Decoding: Greedy when temperature < 0.15 (default 0.1), sampled otherwise
- Context: 4096 tokens max
- Two-step tokenization (L-347): `apply_chat_template(tokenize=False)` then `tokenizer(text, return_tensors="pt")` — never `apply_chat_template(return_tensors="pt")` which silently truncates

**Two-pass generation:**
1. Pass 1: Generate normally with retrieved context
2. If pass 1 produces a refusal ("not in my memory") despite evidence being present, pass 2 uses a strict extraction prompt with only the top 3 most relevant texts

**Answer extraction (D-285):** Looks for "Answer: X" in the response and extracts just the answer span, converting verbose chain-of-thought into a clean short answer.

---

## Nexus-5 Bridge Recovery Improvements (vs. Nexus-4)

Nexus-4 scored 44% on HotpotQA bridge questions (vs. 78% on comparison questions). The problem: the second gold paragraph is buried below distractors in semantic search because cosine similarity between the query and the target paragraph is lower than that of 8 thematically similar distractors.

Nexus-5 adds four targeted fixes:

| Component | What It Does | Why It Helps |
|-----------|-------------|-------------|
| **A1/A3: Enhanced Title Index** | BM25 scoring on titles, alias normalization (strips parenthetical disambiguators), multi-step lookup: exact → alias → substring → BM25 → semantic | The bridge entity "Dwarka" now finds `[Dwarka]` by title in O(1) instead of relying on cosine similarity where it ranks 10th |
| **A2: Constrained Bridge Extraction** | Candidates are drawn from known page titles, not free-generated by the LLM | Changes bridge extraction from open-ended generation (~60% accurate) to constrained selection (~85%+) |
| **A4: Paragraph-Pair Reranking** | After retrieving hop-1 and hop-2 paragraphs, score all (h1, h2) pairs by shared entity overlap and bridge mention | Verifies the two paragraphs actually form a coherent reasoning chain, not just individually relevant |
| **A5: Enhanced Full-Context Fallback** | When bridge confidence is low and ≤15 paragraphs are stored, feed everything to the LLM | Safety net — for HotpotQA's 10 paragraphs (~2000 tokens), this fits within the 4096 context window |

---

## How Is It Different from RAG?

Standard RAG (Retrieval-Augmented Generation) is a one-shot retrieve-then-generate pipeline:

```
RAG:     Query → Embed → Top-k retrieval → Concatenate → LLM → Answer
Nexus-5: Query → Embed → Retrieve → Extract bridge → Lookup → Retrieve again
                                                       → Rerank pairs → LLM → Answer
```

| Dimension | Standard RAG | Nexus-5 |
|-----------|-------------|---------|
| **Retrieval** | Single-pass: embed query, cosine similarity, return top-k | Multi-hop: retrieve, identify bridge entity, look up by title, retrieve again — up to 7 hops |
| **Memory structure** | Flat vector store (one embedding per chunk) | Dual-stream: typed slots with PTC tags + 3-tier latent pyramid with access-based promotion |
| **Routing** | Fixed: always retrieve k documents | Adaptive: entropy-gated k (3-10), dynamic depth, confidence-based stopping |
| **Bridge questions** | Fails when the second document doesn't match the original query | Title-aware lookup bypasses semantic similarity for bridge entities |
| **Deduplication** | None or basic | Subject-aware: won't merge "Entity_176 LIKES red" and "Entity_131 LIKES red" |
| **Context format** | Concatenated chunks | Narrative accumulation: "Fact A. Furthermore, Fact B." (+33pp EM) |
| **Failure handling** | Single generation pass | Two-pass: if pass 1 refuses, pass 2 uses strict extraction prompt with narrowed evidence |

**In short:** RAG retrieves once and hopes the answer is in the top-k. Nexus-5 retrieves iteratively, following chains of reasoning, and uses structural knowledge (titles, PTC tags) to find documents that semantic similarity misses.

### Comparison with Other Agent Types

| Agent Type | Approach | Nexus-5 Difference |
|-----------|---------|-------------------|
| **Standard RAG** (LangChain, LlamaIndex) | Retrieve chunks → concatenate → generate | Nexus-5 does multi-hop chain reasoning, not single-pass retrieval |
| **ReAct agents** (reason-act-observe loops) | LLM decides what tool to call each step | Nexus-5's routing is algorithmic (entropy-based), not LLM-decided — faster, more deterministic |
| **Graph RAG** (knowledge graph retrieval) | Pre-built knowledge graph with entity-relation triples | Nexus-5 builds PTC tags on-the-fly from regex patterns — no upfront graph construction, but less precise for complex ontologies |
| **Trainable memory agents** (Nexus-2) | Learned memory projections, trained on task data | Nexus-5 is inference-only — no training needed, but can't adapt its encoder to domain-specific data |
| **Long-context LLMs** (Claude, GPT-4 with 128k context) | Feed everything into the context window | Nexus-5 runs on a 7B model with 4096 tokens — retrieval is necessary, not optional. Much cheaper to run |

---

## Strengths

1. **Multi-hop reasoning works.** 2-hop questions on natural text score 100%. The bridge recovery pipeline correctly identifies connecting entities and looks them up by title.

2. **Structured facts are near-perfect.** PTC regex extraction + text search gives deterministic retrieval for structured chains. No LLM calls needed for "Alpha KNOWS Bravo KNOWS Charlie" chains.

3. **Noise-robust.** 100% accuracy when target facts are buried among 15 thematically similar distractors. The hybrid scoring (cosine + keyword + subject match) discriminates well.

4. **Runs on modest hardware.** One GPU, 5GB VRAM for the LLM, ~1GB for the encoder. No training. Latency is 400-2000ms per query.

5. **No hallucination by design.** The system prompt instructs "never fabricate" and the two-pass pipeline means the LLM only extracts answers from retrieved evidence, never generates from parametric knowledge.

6. **Deterministic where possible.** Greedy decoding, regex-based PTC extraction, title-based lookup, pattern-matched chain traversal — the LLM is only invoked when algorithmic methods aren't sufficient.

7. **Correction handling.** The `correction` slot type overwrites previous facts, and the system prompt supports `[TOOL_CALL: correct]` for runtime updates.

---

## Weaknesses

1. **3-hop natural language reasoning drops to 50%.** The chain breaks when the bridge extractor picks the wrong connecting entity at hop 2. Each hop is ~85% accurate, so 3 hops = 0.85^3 ≈ 61%.

2. **The frozen encoder is a ceiling.** MiniLM-L6-v2 (384d) cannot discriminate semantically similar paragraphs. When 8 paragraphs about radar stations are more similar to the query than the one about Dwarka, cosine similarity alone won't find Dwarka — that's why the title index exists, but it only works for Wikipedia-format text with `[Title]` prefixes.

3. **PTC extraction only covers structured patterns.** The 16 regex patterns handle "X KNOWS Y", "X lives in Y", etc. — but not natural language like "Marie Curie discovered two elements". Unstructured text falls back to pure semantic search, losing the precision benefits.

4. **4096 token context window is tight.** HotpotQA's 10 paragraphs (~2000 tokens) fit, but a system with 50+ paragraphs would overflow. The full-context fallback can't handle large document sets.

5. **No learning from mistakes.** The agent doesn't update its retrieval strategy based on whether previous answers were correct. Each query is independent.

6. **Single-model bottleneck.** Qwen-7B-4bit has limited reasoning ability. It sometimes refuses to answer despite having the evidence, which is why pass 2 exists. A larger or more capable model would improve accuracy significantly.

7. **Title-dependent bridge recovery.** The enhanced title index (Nexus-5's main improvement) only works when facts have bracketed title prefixes. For free-form text without titles, bridge recovery falls back to LLM extraction, which is noisy.

8. **No training, no adaptation.** The encoder never fine-tunes on domain-specific data. A medical knowledge base and a sports knowledge base use the same generic MiniLM embeddings.

---

## Benchmark Results

Tested with `benchmarks/real_world_suite.py` (quick mode, 4 suites, no HotpotQA):

| Suite | Score | Detail |
|-------|-------|--------|
| Wiki Recall | 93.75% (15/16) | Marie Curie 100%, Alan Turing 100%, Great Wall 80% |
| Conversation Memory | 95.45% (21/22) | Personal facts 100%, technical project 87.5%, corrections 100% |
| Noise Robustness | 100% (7/7) | Target facts found among 15 distractors |
| Real Multi-Hop | 85.71% (6/7) | 2-hop 100%, 3-hop 50% |
| **Overall** | **93.28%** | Weighted average |

Median latency: 434-2045ms per query depending on complexity.

---

## Use Cases

### Good Fit

- **Knowledge-base QA**: Ingest company documentation, product specs, or policy documents and answer questions — including those requiring connecting information across documents
- **Research assistant**: Feed in papers or notes and ask questions that require synthesizing across sources
- **Tutoring/education**: Teach facts about a subject, then quiz — the agent tracks what it knows and admits what it doesn't
- **Customer support memory**: Remember user profile details, past interactions, technical specifications across a conversation
- **Data room analysis**: Ingest a set of related documents (financial reports, contracts, technical specs) and answer cross-referencing questions

### Poor Fit

- **Real-time large-corpus search**: 10,000 slots is a hard ceiling; for millions of documents, use a proper vector database with Nexus-5 as the reasoning layer on top
- **Tasks requiring parametric knowledge**: The agent deliberately avoids using the LLM's built-in knowledge — it only answers from memory. If nothing is taught, it knows nothing
- **Creative generation**: The system prompt and two-pass pipeline are optimized for factual extraction, not creative writing
- **Multi-modal**: Text only — no images, tables, or structured databases

---

## How to Adapt and Improve

### Short-Term (Targeted Fixes)

1. **Run the full HotpotQA benchmark** (50 questions, including bridge questions) to measure the actual bridge recovery lift vs. Nexus-4's 44%. The spec targets 65%+.

2. **Improve 3-hop accuracy.** The 50% failure rate at 3 hops comes from error compounding in bridge extraction. Options:
   - Feed more context to the bridge extractor (currently top 3 texts, could use top 5)
   - Use a beam search approach: maintain 2-3 candidate bridges at each hop instead of committing to one
   - Add a verification step: after extracting the chain, ask the LLM "does this chain answer the question?" before committing

3. **Expand PTC patterns.** Add regex patterns for natural language relations: "X discovered Y", "X invented Y", "X is the capital of Y", "X was founded by Y". Each pattern gives deterministic retrieval for that relation type.

4. **Swap the LLM.** Qwen-7B-4bit is the bottleneck for reasoning. A 13B or 70B model (or an API call to a frontier model) would improve bridge extraction accuracy and answer quality with no other changes.

### Medium-Term (Architecture Evolution)

5. **Learned encoder fine-tuning.** Fine-tune MiniLM on domain-specific data (or swap to a larger encoder like E5-large-v2 at 1024d) to improve base cosine similarity discrimination. This is the single highest-impact change.

6. **IWRS scoring for the contextual pyramid.** Replace the simple access-count promotion with Importance-Weighted Retrieval Scoring (D-413), where tier promotion is based on how useful a fact was for answering previous questions.

7. **Dynamic reasoning depth controller.** Replace the entropy-based stopping heuristic with a learned meta-routing head that outputs continue/stop probabilities. This would allow the system to handle 5+ hop chains reliably.

8. **Write-gating for episodic memory.** Currently all taught facts are stored unconditionally. A write gate that evaluates novelty, importance, and redundancy before storing would improve memory quality at high scale.

9. **Sentence-level storage.** Currently paragraphs are stored whole, which dilutes the embedding signal. Splitting into sentences and storing each separately (with back-pointers to the paragraph) would improve retrieval precision — but requires careful dedup to avoid slot explosion.

### Long-Term (Research Directions)

10. **Training-time intermediate supervision.** Instead of inference-only, train the encoder end-to-end with supervision at each hop of a multi-hop chain. This is the approach used by successful HotpotQA systems but requires labeled data and a training pipeline.

11. **Curriculum learning.** Train on progressively harder chains (1-hop → 2-hop → 5-hop) to break through the current 3-hop ceiling. Research finding D-128 shows this approach works for grokking multi-hop reasoning.

12. **Typed graph heads (TME).** Replace the flat slot structure with relation-typed queries that combine entity IDs with relationship signatures. This would allow queries like "who did X marry?" to be answered without the LLM by traversing typed edges directly.

13. **Scale the memory.** Replace the in-memory numpy arrays with a proper vector database (FAISS, Qdrant, Weaviate) for millions of facts. The title index and PTC tags would become metadata filters on the vector search.

14. **Multi-model ensemble.** Use a small fast model (7B) for routine queries and escalate to a large model (70B+) only for complex multi-hop questions where the small model fails. The entropy gate already identifies uncertain queries — route those to the bigger model.

---

## File Structure

```
nexus-5/
├── nexus5/
│   ├── __init__.py                  # Package, v0.1.0
│   ├── config.py                    # 30+ hyperparameters with anti-pattern guards
│   ├── agent.py                     # Main orchestrator (Nexus5Agent)
│   ├── memory/
│   │   ├── encoder.py               # Frozen MiniLM-L6-v2 (384d)
│   │   ├── commitment_store.py      # Typed slots + title index + BM25
│   │   ├── contextual_pyramid.py    # 3-tier latent storage
│   │   └── dual_stream.py           # Merge layer + entity extraction
│   ├── routing/
│   │   ├── entropy_gate.py          # Shannon entropy → routing decisions
│   │   └── meta_router.py           # Per-hop projections, dynamic depth
│   ├── reasoning/
│   │   ├── bridge_extractor.py      # Constrained title-aware extraction
│   │   └── chain_of_memory.py       # Multi-hop + pair reranking
│   └── generation/
│       └── llm_engine.py            # Qwen-7B-4bit, two-step tokenization
├── benchmarks/
│   ├── adapter.py                   # Nexus5Adapter (teach/query/reset)
│   └── real_world_suite.py          # 5 suites: HotpotQA, Wiki, Conv, Noise, MultiHop
├── run_benchmark.py                 # Entry point
├── requirements.txt                 # torch (CUDA 12.1), transformers, etc.
├── ARCHITECTURE_VISION.md           # Deferred architecture ideas (Phase B)
├── BRIDGE_RECOVERY_PLAN.md          # Implementation plan (Phase A) — what was built
└── NEXUS5.md                        # This document
```

---

## Key Design Decisions and Their Rationale

| Decision | Rationale | Research Finding |
|----------|-----------|-----------------|
| Hard slot assignment (not soft gating) | Soft gating accuracy plateaus at 1/n | L-362 |
| Semantic descriptors as retrieval keys | +15.8pp over exact entity names | D-422 |
| Dedup threshold 0.98 with subject check | Prevents merging different entities with similar embeddings | D-377 |
| Entropy-based routing (not output softmax) | Memory attention gaps 15x larger, more reliable signal | D-108, D-109 |
| Per-hop projections (not shared) | Shared projections collapse at depth ≥ 3 | L-036 |
| Narrative accumulation (not entity lists) | +33pp exact match at k=10 | D-316 |
| Top-3 retrieval (not top-10) | Selective top-3 beats top-10 on precision | D-261 |
| Dynamic depth up to 7 hops | K=3 ceiling is architecture-intrinsic | D-329 |
| Two-step tokenization | `apply_chat_template(return_tensors='pt')` silently truncates | L-347 |
| Don't widen hop-1 k | Expanding hop-1 from k=3 to k=5 hurts hop-2 by -12pp | D-807 |
| Greedy decoding at temp < 0.15 | Deterministic, reproducible answers for factual QA | Standard practice |
