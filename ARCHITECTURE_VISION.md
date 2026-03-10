# Nexus-5: Architecture Vision (Deferred)

## Status: DESIGN DOCUMENT — Not for immediate implementation

This document captures the larger "Memory-Native Meta-Routing" architecture vision.
It is separated from the Bridge Recovery Plan (BRIDGE_RECOVERY_PLAN.md) which is the
immediate implementation target. Items here should only be promoted to implementation
after Phase A proves which retrieval improvements actually move the needle.

## The Vision: Memory-Native Meta-Routing

Move beyond "bolt-on" memory (RAG, external KV stores) toward a model where memory
traversal is a core computation. The architecture treats retrieval as reasoning,
not as a preprocessing step.

## Components (Deferred)

### 1. Handicapped Backbone
- Small Transformer/LSTM with reduced capacity to force reliance on external memory
- **Defer because**: The benchmark failure is retrieval, not backbone capacity.
  The frozen MiniLM encoder is already "handicapped" — it can't memorize facts.

### 2. Typed Graph Heads (TME)
- Relation-typed queries that combine entity IDs with relationship signatures (L-339)
- **Partially implemented in nexus-4**: PTC tags do subject/predicate/object extraction
  for structured facts. Missing for Wikipedia text.
- **Phase B candidate**: After title-based lookup works, TME could improve
  multi-relation discrimination at high entity counts.

### 3. Dynamic Reasoning Depth Controller
- Meta-routing head with continue/stop signal per hop
- Per-hop projection layers (L-036)
- **Defer because**: HotpotQA needs exactly 2 hops. Dynamic depth is relevant for
  5+ hop chains which aren't the current bottleneck.
- **Phase B candidate**: If we add benchmarks requiring 3+ real-world hops.

### 4. Dual-Stream Memory Interface
- Structured Stream (Commitment Store): Already implemented in nexus-4
- Latent Stream (Contextual Pyramid): Already implemented in nexus-4
- **What's missing**: Write-gating for episodic memory (L-362), IWRS scoring (D-413)
- **Phase B candidate**: IWRS scoring for the contextual pyramid tier promotion

### 5. Entropy-Adaptive Routing (D-793)
- Dynamic confidence thresholds during inference
- Default k=3 retrieval depth (D-807)
- **Already partially implemented in nexus-4**: entropy_gate.py exists
- **Phase B candidate**: Tune thresholds on real HotpotQA data after Phase A

### 6. Training Recipe (2-Phase)
- Phase 1: Handicapped warmup on synthetic tasks
- Phase 2: Intermediate supervision with chain-of-memory
- **Defer because**: Nexus-4/5 are inference-only agents. Training requires a
  different development pipeline and is a separate research track.

## Lab Findings Catalog

### Directly relevant (used in Bridge Recovery Plan)
- D-422: Semantic descriptors > exact entity names for retrieval
- D-807: Don't widen hop-1 k — fix hop-2 lookup instead
- D-316: Narrative accumulation for context formatting
- D-108/D-109: Memory attention for confidence routing
- D-220: Adversarial validation on real data
- L-299: LLM reasoning is bottleneck after retrieval solved

### Relevant to future architecture (deferred)
- L-362: Hard slot assignment for binding problem
- L-348: Static AMM slots need write mechanism
- D-128: Intermediate supervision for multi-hop grokking
- D-329/D-330: K=3 ceiling is architecture-intrinsic
- L-376: Single-hop doesn't generalize to multi-hop zero-shot
- D-263: Entropy-adaptive recency bias
- D-413: IWRS zero-LLM compression matches RAG
- L-036: Per-hop projections required for N≥3

### Anti-patterns (always applicable)
- Never use output softmax for routing (D-108)
- Never widen hop-1 k without measuring hop-2 impact (D-807)
- Never use guidance tokens for multi-hop reasoning (L-254)
- Never use BiLSTM for key computation (L-025)
- Never combine entropy + RQA dual losses (D-330)
- Validate gates on realistic data, not synthetic-only (D-220)

## When to Promote Items to Implementation

An item moves from this document to an implementation plan when:

1. Phase A is complete and bridge accuracy is measured
2. A specific benchmark failure is traced to the deferred component
3. The expected lift is quantified against the specific failure
4. The implementation is scoped to the narrowest change that tests the hypothesis

Do NOT implement items from this document as a batch. Each should be a
separate, measurable experiment with clear before/after metrics.

## Relationship to Other Agents

| Agent | Architecture | Strengths | Weaknesses |
|-------|-------------|-----------|------------|
| Nexus-2 | Trainable AMM + fixed N-hop | Best synthetic (0.98) | No real-world benchmark |
| Nexus-3 | Inference-only narrative | Simple, fast | Weak multihop (0.61) |
| Nexus-4 | Dual-stream + entropy routing | Strong synthetic (0.98), real-world baseline (0.85) | Bridge questions (44%) |
| **Nexus-5** | Nexus-4 + title-aware bridge pipeline | Target: bridge 65%+ | TBD |

Nexus-5 is NOT a rewrite of nexus-4. It is nexus-4 with a targeted bridge recovery
patch. The codebase should fork from nexus-4 and modify only the retrieval pipeline.
