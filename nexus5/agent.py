"""Nexus-5 Agent — bridge QA recovery on top of Nexus-4 dual-stream architecture.

Fork of Nexus-4 with targeted bridge pipeline improvements.
Pipeline: Encode → Route → Reason (with bridge recovery) → Generate
"""

import logging
import re
import time
from typing import Any, Dict, List, Optional

from .config import Nexus5Config
from .memory.encoder import FrozenEncoder
from .memory.dual_stream import DualStreamMemory
from .routing.entropy_gate import EntropyAdaptiveGate
from .routing.meta_router import MetaRouter
from .reasoning.bridge_extractor import BridgeExtractor
from .reasoning.chain_of_memory import ChainOfMemoryReasoner
from .generation.llm_engine import LLMEngine

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are NEXUS-5, an advanced AI assistant with dual-stream persistent memory and dynamic multi-hop reasoning.

You have access to your memory — a network of interconnected facts stored in both structured and latent forms. When [Retrieved Memory] appears below, those are facts you know. Trust them fully.

CRITICAL RULES:
1. If the answer IS in [Retrieved Memory], use it confidently and directly.
2. If the answer is NOT in [Retrieved Memory], say "That information is not in my memory."
3. NEVER fabricate facts, names, numbers, or URLs.
4. When the user teaches you something new, acknowledge it and remember it.
5. Be concise: 1-3 sentences unless more detail is requested.
6. For multi-hop questions, reason step-by-step using the narrative chain provided.

Available tools (invoke with [TOOL_CALL: name | argument]):
- remember | fact1; fact2; fact3 — Store new facts (semicolon-separated)
- correct | wrong info | correct info — Fix an incorrect memory
- think | question — Reason through a complex question step by step
"""


class Nexus5Agent:
    """Main Nexus-5 agent with bridge QA recovery pipeline."""

    def __init__(self, config: Optional[Nexus5Config] = None, device: str = "auto"):
        self.config = config or Nexus5Config()

        if device != "auto":
            self.config.device = device

        import torch
        if self.config.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.config.device

        self.encoder = FrozenEncoder(
            model_name=self.config.encoder_model,
            device=self._device,
        )

        self.memory = DualStreamMemory(
            encoder=self.encoder,
            config=self.config,
        )

        self.entropy_gate = EntropyAdaptiveGate(
            entropy_low=self.config.entropy_low,
            entropy_high=self.config.entropy_high,
            base_k=self.config.default_k,
            max_k=self.config.max_k,
        )

        self.meta_router = MetaRouter(
            d_embed=self.config.d_embed,
            max_hops=self.config.max_hops,
            stop_threshold=self.config.stop_threshold,
            entropy_gate=self.entropy_gate,
        )

        self.llm = LLMEngine(
            model_name=self.config.model_name,
            device=self._device,
            use_4bit=self.config.use_4bit,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            repetition_penalty=self.config.repetition_penalty,
            top_p=self.config.top_p,
            max_context_length=self.config.max_context_length,
        )

        self.bridge_extractor = BridgeExtractor(llm=self.llm)

        self.reasoner = ChainOfMemoryReasoner(
            memory=self.memory,
            bridge_extractor=self.bridge_extractor,
            max_hops=self.config.max_hops,
            top_k_per_hop=self.config.default_k,
            pair_rerank=self.config.pair_rerank_enabled,
            full_context_max=self.config.full_context_max_paragraphs,
        )

        self.history: List[Dict[str, str]] = []

    _REFUSAL_PATTERNS = [
        'not in my memory',
        'not in my retrieved memory',
        'i don\'t have',
        'i do not have',
        'information is not available',
        'does not provide',
        'does not contain',
        'no information about',
        'cannot determine',
        'cannot answer',
        'not enough information',
        'not mentioned in',
    ]

    def interact(self, user_input: str) -> str:
        """Process a user query and return a response."""
        self._extract_and_store_facts(user_input)

        initial_results = self._entity_aware_retrieval(user_input)

        reasoning_result = self.reasoner.reason(user_input, initial_results=initial_results)
        narrative = reasoning_result["narrative"]
        hops_used = reasoning_result["hops_used"]
        chain = reasoning_result["chain"]

        log.info("Reasoning: %d hops, %d chain entries, bridges=%s",
                 hops_used, len(chain),
                 reasoning_result["bridge_entities"])

        scores = reasoning_result["per_hop_scores"]
        confidence, route = self.entropy_gate.confidence_level(scores)

        messages = self._build_messages(user_input, narrative, route)

        response = self.llm.generate(
            messages,
            greedy=(self.config.temperature < self.config.greedy_temp_threshold),
        )

        response = self._handle_tool_calls(response, user_input)
        response = self._extract_structured_answer(response)

        # Pass 2: if pass 1 refused but we had evidence, retry with directive prompt
        if chain and self._is_refusal(response):
            log.info("Pass 1 refused with %d evidence texts, attempting pass 2", len(chain))
            pass2 = self._extraction_pass2(user_input, chain)
            if pass2:
                pass2 = self._extract_structured_answer(pass2)
                if not self._is_refusal(pass2):
                    log.info("Pass 2 recovered answer: %s", pass2[:100])
                    response = pass2

        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": response})
        if len(self.history) > 20:
            self.history = self.history[-20:]

        return response

    def interact_with_metadata(self, user_input: str) -> Dict[str, Any]:
        """Process a user query and return response with full diagnostic metadata."""
        t0 = time.perf_counter()

        self._extract_and_store_facts(user_input)

        initial_results = self._entity_aware_retrieval(user_input)

        reasoning_result = self.reasoner.reason(user_input, initial_results=initial_results)
        narrative = reasoning_result["narrative"]
        hops_used = reasoning_result["hops_used"]
        chain = reasoning_result["chain"]

        scores = reasoning_result["per_hop_scores"]
        confidence, route = self.entropy_gate.confidence_level(scores)
        entropy = self.entropy_gate.compute_entropy(scores)

        # Build references from initial retrieval results
        references = []
        if initial_results:
            for text, score in initial_results[:8]:
                references.append({"text": text, "score": round(float(score), 4), "source": "retrieval"})

        messages = self._build_messages(user_input, narrative, route)

        response = self.llm.generate(
            messages,
            greedy=(self.config.temperature < self.config.greedy_temp_threshold),
        )

        response = self._handle_tool_calls(response, user_input)
        response = self._extract_structured_answer(response)

        # Pass 2: if pass 1 refused but we had evidence, retry
        if chain and self._is_refusal(response):
            pass2 = self._extraction_pass2(user_input, chain)
            if pass2:
                pass2 = self._extract_structured_answer(pass2)
                if not self._is_refusal(pass2):
                    response = pass2

        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": response})
        if len(self.history) > 20:
            self.history = self.history[-20:]

        latency_ms = (time.perf_counter() - t0) * 1000

        return {
            "answer": response,
            "confidence": round(float(confidence), 4),
            "routing_decision": route,
            "entropy": round(float(entropy), 4),
            "hops_used": hops_used,
            "references": references,
            "reasoning_chain": chain[:10],
            "bridge_entities": reasoning_result.get("bridge_entities", []),
            "latency_ms": round(latency_ms, 1),
        }

    _ANSWER_PATTERN = re.compile(r'(?i)\b(?:final\s+)?answer\s*:\s*(.+)')

    def _extract_structured_answer(self, response: str) -> str:
        """Extract the 'Answer: X' line if present (D-285 format enforcement)."""
        if not response:
            return response

        for line in reversed(response.strip().split('\n')):
            m = self._ANSWER_PATTERN.search(line)
            if m:
                answer = m.group(1).strip().rstrip('.')
                if answer and answer.lower() not in ("i don't know", "unknown", "n/a", "none"):
                    log.info("Extracted structured answer: '%s'", answer)
                    return answer
                return response
        return response

    def _is_refusal(self, response: str) -> bool:
        """Check if the response indicates the LLM refused to answer."""
        if not response or not response.strip():
            return True
        resp_lower = response.lower()
        return any(p in resp_lower for p in self._REFUSAL_PATTERNS)

    def _extraction_pass2(self, question: str, chain: List[str]) -> Optional[str]:
        """Directive extraction pass over narrowed evidence."""
        evidence = chain[:3] if len(chain) <= 5 else self._pick_top_evidence(question, chain)

        evidence_block = "\n\n".join(f"Fact {i+1}: {t}" for i, t in enumerate(evidence))

        messages = [
            {"role": "system", "content": (
                "You are an answer extraction system. Given a question and supporting facts, "
                "extract the shortest exact answer. Rules:\n"
                "1. The answer IS in the facts below. Find it.\n"
                "2. Return ONLY the answer — a name, number, yes/no, or short phrase.\n"
                "3. Do NOT say 'not in my memory' or 'I don't know'.\n"
                "4. If the question asks yes/no, answer 'Yes' or 'No' first, then briefly explain.\n"
                "5. Prefer exact spans from the evidence over paraphrasing."
            )},
            {"role": "user", "content": (
                f"Question: {question}\n\n"
                f"Supporting facts:\n{evidence_block}\n\n"
                f"Answer:"
            )},
        ]

        try:
            return self.llm.generate(messages, greedy=True)
        except Exception as e:
            log.warning("Pass 2 extraction failed: %s", e)
            return None

    def _pick_top_evidence(self, question: str, chain: List[str]) -> List[str]:
        """Pick the 3 most relevant evidence texts for pass 2."""
        q_tokens = set(re.findall(r'\w+', question.lower()))
        scored = []
        for text in chain:
            t_tokens = set(re.findall(r'\w+', text.lower()))
            overlap = len(q_tokens & t_tokens)
            scored.append((text, overlap))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [t for t, _ in scored[:3]]

    def _build_messages(
        self,
        user_input: str,
        context: str,
        route: str,
    ) -> List[Dict[str, str]]:
        """Build chat messages for the LLM."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        for msg in self.history[-10:]:
            messages.append(msg)

        if context and route != "REJECT":
            if route in ("HEDGE", "SKIP"):
                context_block = f"[Retrieved Memory (uncertain — verify before using)]\n{context}"
            else:
                context_block = f"[Retrieved Memory]\n{context}"
            answer_instruction = (
                "\n\nThink step by step, then provide your final answer on the last line "
                "in the format: Answer: <short answer>\n"
                "The answer must be the shortest exact span from the evidence — "
                "a name, number, yes/no, or short phrase."
            )
            user_msg = f"{context_block}\n\nUser: {user_input}{answer_instruction}"
        else:
            user_msg = user_input

        messages.append({"role": "user", "content": user_msg})
        return messages

    _STOP_WORDS = frozenset({
        'what', 'where', 'who', 'which', 'when', 'how', 'why', 'does', 'did',
        'is', 'are', 'was', 'were', 'the', 'that', 'this', 'from', 'with',
        'for', 'not', 'all', 'but', 'can', 'has', 'have', 'using', 'rule',
        'starting', 'following', 'links', 'times', 'hops', 'steps',
        'like', 'own', 'know', 'reach', 'three', 'boxes', 'key',
        'if', 'and', 'or', 'then', 'furthermore',
    })

    def _entity_aware_retrieval(self, query: str):
        """Merge text-based entity search with semantic retrieval."""
        seen = set()
        merged = []

        for entity in re.findall(r'\b(Entity_\d+)\b', query, re.IGNORECASE):
            for text, score in self.memory.text_search(entity, top_k=5):
                if text not in seen:
                    seen.add(text)
                    merged.append((text, score))

        if not merged:
            for entity in re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', query):
                if entity.lower() in self._STOP_WORDS:
                    continue
                for text, score in self.memory.text_search(entity, top_k=3):
                    if text not in seen:
                        seen.add(text)
                        merged.append((text, score))

        if not merged:
            for entity in re.findall(r'\b([A-Z][a-zA-Z]*(?:_\d+)?)\b', query):
                if entity.lower() in self._STOP_WORDS:
                    continue
                for text, score in self.memory.text_search(entity, top_k=3):
                    if text not in seen:
                        seen.add(text)
                        merged.append((text, score))

        if not merged:
            return None

        semantic_results = self.memory.retrieve(query, top_k=8)

        for text, score in semantic_results:
            if text not in seen:
                seen.add(text)
                merged.append((text, score))

        return merged[:12] if merged else None

    def _extract_and_store_facts(self, user_input: str):
        """Extract factual statements from user input and store them."""
        fact_patterns = [
            (r"\bmy name is\s+(.+?)(?:\.|$)", "identity"),
            (r"\bi am\s+(.+?)(?:\.|$)", "identity"),
            (r"\bi live in\s+(.+?)(?:\.|$)", "fact"),
            (r"\bi work (?:at|for)\s+(.+?)(?:\.|$)", "fact"),
            (r"\bremember that\s+(.+?)(?:\.|$)", "fact"),
        ]

        for pattern, slot_type in fact_patterns:
            match = re.search(pattern, user_input, re.IGNORECASE)
            if match:
                fact = match.group(1).strip()
                self.memory.store(f"User: {fact}", slot_type=slot_type)

    def _handle_tool_calls(self, response: str, user_input: str) -> str:
        """Process tool calls in the response."""
        pattern = re.compile(self.config.tool_call_pattern)
        calls = 0

        while calls < self.config.max_tool_calls:
            match = pattern.search(response)
            if not match:
                break

            name = match.group(1).strip().lower()
            arg = match.group(2).strip()
            calls += 1

            result = self._execute_tool(name, arg, user_input)
            response = response[:match.start()] + result + response[match.end():]

        return response.strip()

    def _execute_tool(self, name: str, arg: str, user_input: str) -> str:
        """Execute a tool call."""
        if name == "remember":
            facts = [f.strip() for f in arg.split(";") if f.strip()]
            for fact in facts:
                self.memory.store(fact, slot_type="fact")
            return f"(Stored {len(facts)} fact(s))"

        elif name == "correct":
            parts = [p.strip() for p in arg.split("|")]
            if len(parts) >= 2:
                self.memory.store(parts[1], slot_type="correction")
                return f"(Corrected: {parts[0]} -> {parts[1]})"
            return "(Correction failed)"

        elif name == "think":
            result = self.reasoner.reason(arg)
            if result["chain"]:
                return f"(Reasoning: {result['narrative'][:200]}...)"
            return "(No relevant memories)"

        return f"(Unknown tool: {name})"

    def reset(self):
        """Clear all memory and history (for benchmark isolation)."""
        self.memory.clear()
        self.history.clear()
