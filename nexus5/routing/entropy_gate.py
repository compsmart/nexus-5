"""Entropy-Adaptive Gate — uses memory attention for routing decisions.

Key findings:
- D-108: Memory attention gaps 15x larger than output softmax — use memory attention.
- D-109: Output softmax entropy is unreliable for routing.
- D-793: Entropy-adaptive k improves coverage on uncertain queries.
"""

import logging
from typing import List, Tuple

import numpy as np

log = logging.getLogger(__name__)


class EntropyAdaptiveGate:
    """Entropy-based routing gate using memory attention scores."""

    def __init__(
        self,
        entropy_low: float = 0.3,
        entropy_high: float = 1.5,
        base_k: int = 3,
        max_k: int = 10,
    ):
        self.entropy_low = entropy_low
        self.entropy_high = entropy_high
        self.base_k = base_k
        self.max_k = max_k

    def compute_entropy(self, scores: List[float]) -> float:
        """Compute Shannon entropy of similarity score distribution."""
        if not scores or len(scores) < 2:
            return 0.0

        arr = np.array(scores, dtype=np.float64)
        arr = np.maximum(arr, 1e-10)
        total = arr.sum()
        if total <= 0:
            return 0.0

        probs = arr / total
        entropy = -float(np.sum(probs * np.log(probs + 1e-10)))
        return entropy

    def should_stop(self, scores: List[float]) -> bool:
        """Determine if routing should stop based on retrieval entropy."""
        entropy = self.compute_entropy(scores)
        return entropy < self.entropy_low

    def should_continue(self, scores: List[float]) -> bool:
        """Determine if routing should continue (high entropy = uncertainty)."""
        entropy = self.compute_entropy(scores)
        return entropy >= self.entropy_low

    def adaptive_k(self, scores: List[float]) -> int:
        """Compute adaptive top-k based on entropy."""
        entropy = self.compute_entropy(scores)

        if entropy <= self.entropy_low:
            return self.base_k
        elif entropy >= self.entropy_high:
            return self.max_k
        else:
            ratio = (entropy - self.entropy_low) / (self.entropy_high - self.entropy_low)
            return int(self.base_k + ratio * (self.max_k - self.base_k))

    def confidence_level(self, scores: List[float]) -> Tuple[float, str]:
        """Compute confidence level and routing decision."""
        if not scores:
            return 0.0, "REJECT"

        max_score = max(scores)
        entropy = self.compute_entropy(scores)

        if max_score >= 0.40 and entropy < self.entropy_high:
            return max_score, "INJECT_FULL"
        elif max_score >= 0.25:
            if entropy < self.entropy_low:
                return max_score, "INJECT_TOP1"
            else:
                return max_score, "HEDGE"
        elif max_score >= 0.10:
            return max_score, "SKIP"
        else:
            return max_score, "REJECT"
