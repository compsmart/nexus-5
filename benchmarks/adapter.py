"""Clean adapter wrapping the Nexus-5 agent for benchmarking.

No shortcuts — all queries go through the real agent pipeline.
"""

import sys
from pathlib import Path

# Ensure nexus-5 root is importable
_NEXUS5_DIR = Path(__file__).resolve().parent.parent
if str(_NEXUS5_DIR) not in sys.path:
    sys.path.insert(0, str(_NEXUS5_DIR))


class Nexus5Adapter:
    """Wraps the actual Nexus5Agent for benchmark evaluation."""

    agent_name = "nexus-5"

    def __init__(self, device="cpu", **kwargs):
        self.device = device
        self._agent = None
        self.model_name = "Qwen/Qwen2.5-7B-Instruct"

    def _ensure_loaded(self):
        if self._agent is not None:
            return
        from nexus5.config import Nexus5Config
        from nexus5.agent import Nexus5Agent
        cfg = Nexus5Config()
        self._agent = Nexus5Agent(config=cfg, device=self.device)

    def reset(self):
        self._ensure_loaded()
        self._agent.reset()

    def teach(self, text: str):
        self._ensure_loaded()
        self._agent.memory.store(text, slot_type="fact")

    def query(self, text: str) -> str:
        self._ensure_loaded()
        return self._agent.interact(text)
