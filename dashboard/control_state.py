"""Persisted control-plane state: the knobs an operator can push at runtime.

Maps directly onto the project's real config fields:
  nprobe          -> IndexConfig.nprobe
  local_top_m     -> QueryConfig.local_top_m
  active_shards   -> which of `total_shards` are in the probe set P
  timeout_s       -> PipelineConfig.timeout_s (straggler cutoff; 0 = wait-all)
  cost_per_node_hour -> assumption behind the cost/query KPI, editable in the UI
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

STATE_PATH = Path(__file__).parent / "control_state.json"

DEFAULT_TOTAL_SHARDS = 4


@dataclass
class ControlState:
    nprobe: int = 16
    local_top_m: int = 50
    total_shards: int = DEFAULT_TOTAL_SHARDS
    active_shards: list[int] = field(default_factory=lambda: list(range(DEFAULT_TOTAL_SHARDS)))
    timeout_s: float = 0.0
    cost_per_node_hour: float = 0.08

    def clamp(self) -> None:
        self.nprobe = max(1, min(512, int(self.nprobe)))
        self.local_top_m = max(1, min(500, int(self.local_top_m)))
        self.total_shards = max(1, min(16, int(self.total_shards)))
        self.active_shards = sorted(
            {s for s in self.active_shards if 0 <= s < self.total_shards}
        ) or [0]
        self.timeout_s = max(0.0, min(2.0, float(self.timeout_s)))
        self.cost_per_node_hour = max(0.0, float(self.cost_per_node_hour))


_lock = threading.Lock()


def load() -> ControlState:
    with _lock:
        if STATE_PATH.exists():
            try:
                data = json.loads(STATE_PATH.read_text())
                st = ControlState(**{k: v for k, v in data.items() if k in ControlState.__annotations__})
                st.clamp()
                return st
            except (OSError, TypeError, ValueError):
                pass  # unreadable or hand-edited file: fall back to the defaults
        return ControlState()


def save(state: ControlState) -> None:
    state.clamp()
    with _lock:
        STATE_PATH.write_text(json.dumps(asdict(state), indent=2))


def update(patch: dict) -> ControlState:
    """Apply the known fields of `patch` and persist; TypeError/ValueError on bad values."""
    state = load()
    known = {f.name for f in fields(ControlState)}
    for key, value in patch.items():
        if key in known:
            setattr(state, key, value)
    save(state)
    return state
