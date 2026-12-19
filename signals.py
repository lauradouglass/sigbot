"""
Directional signal produced by the research agent. Consumed by the
execution layer to size and place taker orders.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any


class Direction(StrEnum):
    DEM = "dem"
    REP = "rep"


@dataclass
class DirectionalSignal:
    race_key: str               # e.g. "north carolina senate"
    direction: Direction        # which party we think wins
    confidence: float           # 0.0 - 1.0
    fair_value: float           # our estimate of P(direction wins)
    market_price: float         # current YES price on the DEM exchange
    edge: float                 # fair_value - market_price (for DEM) or (1-fair) - market_price (for REP)
    reasoning: str              # LLM's justification, for logging
    sources: list[str] = field(default_factory=list)   # URLs or source names
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime | None = None   # stale signals are ignored

    def is_fresh(self) -> bool:
        if self.expires_at is None:
            return True
        return datetime.now(timezone.utc) < self.expires_at

    def __post_init__(self) -> None:
        # Clamp confidence and fair value
        self.confidence = max(0.0, min(1.0, self.confidence))
        self.fair_value = max(0.0, min(1.0, self.fair_value))