"""DSL for hybrid regime-switched strategy candidates.

Three-level hierarchy with grouped indicators:
  Regime (trend/macro)  -> determines market state (BULL/BEAR)
  Filter (crowd/flow)   -> should we trade in this state?
  Trigger (event)       -> specific entry moment

Each level draws from its own indicator pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


# ---------------------------------------------------------------------------
# Indicator groups -- each level uses its own pool
# ---------------------------------------------------------------------------

# Level 1: Regime -- trend, macro, volatility
REGIME_NUMERIC = [
    "rsi_14",
    "rsi_4h",
    "ema50_dev",
    "mtf_4h_ema50_dev",
    "mtf_4h_rsi",
    "mtf_1d_ema50_dev",
    "mtf_1d_rsi",
    "realized_vol",
    "atr_pct",
]
REGIME_CATEGORICAL = {
    "mtf_1d_trend": ["BULLISH", "BEARISH"],
    "htf_4h_trend": ["BULLISH", "BEARISH"],
    "mtf_4h_trend_real": ["BULLISH", "BEARISH"],
}

# Level 2: Filter -- crowd and flow state
FILTER_NUMERIC = [
    "ls_ratio",
    "lsr_zscore",
    "funding_rate",
    "funding_slope",
    "premium_zscore",
    "premium_change_4h",
    "premium_index",
]
FILTER_CATEGORICAL = {
    "funding_trend": ["FLIPPED", "RISING", "FALLING"],
}

# Level 3: Trigger -- transient events
TRIGGER_NUMERIC = [
    "oi_change_4h",
    "oi_change_24h",
    "lsr_change_4h",
    "volume_ratio",
    "bar_range_pct",
    "price_change_24h",
]
TRIGGER_CATEGORICAL: Dict[str, List[str]] = {}

# Combined (for pre-compute and backwards compat)
NUMERIC_FEATURES = sorted(set(REGIME_NUMERIC + FILTER_NUMERIC + TRIGGER_NUMERIC))
CATEGORICAL_FEATURES = {**REGIME_CATEGORICAL, **FILTER_CATEGORICAL, **TRIGGER_CATEGORICAL}

# Feature pools by level name
LEVEL_POOLS = {
    "regime": {"numeric": REGIME_NUMERIC, "categorical": REGIME_CATEGORICAL},
    "filter": {"numeric": FILTER_NUMERIC, "categorical": FILTER_CATEGORICAL},
    "trigger": {"numeric": TRIGGER_NUMERIC, "categorical": TRIGGER_CATEGORICAL},
}

TRANSFORMS = [
    "raw", "delta_1", "delta_4", "delta_24", "delta_48",
    "percentile_90", "percentile_180", "zscore_90", "mad_z_90",
    "accel", "rising_dur", "falling_dur",
]
OPERATORS = [">", "<", "=="]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Condition:
    feature: str
    transform: str
    op: str
    value: Any

    def to_dict(self) -> Dict[str, Any]:
        return {"feature": self.feature, "transform": self.transform, "op": self.op, "value": self.value}


@dataclass
class RuleBlock:
    logic: str  # "all" or "any"
    conditions: List[Condition] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"logic": self.logic, "conditions": [c.to_dict() for c in self.conditions]}


@dataclass
class HybridStrategy:
    """Three-level strategy candidate.

    - mode="directional": trades only in `direction` when regime+filter+trigger match.
    - mode="switched": LONG when regime=TRUE, SHORT when regime=FALSE.
      Filter and trigger must fire in both cases.
    """

    name: str
    mode: str  # "directional" or "switched"
    direction: str  # "SHORT" or "LONG" (directional mode only)
    regime: RuleBlock   # Level 1: trend/macro
    filter: RuleBlock   # Level 2: crowd/flow
    trigger: RuleBlock  # Level 3: event
    thesis: str = ""
    train_metrics: Dict[str, Any] | None = None
    test_metrics: Dict[str, Any] | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "direction": self.direction,
            "regime": self.regime.to_dict(),
            "filter": self.filter.to_dict(),
            "trigger": self.trigger.to_dict(),
            "thesis": self.thesis,
            "train_metrics": self.train_metrics,
            "test_metrics": self.test_metrics,
        }


def strategy_to_text(s: HybridStrategy) -> str:
    def block_text(label: str, block: RuleBlock) -> str:
        joiner = " AND " if block.logic == "all" else " OR "
        parts = [f"{c.feature}.{c.transform} {c.op} {c.value}" for c in block.conditions]
        return f"{label}[{joiner.join(parts)}]"

    mode_str = "SWITCH" if s.mode == "switched" else s.direction
    blocks = [block_text("R", s.regime)]
    if s.filter.conditions:
        blocks.append(block_text("F", s.filter))
    blocks.append(block_text("T", s.trigger))
    return f"{mode_str} | {' | '.join(blocks)}"
