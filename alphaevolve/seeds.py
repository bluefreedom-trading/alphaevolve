"""Seed hypotheses for evolutionary search.

Three-level structure: Regime (trend) -> Filter (crowd) -> Trigger (event).
These are starting points for evolution -- hand-crafted hypotheses
that encode common market microstructure patterns.
"""

from .dsl import Condition, HybridStrategy, RuleBlock


def _empty() -> RuleBlock:
    return RuleBlock(logic="all")


def get_seeds() -> list[HybridStrategy]:
    return [
        # --- Switched strategies ---

        # Seed 1: daily trend switch + crowd filter + OI trigger
        HybridStrategy(
            name="seed_trend_crowd_oi",
            mode="switched",
            direction="SHORT",
            regime=RuleBlock(logic="all", conditions=[
                Condition("mtf_1d_trend", "raw", "==", "BULLISH"),
            ]),
            filter=RuleBlock(logic="all", conditions=[
                Condition("ls_ratio", "raw", ">", 3.5),
            ]),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("oi_change_4h", "raw", "<", -3.0),
            ]),
            thesis="trend regime + crowd overheated + OI dropping",
        ),

        # Seed 2: 4h trend switch + zscore filter + volume trigger
        HybridStrategy(
            name="seed_4h_zscore_vol",
            mode="switched",
            direction="SHORT",
            regime=RuleBlock(logic="all", conditions=[
                Condition("htf_4h_trend", "raw", "==", "BULLISH"),
            ]),
            filter=RuleBlock(logic="all", conditions=[
                Condition("lsr_zscore", "raw", ">", 2.0),
            ]),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("oi_change_4h", "raw", "<", -3.0),
            ]),
            thesis="4h trend regime + zscore extreme + OI drop",
        ),

        # Seed 3: RSI regime + funding filter + LSR change trigger
        HybridStrategy(
            name="seed_rsi_funding_lsr",
            mode="switched",
            direction="SHORT",
            regime=RuleBlock(logic="all", conditions=[
                Condition("rsi_14", "raw", ">", 60.0),
            ]),
            filter=RuleBlock(logic="all", conditions=[
                Condition("funding_slope", "raw", "<", -0.00005),
                Condition("ls_ratio", "raw", ">", 3.0),
            ]),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("lsr_change_4h", "raw", ">", 0.3),
            ]),
            thesis="RSI regime + funding reversing + crowd still piling in",
        ),

        # Seed 4: daily trend + premium filter + price trigger
        HybridStrategy(
            name="seed_trend_premium_price",
            mode="switched",
            direction="SHORT",
            regime=RuleBlock(logic="all", conditions=[
                Condition("mtf_1d_trend", "raw", "==", "BULLISH"),
            ]),
            filter=RuleBlock(logic="all", conditions=[
                Condition("premium_zscore", "raw", ">", 1.0),
            ]),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("price_change_24h", "raw", ">", 2.0),
                Condition("volume_ratio", "raw", ">", 1.5),
            ]),
            thesis="bullish regime + premium overheated + strong move = reversal",
        ),

        # --- Directional SHORT ---

        # Seed 5: crowd premium fade
        HybridStrategy(
            name="seed_crowd_premium_fade",
            mode="directional",
            direction="SHORT",
            regime=RuleBlock(logic="all", conditions=[
                Condition("rsi_14", "raw", ">", 50.0),
            ]),
            filter=RuleBlock(logic="all", conditions=[
                Condition("ls_ratio", "raw", ">", 4.9),
                Condition("premium_zscore", "raw", ">", 1.3),
            ]),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("oi_change_4h", "raw", "<", 0.0),
            ]),
            thesis="crowd premium fade -- proven SHORT rule",
        ),

        # Seed 6: funding slope reversal
        HybridStrategy(
            name="seed_funding_slope_rev",
            mode="directional",
            direction="SHORT",
            regime=RuleBlock(logic="all", conditions=[
                Condition("ema50_dev", "raw", ">", 0.0),
            ]),
            filter=RuleBlock(logic="all", conditions=[
                Condition("ls_ratio", "raw", ">", 3.5),
                Condition("funding_slope", "raw", "<", -0.00005),
            ]),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("lsr_change_4h", "raw", ">", 0.2),
            ]),
            thesis="funding reversal + crowd still long",
        ),

        # Seed 7: high vol extreme (no filter)
        HybridStrategy(
            name="seed_highvol_extreme",
            mode="directional",
            direction="SHORT",
            regime=RuleBlock(logic="all", conditions=[
                Condition("realized_vol", "percentile_90", ">", 0.8),
            ]),
            filter=_empty(),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("volume_ratio", "raw", ">", 2.0),
                Condition("bar_range_pct", "percentile_90", ">", 0.8),
            ]),
            thesis="high volatility + volume spike = exhaustion SHORT",
        ),

        # --- Directional LONG ---

        # Seed 8: bear oversold + crowd low
        HybridStrategy(
            name="seed_bear_oversold",
            mode="directional",
            direction="LONG",
            regime=RuleBlock(logic="all", conditions=[
                Condition("rsi_14", "raw", "<", 35.0),
            ]),
            filter=RuleBlock(logic="all", conditions=[
                Condition("ls_ratio", "raw", "<", 2.0),
            ]),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("oi_change_4h", "raw", ">", 1.0),
            ]),
            thesis="oversold + low crowd + fresh OI = bounce LONG",
        ),

        # Seed 9: bull trend + negative premium + volume
        HybridStrategy(
            name="seed_bull_neg_premium",
            mode="directional",
            direction="LONG",
            regime=RuleBlock(logic="all", conditions=[
                Condition("mtf_1d_trend", "raw", "==", "BULLISH"),
            ]),
            filter=RuleBlock(logic="all", conditions=[
                Condition("premium_zscore", "raw", "<", -1.0),
            ]),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("volume_ratio", "raw", ">", 1.5),
            ]),
            thesis="bull trend + negative premium (discount) + volume = buy dip",
        ),

        # Seed 10: extreme zscore with no filter
        HybridStrategy(
            name="seed_zscore_extreme_raw",
            mode="directional",
            direction="SHORT",
            regime=RuleBlock(logic="all", conditions=[
                Condition("ema50_dev", "raw", ">", 2.0),
            ]),
            filter=_empty(),
            trigger=RuleBlock(logic="all", conditions=[
                Condition("lsr_change_4h", "percentile_90", ">", 0.95),
                Condition("oi_change_4h", "raw", "<", -2.0),
            ]),
            thesis="extended + extreme crowd spike + OI drop = fade",
        ),
    ]
