"""Monthly-based evaluator for hybrid strategies on multi-year data.

Key optimization: ALL transforms (zscore, percentile, delta, mad_z) are
pre-computed once at load time. Evaluation is then pure float comparisons -- O(1).
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import pickle
import random
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence, Tuple

from .stats import (
    bootstrap_ci,
    calculate_sharpe,
    calculate_trade_max_dd,
    permutation_test,
    ttest_expectancy,
)
from .dsl import (
    CATEGORICAL_FEATURES,
    LEVEL_POOLS,
    NUMERIC_FEATURES,
    Condition,
    HybridStrategy,
    RuleBlock,
)


# ---------------------------------------------------------------------------
# Configuration constants (inlined, no external dependency)
# ---------------------------------------------------------------------------

COMMISSION_PCT = 0.0016   # 0.16% round-trip commission
COOLDOWN_BARS = 12        # minimum bars between entries per coin
WARMUP_BARS = 48          # bars skipped at start for indicator stabilization


# ---------------------------------------------------------------------------
# Pre-computation of all transforms
# ---------------------------------------------------------------------------

def _rolling_percentile(values: List[float | None], window: int) -> List[float | None]:
    """Compute rolling percentile rank for each position."""
    result: List[float | None] = [None] * len(values)
    for i in range(len(values)):
        if values[i] is None:
            continue
        start = max(0, i - window)
        hist = [v for v in values[start:i] if v is not None]
        if not hist:
            continue
        count = sum(1 for h in hist if h <= values[i])
        result[i] = count / len(hist)
    return result


def _rolling_zscore(values: List[float | None], window: int) -> List[float | None]:
    """Compute rolling z-score for each position."""
    result: List[float | None] = [None] * len(values)
    for i in range(len(values)):
        if values[i] is None:
            continue
        start = max(0, i - window)
        hist = [v for v in values[start:i] if v is not None]
        if len(hist) < 10:
            continue
        mean = sum(hist) / len(hist)
        var = sum((v - mean) ** 2 for v in hist) / len(hist)
        std = math.sqrt(var)
        if std <= 1e-12:
            continue
        result[i] = (values[i] - mean) / std
    return result


def _rolling_mad_z(values: List[float | None], window: int) -> List[float | None]:
    """Compute rolling MAD z-score (robust) for each position."""
    result: List[float | None] = [None] * len(values)
    for i in range(len(values)):
        if values[i] is None:
            continue
        start = max(0, i - window)
        hist = [v for v in values[start:i] if v is not None]
        if len(hist) < 10:
            continue
        hist_sorted = sorted(hist)
        n = len(hist_sorted)
        med = hist_sorted[n // 2] if n % 2 == 1 else (hist_sorted[n // 2 - 1] + hist_sorted[n // 2]) / 2
        deviations = sorted(abs(v - med) for v in hist)
        mad = deviations[n // 2] if n % 2 == 1 else (deviations[n // 2 - 1] + deviations[n // 2]) / 2
        if mad <= 1e-12:
            continue
        result[i] = 0.6745 * (values[i] - med) / mad
    return result


def _delta_n(values: List[float | None], lag: int) -> List[float | None]:
    """Compute delta with arbitrary lag: value[i] - value[i-lag]."""
    result: List[float | None] = [None] * len(values)
    for i in range(lag, len(values)):
        if values[i] is not None and values[i - lag] is not None:
            result[i] = values[i] - values[i - lag]
    return result


def _acceleration(values: List[float | None]) -> List[float | None]:
    """Second derivative: delta of delta (acceleration)."""
    delta1 = _delta_n(values, 1)
    return _delta_n(delta1, 1)


def _rising_duration(values: List[float | None]) -> List[float | None]:
    """Count consecutive hours value has been rising."""
    result: List[float | None] = [None] * len(values)
    streak = 0
    for i in range(1, len(values)):
        if values[i] is not None and values[i - 1] is not None:
            if values[i] > values[i - 1]:
                streak += 1
            else:
                streak = 0
            result[i] = float(streak)
    return result


def _falling_duration(values: List[float | None]) -> List[float | None]:
    """Count consecutive hours value has been falling."""
    result: List[float | None] = [None] * len(values)
    streak = 0
    for i in range(1, len(values)):
        if values[i] is not None and values[i - 1] is not None:
            if values[i] < values[i - 1]:
                streak += 1
            else:
                streak = 0
            result[i] = float(streak)
    return result


HOLD_PERIODS = [24, 48, 72]  # multi-hold PnL

# Cache for trigger hit rate (keyed by trigger conditions text)
_trigger_hit_cache: Dict[str, float] = {}


def precompute_trade_outcomes(rows: List[dict]) -> List[dict]:
    """Add pre-computed trade PnLs for multiple hold periods.

    For bar i and hold H, adds:
      _long_pnl_H, _short_pnl_H, _entry_month
    """
    n = len(rows)
    commission = COMMISSION_PCT * 100.0
    for i in range(n):
        # Entry month (same for all holds)
        if i + 1 < n:
            ts = rows[i + 1].get("timestamp", 0)
            try:
                dt = datetime.fromtimestamp(float(ts) / 1000.0, tz=timezone.utc)
                rows[i]["_entry_month"] = f"{dt.year}-{dt.month:02d}"
            except (ValueError, TypeError, OSError):
                rows[i]["_entry_month"] = "unknown"
        else:
            rows[i]["_entry_month"] = None

        for hold in HOLD_PERIODS:
            if i + 1 + hold >= n:
                rows[i][f"_long_pnl_{hold}"] = None
                rows[i][f"_short_pnl_{hold}"] = None
                continue
            entry = rows[i + 1].get("open")
            exit_price = rows[i + 1 + hold].get("close")
            if entry is None or exit_price is None or entry <= 0 or exit_price <= 0:
                rows[i][f"_long_pnl_{hold}"] = None
                rows[i][f"_short_pnl_{hold}"] = None
                continue
            rows[i][f"_long_pnl_{hold}"] = ((exit_price - entry) / entry) * 100.0 - commission
            rows[i][f"_short_pnl_{hold}"] = ((entry - exit_price) / entry) * 100.0 - commission
    return rows


def precompute_transforms(rows: List[dict]) -> List[dict]:
    """Add pre-computed transform columns to each row.

    For each numeric feature F and transform T, adds column "F__T" to each row.
    This makes evaluation O(1) per condition instead of O(window).
    """
    n = len(rows)
    if n == 0:
        return rows

    # Extract raw float arrays
    raw_arrays: Dict[str, List[float | None]] = {}
    for feature in NUMERIC_FEATURES:
        arr = []
        for row in rows:
            v = row.get(feature)
            if v in (None, ""):
                arr.append(None)
            else:
                try:
                    arr.append(float(v))
                except (ValueError, TypeError):
                    arr.append(None)
        raw_arrays[feature] = arr

    # Compute transforms
    computed: Dict[str, List[float | None]] = {}
    for feature in NUMERIC_FEATURES:
        raw = raw_arrays[feature]
        computed[f"{feature}__delta_1"] = _delta_n(raw, 1)
        computed[f"{feature}__delta_4"] = _delta_n(raw, 4)
        computed[f"{feature}__delta_24"] = _delta_n(raw, 24)
        computed[f"{feature}__delta_48"] = _delta_n(raw, 48)
        computed[f"{feature}__percentile_90"] = _rolling_percentile(raw, 90)
        computed[f"{feature}__percentile_180"] = _rolling_percentile(raw, 180)
        computed[f"{feature}__zscore_90"] = _rolling_zscore(raw, 90)
        computed[f"{feature}__mad_z_90"] = _rolling_mad_z(raw, 90)

    # Structural features: acceleration and duration (only for key indicators)
    for feature in ["oi_change_4h", "oi_change_24h"]:
        if feature in raw_arrays:
            computed[f"{feature}__accel"] = _acceleration(raw_arrays[feature])
    for feature in ["ls_ratio", "lsr_zscore", "funding_rate", "premium_zscore"]:
        if feature in raw_arrays:
            computed[f"{feature}__rising_dur"] = _rising_duration(raw_arrays[feature])
            computed[f"{feature}__falling_dur"] = _falling_duration(raw_arrays[feature])

    # Merge into rows
    enriched = []
    for i, row in enumerate(rows):
        new_row = dict(row)
        for key, arr in computed.items():
            val = arr[i]
            if val is not None:
                new_row[key] = val
        enriched.append(new_row)

    return enriched


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _parse_row(row: dict) -> dict:
    """Convert string values to floats where possible."""
    result = {}
    for k, v in row.items():
        try:
            result[k] = float(v)
        except (ValueError, TypeError):
            result[k] = v
    return result


def _cache_key(data_dirs: Sequence[str], coins: Sequence[str]) -> str:
    """Deterministic hash for cache filename."""
    raw = f"{sorted(data_dirs)}_{sorted(coins)}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def load_multi_year(
    data_dirs: Sequence[str],
    coins: Sequence[str],
    precompute: bool = True,
    cache_dir: str = "/tmp/alphaevolve_cache",
) -> Dict[str, List[dict]]:
    """Load, concatenate, sort, and optionally pre-compute transforms.

    Uses pickle cache to skip pre-compute on subsequent runs.
    """
    # Try cache first
    if precompute:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"precomp_v3_{_cache_key(data_dirs, coins)}.pkl")
        if os.path.exists(cache_path):
            t0 = time.time()
            with open(cache_path, "rb") as f:
                result = pickle.load(f)
            print(f"  Loaded from cache in {time.time() - t0:.1f}s ({cache_path})")
            return result

    result: Dict[str, List[dict]] = {}
    for data_dir in data_dirs:
        # Derive era label from directory name (e.g. "data_y5/aligned" -> "data_y5")
        parts = os.path.normpath(data_dir).split(os.sep)
        era_label = next((p for p in reversed(parts) if p.startswith("data")), parts[-1])
        for coin in coins:
            path = os.path.join(data_dir, f"{coin}.csv")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                for row in csv.DictReader(f):
                    parsed = _parse_row(row)
                    parsed["_era"] = era_label
                    result.setdefault(coin, []).append(parsed)

    # Sort by timestamp
    for coin in result:
        result[coin].sort(key=lambda r: r.get("timestamp", 0))

    if precompute:
        t0 = time.time()
        for coin in result:
            result[coin] = precompute_transforms(result[coin])
        elapsed = time.time() - t0
        print(f"  Pre-computed transforms in {elapsed:.1f}s")
        # Save cache
        with open(cache_path, "wb") as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Cached to {cache_path}")

    return result


def split_by_dirs(
    train_dirs: Sequence[str],
    test_dirs: Sequence[str],
    coins: Sequence[str],
) -> Tuple[Dict[str, List[dict]], Dict[str, List[dict]]]:
    print("Loading TRAIN data...")
    train = load_multi_year(train_dirs, coins)
    print("Loading TEST data...")
    test = load_multi_year(test_dirs, coins)
    return train, test


# ---------------------------------------------------------------------------
# Baseline: average PnL of random entry per direction per month
# Pre-computed once, used to detrend strategy returns.
# ---------------------------------------------------------------------------

def compute_baseline(
    data_by_coin: Dict[str, List[dict]],
    hold_bars: int,
) -> Dict[str, Dict[str, float]]:
    """Compute average monthly PnL for random LONG and SHORT entries.

    Returns {"YYYY-MM": {"LONG": avg_pnl, "SHORT": avg_pnl}, ...}
    Every bar (after warmup, respecting hold) is a potential entry.
    """
    monthly_pnls: Dict[str, Dict[str, List[float]]] = {}  # month -> dir -> [pnls]

    for coin, rows in data_by_coin.items():
        n = len(rows)
        for idx in range(WARMUP_BARS, n - hold_bars - 1):
            entry_row = rows[idx + 1]
            exit_row = rows[idx + 1 + hold_bars]
            entry = entry_row.get("open")
            exit_price = exit_row.get("close")
            if entry is None or exit_price is None or entry <= 0 or exit_price <= 0:
                continue

            ts = entry_row.get("timestamp", 0)
            month = _ts_to_month(ts)

            long_pnl = ((exit_price - entry) / entry) * 100.0 - COMMISSION_PCT * 100.0
            short_pnl = ((entry - exit_price) / entry) * 100.0 - COMMISSION_PCT * 100.0

            if month not in monthly_pnls:
                monthly_pnls[month] = {"LONG": [], "SHORT": []}
            monthly_pnls[month]["LONG"].append(long_pnl)
            monthly_pnls[month]["SHORT"].append(short_pnl)

    # Average per month per direction
    baseline: Dict[str, Dict[str, float]] = {}
    for month, dirs in monthly_pnls.items():
        baseline[month] = {}
        for d in ("LONG", "SHORT"):
            ps = dirs.get(d, [])
            baseline[month][d] = (sum(ps) / len(ps)) if ps else 0.0

    return baseline


# ---------------------------------------------------------------------------
# Fast condition evaluation (pre-computed lookups)
# ---------------------------------------------------------------------------

def check_condition(row: dict, condition: Condition) -> bool:
    """Check a single condition against a pre-computed row. O(1)."""
    feature = condition.feature

    if feature in CATEGORICAL_FEATURES:
        val = row.get(feature)
        if val is None:
            return False
        return str(val) == str(condition.value)

    # For numeric: lookup pre-computed column
    if condition.transform == "raw":
        val = row.get(feature)
    else:
        col = f"{feature}__{condition.transform}"
        val = row.get(col)

    if val is None:
        return False

    # Ensure numeric comparison
    if isinstance(val, str):
        try:
            val = float(val)
        except (ValueError, TypeError):
            return False

    if condition.op == ">":
        return val > condition.value
    if condition.op == "<":
        return val < condition.value
    if condition.op == "==":
        return val == condition.value
    return False


def check_block(row: dict, block: RuleBlock) -> bool:
    """Check all conditions in a block against a pre-computed row."""
    checks = [check_condition(row, c) for c in block.conditions]
    if not checks:
        return False
    return all(checks) if block.logic == "all" else any(checks)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _ts_to_month(ts_ms) -> str:
    try:
        ts = float(ts_ms)
    except (ValueError, TypeError):
        return "unknown"
    dt = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc)
    return f"{dt.year}-{dt.month:02d}"


# ---------------------------------------------------------------------------
# Trade generation
# ---------------------------------------------------------------------------

def generate_trades(
    strategy: HybridStrategy,
    data_by_coin: Dict[str, List[dict]],
    hold_bars: int,
) -> List[Dict[str, Any]]:
    """Generate all trades. Uses pre-computed rows + pre-computed PnLs for max speed."""
    trades = []
    for coin, rows in data_by_coin.items():
        last_bar = -COOLDOWN_BARS - 1
        n = len(rows)
        for idx in range(WARMUP_BARS, n - hold_bars - 1):
            if idx - last_bar < COOLDOWN_BARS:
                continue

            row = rows[idx]

            # Level 3: trigger (event) -- checked first, cheapest filter
            if not check_block(row, strategy.trigger):
                continue

            # Level 2: filter (crowd/flow) -- if present
            if strategy.filter.conditions and not check_block(row, strategy.filter):
                continue

            # Level 1: regime (trend/macro)
            regime_ok = check_block(row, strategy.regime)

            if strategy.mode == "switched":
                direction = "LONG" if regime_ok else "SHORT"
            else:
                if not regime_ok:
                    continue
                direction = strategy.direction

            # Use pre-computed trade outcomes (24h default)
            pnl_key = f"_long_pnl_{hold_bars}" if direction == "LONG" else f"_short_pnl_{hold_bars}"
            pnl = row.get(pnl_key)
            month = row.get("_entry_month")

            if pnl is None:
                # Fallback: compute on the fly
                entry_row = rows[idx + 1]
                exit_row = rows[idx + 1 + hold_bars]
                entry = entry_row.get("open")
                exit_price = exit_row.get("close")
                if entry is None or exit_price is None or entry <= 0 or exit_price <= 0:
                    continue
                if direction == "LONG":
                    pnl = ((exit_price - entry) / entry) * 100.0
                else:
                    pnl = ((entry - exit_price) / entry) * 100.0
                pnl -= COMMISSION_PCT * 100.0
                month = _ts_to_month(entry_row.get("timestamp", 0))

            trades.append({
                "coin": coin,
                "direction": direction,
                "pnl": pnl,
                "month": month,
                "bar_idx": idx,
                "era": row.get("_era", "unknown"),
            })
            last_bar = idx

    trades.sort(key=lambda t: t["bar_idx"])
    return trades


# ---------------------------------------------------------------------------
# Monthly metrics
# ---------------------------------------------------------------------------

def compute_monthly_metrics(
    trades: List[Dict[str, Any]],
    baseline: Dict[str, Dict[str, float]] | None = None,
) -> Dict[str, Any]:
    empty = {
        "n_months": 0, "monthly_returns": {}, "monthly_counts": {},
        "pct_positive_months": 0.0, "worst_month": 0.0, "best_month": 0.0,
        "median_month": 0.0, "monthly_sharpe": 0.0,
        "avg_trades_per_month": 0.0, "min_trades_month": 0,
        # Alpha metrics
        "monthly_alpha": {}, "pct_positive_alpha_months": 0.0,
        "worst_alpha_month": 0.0, "median_alpha_month": 0.0,
        "alpha_sharpe": 0.0, "avg_alpha": 0.0,
    }
    if not trades:
        return empty

    # Group trades by month, tracking direction for baseline subtraction
    monthly: Dict[str, List[Dict]] = {}
    for t in trades:
        monthly.setdefault(t["month"], []).append(t)

    monthly_sums: Dict[str, float] = {}
    monthly_alpha_sums: Dict[str, float] = {}
    monthly_counts: Dict[str, int] = {}

    for m, month_trades in monthly.items():
        pnl_sum = sum(t["pnl"] for t in month_trades)
        monthly_sums[m] = pnl_sum
        monthly_counts[m] = len(month_trades)

        # Alpha = strategy PnL - baseline PnL (what random entry of same direction gives)
        if baseline and m in baseline:
            alpha_sum = 0.0
            for t in month_trades:
                base_avg = baseline[m].get(t["direction"], 0.0)
                alpha_sum += t["pnl"] - base_avg
            monthly_alpha_sums[m] = alpha_sum
        else:
            monthly_alpha_sums[m] = pnl_sum  # no baseline = raw pnl

    sums = list(monthly_sums.values())
    alphas = list(monthly_alpha_sums.values())
    counts = list(monthly_counts.values())
    n_months = len(sums)

    positive = sum(1 for s in sums if s > 0)
    pct_positive = positive / n_months if n_months else 0.0
    worst = min(sums) if sums else 0.0
    best = max(sums) if sums else 0.0
    median = _median(sums) if sums else 0.0
    avg_trades = (sum(counts) / n_months) if n_months else 0.0
    min_trades = min(counts) if counts else 0

    # Alpha metrics
    alpha_positive = sum(1 for a in alphas if a > 0)
    pct_alpha_positive = alpha_positive / n_months if n_months else 0.0
    worst_alpha = min(alphas) if alphas else 0.0
    median_alpha = _median(alphas) if alphas else 0.0
    avg_alpha = (sum(alphas) / n_months) if n_months else 0.0

    def _sharpe(values: List[float]) -> float:
        if len(values) < 2:
            return 0.0
        mean_m = sum(values) / len(values)
        var_m = sum((s - mean_m) ** 2 for s in values) / (len(values) - 1)
        std_m = math.sqrt(var_m)
        return (mean_m / std_m * math.sqrt(12)) if std_m > 1e-12 else 0.0

    return {
        "n_months": n_months,
        "monthly_returns": monthly_sums,
        "monthly_counts": monthly_counts,
        "pct_positive_months": pct_positive,
        "worst_month": worst,
        "best_month": best,
        "median_month": median,
        "monthly_sharpe": _sharpe(sums),
        "avg_trades_per_month": avg_trades,
        "min_trades_month": min_trades,
        # Alpha (detrended)
        "monthly_alpha": monthly_alpha_sums,
        "pct_positive_alpha_months": pct_alpha_positive,
        "worst_alpha_month": worst_alpha,
        "median_alpha_month": median_alpha,
        "alpha_sharpe": _sharpe(alphas),
        "avg_alpha": avg_alpha,
    }


# ---------------------------------------------------------------------------
# Per-era alpha computation
# ---------------------------------------------------------------------------

def compute_per_era_alpha(
    trades: List[Dict[str, Any]],
    baseline: Dict[str, Dict[str, float]] | None,
) -> Dict[str, Dict[str, float]]:
    """Compute per-era alpha statistics.

    Groups trades by era, computes per-trade alpha, returns t-stat per era.
    Returns {era: {alpha_t_stat, n_trades, alpha_mean, n_months}}.
    """
    era_trades: Dict[str, List[float]] = {}
    era_months: Dict[str, set] = {}
    for t in trades:
        era = t.get("era", "unknown")
        base_avg = 0.0
        if baseline:
            base_avg = baseline.get(t["month"], {}).get(t["direction"], 0.0)
        alpha = t["pnl"] - base_avg
        era_trades.setdefault(era, []).append(alpha)
        era_months.setdefault(era, set()).add(t["month"])

    result: Dict[str, Dict[str, float]] = {}
    for era, alphas in era_trades.items():
        n = len(alphas)
        alpha_mean = sum(alphas) / n if n else 0.0
        if n >= 2:
            var = sum((a - alpha_mean) ** 2 for a in alphas) / (n - 1)
            std = math.sqrt(var) if var > 0 else 0.0
            t_stat = (alpha_mean / (std / math.sqrt(n))) if std > 1e-12 else 0.0
        else:
            t_stat = 0.0
        result[era] = {
            "alpha_t_stat": t_stat,
            "n_trades": n,
            "alpha_mean": alpha_mean,
            "n_months": len(era_months.get(era, set())),
        }
    return result


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

def compute_per_era_pnl(
    trades: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Compute per-era raw PnL statistics (not alpha-detrended).

    Returns {era: {avg_pnl, n_trades, total_pnl, win_rate}}.
    """
    era_trades: Dict[str, List[float]] = {}
    for t in trades:
        era = t.get("era", "unknown")
        era_trades.setdefault(era, []).append(t["pnl"])

    result: Dict[str, Dict[str, float]] = {}
    for era, pnls in era_trades.items():
        n = len(pnls)
        total = sum(pnls)
        wins = sum(1 for p in pnls if p > 0)
        result[era] = {
            "avg_pnl": total / n if n else 0.0,
            "n_trades": n,
            "total_pnl": total,
            "win_rate": wins / n if n else 0.0,
        }
    return result


def evaluate_strategy(
    strategy: HybridStrategy,
    data_by_coin: Dict[str, List[dict]],
    hold_bars: int,
    min_total_trades: int,
    min_trades_per_month: float,
    min_positive_months_pct: float,
    max_worst_month: float,
    alpha_level: float,
    n_total_tests: int,
    baseline: Dict[str, Dict[str, float]] | None = None,
    min_era_t_stat: float = 0.0,
    min_era_trades: int = 10,
    min_positive_eras_pct: float = 0.5,
    fitness_mode: str = "alpha",  # "alpha" (v3) or "conviction" (v4)
) -> Dict[str, Any]:
    trades = generate_trades(strategy, data_by_coin, hold_bars)
    pnls = [t["pnl"] for t in trades]

    total_trades = len(pnls)
    avg_pnl = (sum(pnls) / total_trades) if total_trades else 0.0
    sharpe = calculate_sharpe(pnls) if total_trades >= 2 else 0.0
    max_dd = calculate_trade_max_dd(pnls) if pnls else 0.0

    mm = compute_monthly_metrics(trades, baseline)

    # Fast filter only: t-test. Bootstrap/permutation deferred to top candidates.
    t_stat, p_value = ttest_expectancy(pnls)

    # Per-coin
    coin_pnls: Dict[str, List[float]] = {}
    for t in trades:
        coin_pnls.setdefault(t["coin"], []).append(t["pnl"])
    per_coin = {}
    for c, ps in coin_pnls.items():
        per_coin[c] = {
            "n_trades": len(ps),
            "avg_pnl": sum(ps) / len(ps) if ps else 0.0,
        }

    # Direction split
    long_pnls = [t["pnl"] for t in trades if t["direction"] == "LONG"]
    short_pnls = [t["pnl"] for t in trades if t["direction"] == "SHORT"]
    direction_stats = {
        "long_n": len(long_pnls),
        "long_avg": (sum(long_pnls) / len(long_pnls)) if long_pnls else 0.0,
        "short_n": len(short_pnls),
        "short_avg": (sum(short_pnls) / len(short_pnls)) if short_pnls else 0.0,
    }

    complexity = len(strategy.regime.conditions) + len(strategy.filter.conditions) + len(strategy.trigger.conditions)

    # Hit rate: what fraction of possible bars does the rule fire on?
    total_possible_bars = sum(
        max(0, len(rows) - WARMUP_BARS - hold_bars - 1)
        for rows in data_by_coin.values()
    )
    hit_rate = total_trades / total_possible_bars if total_possible_bars > 0 else 0.0

    # Trigger hit rate: how often does trigger fire WITHOUT regime/filter?
    # Use cache keyed by trigger text to avoid recomputing for same trigger
    trigger_key = str([(c.feature, c.transform, c.op, c.value) for c in strategy.trigger.conditions])
    if trigger_key in _trigger_hit_cache:
        trigger_hit_rate = _trigger_hit_cache[trigger_key]
    else:
        trigger_fires = 0
        for coin, rows in data_by_coin.items():
            for idx in range(WARMUP_BARS, len(rows) - hold_bars - 1):
                if check_block(rows[idx], strategy.trigger):
                    trigger_fires += 1
        trigger_hit_rate = trigger_fires / total_possible_bars if total_possible_bars > 0 else 0.0
        _trigger_hit_cache[trigger_key] = trigger_hit_rate

    # Alpha t-statistic (per-trade alpha)
    alpha_per_trade = []
    if baseline:
        for t in trades:
            base_avg = baseline.get(t["month"], {}).get(t["direction"], 0.0)
            alpha_per_trade.append(t["pnl"] - base_avg)
    else:
        alpha_per_trade = list(pnls)

    if len(alpha_per_trade) >= 2:
        alpha_mean = sum(alpha_per_trade) / len(alpha_per_trade)
        alpha_var = sum((a - alpha_mean) ** 2 for a in alpha_per_trade) / (len(alpha_per_trade) - 1)
        alpha_std = math.sqrt(alpha_var) if alpha_var > 0 else 0.0
        alpha_t_stat = (alpha_mean / (alpha_std / math.sqrt(len(alpha_per_trade)))) if alpha_std > 1e-12 else 0.0
    else:
        alpha_mean = alpha_per_trade[0] if alpha_per_trade else 0.0
        alpha_t_stat = 0.0

    # Win rate
    win_rate = sum(1 for p in pnls if p > 0) / total_trades if total_trades else 0.0

    # Per-era alpha
    per_era = compute_per_era_alpha(trades, baseline)
    n_eras = len(per_era)
    n_positive_eras = sum(1 for v in per_era.values() if v["alpha_t_stat"] > min_era_t_stat)
    min_era_n = min((v["n_trades"] for v in per_era.values()), default=0)
    era_breadth = n_positive_eras / n_eras if n_eras > 0 else 0.0

    # Per-era raw PnL (for conviction mode)
    per_era_pnl = compute_per_era_pnl(trades)
    n_positive_pnl_eras = sum(1 for v in per_era_pnl.values() if v["avg_pnl"] > 0)
    min_era_avg_pnl = min((v["avg_pnl"] for v in per_era_pnl.values()), default=0.0)

    if fitness_mode == "conviction":
        # ── Conviction fitness (v4): optimizes for high PnL, high WR, all years positive ──
        valid = (
            total_trades >= min_total_trades
            and hit_rate <= 0.05
            and trigger_hit_rate <= 0.30
            and avg_pnl > 0
            and n_positive_pnl_eras >= n_eras  # ALL eras must have positive PnL
            and min_era_n >= min_era_trades
            and win_rate > 0.50
        )
        if valid:
            # Core: worst year avg PnL
            fitness = min_era_avg_pnl
            # WR bonus: capped at 1.3x to prevent WR-chasing with tiny samples
            if win_rate > 0.50:
                fitness *= min(1.3, win_rate / 0.60)
            # Conviction bonus: reward high avg PnL (log scale)
            if avg_pnl > 0.5:
                fitness *= (1.0 + math.log2(avg_pnl + 1))
            # Selectivity: prefer 50-200 trades/year over 500+
            trades_per_era = total_trades / n_eras if n_eras > 0 else total_trades
            if trades_per_era <= 200:
                fitness *= 1.2
            elif trades_per_era > 500:
                fitness *= 0.6
            # Complexity penalty: fewer conditions = better (-3% per condition)
            fitness *= max(0.5, 1.0 - complexity * 0.03)
            # Min trades per era: 25+ is more trustworthy than 10
            min_era_trades_actual = min((v["n_trades"] for v in per_era_pnl.values()), default=0)
            if min_era_trades_actual >= 25:
                fitness *= 1.3  # robust sample
            elif min_era_trades_actual < 15:
                fitness *= 0.7  # suspicious
        else:
            # Gradient toward validity
            fitness = -100.0
            if total_trades > 0:
                fitness += min(10.0, total_trades / min_total_trades * 10.0)
            if avg_pnl > 0:
                fitness += min(15.0, avg_pnl * 5.0)
            if win_rate > 0.40:
                fitness += min(10.0, (win_rate - 0.40) * 50.0)
            # Per-era PnL gradient
            if n_eras > 0:
                fitness += min(10.0, n_positive_pnl_eras * 3.0)
                fitness -= sum(1 for v in per_era_pnl.values() if v["n_trades"] == 0) * 5.0
            fitness -= max(0.0, hit_rate - 0.05) * 500.0
            fitness -= max(0.0, trigger_hit_rate - 0.30) * 100.0
    else:
        # ── Alpha fitness (v3): optimizes for statistical significance ──
        valid = (
            total_trades >= min_total_trades
            and mm["avg_trades_per_month"] >= min_trades_per_month
            and mm["pct_positive_alpha_months"] >= min_positive_months_pct
            and mm["worst_alpha_month"] >= max_worst_month
            and hit_rate <= 0.05
            and trigger_hit_rate <= 0.30
            and alpha_t_stat > 2.0
            and alpha_mean > 0
            and n_positive_eras >= math.ceil(n_eras * min_positive_eras_pct)
            and min_era_n >= min_era_trades
        )
        if valid:
            era_t_values = [v["alpha_t_stat"] for v in per_era.values()]
            if len(era_t_values) >= 2:
                era_mean = sum(era_t_values) / len(era_t_values)
                era_std = (sum((x - era_mean) ** 2 for x in era_t_values) / (len(era_t_values) - 1)) ** 0.5
            else:
                era_std = 0.0
            sample_weight = math.log2(max(total_trades, 2)) / math.log2(500)
            fitness = alpha_t_stat * era_breadth * sample_weight - 0.5 * era_std
        else:
            fitness = -100.0
            if total_trades > 0:
                fitness += min(10.0, total_trades / min_total_trades * 10.0)
            if alpha_t_stat > 0:
                fitness += min(10.0, alpha_t_stat * 3.0)
            fitness -= max(0.0, hit_rate - 0.05) * 500.0
            fitness -= max(0.0, trigger_hit_rate - 0.30) * 100.0
            if n_eras > 0:
                n_eras_with_trades = sum(1 for v in per_era.values() if v["n_trades"] > 0)
                fitness += min(5.0, n_eras_with_trades * 1.5)
                fitness += min(5.0, n_positive_eras * 2.0)
                fitness -= (n_eras - n_eras_with_trades) * 5.0

    return {
        "fitness": fitness,
        "valid": valid,
        "n_trades": total_trades,
        "avg_pnl": avg_pnl,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "t_stat": t_stat,
        "p_value": p_value,
        "complexity": complexity,
        "hit_rate": hit_rate,
        "trigger_hit_rate": trigger_hit_rate,
        "alpha_t_stat": alpha_t_stat,
        "alpha_mean_per_trade": alpha_mean,
        "direction_stats": direction_stats,
        "per_coin": per_coin,
        "n_months": mm["n_months"],
        "pct_positive_months": mm["pct_positive_months"],
        "worst_month": mm["worst_month"],
        "best_month": mm["best_month"],
        "median_month": mm["median_month"],
        "monthly_sharpe": mm["monthly_sharpe"],
        "avg_trades_per_month": mm["avg_trades_per_month"],
        "min_trades_month": mm["min_trades_month"],
        "monthly_returns": mm["monthly_returns"],
        "monthly_counts": mm.get("monthly_counts", {}),
        # Alpha (detrended)
        "monthly_alpha": mm["monthly_alpha"],
        "pct_positive_alpha_months": mm["pct_positive_alpha_months"],
        "worst_alpha_month": mm["worst_alpha_month"],
        "median_alpha_month": mm["median_alpha_month"],
        "alpha_sharpe": mm["alpha_sharpe"],
        "avg_alpha": mm["avg_alpha"],
        # Era metrics (v3)
        "per_era": per_era,
        "era_breadth": era_breadth,
        "n_positive_eras": n_positive_eras,
        "min_era_n_trades": min_era_n,
        "n_eras": n_eras,
        # v4 conviction metrics
        "win_rate": win_rate,
        "per_era_pnl": per_era_pnl,
        "min_era_avg_pnl": min_era_avg_pnl,
        "n_positive_pnl_eras": n_positive_pnl_eras,
    }


# ---------------------------------------------------------------------------
# Evaluate population
# ---------------------------------------------------------------------------

def deep_validate_top(
    candidates: Sequence[HybridStrategy],
    data_by_coin: Dict[str, List[dict]],
    hold_bars: int,
    baseline: Dict[str, Dict[str, float]] | None = None,
) -> None:
    """Run expensive bootstrap/permutation on top candidates only.

    Called after evolution completes, on the final top 5-10%.
    Adds ci_lo, ci_hi, perm_p to train_metrics.
    """
    t0 = time.time()
    for s in candidates:
        if not s.train_metrics or s.train_metrics.get("n_trades", 0) < 2:
            continue
        trades = generate_trades(s, data_by_coin, hold_bars)
        # Compute alpha per trade
        alphas = []
        for t in trades:
            base = baseline.get(t["month"], {}).get(t["direction"], 0.0) if baseline else 0.0
            alphas.append(t["pnl"] - base)

        if len(alphas) >= 2:
            _, ci_lo, ci_hi = bootstrap_ci(alphas)
            perm_p = permutation_test(alphas)
        else:
            ci_lo, ci_hi, perm_p = 0.0, 0.0, 1.0

        s.train_metrics["ci_lo"] = ci_lo
        s.train_metrics["ci_hi"] = ci_hi
        s.train_metrics["perm_p"] = perm_p

    print(f"  Deep validation: {len(candidates)} candidates in {time.time() - t0:.1f}s")


def evaluate_population(
    population: Sequence[HybridStrategy],
    data_by_coin: Dict[str, List[dict]],
    hold_bars: int,
    min_total_trades: int,
    min_trades_per_month: float,
    min_positive_months_pct: float,
    max_worst_month: float,
    alpha_level: float,
    attr_name: str,
    baseline: Dict[str, Dict[str, float]] | None = None,
    min_era_t_stat: float = 0.0,
    min_era_trades: int = 10,
    min_positive_eras_pct: float = 0.5,
    fitness_mode: str = "alpha",
) -> None:
    n_total_tests = len(population)
    t0 = time.time()

    for idx, candidate in enumerate(population, start=1):
        metrics = evaluate_strategy(
            candidate, data_by_coin, hold_bars,
            min_total_trades, min_trades_per_month,
            min_positive_months_pct, max_worst_month,
            alpha_level, n_total_tests,
            baseline=baseline,
            min_era_t_stat=min_era_t_stat,
            min_era_trades=min_era_trades,
            min_positive_eras_pct=min_positive_eras_pct,
            fitness_mode=fitness_mode,
        )
        setattr(candidate, attr_name, metrics)

    # Novelty penalty: if candidate's feature set matches the leader's, reduce fitness
    # This prevents population from converging on one strategy
    if fitness_mode == "conviction":
        best_cand = max(population, key=lambda s: getattr(s, attr_name, {}).get("fitness", -9999))
        best_features = set()
        for level in [best_cand.regime, best_cand.filter, best_cand.trigger]:
            for c in level.conditions:
                best_features.add(c.feature)
        for candidate in population:
            if candidate is best_cand:
                continue
            cand_features = set()
            for level in [candidate.regime, candidate.filter, candidate.trigger]:
                for c in level.conditions:
                    cand_features.add(c.feature)
            if best_features and cand_features:
                overlap = len(best_features & cand_features) / len(best_features | cand_features)
                if overlap > 0.8:  # >80% same features = too similar
                    m = getattr(candidate, attr_name)
                    m["fitness"] *= 0.5
                    m["novelty_penalty"] = True

    elapsed = time.time() - t0
    # Summary line
    valid_count = sum(1 for s in population if getattr(s, attr_name, {}).get("valid", False))
    best = max(population, key=lambda s: getattr(s, attr_name, {}).get("fitness", -9999))
    bm = getattr(best, attr_name)
    print(
        f"  [{attr_name}] {len(population)} candidates in {elapsed:.1f}s | "
        f"valid={valid_count} | "
        f"best: fit={bm['fitness']:+.2f} n={bm['n_trades']} hit={bm.get('hit_rate',0):.1%} "
        f"trig={bm.get('trigger_hit_rate',0):.0%} at={bm.get('alpha_t_stat',0):.2f} "
        f"a/trade={bm.get('alpha_mean_per_trade',0):+.3f}%"
    )
    if bm.get("per_era_pnl") and fitness_mode == "conviction":
        era_parts = [f"{e}:pnl={v['avg_pnl']:+.2f}%({v['n_trades']}t,{v['win_rate']:.0%}WR)"
                     for e, v in sorted(bm["per_era_pnl"].items())]
        print(f"    eras: {' | '.join(era_parts)}")
    elif bm.get("per_era"):
        era_parts = [f"{e}:{v['alpha_t_stat']:.1f}({v['n_trades']})"
                     for e, v in sorted(bm["per_era"].items())]
        print(f"    eras: {' | '.join(era_parts)} breadth={bm.get('era_breadth',0):.0%}")


# ---------------------------------------------------------------------------
# Mutation / crossover
# ---------------------------------------------------------------------------

def random_condition(rng: random.Random, level: str = "trigger") -> Condition:
    """Generate a random condition from the given level's indicator pool."""
    pool = LEVEL_POOLS.get(level, LEVEL_POOLS["trigger"])
    cat_features = pool["categorical"]
    num_features = pool["numeric"]

    # Chance of categorical condition (if available)
    if cat_features and rng.random() < 0.25:
        feature = rng.choice(list(cat_features.keys()))
        return Condition(feature, "raw", "==", rng.choice(cat_features[feature]))

    feature = rng.choice(num_features)
    transform = rng.choice([
        "raw", "delta_1", "delta_4", "delta_24", "delta_48",
        "percentile_90", "percentile_180", "zscore_90", "mad_z_90",
        "accel", "rising_dur", "falling_dur",
    ])
    op = rng.choice([">", "<"])

    if transform in ("rising_dur", "falling_dur"):
        value = round(rng.uniform(2, 24), 0)  # 2-24 hours
    elif transform == "accel":
        value = round(rng.uniform(-2, 2), 2)
    elif transform.startswith("percentile"):
        value = round(rng.uniform(0.55, 0.99), 3)
    elif "zscore" in transform or "mad_z" in transform:
        value = round(rng.uniform(0.5, 3.5), 3)
    elif feature in ("funding_rate", "funding_slope"):
        value = round(rng.uniform(-0.001, 0.001), 6)
    elif "rsi" in feature:
        value = round(rng.uniform(20, 85), 1)
    else:
        value = round(rng.uniform(-10, 10), 3)

    return Condition(feature, transform, op, value)


def random_block(rng: random.Random, min_cond: int, max_cond: int, level: str = "trigger") -> RuleBlock:
    count = rng.randint(min_cond, max_cond)
    return RuleBlock(logic="all", conditions=[random_condition(rng, level) for _ in range(count)])


def clone_condition(c: Condition) -> Condition:
    return Condition(**c.to_dict())


def normalize_block(block: RuleBlock, max_conditions: int = 4) -> RuleBlock:
    seen = set()
    normalized = []
    for c in block.conditions:
        key = (c.feature, c.transform, c.op, str(c.value))
        if key in seen:
            continue
        seen.add(key)
        normalized.append(c)
        if len(normalized) >= max_conditions:
            break
    return RuleBlock(logic=block.logic, conditions=normalized)


def random_candidate(rng: random.Random, idx: int) -> HybridStrategy:
    mode = rng.choice(["directional", "directional", "switched"])
    direction = rng.choice(["SHORT", "LONG"])
    # Filter is optional (50% chance of having one)
    has_filter = rng.random() < 0.5
    return HybridStrategy(
        name=f"cand_{idx:05d}",
        mode=mode,
        direction=direction,
        regime=random_block(rng, 1, 2, level="regime"),
        filter=random_block(rng, 1, 2, level="filter") if has_filter else RuleBlock(logic="all"),
        trigger=random_block(rng, 1, 3, level="trigger"),
        thesis="random seed",
    )


def mutate_candidate(parent: HybridStrategy, rng: random.Random, idx: int) -> HybridStrategy:
    regime_conds = [clone_condition(c) for c in parent.regime.conditions]
    filter_conds = [clone_condition(c) for c in parent.filter.conditions]
    trigger_conds = [clone_condition(c) for c in parent.trigger.conditions]

    # Pick which level to mutate
    level_roll = rng.random()
    if level_roll < 0.25:
        target, level = regime_conds, "regime"
    elif level_roll < 0.50:
        target, level = filter_conds, "filter"
    else:
        target, level = trigger_conds, "trigger"

    roll = rng.random()
    if roll < 0.4 and target:
        # Replace a condition (from correct pool)
        target[rng.randrange(len(target))] = random_condition(rng, level)
    elif roll < 0.6 and len(target) < 4:
        # Add a condition
        target.append(random_condition(rng, level))
    elif roll < 0.75 and len(target) > 1:
        # Remove a condition
        del target[rng.randrange(len(target))]
    elif roll < 0.9:
        # Tweak a numeric value
        if target:
            c = target[rng.randrange(len(target))]
            if isinstance(c.value, (int, float)) and c.feature not in CATEGORICAL_FEATURES:
                delta = c.value * rng.uniform(-0.3, 0.3) if abs(c.value) > 1e-6 else rng.uniform(-0.5, 0.5)
                c.value = round(c.value + delta, 6)
    else:
        # Add/remove filter block entirely
        if filter_conds:
            filter_conds.clear()
        else:
            filter_conds.append(random_condition(rng, "filter"))

    mode = parent.mode
    direction = parent.direction
    if rng.random() < 0.08:
        mode = "switched" if mode == "directional" else "directional"
    if rng.random() < 0.10 and mode == "directional":
        direction = "LONG" if direction == "SHORT" else "SHORT"

    return HybridStrategy(
        name=f"cand_{idx:05d}",
        mode=mode,
        direction=direction,
        regime=normalize_block(RuleBlock(logic="all", conditions=regime_conds)),
        filter=normalize_block(RuleBlock(logic="all", conditions=filter_conds)),
        trigger=normalize_block(RuleBlock(logic="all", conditions=trigger_conds)),
        thesis=f"mut({parent.name})",
    )


def crossover(p1: HybridStrategy, p2: HybridStrategy, rng: random.Random, idx: int) -> HybridStrategy:
    # Each level independently chosen from p1 or p2
    regime = RuleBlock(logic="all", conditions=[
        clone_condition(c) for c in (p1 if rng.random() < 0.5 else p2).regime.conditions
    ])
    filt_source = p1 if rng.random() < 0.5 else p2
    filt = RuleBlock(logic="all", conditions=[
        clone_condition(c) for c in filt_source.filter.conditions
    ])
    trigger = RuleBlock(logic="all", conditions=[
        clone_condition(c) for c in (p1 if rng.random() < 0.5 else p2).trigger.conditions
    ])

    mode = rng.choice([p1.mode, p2.mode])
    direction = rng.choice([p1.direction, p2.direction])

    return HybridStrategy(
        name=f"cand_{idx:05d}",
        mode=mode,
        direction=direction,
        regime=normalize_block(regime),
        filter=normalize_block(filt),
        trigger=normalize_block(trigger),
        thesis=f"cross({p1.name},{p2.name})",
    )
