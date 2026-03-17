# Fitness Function Requirements

## Problems discovered during development

### 1. Regime bias (without detrending)
**Problem:** "SHORT when RSI low" gets 100% positive months simply because SHORT works in bear markets, not because the rule is good.
**Solution:** Alpha detrending -- subtract baseline (average PnL of random entry of the same direction in the same month).
**Status:** Implemented.

### 2. Loose rules (with detrending)
**Problem:** Evolution finds rules with garbage triggers (e.g. `oi_change < 5.7` = always true). More trades -> more stable monthly sum -> higher fitness.
**Solution:** Selectivity penalty -- penalize hit rate above threshold.
**Status:** Implemented (threshold 5%).

### 3. Monthly sum bias
**Problem:** `fitness = f(monthly_alpha_sum)`. A rule with 10,000 trades and alpha +0.05%/trade gives monthly sum +50%. A rule with 500 trades and alpha +1.0%/trade gives monthly sum +5%. The first wins, even though the second is a better rule.
**Solution:** Alpha t-statistic as fitness.
**Status:** Implemented.

### 4. Small sample luck
**Problem:** 2 lucky trades x +5% -> avg alpha = +5% -> looks like a genius signal. But it's noise, not edge.
**Solution:** Alpha t-statistic automatically handles this -- `t = mean / (std / sqrt(N))`. With N=2, t-stat is small.
**Status:** Implemented (solved together with #3).

### 5. Convergence / monoculture
**Problem:** Population converges to a single pattern within 10-15 generations. Hot-injected diverse seeds mutate back to the dominant one.
**Solution:** Island model -- multiple isolated populations with periodic migration.
**Status:** Implemented.

---

## What makes an ideal entry signal

An ideal entry signal is:

1. **Selective:** fires rarely (< 5% of bars), in specific market conditions
2. **Statistically proven alpha:** t-stat alpha > 3.0 (confidence that the edge is real, not luck)
3. **Consistent:** works across different market regimes (not only in bear or bull markets)
4. **Monthly stable:** no catastrophic months (worst alpha month > -10%)
5. **Interpretable:** three levels (regime -> filter -> trigger) make sense, trigger is an event, not "almost always true"
6. **Sufficient frequency:** at least 3-5 trades per month (otherwise no statistics)
7. **Works on test:** alpha persists on out-of-sample data

---

## Fitness function design

### Why t-statistic of alpha

`t-stat = avg_alpha / (std_alpha / sqrt(N))`

This is ONE number that automatically balances EVERYTHING:

| Situation | avg_alpha | N | std | t-stat | Verdict |
|-----------|-----------|---|-----|--------|---------|
| 2 lucky trades | +5.0% | 2 | 3.0% | 2.4 | Too little data, don't trust |
| 500 precise entries | +0.3% | 500 | 1.5% | 4.5 | **Excellent** |
| 10000 garbage entries | +0.05% | 10000 | 2.0% | 2.5 | Weak edge |
| 200 good entries | +0.8% | 200 | 2.0% | 5.7 | **Best** |

- Small N -> small t (two lucky trades won't fool it)
- Large N, small edge -> small t (garbage rules won't pass)
- Medium N, good edge -> large t (exactly what we want)

### Fitness formula

```python
# For valid candidates
fitness = alpha_t_stat

# That's it. One number. No weights, no coefficient tuning.
```

### Validity criteria (filter, not fitness)

```
total_trades >= 150
avg_trades_per_month >= 3
hit_rate <= 0.05           # selectivity: < 5% of bars
trigger_hit_rate <= 0.30   # trigger alone fires < 30%
alpha_t_stat > 2.0         # minimum statistical significance
alpha_mean > 0             # positive alpha
pct_positive_alpha_months >= 0.60   # monthly consistency
worst_alpha_month >= -10%  # no catastrophic months
```

Monthly consistency remains a **validity filter**, not part of fitness. If a candidate passes the filter, its quality is determined solely by t-stat.

### Gradient for invalid candidates

```python
fitness = -100.0
+ min(10, trades / min_trades * 10)     # reward sufficient count
+ min(10, alpha_t_stat * 3)             # reward statistical edge
- max(0, hit_rate - 0.05) * 500         # harshly penalize loose rules
- max(0, trigger_hit_rate - 0.30) * 100 # penalize always-true triggers
```

---

## What baseline subtracts

For each month M and direction D:
```
baseline[M][D] = avg PnL of all possible D-entries in month M
```

For each strategy trade:
```
alpha = trade.pnl - baseline[trade.month][trade.direction]
```

Alpha t-stat is computed over the array of alpha values:
```
alphas = [trade.pnl - baseline[trade.month][trade.direction] for trade in trades]
alpha_t_stat = mean(alphas) / (std(alphas) / sqrt(len(alphas)))
```

This removes:
- Trend bias (SHORT always works in bear markets -> baseline SHORT is also positive -> alpha = 0)
- Seasonality (if January is always good for LONG -> baseline LONG in January is high)

What remains is pure edge: the rule enters BETTER than a random entry of the same direction.
