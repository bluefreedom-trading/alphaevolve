# AlphaEvolve

Evolutionary search engine for discovering statistically validated trading entry signals. Uses a genetic algorithm with island-model parallelism to explore a structured DSL of market conditions, evolving candidates toward high alpha t-statistics on detrended returns.

**Pure Python. No external dependencies.**

## What it does

AlphaEvolve searches for entry signals that have genuine predictive edge -- not signals that merely correlate with market direction. It does this by:

1. Defining a **three-level DSL** (Domain Specific Language) for entry rules:
   - **Regime** (trend/macro state) -- determines the market environment
   - **Filter** (crowd/flow) -- confirms the setup is present
   - **Trigger** (event) -- identifies the specific entry moment

2. Running an **evolutionary search** over this DSL:
   - Candidates are mutated, crossed over, and selected based on fitness
   - **Island model** prevents premature convergence (multiple isolated populations with periodic migration)
   - **Seed injection** allows hand-crafted hypotheses to bootstrap the search

3. Evaluating each candidate with **alpha detrending**:
   - Raw PnL is detrended by subtracting the baseline (average PnL of a random entry of the same direction in the same month)
   - Fitness = **alpha t-statistic** -- a single number that balances edge size, consistency, and sample size
   - Validity filters ensure selectivity (< 5% hit rate), trigger quality (< 30% trigger-only rate), and monthly stability

4. **Train/test validation** -- final candidates are evaluated on held-out data

## Key features

- **Island model**: N isolated populations (default 4) evolve independently. Top candidates migrate periodically via ring topology, preventing monoculture while allowing good genes to spread.

- **Alpha detrending**: Every trade's PnL is compared against what a random entry of the same direction would have earned in the same month. This removes trend bias (e.g. "SHORT always works in bear markets") and isolates genuine edge.

- **t-stat fitness**: `fitness = alpha_t_stat = mean(alpha) / (std(alpha) / sqrt(N))`. One number. No weights. No coefficient tuning. Automatically balances edge size vs sample size vs consistency.

- **3-level DSL**: Regime -> Filter -> Trigger hierarchy enforces interpretable rules. Each level draws from its own indicator pool, preventing the search from mixing regime indicators with trigger events.

- **12 transforms**: Each numeric indicator is automatically expanded with `delta_1/4/24/48`, `percentile_90/180`, `zscore_90`, `mad_z_90`, `accel`, `rising_dur`, `falling_dur` -- giving the search access to dynamics ("LSR has been rising for 24 hours") without manual feature engineering.

- **Hot seed injection**: Drop a JSON file with strategy definitions into the results directory during a run. The engine picks them up, injects them into islands, and continues evolving. Useful for testing specific hypotheses mid-run.

- **Disk cache**: Pre-computed transforms are cached to `/tmp/alphaevolve_cache/` as pickle files. Second runs on the same data load in seconds instead of minutes.

- **Deep validation**: Top candidates receive expensive bootstrap confidence intervals and permutation tests after evolution completes.

## Architecture

```
Regime (Level 1)          Filter (Level 2)          Trigger (Level 3)
================          ================          =================
trend indicators          crowd/flow indicators     transient events
  rsi_14                    ls_ratio                  oi_change_4h
  ema50_dev                 funding_rate              volume_ratio
  mtf_1d_trend              premium_zscore            lsr_change_4h
  realized_vol              funding_trend             price_change_24h
  ...                       ...                       ...

     |                         |                         |
     v                         v                         v
  Regime OK?  --------->  Filter OK?  ---------->  Trigger fires?
     |                                                   |
     |  (switched mode:                                  |
     |   LONG if regime=True                             |
     |   SHORT if regime=False)                          |
     v                                                   v
                        GENERATE TRADE
                    direction + hold_bars
                             |
                             v
                     PnL - baseline = alpha
                             |
                             v
                    alpha t-stat = FITNESS
```

### Evolutionary operators

| Operator | Probability | Description |
|----------|-------------|-------------|
| **Mutation: replace condition** | 40% | Replace a random condition in a random level |
| **Mutation: add condition** | 20% | Add a new condition (max 4 per level) |
| **Mutation: remove condition** | 15% | Remove a random condition (min 1 per level) |
| **Mutation: tweak value** | 15% | Perturb a numeric threshold by +/- 30% |
| **Mutation: toggle filter** | 10% | Add or remove the entire filter level |
| **Crossover** | 20% | Per-level crossover from two parents |
| **Random injection** | 25% | Fresh random candidate (maintains diversity) |

### Validity criteria

A candidate is "valid" only if ALL of these hold:

| Criterion | Threshold | Purpose |
|-----------|-----------|---------|
| Total trades | >= 150 | Statistical reliability |
| Trades per month | >= 3 | Monthly consistency |
| Hit rate | <= 5% | Rule is selective, not always-on |
| Trigger hit rate | <= 30% | Trigger is an event, not a condition |
| Alpha t-stat | > 2.0 | Statistically significant edge |
| Alpha mean | > 0 | Positive expected value |
| Positive alpha months | >= 60% | Works across time periods |
| Worst alpha month | >= -10% | No catastrophic months |

## Data format

CSV files with 1h OHLCV bars + market microstructure indicators. See [`example_data/README.md`](example_data/README.md) for the full column specification.

```
data/
  train/        # training period (e.g. 2022-2024)
    BTC.csv
    ETH.csv
    SOL.csv
  test/         # held-out test period (e.g. 2024-2025)
    BTC.csv
    ETH.csv
    SOL.csv
```

Required columns: `timestamp` (ms), `open`, `high`, `low`, `close`, `volume`, plus indicator columns used by the DSL (see data format docs).

## Usage

### Basic run

```bash
python -m alphaevolve.run \
    --train-dirs data/train \
    --test-dirs data/test \
    --coins BTC,ETH,SOL
```

### Full options

```bash
python -m alphaevolve.run \
    --train-dirs data/y3 data/y4 data/y5 \
    --test-dirs data/y1 data/y2 \
    --coins BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,NEAR \
    --islands 4 \
    --island-size 12 \
    --generations 200 \
    --migration-interval 15 \
    --migration-count 2 \
    --hold-bars 24 \
    --crossover-rate 0.2 \
    --min-total-trades 150 \
    --min-trades-per-month 3.0 \
    --min-positive-months-pct 0.60 \
    --max-worst-month -10.0 \
    --alpha 0.05 \
    --checkpoint-every 5 \
    --seed 42 \
    --output results/alphaevolve.json
```

### Command-line arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--train-dirs` | (required) | One or more directories with training CSVs |
| `--test-dirs` | (required) | One or more directories with test CSVs |
| `--coins` | (required) | Comma-separated coin symbols |
| `--islands` | 4 | Number of isolated populations |
| `--island-size` | 12 | Candidates per island |
| `--generations` | 200 | Number of evolutionary generations |
| `--migration-interval` | 15 | Generations between migrations |
| `--migration-count` | 2 | Candidates migrated per island |
| `--hold-bars` | 24 | Trade holding period in bars (hours) |
| `--crossover-rate` | 0.2 | Probability of crossover vs mutation |
| `--min-total-trades` | 150 | Minimum trades for validity |
| `--min-trades-per-month` | 3.0 | Minimum avg trades per month |
| `--min-positive-months-pct` | 0.60 | Minimum fraction of positive alpha months |
| `--max-worst-month` | -10.0 | Maximum allowed worst alpha month (%) |
| `--alpha` | 0.05 | Significance level |
| `--checkpoint-every` | 5 | Save checkpoint every N generations |
| `--seed` | 42 | Random seed for reproducibility |
| `--output` | results/alphaevolve.json | Output file path |

### Hot seed injection

While the search is running, you can inject new hypotheses:

1. Create a JSON file at `results/alphaevolve.hot_seeds.json` (same prefix as `--output`, with `.hot_seeds.json` suffix):

```json
[
  {
    "mode": "directional",
    "direction": "SHORT",
    "regime": {
      "logic": "all",
      "conditions": [
        {"feature": "rsi_14", "transform": "raw", "op": ">", "value": 65}
      ]
    },
    "filter": {
      "logic": "all",
      "conditions": [
        {"feature": "ls_ratio", "transform": "raw", "op": ">", "value": 4.0}
      ]
    },
    "trigger": {
      "logic": "all",
      "conditions": [
        {"feature": "oi_change_4h", "transform": "raw", "op": "<", "value": -3.0}
      ]
    },
    "thesis": "RSI overbought + crowd extreme + OI flush"
  }
]
```

2. The engine picks it up on the next generation, distributes candidates across islands, and deletes the file.

### Output format

Checkpoint JSON files contain the top 16 candidates with full metrics:

```json
{
  "checkpoint_time": "2025-03-15T12:00:00+00:00",
  "generation": 100,
  "config": { ... },
  "leaders": [
    {
      "name": "cand_00042",
      "mode": "directional",
      "direction": "SHORT",
      "regime": { "logic": "all", "conditions": [...] },
      "filter": { "logic": "all", "conditions": [...] },
      "trigger": { "logic": "all", "conditions": [...] },
      "thesis": "mut(seed_crowd_premium_fade)",
      "train_metrics": {
        "fitness": 4.52,
        "valid": true,
        "n_trades": 312,
        "alpha_t_stat": 4.52,
        "alpha_mean_per_trade": 0.31,
        "hit_rate": 0.023,
        "pct_positive_alpha_months": 0.72,
        ...
      },
      "test_metrics": { ... }
    }
  ]
}
```

## Project structure

```
alphaevolve/
  alphaevolve/
    __init__.py         # Package init
    dsl.py              # Three-level DSL: Condition, RuleBlock, HybridStrategy
    evaluator.py        # Pre-computation, trade generation, fitness evaluation, genetic operators
    run.py              # Main evolutionary loop with island model
    seeds.py            # Hand-crafted seed hypotheses
    stats.py            # Pure-Python statistical tests (t-test, bootstrap, permutation)
  example_data/
    README.md           # Data format specification
  FITNESS_REQUIREMENTS.md   # Design rationale for the fitness function
  README.md             # This file
```

## Configuration constants

These are defined in `evaluator.py` and can be adjusted by editing the source:

| Constant | Default | Description |
|----------|---------|-------------|
| `COMMISSION_PCT` | 0.0016 | Round-trip trading commission (0.16%) |
| `COOLDOWN_BARS` | 12 | Minimum bars between entries per coin |
| `WARMUP_BARS` | 48 | Bars skipped at start for indicator stabilization |

## License

MIT
