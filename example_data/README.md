# Data Format

AlphaEvolve expects CSV files with 1-hour (1h) OHLCV bars enriched with market microstructure data.

## File layout

```
data/
  train/
    BTC.csv
    ETH.csv
    SOL.csv
    ...
  test/
    BTC.csv
    ETH.csv
    SOL.csv
    ...
```

Each file is named `{COIN}.csv` and contains one row per hourly bar, sorted by timestamp ascending.

## Required columns

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | int | Unix timestamp in **milliseconds** |
| `open` | float | Bar open price |
| `high` | float | Bar high price |
| `low` | float | Bar low price |
| `close` | float | Bar close price |
| `volume` | float | Bar volume (base currency) |

## Indicator columns (used by DSL)

The following columns are used by the three-level DSL (Regime / Filter / Trigger). They should be pre-computed and included in the CSV. Missing columns are treated as `None` and conditions referencing them will not fire.

### Level 1: Regime (trend/macro)

| Column | Description |
|--------|-------------|
| `rsi_14` | RSI(14) on 1h bars |
| `rsi_4h` | RSI(14) on 4h bars |
| `ema50_dev` | Price deviation from EMA(50), in percent |
| `mtf_4h_ema50_dev` | 4h-timeframe EMA(50) deviation |
| `mtf_4h_rsi` | 4h-timeframe RSI |
| `mtf_1d_ema50_dev` | Daily EMA(50) deviation |
| `mtf_1d_rsi` | Daily RSI |
| `realized_vol` | Annualized realized volatility |
| `atr_pct` | ATR(14) as percent of price |
| `mtf_1d_trend` | Categorical: `BULLISH` or `BEARISH` (daily EMA cross) |
| `htf_4h_trend` | Categorical: `BULLISH` or `BEARISH` (4h EMA cross) |
| `mtf_4h_trend_real` | Categorical: `BULLISH` or `BEARISH` (4h trend using real 4h bars) |

### Level 2: Filter (crowd/flow)

| Column | Description |
|--------|-------------|
| `ls_ratio` | Long/Short ratio (Bybit account ratio) |
| `lsr_zscore` | Z-score of LSR over 168h rolling window |
| `funding_rate` | Perpetual funding rate |
| `funding_slope` | 3-period slope of funding rate |
| `premium_zscore` | Z-score of premium index over 48h |
| `premium_change_4h` | 4h change in premium index |
| `premium_index` | Raw premium index |
| `funding_trend` | Categorical: `FLIPPED`, `RISING`, or `FALLING` |

### Level 3: Trigger (transient events)

| Column | Description |
|--------|-------------|
| `oi_change_4h` | Open interest change over 4h, percent |
| `oi_change_24h` | Open interest change over 24h, percent |
| `lsr_change_4h` | LSR change over 4h |
| `volume_ratio` | Current volume / 20-period average volume |
| `bar_range_pct` | (high - low) / close * 100 |
| `price_change_24h` | Price change over 24h, percent |

## Derived transforms

AlphaEvolve pre-computes the following transforms for every numeric column at load time. You do NOT need to include these in your CSV:

- `delta_1`, `delta_4`, `delta_24`, `delta_48` -- value change over N bars
- `percentile_90`, `percentile_180` -- rolling percentile rank
- `zscore_90` -- rolling z-score (90-bar window)
- `mad_z_90` -- robust MAD z-score (90-bar window)
- `accel` -- second derivative (for OI columns)
- `rising_dur`, `falling_dur` -- consecutive rising/falling bar count (for LSR, funding, premium)

## Example row

```csv
timestamp,open,high,low,close,volume,rsi_14,ema50_dev,ls_ratio,funding_rate,oi_change_4h,volume_ratio,mtf_1d_trend,...
1704067200000,42150.5,42300.0,42050.0,42200.0,1234.5,55.3,1.2,3.45,0.00012,-2.1,1.8,BULLISH,...
```

## Notes

- Timestamps must be in milliseconds (Unix epoch * 1000).
- Categorical columns should contain exact string values (e.g. `BULLISH`, not `bullish`).
- Missing values can be empty strings or omitted -- they will be treated as `None`.
- The first 48 bars of each coin's data are skipped (warmup period for indicator stabilization).
- Train/test split is done by providing separate directories, not by time ratio within a single file.
