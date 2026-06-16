# Statistical Arbitrage Backtest

Cross-sectional mean reversion on US equities (Russell 3000 panel), Jan 2010 → present.
Long recent losers / short recent winners, equal-weight, dollar-neutral, weekly rebalance.

**Read `CLAUDE.md` first** — it contains the strategy spec and the correctness
rules that must not be broken.

## Setup

```bash
pip install -r requirements.txt
```

## Data

Not included in the repo. You have three daily (close) parquet panels covering
the Russell 3000 for ~10 years:
- **price** — individual stock price
- **market cap**
- **cash volume** — dollar amount traded that day

Put their paths in `config.json` under `data_paths` before running anything.

## Run order

The order matters. Do not skip the audit.

```bash
# 1. Audit the data FIRST. Confirms adjusted prices, layout, units, dead tickers.
#    Then fill the "Open questions" block in CLAUDE.md and fix config.json.
python data_audit.py

# 2. Run the backtest (writes results to ./outputs/).
python backtest.py

# 3. Build the metrics table + charts from the backtest output.
python metrics.py
```

`data_audit.py` and `backtest.py` are also written with `#%%` cell markers, so
they can be opened as notebooks for interactive exploration.

## MVP definition

The minimum presentable result is **Phase 2** in CLAUDE.md: a gross equity curve
that runs start-to-finish with no look-ahead. **Phase 3** (gross vs net + full
metrics + benchmark) is a complete result. Everything beyond is robustness.

## Outputs

`backtest.py` writes daily gross/net returns, turnover, and the equity curve to
`./outputs/`. `metrics.py` reads those and produces the performance table and
plots used in the presentation.
