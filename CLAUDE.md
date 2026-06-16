# CLAUDE.md — Statistical Arbitrage Backtest

> Context file for the coding agent. Read this first. It defines **what we are
> building, why, and the rules that must never be broken**. If something here
> conflicts with a quick shortcut, the rule wins. Correctness > returns.

---

## 1. What this project is

An end-to-end **statistical arbitrage backtest** on US equities, Jan 2010 → present.
This is an *exploratory* first task: the goal is **correct methodology and clear
reasoning**, NOT maximizing Sharpe. A flat-but-honest net result is a successful
outcome if the reasoning is sound.

Deliverable is presented Thursday evening. Three artifacts are due:
1. Reproducible code (this repo: notebook for exploration + scripts).
2. A 10–15 min presentation.
3. A 1-page executive summary answering 5 questions (see §8).

## 2. The strategy

**Cross-sectional mean reversion** (chosen because the dataset is a large liquid
universe, which is exactly where this method fits — not pairs/cointegration).

**Hypothesis (the one to defend):**
> Among large, liquid US equities, short-term *extreme relative
> underperformance* tends to partially reverse over the next trading period,
> after controlling for broad market movement.

**Mechanics, at each rebalance date `t`:**
1. Build the **point-in-time** liquid universe (see §3).
2. Compute each stock's recent return over a trailing `lookback` window.
3. Rank cross-sectionally.
4. **Long the bottom decile (losers), short the top decile (winners).**
5. Equal-weight, **dollar-neutral** (sum long $ = sum short $).
6. Hold until next rebalance, then re-form.

| Param | Default | Notes |
|---|---|---|
| Universe size | 500 | top-N by trailing dollar-volume |
| Decile | 10% | each side; ~50 long / ~50 short |
| Lookback | 5 trading days | sweep 1/3/5/10 in robustness |
| Rebalance | every 5 trading days (weekly) | justified by cost/turnover, NOT overfitting |
| Liquidity window | 20 days | trailing avg dollar-volume for ranking |
| Min history | 60 days | matches research notes |
| Price filter | ≥ $5 | drop penny stocks |
| Market-cap filter | ≥ $1B | **verify units after data audit** |
| Cost per side | 5 bps | sweep 0/5/10/20 bps |
| Annualization | 252 | daily returns |
| Implementation lag | 1 day | see RULE 2 — non-negotiable |

## 3. Universe construction — point-in-time

Define the universe **by trailing dollar-volume, not "the S&P 500."** We do not
have point-in-time index membership, and "500 largest by market cap" conflicts
with "rank by volume." Resolve it cleanly:

- **Rank** by trailing 20-day average dollar-volume → take top 500.
- **Filter** that set by: price ≥ $5, market cap ≥ $1B, ≥ 60 days of history
  **as of the rebalance date**.
- Selection uses only data available **at or before** `t`. No future data.

This single rule also handles survivorship on *selection* (see RULE 3).

---

## 4. NON-NEGOTIABLE correctness rules

These are the things that silently corrupt a stat-arb backtest. Every one of
them must hold. If you cannot verify one, STOP and flag it.

### RULE 1 — Prices MUST be split/dividend adjusted
Raw (unadjusted) prices make a 2:1 split look like a −50% return, which this
strategy will read as a massive "loser" and try to buy. That is pure noise
masquerading as signal. **Before anything else**, confirm the price panel is
adjusted (the data audit checks for daily returns clustered near −50% / +100%).
Do not proceed to backtesting on unadjusted prices.

### RULE 2 — Implementation lag (no look-ahead, no bid-ask bounce)
Signal is computed on the **close of day `t`**. You cannot trade at that same
close — you only knew it once it printed. So:
- Form the signal from returns **up to and including close `t`**.
- **Enter at the next close (`t+1`)**, i.e. skip the `t → t+1` move.
- In code: the effective weight matrix is shifted so that returns are applied
  starting `impl_lag + 1` days after the signal date.
Skipping this is the #1 way to manufacture fake alpha out of microstructure
(today's loser bounces tomorrow simply from the bid-ask spread).

### RULE 3 — Point-in-time universe + correct delisting handling
Two *separate* issues, do not conflate them:
- **(a) Selection survivorship** — handled by RULE in §3: only names with valid
  data *as of `t`* can be selected. Dead/acquired tickers sitting in the panel
  are GOOD (they prevent survivorship bias). Keep them.
- **(b) A held name that delists mid-period** — **exit at its last available
  price.** Do **NOT** "swap in the next valid stock" (that was in the original
  plan and is wrong — it fabricates a fill at a price that never existed and
  leaks information). In code: when a held name's price goes NaN, its weight
  becomes 0 from that point (position closed at last good price).

### RULE 4 — Costs decide this strategy
Short-term reversal in liquid names is heavily arbitraged. The honest question
is whether anything survives costs. So **always** report **gross AND net**,
measure **realized turnover**, and **sweep cost** at 0/5/10/20 bps. Never show a
gross-only number as if it were the result.

### RULE 5 — Reproducible
Fixed config (config.json), fixed data, deterministic. Anyone re-running the
scripts in order gets the same numbers.

---

## 5. Market-neutrality: do it for real, then verify

- Scalar cross-sectional demeaning of returns is a **no-op** for rank-based
  decile selection (subtracting a constant from every stock doesn't change the
  ranking). Don't rely on it for "market control."
- Real market control = either **beta-adjust** each return (`r_i − β_i · r_mkt`)
  before ranking, or rely on the **dollar-neutral long/short** construction to
  cancel market exposure ex-post. The MVP uses dollar-neutral construction.
- Either way, **diagnose realized beta**: regress the strategy's daily returns
  on the market and report `alpha` and `beta`. Claiming neutrality without
  measuring it is not allowed.

## 6. Repo layout

```
statarb/
├── CLAUDE.md          # this file
├── README.md          # setup + run order
├── requirements.txt
├── config.json        # all params + data schema (fill schema after audit)
├── data_audit.py      # RUN FIRST — verifies RULE 1, 3, units, layout
├── backtest.py        # universe → signal → weights → gross/net/turnover
└── metrics.py         # performance table, beta diagnostic, charts
```

Data is NOT in this repo. Point the scripts at the three parquet panels
(price, market cap, cash volume) via paths in config.json.

## 7. Phased plan (what to do, in order)

- **Phase 0 — Data audit.** Run `data_audit.py`. Confirm adjusted prices (RULE
  1), inspect dead tickers, confirm layout (long vs wide), missing-data pattern,
  and the **units** of market cap / price / dollar-volume. Fill the "Open
  questions" block in §9 and correct config.json. **Do not proceed without
  adjusted prices.**
- **Phase 1 — Aligned panels.** Load the three panels into aligned wide matrices
  (date × ticker) for price, mcap, dollar-volume. Compute daily returns. Write
  the point-in-time universe function.
- **Phase 2 — Minimal GROSS backtest.** End-to-end, gross only. This is the
  presentable MVP: an equity curve that runs start→finish without look-ahead.
- **Phase 3 — Costs + metrics + benchmark.** Gross vs net, full metric table,
  charts, benchmark (SPY and a cap-weighted universe index). **Reaching Phase 3
  by Thursday = a complete result.**
- **Phase 4 — Robustness.** Param sweep (lookback 1/3/5/10, decile vs quintile,
  weekly vs daily, lag 0 vs 1), subperiods, cost sensitivity. Impressive if
  reached.
- **Phase 5 — Slides + 1-page summary.**

Do not sacrifice correctness in Phases 0–2 to rush into 3–5.

## 8. The 5 questions the exec summary must answer

1. What strategy did you test?
2. Why should it work?
3. Did it work **gross**?
4. Did it work **net** (after costs)?
5. Is it worth continuing to investigate? Why / why not?

## 9. Open questions — FILL THESE AFTER THE DATA AUDIT

```
[ ] Are prices split/dividend ADJUSTED?            -> (yes / no / ??)
[ ] Panel layout: long (date,ticker,value) or wide (date × ticker)?
[ ] Market-cap units: raw $ / millions / billions?  -> ($1B filter must match)
[ ] Dollar-volume units: raw $ / thousands / millions?
[ ] Price units: plain $ ?
[ ] How are dead/acquired tickers represented? (NaN after last date / dropped?)
[ ] Do the three panels share the same date index and ticker set?
[ ] First and last date actually present in the data?
[ ] Any obvious bad rows (zero/negative prices, absurd values)?
```

## 10. Honest finding to expect (so it isn't a surprise)

In liquid large caps, short-term reversal is largely arbitraged away and/or
eaten by costs. The likely outcome: **decent gross, roughly flat net.** That is
a legitimate and presentable result — frame it as evidence of efficiency in
liquid names, and note that the strongest reversal historically lives in
small/illiquid names, which we deliberately exclude. Don't twist parameters to
manufacture a positive net number; report what's there.
