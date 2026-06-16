"""
backtest.py  —  cross-sectional mean-reversion backtest.

Pipeline:  load panels -> point-in-time universe -> signal -> dollar-neutral
weights -> apply implementation lag -> gross/net/turnover -> equity curves.

The correctness rules from CLAUDE.md are enforced here:
  - RULE 2: implementation lag. Signal uses info up to close t; we enter at
    close t+1. In matrix terms the weight matrix is shifted by impl_lag+1 rows
    before returns are applied.
  - RULE 3: universe is point-in-time (only names valid as of t can be picked),
    and a held name that delists is exited at its last price (its weight goes to
    0 and its NaN return contributes nothing) — we do NOT swap in a replacement.
  - RULE 4: gross AND net are produced, with realized turnover.

Simplifying assumptions (documented, defensible for an exploratory MVP):
  - Between rebalances, target weights are held constant (no intra-period drift
    re-scaling). This keeps turnover at each rebalance well-defined.
  - A held name with a missing daily return is treated as 0 return that day
    (i.e. held flat / closed at last price).
  - Returns are reported on a book with $1 long and $1 short (gross exposure 2,
    net 0). gross_ret = sum_i w_i r_i.

Run order: data_audit.py FIRST, then this. See README.md.
Has #%% markers for interactive use.
"""

#%%
import json
import os
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
def load_config(path="config.json"):
    with open(path) as f:
        return json.load(f)


def _to_wide(df, schema):
    """Normalize a panel to wide: index=date (datetime), columns=tickers."""
    if schema["layout"] == "long":
        df = df.pivot(
            index=schema["date_col"],
            columns=schema["ticker_col"],
            values=schema["value_col"],
        )
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def load_panel(path, schema):
    return _to_wide(pd.read_parquet(path), schema)


# ---------------------------------------------------------------------------
def build_universe(t, px, mcap, dvol, cfg):
    """Tickers eligible AND selected at rebalance date `t`, using only data <= t.

    Rank by trailing dollar-volume (top N), after applying the filters.
    Returns an Index of selected tickers.
    """
    win = cfg["liquidity_window"]

    # trailing average dollar-volume as of t (inclusive)
    dvol_win = dvol.loc[:t].tail(win)
    avg_dvol = dvol_win.mean(axis=0)

    price_t = px.loc[:t].iloc[-1]
    mcap_t = mcap.loc[:t].iloc[-1]
    hist = px.loc[:t].notna().sum(axis=0)            # days of history as of t

    eligible = (
        (price_t >= cfg["price_min"])
        & (mcap_t >= cfg["mcap_min"])
        & (hist >= cfg["min_history"])
        & avg_dvol.notna()
        & price_t.notna()
    )
    ranked = avg_dvol[eligible].sort_values(ascending=False)
    return ranked.head(cfg["universe_size"]).index


def compute_signal(t, px, universe, cfg):
    """Trailing `lookback`-day return as of close t (no look-ahead)."""
    lb = cfg["lookback"]
    window = px.loc[:t, universe]
    if len(window) <= lb:
        return pd.Series(dtype=float)
    sig = window.iloc[-1] / window.iloc[-1 - lb] - 1.0
    return sig.dropna()


def target_weights(signal, all_tickers, cfg):
    """Long bottom decile (losers), short top decile (winners).

    Equal-weight each side, dollar-neutral: long side sums to +1, short to -1.
    Returns a full-width Series over `all_tickers` (zeros for non-positions).
    """
    w = pd.Series(0.0, index=all_tickers)
    n = len(signal)
    if n < 10:                                        # too few names to form deciles
        return w
    k = max(1, int(np.floor(n * cfg["decile"])))
    order = signal.sort_values()
    longs = order.index[:k]                           # lowest returns -> buy
    shorts = order.index[-k:]                         # highest returns -> short
    w.loc[longs] = 1.0 / k
    w.loc[shorts] = -1.0 / k
    return w


# ---------------------------------------------------------------------------
def run_backtest(px, mcap, dvol, cfg):
    """Build the daily weight matrix and compute gross/net/turnover series."""
    dates = px.index
    tickers = px.columns

    # rebalance schedule: every rebalance_freq trading days
    rb_idx = range(0, len(dates), cfg["rebalance_freq"])
    rebalance_dates = [dates[i] for i in rb_idx]

    # --- build target weights at each rebalance (full-width rows) -----------
    rows = {}
    for t in rebalance_dates:
        uni = build_universe(t, px, mcap, dvol, cfg)
        if len(uni) == 0:
            rows[t] = pd.Series(0.0, index=tickers)
            continue
        sig = compute_signal(t, px, uni, cfg)
        rows[t] = target_weights(sig, tickers, cfg)

    W_rebal = pd.DataFrame(rows).T                    # index=rebalance dates
    # hold weights between rebalances; each rebalance fully replaces prior row
    W = W_rebal.reindex(dates).ffill().fillna(0.0)

    # --- RULE 3: exit delisted names (weight -> 0 where price is NaN) --------
    W = W.where(px.notna(), 0.0)

    # --- RULE 2: implementation lag -----------------------------------------
    # signal/weights decided on close t; enter at close t+1 => returns apply
    # starting impl_lag+1 days later.
    W_eff = W.shift(cfg["impl_lag"] + 1).fillna(0.0)

    # --- returns ------------------------------------------------------------
    R = px.pct_change()
    R0 = R.fillna(0.0)                                # held-flat for missing days

    gross = (W_eff * R0).sum(axis=1)

    # turnover = gross notional traded as a fraction of capital (sum |Δw|).
    # cost_per_side is charged on that traded notional.
    turnover = W_eff.diff().abs().sum(axis=1)
    net = gross - cfg["cost_per_side"] * turnover

    # --- exposures / diagnostics -------------------------------------------
    long_exp = W_eff.clip(lower=0).sum(axis=1)
    short_exp = (-W_eff.clip(upper=0)).sum(axis=1)
    n_long = (W_eff > 0).sum(axis=1)
    n_short = (W_eff < 0).sum(axis=1)

    out = pd.DataFrame(
        {
            "gross_ret": gross,
            "net_ret": net,
            "turnover": turnover,
            "long_exp": long_exp,
            "short_exp": short_exp,
            "n_long": n_long,
            "n_short": n_short,
        }
    )
    # drop the leading warm-up where no position is on yet
    first_trade = out.index[(out["n_long"] + out["n_short"]) > 0]
    if len(first_trade):
        out = out.loc[first_trade[0]:]

    out["equity_gross"] = (1.0 + out["gross_ret"]).cumprod()
    out["equity_net"] = (1.0 + out["net_ret"]).cumprod()
    return out


# ---------------------------------------------------------------------------
def cost_sweep(px, mcap, dvol, cfg):
    """Re-price the SAME gross/turnover path at several cost levels (RULE 4)."""
    base = run_backtest(px, mcap, dvol, cfg)
    res = {}
    for bps in cfg.get("cost_sweep_bps", [0, 5, 10, 20]):
        c = bps / 10000.0
        net = base["gross_ret"] - c * base["turnover"]
        res[bps] = (1.0 + net).cumprod()
    return base, pd.DataFrame(res)


#%%
if __name__ == "__main__":
    cfg = load_config()
    sch = cfg["schema"]

    print("Loading panels...")
    px = load_panel(cfg["data_paths"]["price"], sch)
    mcap = load_panel(cfg["data_paths"]["market_cap"], sch)
    dvol = load_panel(cfg["data_paths"]["cash_volume"], sch)

    # align all three to a common date index + ticker set
    common_dates = px.index.intersection(mcap.index).intersection(dvol.index)
    common_tk = px.columns.intersection(mcap.columns).intersection(dvol.columns)
    px = px.loc[common_dates, common_tk]
    mcap = mcap.loc[common_dates, common_tk]
    dvol = dvol.loc[common_dates, common_tk]
    print(f"aligned: {px.shape[0]} dates x {px.shape[1]} tickers")

    print("Running backtest...")
    res = run_backtest(px, mcap, dvol, cfg)

    os.makedirs(cfg["output_dir"], exist_ok=True)
    res.to_parquet(os.path.join(cfg["output_dir"], "backtest_results.parquet"))

    _, sweep = cost_sweep(px, mcap, dvol, cfg)
    sweep.to_parquet(os.path.join(cfg["output_dir"], "cost_sweep.parquet"))

    print("\nSaved -> {}/backtest_results.parquet".format(cfg["output_dir"]))
    print("Saved -> {}/cost_sweep.parquet".format(cfg["output_dir"]))
    print("\nPeriod:", res.index.min().date(), "->", res.index.max().date())
    print(f"Final equity  gross={res['equity_gross'].iloc[-1]:.3f}  "
          f"net={res['equity_net'].iloc[-1]:.3f}")
    print("Now run: python metrics.py")
