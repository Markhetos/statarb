"""
metrics.py  —  performance metrics + charts from backtest output.

Reads ./outputs/backtest_results.parquet (written by backtest.py) and produces:
  - the metric table required by the brief: cumulative & annualized return,
    annualized vol, Sharpe, max drawdown, hit ratio, turnover;
  - a realized-beta diagnostic (RULE in CLAUDE.md §5 — neutrality must be
    measured, not assumed). Needs a benchmark series; set benchmark_path in
    config.json, else this part is skipped.
  - charts: equity curve (log scale, gross vs net), drawdown, yearly returns,
    and the cost sweep.

Has #%% markers for interactive use.
"""

#%%
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_config(path="config.json"):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
def summary(returns, ann):
    """Standard performance stats for a daily return series."""
    r = returns.dropna()
    eq = (1.0 + r).cumprod()
    cum = eq.iloc[-1] - 1.0
    yrs = len(r) / ann
    cagr = eq.iloc[-1] ** (1.0 / yrs) - 1.0 if yrs > 0 else np.nan
    vol = r.std() * np.sqrt(ann)
    sharpe = (r.mean() * ann) / vol if vol > 0 else np.nan
    dd = (eq / eq.cummax() - 1.0).min()
    hit = (r > 0).mean()
    return {
        "cumulative_return": cum,
        "annualized_return": cagr,
        "annualized_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": dd,
        "hit_ratio": hit,
    }


def market_beta(strat_ret, mkt_ret):
    """Realized alpha/beta of the strategy vs the market (OLS via covariance)."""
    df = pd.concat([strat_ret, mkt_ret], axis=1).dropna()
    df.columns = ["s", "m"]
    if len(df) < 30:
        return None
    cov = np.cov(df["s"], df["m"])
    beta = cov[0, 1] / cov[1, 1]
    alpha_daily = df["s"].mean() - beta * df["m"].mean()
    return {"beta": beta, "alpha_daily": alpha_daily}


def fmt_table(stats_gross, stats_net):
    rows = [
        ("Cumulative return", "cumulative_return", "{:.1%}"),
        ("Annualized return", "annualized_return", "{:.2%}"),
        ("Annualized vol", "annualized_vol", "{:.2%}"),
        ("Sharpe", "sharpe", "{:.2f}"),
        ("Max drawdown", "max_drawdown", "{:.1%}"),
        ("Hit ratio", "hit_ratio", "{:.1%}"),
    ]
    print(f"\n{'metric':<22}{'gross':>14}{'net':>14}")
    print("-" * 50)
    for label, key, f in rows:
        print(f"{label:<22}{f.format(stats_gross[key]):>14}"
              f"{f.format(stats_net[key]):>14}")


#%%
def report(res, cfg, sweep=None):
    ann = cfg["annualization"]

    sg = summary(res["gross_ret"], ann)
    sn = summary(res["net_ret"], ann)
    fmt_table(sg, sn)

    # turnover reported on days something actually traded
    traded = res["turnover"][res["turnover"] > 0]
    print(f"\navg turnover (trading days): {traded.mean():.2%}")
    print(f"avg gross exposure: {(res['long_exp'] + res['short_exp']).mean():.2f}"
          f"   avg net exposure: {(res['long_exp'] - res['short_exp']).mean():+.3f}")

    # realized beta vs benchmark, if provided
    if cfg.get("benchmark_path"):
        bench = pd.read_parquet(cfg["benchmark_path"]).squeeze()
        bench.index = pd.to_datetime(bench.index)
        mkt_ret = bench.pct_change().reindex(res.index)
        for label, col in [("gross", "gross_ret"), ("net", "net_ret")]:
            b = market_beta(res[col], mkt_ret)
            if b:
                print(f"realized beta ({label}): {b['beta']:+.3f}   "
                      f"alpha/day: {b['alpha_daily']:+.5f}")
    else:
        print("\n[beta diagnostic skipped — set benchmark_path in config.json]")

    # ---- charts -----------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    # (1) equity, log scale, gross vs net
    ax[0, 0].plot(res.index, res["equity_gross"], label="gross")
    ax[0, 0].plot(res.index, res["equity_net"], label="net")
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_title("Equity curve (log scale)")
    ax[0, 0].legend()

    # (2) drawdown (net)
    eq = res["equity_net"]
    dd = eq / eq.cummax() - 1.0
    ax[0, 1].fill_between(dd.index, dd.values, 0, color="tab:red", alpha=0.4)
    ax[0, 1].set_title("Drawdown (net)")

    # (3) yearly returns (net)
    yearly = res["net_ret"].groupby(res.index.year).apply(
        lambda r: (1 + r).prod() - 1
    )
    ax[1, 0].bar(yearly.index.astype(str), yearly.values)
    ax[1, 0].axhline(0, color="k", lw=0.8)
    ax[1, 0].set_title("Yearly returns (net)")
    ax[1, 0].tick_params(axis="x", rotation=45)

    # (4) cost sweep, if available
    if sweep is not None:
        for col in sweep.columns:
            ax[1, 1].plot(sweep.index, sweep[col], label=f"{col} bps")
        ax[1, 1].set_yscale("log")
        ax[1, 1].set_title("Cost sensitivity")
        ax[1, 1].legend()
    else:
        ax[1, 1].axis("off")

    plt.tight_layout()
    out = os.path.join(cfg["output_dir"], "report.png")
    plt.savefig(out, dpi=130)
    print(f"\nCharts saved -> {out}")


#%%
if __name__ == "__main__":
    cfg = load_config()
    res = pd.read_parquet(
        os.path.join(cfg["output_dir"], "backtest_results.parquet")
    )
    sweep_path = os.path.join(cfg["output_dir"], "cost_sweep.parquet")
    sweep = pd.read_parquet(sweep_path) if os.path.exists(sweep_path) else None
    report(res, cfg, sweep)
