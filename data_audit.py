"""
data_audit.py  —  RUN THIS FIRST.

Before any backtesting, verify the data won't silently corrupt the result.
This script checks the things from CLAUDE.md that matter most:

  RULE 1  - Are prices split/dividend ADJUSTED? (clusters of ~-50% / +100% returns
            are the fingerprint of UNADJUSTED prices and will wreck the signal.)
  RULE 3  - Are dead/acquired tickers present (NaN after last date)? Good if so.
  Units   - market cap, dollar-volume, price magnitudes (so the $1B / $5 filters
            actually mean what we think).
  Layout  - long vs wide, shared date index, shared ticker set.

It prints a report. Use it to fill the "Open questions" block in CLAUDE.md and
to correct config.json (schema + mcap units). It does NOT modify anything.

Has #%% cell markers so it can be run interactively as a notebook.
"""

#%%
import json
import numpy as np
import pandas as pd

with open("config.json") as f:
    CFG = json.load(f)

SCHEMA = CFG["schema"]


def load_panel(path):
    """Load one parquet panel and normalize to a WIDE matrix (index=date, cols=tickers).

    Handles both layouts declared in config.json:schema.layout.
    """
    df = pd.read_parquet(path)
    if SCHEMA["layout"] == "long":
        df = df.pivot(
            index=SCHEMA["date_col"],
            columns=SCHEMA["ticker_col"],
            values=SCHEMA["value_col"],
        )
    # else: assume already wide (date index, ticker columns)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df


#%%
# ---- Load all three panels -------------------------------------------------
print("Loading panels...")
px = load_panel(CFG["data_paths"]["price"])
mcap = load_panel(CFG["data_paths"]["market_cap"])
dv = load_panel(CFG["data_paths"]["cash_volume"])

for name, d in [("price", px), ("market_cap", mcap), ("cash_volume", dv)]:
    print(f"\n[{name}]  shape={d.shape}  "
          f"dates {d.index.min().date()} -> {d.index.max().date()}  "
          f"tickers={d.shape[1]}")


#%%
# ---- Date index + ticker set alignment ------------------------------------
print("\n=== ALIGNMENT ===")
print("Identical date index (price == mcap):", px.index.equals(mcap.index))
print("Identical date index (price == dvol):", px.index.equals(dv.index))

set_px, set_mc, set_dv = set(px.columns), set(mcap.columns), set(dv.columns)
print(f"Tickers  price={len(set_px)}  mcap={len(set_mc)}  dvol={len(set_dv)}")
print(f"In all three: {len(set_px & set_mc & set_dv)}")
print(f"In price but not mcap: {len(set_px - set_mc)}  "
      f"| in price but not dvol: {len(set_px - set_dv)}")


#%%
# ---- RULE 1: ADJUSTED-PRICE CHECK (the important one) ----------------------
# Unadjusted prices show returns piled up near -50% (2:1 split) and +100%
# (reverse). Adjusted prices do not. We look at the far tails of the daily
# return distribution and count how many land in those split-like bands.
print("\n=== RULE 1: ADJUSTED PRICE CHECK ===")
rets = px.pct_change()
flat = rets.values[np.isfinite(rets.values)]

near_half_down = np.mean((flat > -0.55) & (flat < -0.45))   # ~ -50%
near_double_up = np.mean((flat > 0.90) & (flat < 1.10))     # ~ +100%
big_moves = np.mean(np.abs(flat) > 0.40)

print(f"share of daily returns in [-55%,-45%] : {near_half_down:.4%}")
print(f"share of daily returns in [+90%,+110%]: {near_double_up:.4%}")
print(f"share of |daily return| > 40%         : {big_moves:.4%}")
print("Percentiles of daily returns:")
for q in [0.001, 0.01, 0.5, 0.99, 0.999]:
    print(f"  {q:>6.1%}: {np.quantile(flat, q): .4f}")
print(
    "\nINTERPRETATION: a NOTICEABLE spike near -50% / +100% (well above the\n"
    "smooth tail) suggests UNADJUSTED prices -> STOP and get adjusted prices.\n"
    "A smooth tail with only a few isolated large moves is consistent with\n"
    "adjusted prices. Eyeball the worst single-day moves below to sanity-check."
)

# Show the largest single-day moves so you can eyeball whether they're real
# events or split artifacts.
worst = (
    rets.stack(dropna=True)
    .sort_values()
    .head(15)
    .rename("ret")
    .reset_index()
)
worst.columns = ["date", "ticker", "ret"]
print("\n15 most negative single-day returns:")
print(worst.to_string(index=False))


#%%
# ---- RULE 3: dead / acquired tickers ---------------------------------------
# A delisted name should have prices up to some date, then NaN forever after.
# Count names whose last valid price is well before the panel's end.
print("\n=== RULE 3: DEAD / ACQUIRED TICKERS ===")
last_valid = px.apply(lambda s: s.last_valid_index())
panel_end = px.index.max()
# "dead" = last price more than ~10 trading days before the end of the panel
dead = last_valid[last_valid < panel_end - pd.Timedelta(days=15)]
print(f"tickers whose price ends >15 days before panel end: {len(dead)}")
print("(These are good — they prevent survivorship bias. Keep them.)")
if len(dead):
    print("examples:")
    print(dead.sort_values().head(10).to_string())


#%%
# ---- Missing-data pattern ---------------------------------------------------
print("\n=== MISSING DATA ===")
miss = px.isna().mean().sort_values(ascending=False)
print(f"avg fraction missing per ticker: {miss.mean():.2%}")
print(f"tickers >50% missing: {(miss > 0.5).sum()}")
# rows (dates) where almost everything is NaN can signal calendar problems
row_miss = px.isna().mean(axis=1)
print(f"dates with >90% tickers missing: {(row_miss > 0.9).sum()}")


#%%
# ---- Units: magnitudes of each panel ---------------------------------------
# So the $1B market-cap and $5 price filters actually mean what we intend.
print("\n=== UNITS / MAGNITUDES ===")
def describe(d, label):
    v = d.values[np.isfinite(d.values)]
    print(f"\n[{label}] median={np.median(v):,.2f}  "
          f"p1={np.quantile(v,0.01):,.2f}  p99={np.quantile(v,0.99):,.2f}  "
          f"max={v.max():,.2f}")

describe(px, "price")
describe(mcap, "market_cap")
describe(dv, "cash_volume")
print(
    "\nDECIDE: if market_cap median is ~1e2-1e3 it is stored in MILLIONS; if\n"
    "~1e9-1e11 it is raw dollars. Set config.json:mcap_min to match (1e9 raw\n"
    "dollars == 1000 if stored in millions). Same logic for cash_volume.\n"
    "Price should look like normal share prices (single to low-thousands $)."
)


#%%
# ---- Bad rows ---------------------------------------------------------------
print("\n=== SANITY: BAD VALUES ===")
print(f"non-positive prices: {(px <= 0).sum().sum()}")
print(f"non-positive mcap  : {(mcap <= 0).sum().sum()}")
print(f"negative dollar-vol: {(dv < 0).sum().sum()}")

print("\nAUDIT COMPLETE. Now fill the 'Open questions' block in CLAUDE.md and\n"
      "correct config.json (schema + mcap/dvol units) before running backtest.py.")
