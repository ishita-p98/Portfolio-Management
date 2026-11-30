"""Part 2: International Momentum (25%).

Signal in month t: cumulative return from t-12 to t-2 (11 months, t-1 skipped).
Weights: top 3 -> 4/15 each (80%), bottom 3 -> 0%, middle 14 -> 1/70 each (20%).
Rebalanced monthly, no transaction costs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common as c

plt = c.style()

W = c.load_world()
fac = c.load_factors()
COUNTRIES = list(W.columns)
N = len(COUNTRIES)
assert N == 20

W_TOP, W_MID, W_BOT = 4 / 15, 1 / 70, 0.0

# --- signal: 11-month cumulative return, lagged so month t-1 is skipped -----
gross = 1.0 + W
sig = gross.rolling(11).apply(np.prod, raw=True).shift(2) - 1.0  # available at t
sig = sig.dropna(how="any")

weights = pd.DataFrame(0.0, index=sig.index, columns=COUNTRIES)
ranks = sig.rank(axis=1, ascending=False, method="first")  # 1 = best performer
weights[ranks <= 3] = W_TOP
weights[(ranks > 3) & (ranks <= N - 3)] = W_MID
weights[ranks > N - 3] = W_BOT
assert np.allclose(weights.sum(axis=1), 1.0), "weights must sum to 1 each month"

# --- realised strategy returns --------------------------------------------
idx = weights.index.intersection(W.index)
mom = (weights.loc[idx] * W.loc[idx]).sum(axis=1).rename("Momentum")
ew = W.loc[idx].mean(axis=1).rename("Equal-weight 20")
# reference long-short: equal-weighted top 3 minus equal-weighted bottom 3
top3 = W.loc[idx].where(ranks.loc[idx] <= 3).mean(axis=1)
bot3 = W.loc[idx].where(ranks.loc[idx] > N - 3).mean(axis=1)
ls = (top3 - bot3).rename("Long-short (WML)")

print(f"Part 2 sample: {idx[0]} to {idx[-1]}  ({len(idx)} months)")
print("Weight check - per-month sum:", weights.sum(axis=1).round(10).unique())
print("Holdings example (%s):" % idx[0],
      {k: round(v, 4) for k, v in weights.loc[idx[0]].items() if v > 0.02})

# --- performance -----------------------------------------------------------
f = fac.reindex(idx)
rf_ann = f["RF"].mean() * 12
table = pd.DataFrame({
    "Momentum strategy": c.perf_stats(mom, rf_annual=rf_ann),
    "Equal-weight 20 countries": c.perf_stats(ew, rf_annual=rf_ann),
    # The top3-minus-bottom3 book is self-financing: the short leg funds the
    # long leg, so its return is already an excess return and the risk-free
    # rate must not be subtracted a second time.  This is the same rule the
    # MOM factor row below uses, and the one stated in the note to the factor
    # regression table ("excess returns over the 1-month T-bill, except the
    # self-financing long-short portfolio").
    "Long-short (top3 - bottom3)": c.perf_stats(ls, rf_annual=0.0),
    # f["Mkt"] is the TOTAL market return (Mkt-RF + RF), so here the
    # risk-free rate is correctly subtracted.
    "US market (Mkt factor)": c.perf_stats(f["Mkt"], rf_annual=rf_ann),
    "MOM factor (US, long-short)": c.perf_stats(f["Mom"], rf_annual=0.0),
}).T
table["Avg. RF (ann.)"] = rf_ann
c.save_table(table, "p2_1_performance")
print("\n=== Strategy performance ===\n", table.round(4).to_string())

# --- four-factor attribution ----------------------------------------------
rows = {}
for nm, r in [("Momentum strategy", mom), ("Equal-weight 20", ew),
              ("Long-short (WML)", ls)]:
    exc = r - f["RF"] if nm != "Long-short (WML)" else r  # LS is self-financing
    for mdl, X in [("CAPM", ["Mkt-RF"]), ("4-factor", ["Mkt-RF", "SMB", "HML", "Mom"])]:
        res = c.ols(exc, f[X], nw_lags=6)
        d = {"alpha (mth, %)": res.params["const"] * 100,
             # arithmetic annualisation of a regression intercept
             "alpha (ann, %)": res.params["const"] * 12 * 100,
             "t(alpha)": res.tvalues["const"]}
        for v in ["Mkt-RF", "SMB", "HML", "Mom"]:
            d[f"b {v}"] = res.params.get(v, np.nan)
            d[f"t {v}"] = res.tvalues.get(v, np.nan)
        d["R2"] = res.rsquared
        rows[(nm, mdl)] = pd.Series(d)
reg = pd.DataFrame(rows).T
reg.index = pd.MultiIndex.from_tuples(reg.index, names=["Portfolio", "Model"])
c.save_table(reg, "p2_2_factor_regressions")
print("\n=== Factor regressions ===\n", reg.round(3).to_string())

# --- turnover / concentration diagnostics ---------------------------------
turn = weights.diff().abs().sum(axis=1) / 2
freq = (weights == W_TOP).mean().sort_values(ascending=False)
c.save_table(freq.to_frame("Share of months in top 3"), "p2_3_top3_frequency")
print("\nAverage one-way turnover per month: %.2f%%" % (turn.mean() * 100))
print("Most often in the winner bucket:\n", (freq * 100).round(1).head(6).to_string())

# --- plots -----------------------------------------------------------------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
for s, col, lw in [(mom, "#c0392b", 1.6), (ew, "#3b6ea5", 1.3),
                   (f["Mkt"], "#7f8c8d", 1.0)]:
    a1.plot(s.index.to_timestamp(), (1 + s).cumprod(), color=col, lw=lw, label=s.name)
a1.set_yscale("log"); a1.set_ylabel("Cumulative value of $1 (log scale)")
a1.legend(loc="upper left")
a1.set_title("International momentum: cumulative performance, %s-%s"
             % (idx[0], idx[-1]))

w = (1 + mom).cumprod()
dd = w / w.cummax() - 1
a2.fill_between(dd.index.to_timestamp(), dd * 100, 0, color="#c0392b", alpha=.35)
we = (1 + ew).cumprod(); a2.plot(idx.to_timestamp(), (we / we.cummax() - 1) * 100,
                                 color="#3b6ea5", lw=1, label="Equal-weight 20")
a2.set_ylabel("Drawdown (%)"); a2.legend(loc="lower left")
fig.tight_layout(); fig.savefig(c.fig_path("p2_cumulative")); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4))
(freq * 100).sort_values().plot.barh(ax=ax, color="#3b6ea5")
ax.set_xlabel("% of months ranked in the top 3")
ax.set_title("How often each country is a momentum winner")
fig.savefig(c.fig_path("p2_top3_frequency")); plt.close(fig)

# rolling 36-month annualised excess return of the strategy vs the benchmark
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(idx.to_timestamp(), (mom - ew).rolling(36).mean() * 12 * 100, color="#c0392b")
ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("Ann. %"); ax.set_title("Rolling 36-month return advantage over the equal-weight benchmark")
fig.savefig(c.fig_path("p2_rolling_alpha")); plt.close(fig)

c.save_table(pd.DataFrame({"Momentum": mom, "EW20": ew, "LS": ls}), "p2_0_returns", "%.6f")
c.save_table(weights.head(12), "p2_0_weights_first12", "%.6f")
