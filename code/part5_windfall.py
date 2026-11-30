"""Part 5: Windfall Investment (15%).

1. Eleven stock/bond policy portfolios, EUR 100,000 invested as a lump sum and
   held for 30 years WITHOUT rebalancing, over every one of the 832 possible
   start months (Jan 1927 - Apr 1996).  Because there is no rebalancing the two
   sleeves are compounded separately and the weights drift.
2. Perfect-foresight market timing: how many best months must be predicted to
   beat buy-and-hold equity?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common as c

plt = c.style()

W0 = 100_000.0
HORIZON = 360          # 30 years of monthly observations
RF_CONST = 0.01        # constant annual risk-free rate for the Sharpe ratios
EQ_GRID = np.round(np.arange(0, 1.01, 0.10), 2)

fac = c.load_factors()
MKT, RF = fac["Mkt"].values, fac["RF"].values
IDX = fac.index
print(f"Factor sample: {IDX[0]} .. {IDX[-1]} ({len(IDX)} months)")

# The windfall arrives at the END of month t, so it earns the returns of months
# t+1 ... t+360.  With data through 2026-04 that makes Apr 1996 the last usable
# receipt month and gives exactly the 832 start dates the assignment refers to.
starts = [i for i in range(len(IDX)) if i + 1 + HORIZON <= len(IDX)]
print(f"Start months with 30 years of subsequent data: {len(starts)} "
      f"(receipt at end of {IDX[starts[0]]} .. {IDX[starts[-1]]}; "
      f"last holding period ends {IDX[starts[-1] + HORIZON]})")
assert len(starts) == 832, len(starts)

# ---------------------------------------------------------------- 5.1 -----
records, paths = [], {}
for we in EQ_GRID:
    term, aret, arith, avol, ashp = [], [], [], [], []
    for s in starts:
        me, mr = MKT[s + 1:s + 1 + HORIZON], RF[s + 1:s + 1 + HORIZON]
        # buy and hold: each sleeve compounds on its own, weights drift
        ve = we * W0 * np.cumprod(1 + me)
        vb = (1 - we) * W0 * np.cumprod(1 + mr)
        v = ve + vb
        rp = np.diff(np.concatenate(([W0], v))) / np.concatenate(([W0], v))[:-1]
        term.append(v[-1])
        aret.append((v[-1] / W0) ** (12 / HORIZON) - 1)
        arith.append(rp.mean() * 12)
        vol = rp.std(ddof=1) * np.sqrt(12)
        avol.append(vol)
        # one convention throughout the report: the Sharpe numerator is the
        # ARITHMETIC annualised return, here and in 5.2 and Parts 1-4
        ashp.append((arith[-1] - RF_CONST) / vol if vol > 0 else np.nan)
    paths[we] = pd.DataFrame(
        {"Terminal balance": term, "Ann. return": aret,
         "Ann. return (arith.)": arith,
         "Ann. volatility": avol, "Sharpe ratio": ashp},
        index=IDX[starts])
    r = paths[we]
    records.append({
        "Equity %": int(round(we * 100)), "Bond %": int(round((1 - we) * 100)),
        "Avg terminal balance": r["Terminal balance"].mean(),
        "Median terminal balance": r["Terminal balance"].median(),
        "Min terminal balance": r["Terminal balance"].min(),
        "Max terminal balance": r["Terminal balance"].max(),
        "P5 terminal balance": r["Terminal balance"].quantile(.05),
        "Std of terminal balance": r["Terminal balance"].std(ddof=1),
        "Avg ann. return": r["Ann. return"].mean(),
        "Worst ann. return": r["Ann. return"].min(),
        "Avg ann. return (arith.)": r["Ann. return (arith.)"].mean(),
        "Avg ann. volatility": r["Ann. volatility"].mean(),
        "Avg Sharpe ratio": r["Sharpe ratio"].mean(),
        "P(loses to 100% bonds)": np.nan,
    })
pol = pd.DataFrame(records).set_index("Equity %")
bond_term = paths[0.0]["Terminal balance"]
for we in EQ_GRID:
    pol.loc[int(round(we * 100)), "P(loses to 100% bonds)"] = (
        paths[we]["Terminal balance"] < bond_term).mean()
c.save_table(pol, "p5_1_policy_portfolios", "%.4f")
print("\n=== 5.1 Policy portfolios (averages over 832 start dates) ===")
print(pol.round(4).to_string())

for we in EQ_GRID:
    c.save_table(paths[we], "p5_1_paths_%02d" % int(we * 100), "%.4f")

# plots: each metric as a function of the start date
metrics = [("Terminal balance", "Terminal balance (EUR)", 1),
           ("Ann. return", "Annualised return (%)", 100),
           ("Ann. volatility", "Annualised volatility (%)", 100),
           ("Sharpe ratio", "Annualised Sharpe ratio", 1)]
fig, axes = plt.subplots(4, 1, figsize=(11, 6.8), sharex=True)
cmap = plt.get_cmap("viridis")
for ax, (m, lab, sc) in zip(axes, metrics):
    for i, we in enumerate(EQ_GRID):
        ax.plot(paths[we].index.to_timestamp(), paths[we][m] * sc,
                color=cmap(i / (len(EQ_GRID) - 1)), lw=1,
                label=f"{int(we*100)}/{int((1-we)*100)}")
    ax.set_ylabel(lab)
    if m == "Terminal balance":
        ax.set_yscale("log")
        ax.legend(fontsize=6.5, ncol=6, title="equity/bond", loc="upper left")
axes[-1].set_xlabel("Month in which the windfall is received")
fig.suptitle("Part 5.1: 30-year buy-and-hold outcome by start date", y=.997)
fig.tight_layout(); fig.savefig(c.fig_path("p5_by_startdate")); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
axes[0].plot(pol.index, pol["Avg terminal balance"] / 1e6, "o-", color="#2e8b57")
axes[0].fill_between(pol.index, pol["P5 terminal balance"] / 1e6,
                     pol["Max terminal balance"] / 1e6, alpha=.15, color="#2e8b57")
axes[0].set_ylabel("EUR million"); axes[0].set_title("Avg terminal balance\n(shaded: 5th pct to max)")
axes[1].errorbar(pol["Avg ann. volatility"] * 100, pol["Avg ann. return"] * 100,
                 fmt="o-", color="#3b6ea5")
for e in pol.index:
    axes[1].annotate(f"{e}", (pol.loc[e, "Avg ann. volatility"] * 100,
                              pol.loc[e, "Avg ann. return"] * 100),
                     fontsize=7, xytext=(4, -6), textcoords="offset points")
axes[1].set_xlabel("Avg ann. volatility (%)"); axes[1].set_ylabel("Avg ann. return (%)")
axes[1].set_title("Risk-return trade-off")
axes[2].plot(pol.index, pol["Avg Sharpe ratio"], "o-", color="#c0392b")
axes[2].set_xlabel("Equity allocation (%)"); axes[2].set_ylabel("Avg Sharpe ratio")
axes[2].set_title("Average Sharpe ratio")
for a in axes[::2]:
    a.set_xlabel("Equity allocation (%)")
fig.tight_layout(); fig.savefig(c.fig_path("p5_policy_summary")); plt.close(fig)

# ---------------------------------------------------------------- 5.2 -----
print("\n=== 5.2 Market timing (perfect foresight) ===")
passive_w = float(np.prod(1 + MKT))
order = np.argsort(MKT)[::-1]          # best months of the equity market first
all_rf = np.prod(1 + RF)

# The search is general: it runs over every month in the sample rather
# than stopping at a hard-coded ceiling of 120, and the crossover is verified
# to be the FIRST k that beats buy-and-hold.
rows = []
K_MAX = len(MKT)
for k in range(0, K_MAX + 1):
    mask = np.zeros(len(MKT), bool)
    mask[order[:k]] = True
    r = np.where(mask, MKT, RF)
    wealth = float(np.prod(1 + r))
    vol = r.std(ddof=1) * np.sqrt(12)
    rows.append({
        "k (best months held)": k,
        "Terminal wealth of EUR 1": wealth,
        "Balance of EUR 100,000": wealth * W0,
        "Ann. return": wealth ** (12 / len(MKT)) - 1,
        "Ann. return (arith.)": r.mean() * 12,
        "Ann. volatility": vol,
        # same convention as everywhere else: arithmetic numerator
        "Sharpe ratio": (r.mean() * 12 - RF_CONST) / vol,
        "Beats buy-and-hold": wealth > passive_w,
    })
    if wealth > passive_w and k >= 120:
        break          # crossover found and the reporting grid is complete
tim = pd.DataFrame(rows).set_index("k (best months held)")
_beat = tim.index[tim["Beats buy-and-hold"]]
assert len(_beat), "no k up to %d beats buy-and-hold" % K_MAX
_k = int(_beat.min())
assert not bool(tim.loc[_k - 1, "Beats buy-and-hold"]), "k=%d already beats B&H" % (_k - 1)
print("   crossover: k=%d falls short (EUR %,.0f), k=%d clears it (EUR %,.0f); "
      "passive EUR %,.0f".replace(",", "")
      % (_k - 1, tim.loc[_k - 1, "Terminal wealth of EUR 1"] * W0, _k,
         tim.loc[_k, "Terminal wealth of EUR 1"] * W0, passive_w * W0))
c.save_table(tim, "p5_2_market_timing", "%.6f")

kmin = int(tim.index[tim["Beats buy-and-hold"]].min())
passive_stats = c.perf_stats(fac["Mkt"], rf_annual=RF_CONST)
print(f"Passive 100% equity, {IDX[0]}..{IDX[-1]}: EUR 1 -> EUR {passive_w:,.0f}; "
      f"EUR 100,000 -> EUR {passive_w*W0:,.0f}")
print(f"All-bond (risk free) buy-and-hold:       EUR 1 -> EUR {all_rf:,.2f}")
print(f"Passive ann. return {passive_stats['Ann. return (geom.)']:.4%}, "
      f"vol {passive_stats['Ann. volatility']:.4%}, "
      f"Sharpe {passive_stats['Sharpe ratio']:.3f}")
print(f"\n>>> Smallest k that beats buy-and-hold: {kmin} months "
      f"({kmin/len(MKT):.2%} of the {len(MKT)} months in the sample)")
print("\n", tim.loc[[0, 1, 2, 3, 5, 10, 20, 30, 40, 50, 60, kmin - 1, kmin, kmin + 5]]
      .round(4).to_string())

best = pd.DataFrame({"Date": IDX[order[:15]].astype(str),
                     "Market return (%)": MKT[order[:15]] * 100}).set_index("Date")
c.save_table(best, "p5_2_best_months")
print("\nThe 15 best months of the US equity market:\n", best.round(2).to_string())

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
a1.semilogy(tim.index, tim["Balance of EUR 100,000"], color="#3b6ea5", lw=1.6,
            label="Timing: bonds except the k best months")
a1.axhline(passive_w * W0, color="#c0392b", ls="--", lw=1.4,
           label="Passive 100% equity buy-and-hold")
a1.axvline(kmin, color="k", ls=":", lw=1)
a1.annotate(f"k = {kmin}", (kmin, passive_w * W0), fontsize=8,
            xytext=(6, -18), textcoords="offset points")
a1.set_xlabel("Number of best months predicted perfectly (k)")
a1.set_ylabel("Terminal balance of EUR 100,000 (log scale)")
a1.legend(fontsize=8); a1.set_title("Perfect market timing vs. buy-and-hold")

a2.plot(tim.index, tim["Sharpe ratio"], color="#2e8b57", lw=1.6, label="Timing strategy")
a2.axhline(passive_stats["Sharpe ratio"], color="#c0392b", ls="--", lw=1.4,
           label="Passive equity")
a2.set_xlabel("k"); a2.set_ylabel("Annualised Sharpe ratio"); a2.legend(fontsize=8)
a2.set_title("Risk-adjusted performance of the timing strategy")
fig.tight_layout(); fig.savefig(c.fig_path("p5_timing")); plt.close(fig)
