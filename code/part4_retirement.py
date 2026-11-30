"""Part 4: Retirement Management (15%).

Seven ETF portfolios with costless monthly rebalancing.  Risk-free rate 1% p.a.

The 16 ETFs have staggered inception dates (SPY 2000-01 ... USRT 2016-11), so
the headline comparison uses the common sample in which all seven portfolios
exist; an appendix table reports each portfolio over its own maximum history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common as c

plt = c.style()

RF_ANNUAL = 0.01
PX, RET = c.load_etfs()

EQUITY = ["SPY", "IWM", "FEZ", "EEM"]
BONDS = ["TLT", "AGG", "JNK", "LQD"]
FACTORS = ["MTUM", "SIZE", "VLUE", "USMV"]
ALTS = ["USRT", "QAI", "IGF", "PSP"]

PORTFOLIOS = {
    "i. 60/40 baseline (SPY/TLT)":
        {"SPY": .60, "TLT": .40},
    "ii. Global equity (IWM/FEZ/EEM) + TLT":
        {"IWM": .60 * .50, "FEZ": .60 * .25, "EEM": .60 * .25, "TLT": .40},
    "iii. SPY + diversified credit (AGG/JNK/LQD)":
        {"SPY": .60, "AGG": .40 / 3, "JNK": .40 / 3, "LQD": .40 / 3},
    "iv. EW 4 equity + EW 4 bond ETFs":
        {**{t: .60 / 4 for t in EQUITY}, **{t: .40 / 4 for t in BONDS}},
    "v. Equity factors (MTUM/SIZE/VLUE/USMV) + TLT":
        {**{t: .60 / 4 for t in FACTORS}, "TLT": .40},
    "vi. SPY + alternatives (USRT/QAI/IGF/PSP)":
        {"SPY": .60, **{t: .40 / 4 for t in ALTS}},
    "vii. Equal weight all 16 ETFs":
        {t: 1 / 16 for t in PX.columns},
}
for k, w in PORTFOLIOS.items():
    assert abs(sum(w.values()) - 1) < 1e-9, k

WT = pd.DataFrame(PORTFOLIOS).reindex(PX.columns).fillna(0.0)
c.save_table(WT * 100, "p4_0_weights_percent", "%.3f")
print("=== Portfolio weights (%) ===\n", (WT * 100).round(2).to_string())

# ------------------------------------------------------------ common sample
used = sorted({t for w in PORTFOLIOS.values() for t in w})
start = max(RET[t].first_valid_index() for t in used)
COMMON = RET.loc[start:]
print(f"\nETF inception dates (first return month):")
print(RET.apply(lambda s: s.first_valid_index()).to_string())
print(f"\nCommon sample: {COMMON.index[0]} .. {COMMON.index[-1]} "
      f"({len(COMMON)} months) - binding ETF: "
      f"{max(used, key=lambda t: RET[t].first_valid_index())}")

PR = pd.DataFrame({k: COMMON[list(w)] @ pd.Series(w) for k, w in PORTFOLIOS.items()})
c.save_table(PR, "p4_0_portfolio_returns", "%.6f")

perf = pd.DataFrame({k: c.perf_stats(PR[k], rf_annual=RF_ANNUAL) for k in PR}).T
perf = perf[["N months", "Ann. return (arith.)", "Ann. return (geom.)",
             "Ann. volatility", "Sharpe ratio", "Max drawdown", "Skewness",
             "Min monthly"]]
c.save_table(perf, "p4_1_performance_common")
print("\n=== Performance, common sample (rf = 1%) ===\n", perf.round(4).to_string())

# relative to the baseline
base = PR["i. 60/40 baseline (SPY/TLT)"]
rel = pd.DataFrame({
    "Excess ann. return vs baseline": perf["Ann. return (arith.)"] - perf.loc[
        "i. 60/40 baseline (SPY/TLT)", "Ann. return (arith.)"],
    "Tracking error (ann.)": PR.apply(lambda s: (s - base).std(ddof=1) * np.sqrt(12)),
    "Correlation with baseline": PR.corrwith(base),
    "Beta vs baseline": PR.apply(lambda s: s.cov(base) / base.var()),
})
rel["Information ratio"] = (rel["Excess ann. return vs baseline"] /
                            rel["Tracking error (ann.)"]).replace([np.inf, -np.inf], np.nan)
c.save_table(rel, "p4_2_vs_baseline")
print("\n=== Relative to the 60/40 baseline ===\n", rel.round(4).to_string())

# ------------------------------------- appendix: each over its own history
rows = {}
for k, w in PORTFOLIOS.items():
    s = max(RET[t].first_valid_index() for t in w)
    r = RET.loc[s:, list(w)] @ pd.Series(w)
    st = c.perf_stats(r, rf_annual=RF_ANNUAL)
    st["Start"] = str(s)
    rows[k] = st
full = pd.DataFrame(rows).T[["Start", "N months", "Ann. return (arith.)",
                             "Ann. volatility", "Sharpe ratio", "Max drawdown"]]
c.save_table(full, "p4_1_performance_ownhistory")
print("\n=== Appendix: each portfolio over its own maximum history ===\n",
      full.to_string())

# building-block statistics, to explain the differences
blocks = pd.DataFrame({t: c.perf_stats(COMMON[t], rf_annual=RF_ANNUAL)
                       for t in PX.columns}).T
blocks = blocks[["Ann. return (arith.)", "Ann. volatility", "Sharpe ratio",
                 "Max drawdown"]]
blocks["Corr. with SPY"] = COMMON.corrwith(COMMON["SPY"])
blocks["Corr. with TLT"] = COMMON.corrwith(COMMON["TLT"])
c.save_table(blocks, "p4_3_building_blocks")
print("\n=== Individual ETFs over the common sample ===\n", blocks.round(3).to_string())

# --------------------------------------------- robustness: PSP date alignment
# PSP's series in the raw file is dated two months early: the COVID crash shows
# up in Dec-2019/Jan-2020 rather than Feb/Mar-2020, and corr(PSP, SPY) is only
# 0.09 contemporaneously but 0.70 once PSP is shifted forward two months.  The
# headline tables use the data exactly as supplied; this block shows what
# changes for the two portfolios that hold PSP.
print("\n=== Robustness: PSP appears mis-dated by two months ===")
print("corr(PSP, SPY) by lag applied to PSP:",
      {L: round(RET["PSP"].shift(L).corr(RET["SPY"]), 3) for L in range(-2, 4)})
R2 = RET.copy()
R2["PSP"] = RET["PSP"].shift(2)
rows = {}
for lbl, rr in [("as supplied", RET), ("PSP shifted +2m", R2)]:
    s = rr.loc[start:]
    for k in ["vi. SPY + alternatives (USRT/QAI/IGF/PSP)", "vii. Equal weight all 16 ETFs"]:
        w = pd.Series(PORTFOLIOS[k])
        rows[(k.split(".")[0], lbl)] = c.perf_stats(s[list(w.index)] @ w, rf_annual=RF_ANNUAL)
rob = pd.DataFrame(rows).T[["Ann. return (arith.)", "Ann. volatility",
                            "Sharpe ratio", "Max drawdown"]]
rob.index = pd.MultiIndex.from_tuples(rob.index, names=["Portfolio", "PSP data"])
c.save_table(rob, "p4_4_psp_robustness")
print(rob.round(4).to_string())

# --------------------------------------------------------------------- plots
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
cmap = plt.get_cmap("tab10")
for i, k in enumerate(PR.columns):
    kw = dict(color="k", lw=2.2, zorder=5) if k.startswith("i.") else dict(
        color=cmap(i), lw=1.3)
    a1.plot(PR.index.to_timestamp(), 100 * (1 + PR[k]).cumprod(), label=k, **kw)
a1.set_ylabel("Value of an initial $100"); a1.legend(fontsize=7, loc="upper left")
a1.set_title("Part 4: retirement portfolios, %s - %s (monthly rebalancing)"
             % (PR.index[0], PR.index[-1]))
for i, k in enumerate(PR.columns):
    wl = (1 + PR[k]).cumprod()
    kw = dict(color="k", lw=1.8, zorder=5) if k.startswith("i.") else dict(
        color=cmap(i), lw=1.0)
    a2.plot(PR.index.to_timestamp(), (wl / wl.cummax() - 1) * 100, **kw)
a2.set_ylabel("Drawdown (%)")
fig.tight_layout(); fig.savefig(c.fig_path("p4_cumulative")); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 5.5))
for k in perf.index:
    x, y = perf.loc[k, "Ann. volatility"] * 100, perf.loc[k, "Ann. return (arith.)"] * 100
    ax.scatter(x, y, s=120 if k.startswith("i.") else 55,
               marker="*" if k.startswith("i.") else "o", zorder=4)
    ax.annotate(k.split(".")[0], (x, y), fontsize=8, xytext=(5, 3),
                textcoords="offset points")
ax.set_xlabel("Annualised volatility (%)"); ax.set_ylabel("Annualised return (%)")
ax.set_title("Risk-return map (star = 60/40 baseline)")
fig.savefig(c.fig_path("p4_risk_return")); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(perf)); w = .38
ax.bar(x - w/2, perf["Ann. return (arith.)"] * 100, w, label="Ann. return", color="#2e8b57")
ax.bar(x + w/2, perf["Ann. volatility"] * 100, w, label="Ann. volatility", color="#c0392b")
ax.set_xticks(x); ax.set_xticklabels([k.split(".")[0] for k in perf.index])
ax.set_ylabel("%"); ax.legend(); ax.set_title("Return and risk by portfolio")
fig.savefig(c.fig_path("p4_bars")); plt.close(fig)
