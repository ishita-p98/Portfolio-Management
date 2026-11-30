"""Part 3: Portfolio Replication (25%).

Ten portfolios on the 30 DJIA constituents, full sample Jan 2004 - Dec 2024,
estimation window (where needed) the first half of the sample, to June 2014.
Costless monthly rebalancing back to the target weights; risk-free rate = 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import common as c

plt = c.style()

D = c.load_prices()
P, R, META = D["prices"], D["rets"], D["meta"]
# The benchmark is the DJIA column with its ORIGINAL dates, exactly as
# supplied.  The re-dated copy is computed only for the appendix diagnostic.
DJIA_R = D["djia_ret"]                   # as supplied  <- required benchmark
DJIA_R_REDATED = D["djia_ret_redated"]   # +6 months, appendix only
TICK = list(P.columns)
N = len(TICK)

EST_END = pd.Period("2014-06", "M")
INCEPT = pd.Period("2004-01", "M")
R_EST = R.loc[:EST_END]                      # 2004-02 .. 2014-06
MU = R_EST.mean().values                     # monthly expected returns
S = R_EST.cov().values                       # monthly covariance
SD = np.sqrt(np.diag(S))
ONE = np.ones(N)
Sinv = np.linalg.inv(S)

print(f"Full sample : {R.index[0]} .. {R.index[-1]} ({len(R)} monthly returns)")
print(f"Estimation  : {R_EST.index[0]} .. {R_EST.index[-1]} ({len(R_EST)} months)")

BOUNDS = [(0.0, 1.0)] * N
SUM1 = {"type": "eq", "fun": lambda w: w.sum() - 1.0}


def solve(obj, x0=None, cons=(SUM1,), bounds=BOUNDS, label=""):
    """SLSQP with explicit failure handling.

    The previous version printed a warning and returned r.x regardless, so a
    non-converged vector could silently become a reported portfolio.  Now a
    failure is retried from three further starting points and, if none
    converges, raises.  The returned vector is also checked against the
    constraints it is supposed to satisfy.
    """
    starts = [x0 if x0 is not None else ONE / N, ONE / N,
              (1 / SD) / (1 / SD).sum(), np.eye(N)[int(np.argmin(SD))]]
    last = None
    for i, s0 in enumerate(starts):
        r = minimize(obj, s0, method="SLSQP", bounds=bounds,
                     constraints=list(cons),
                     options={"maxiter": 5000, "ftol": 1e-14})
        last = r
        if r.success:
            if i:
                print("   optimiser %s converged from restart %d" % (label, i))
            break
    if not last.success:
        raise RuntimeError("optimiser failed for %s: %s" % (label, last.message))
    w = last.x
    assert abs(w.sum() - 1.0) < 1e-8, "%s: weights sum to %.10f" % (label, w.sum())
    if bounds is BOUNDS:
        assert w.min() > -1e-9 and w.max() < 1 + 1e-9, "%s: bounds violated" % label
    assert np.isfinite(last.fun), "%s: non-finite objective" % label
    return w


def ser(w, name):
    return pd.Series(np.asarray(w, float), index=TICK, name=name)


W = {}

# ---- i / ii  market-cap weighted ------------------------------------------
# The assignment text says "shares outstading and prices as of Jan 2024",
# but the file has no January-2024 share row.  The course clarification
# document settles it (Q3): "Yes, it means January 2004.  It was a typo."
# Portfolios i and ii therefore use the January-2004 share count, with prices
# from January 2004 (i) and June 2014 (ii).
#
# The data corroborate the clarification independently: the price column is
# quoted on the January-2004 share basis, with post-2004 splits reversed by
# scaling the later prices UP by the split factor.  Exact on every name where
# the vendor's adjustment worked -- Procter & Gamble 335.30 = 167.65 x 2,
# Chevron 289.68 = 144.84 x 2, Coca-Cola 124.52 = 62.26 x 2, Nike
# 605.36 = 75.67 x 8.  The December-2024 counts are on the contemporary
# post-split basis, so pairing them with these prices would count every
# post-2004 split twice.  The robustness table below shows what that would
# have done; it is an appendix exhibit, not an answer.
JAN24 = pd.Period("2024-01", "M")


def capw(share_col, price_period):
    mc = META[share_col].values * P.loc[price_period].values
    return mc / mc.sum()


W["i. Cap-weighted (Jan 2004)"] = ser(capw("shares_2004", INCEPT), "i")
W["ii. Cap-weighted (shares Jan 2004, prices Jun 2014)"] = ser(capw("shares_2004", EST_END), "ii")

rows = {}
for lbl, sh, pm in [("i : shares Jan 2004 x prices Jan 2004 (used)", "shares_2004", INCEPT),
                    ("ii: shares Jan 2004 x prices Jun 2014 (used)", "shares_2004", EST_END),
                    ("(shares Dec 2024 x prices Jan 2024)", "shares_2024", JAN24),
                    ("(shares Dec 2024 x prices Jun 2014)", "shares_2024", EST_END),
                    ("(shares Dec 2024 x prices Dec 2024)", "shares_2024",
                     pd.Period("2024-12", "M")),
                    ("(shares Dec 2024 x prices Jan 2004)", "shares_2024", INCEPT)]:
    wv = capw(sh, pm)
    rr = R @ wv
    rows[lbl] = {"Apple weight (%)": wv[TICK.index("AAPL")] * 100,
                 "Largest weight (%)": wv.max() * 100,
                 "Effective N (1/HHI)": 1 / (wv ** 2).sum(),
                 "Ann. return": rr.mean() * 12,
                 "Ann. volatility": rr.std(ddof=1) * np.sqrt(12),
                 "Sharpe ratio": rr.mean() * 12 / (rr.std(ddof=1) * np.sqrt(12))}
shr = pd.DataFrame(rows).T
c.save_table(shr, "p3_2_shares_robustness")
print("\n=== Share-count robustness (clarification Q3: Jan 2004 is meant) ===\n",
      shr.round(4).to_string())

# ---- iii / iv  alphabetical halves ----------------------------------------
alpha_order = META["name"].sort_values()
first15, last15 = list(alpha_order.index[:15]), list(alpha_order.index[15:])
print("\nAlphabetically FIRST 15 :", ", ".join(META.loc[first15, "name"][:4]), "...")
print("Alphabetically LAST  15 :", ", ".join(META.loc[last15, "name"][:4]), "...")

ew_first = ser([1 / 15 if t in first15 else 0 for t in TICK], "first15")
ew_last = ser([1 / 15 if t in last15 else 0 for t in TICK], "last15")
W["iii. EW alphabetically first 15 (3M-Home Depot)"] = ew_first
W["iv. EW alphabetically last 15 (Honeywell-Wal-Mart)"] = ew_last

# ---- v  tangency ----------------------------------------------------------
w_tan_u = Sinv @ MU
w_tan_u = w_tan_u / w_tan_u.sum()
W["v. Tangency (unconstrained)"] = ser(w_tan_u, "tan_u")
W["v. Tangency (long-only)"] = ser(
    solve(lambda w: -(w @ MU) / np.sqrt(w @ S @ w), label="v tangency LO"), "tan_lo")

# ---- vi  minimum variance -------------------------------------------------
w_mv_u = Sinv @ ONE
w_mv_u = w_mv_u / w_mv_u.sum()
W["vi. Minimum variance (unconstrained)"] = ser(w_mv_u, "mv_u")
W["vi. Minimum variance (long-only)"] = ser(solve(lambda w: w @ S @ w, label="vi min-var LO"), "mv_lo")

# ---- vii  naive risk parity (inverse volatility) --------------------------
W["vii. Inverse-volatility (naive RP)"] = ser((1 / SD) / (1 / SD).sum(), "ivol")

# ---- viii  most diversified portfolio -------------------------------------
# Reported BOTH unconstrained and long-only, as for v and vi.  An earlier
# version solved only the long-only problem and labelled it "Most diversified"
# without qualification, which was misleading: the non-negativity constraint
# binds hard here (fifteen of the thirty weights sit at exactly zero), so that
# vector is a constrained solution presented as the unconstrained object.
# The unconstrained maximiser of the diversification ratio has the closed form
# w proportional to S^-1 * sigma, normalised to sum to one.
w_mdp_u = Sinv @ SD
w_mdp_u = w_mdp_u / w_mdp_u.sum()
W["viii. Most diversified (unconstrained)"] = ser(w_mdp_u, "mdp_u")
W["viii. Most diversified (long-only)"] = ser(
    solve(lambda w: -(w @ SD) / np.sqrt(w @ S @ w), label="viii MDP LO"), "mdp_lo")

# the diversification ratio each one achieves, as a check that the closed form
# really is the better solution of the two
for _k in ("viii. Most diversified (unconstrained)", "viii. Most diversified (long-only)"):
    _w = W[_k].values
    print("   %-42s diversification ratio %.4f"
          % (_k, (_w @ SD) / np.sqrt(_w @ S @ _w)))

# ---- ix  equal budget across the five major groups ------------------------
grp = META["group"]
w_grp = np.array([1 / grp.nunique() / (grp == grp[t]).sum() for t in TICK])
W["ix. Equal group budget (5 x 1/5)"] = ser(w_grp, "grp")

# ---- x  equal risk contribution -------------------------------------------
def erc_obj(w):
    pv = w @ S @ w
    rc = w * (S @ w) / pv          # fractional risk contributions
    return ((rc - 1 / N) ** 2).sum()


W["x. Equal risk contribution"] = ser(
    solve(erc_obj, x0=(1 / SD) / (1 / SD).sum(), label="x ERC"), "erc")

WT = pd.DataFrame(W)
c.save_table(WT * 100, "p3_1_weights_percent", "%.3f")
print("\n=== Weights at inception (%) ===")
print((WT * 100).round(2).to_string())

# diagnostics on the weight vectors
diag = pd.DataFrame({
    "Sum": WT.sum(), "Min": WT.min(), "Max": WT.max(),
    "Gross exposure": WT.abs().sum(),
    "# short": (WT < -1e-8).sum(),
    "# non-zero": (WT.abs() > 1e-8).sum(),
    "Effective N (1/HHI)": 1 / (WT ** 2).sum(),
})
c.save_table(diag, "p3_1_weight_diagnostics")
print("\n=== Weight diagnostics ===\n", diag.round(3).to_string())

# realised risk contributions of the ERC solution (sanity check)
w = WT["x. Equal risk contribution"].values
rc = w * (S @ w) / (w @ S @ w)
print("\nERC check - risk contributions range: %.5f .. %.5f (target %.5f)"
      % (rc.min(), rc.max(), 1 / N))

# --------------------------------------------------------------- benchmark
# The DJIA column is used with its ORIGINAL dates throughout, on the
# course instruction to leave the supplied dating untouched.  Two further
# series are carried alongside it, both clearly marked as diagnostics and
# neither used as the hurdle:
#   - the same column shifted forward six months, which is where its values
#     line up with the published index (see p3_4_djia_redating); it is kept
#     only to document the apparent offset;
#   - a price-weighted index of the 30 constituents.  This is how the DJIA is
#     built in principle, but NOT from these prices: the series carry
#     unreversed splits (Apple runs 22.56 -> 4,507.56), so Apple alone is
#     37.5% of the price sum by Dec 2024.
MKT_F = c.load_factors()["Mkt"]
DJIA_PROXY = P.sum(axis=1).pct_change(fill_method=None).reindex(R.index).rename("DJIA proxy")
CAPW = R @ WT["i. Cap-weighted (Jan 2004)"]

diag_djia = pd.Series({
    "corr(DJIA as supplied, Mkt factor)": DJIA_R.corr(MKT_F.reindex(DJIA_R.index)),
    "corr(DJIA as supplied, cap-wtd 30)": DJIA_R.corr(CAPW),
    "corr(DJIA shifted +6m, Mkt factor)": DJIA_R_REDATED.corr(MKT_F.reindex(DJIA_R_REDATED.index)),
    "corr(DJIA shifted +6m, cap-wtd 30)": DJIA_R_REDATED.corr(CAPW),
    "corr(price-wtd 30, Mkt factor)": DJIA_PROXY.corr(MKT_F.reindex(R.index)),
    "corr(EW 30, Mkt factor)": R.mean(axis=1).corr(MKT_F.reindex(R.index)),
})
c.save_table(diag_djia.to_frame("Correlation"), "p3_4_djia_integrity")
print("\n=== DJIA column integrity check (diagnostic only) ===\n",
      diag_djia.round(3).to_string())

# Appendix evidence for the apparent offset: published Dow closes sit six rows
# early in the file.  Recorded, not acted on.
DJ_RAW_LVL = D["djia"]
known = {"2004-07": 10139.71, "2008-10": 9325.01, "2009-02": 7062.93,
         "2013-12": 16576.66, "2020-03": 21917.16, "2025-06": 44094.77}
rows = {}
for k, v in known.items():
    t = pd.Period(k, "M")
    rows[k] = {
        "Actual DJIA close": v,
        "File row t": float(DJ_RAW_LVL.get(t, np.nan)),
        "File row t-6m": float(DJ_RAW_LVL.get(t - c.DJIA_LAG, np.nan)),
    }
djia_id = pd.DataFrame(rows).T
c.save_table(djia_id, "p3_4_djia_redating", "%.2f")
print("\n=== Appendix: evidence of a six-month offset (not acted on) ===\n",
      djia_id.round(2).to_string())

# ------------------------------------------------- Salesforce dating [A4/CRM]
# The course clarification (Q4) asks whether the DJIA (+6 months), Salesforce
# (+5 months) and PSP (+2 months) columns may be re-dated.  The answer is no:
# "use the datasets as provided, keeping the original dates and column
# alignment."  Every number in this report therefore uses CRM exactly as
# supplied.  The diagnostic below documents the offset, and matters because the
# optimisers that use correlations are the ones it misleads: a series dated
# five months out has near-zero measured correlation with everything, which
# makes it look like an ideal diversifier.
xs_all = R.median(axis=1)
lags = {L: R["CRM"].shift(L).corr(xs_all) for L in range(-6, 7)}
best_lag = max(lags, key=lambda k: lags[k])
others = [t for t in TICK if t != "CRM"]
avg_corr = (R.corr().sum() - 1) / (N - 1)
crm_shift = pd.concat([R[others], R["CRM"].shift(5)], axis=1).corr()["CRM"].drop("CRM").mean()
crm_diag = pd.Series({
    "corr(CRM, cross-sec. median), lag 0": lags[0],
    "corr(CRM, cross-sec. median), lag +5": lags[5],
    "best lag for CRM (months)": float(best_lag),
    "CRM avg corr with other 29, as supplied": avg_corr["CRM"],
    "CRM avg corr with other 29, shifted +5m": crm_shift,
    "lowest avg corr among the other 29": avg_corr[others].min(),
    "median avg corr among the other 29": avg_corr[others].median(),
    "stocks whose best lag is not 0": float(sum(
        max(range(-6, 7), key=lambda L: R[t].shift(L).corr(xs_all)) != 0 for t in TICK)),
})
c.save_table(crm_diag.to_frame("Value"), "p3_4_crm_dating")
print("\n=== Salesforce dating diagnostic (not acted on) ===\n",
      crm_diag.round(3).to_string())

# What the mis-dating does to the portfolios that use correlations.  Reported
# as a clearly separated sensitivity; the headline tables use CRM as supplied.
R_CRM = R.copy()
R_CRM["CRM"] = R["CRM"].shift(5)
R_CRM = R_CRM.dropna(how="any")
est2 = R_CRM.loc[:EST_END]
mu2, S2 = est2.mean().values, est2.cov().values
sd2 = np.sqrt(np.diag(S2))
iv2 = (1 / sd2) / (1 / sd2).sum()


def opt2(obj, x0=None):
    r = minimize(obj, iv2 if x0 is None else x0, method="SLSQP", bounds=BOUNDS,
                 constraints=[SUM1], options={"maxiter": 5000, "ftol": 1e-14})
    if not r.success:
        raise RuntimeError("CRM sensitivity optimiser failed: %s" % r.message)
    return r.x


alt = {
    "v. Tangency (long-only)": opt2(lambda w: -(w @ mu2) / np.sqrt(w @ S2 @ w)),
    "vi. Minimum variance (long-only)": opt2(lambda w: w @ S2 @ w),
    "viii. Most diversified (long-only)": opt2(lambda w: -(w @ sd2) / np.sqrt(w @ S2 @ w)),
    "x. Equal risk contribution": opt2(
        lambda w: ((w * (S2 @ w) / (w @ S2 @ w) - 1 / N) ** 2).sum()),
}
# both legs are scored on the SAME months: shifting CRM costs five
# observations, so the as-supplied leg is restricted to the same window
rows = {}
COMMON_IDX = R_CRM.index
for k, wv in alt.items():
    base = WT[k].values
    a = c.perf_stats((R.loc[COMMON_IDX] @ base), rf_annual=0.0)
    b = c.perf_stats((R_CRM @ wv), rf_annual=0.0)
    rows[k] = {"CRM weight, as supplied (%)": base[TICK.index("CRM")] * 100,
               "CRM weight, CRM shifted (%)": wv[TICK.index("CRM")] * 100,
               "Sharpe, as supplied": a["Sharpe ratio"],
               "Sharpe, CRM shifted": b["Sharpe ratio"],
               "Difference": b["Sharpe ratio"] - a["Sharpe ratio"]}
crm_imp = pd.DataFrame(rows).T
c.save_table(crm_imp, "p3_4_crm_impact")
_bj = c.perf_stats(DJIA_R.reindex(COMMON_IDX).dropna(), rf_annual=0.0)
print("   (both legs scored on %s..%s, %d months; DJIA Sharpe over the same "
      "window %.3f)" % (COMMON_IDX[0], COMMON_IDX[-1], len(COMMON_IDX),
                        _bj["Sharpe ratio"]))
print("\n=== What the Salesforce offset does to the correlation-based portfolios ===\n",
      crm_imp.round(4).to_string())

# Corporate actions the price file failed to reverse.  Flagged, not
# patched in the headline: the assignment's data is used as delivered, as with
# the PSP series in Part 4.  The sensitivity below reverses them with their
# KNOWN ratios (common.ACTION_FIXES), not with a cross-sectional median.
#
# Screen: a drop of more than 30 points below the cross-sectional median, each
# hit then checked against the stock's actual corporate-action history.
VERDICT = {(t, s_): d for (t, s_), (_, d) in c.ACTION_FIXES.items()}
xs_med = R.median(axis=1)
flags = []
for t in R.index:
    for s_ in TICK:
        if R.loc[t, s_] - xs_med[t] < -0.30:
            flags.append({"Date": str(t), "Stock": s_,
                          "Return in file": R.loc[t, s_],
                          "Cross-sec. median": xs_med[t],
                          "Price ratio": 1 + R.loc[t, s_],
                          "Verdict": VERDICT.get((str(t), s_), "genuine market move")})
ca = pd.DataFrame(flags).set_index(["Date", "Stock"])
c.save_table(ca, "p3_5_corporate_actions")
print("\n=== Large idiosyncratic drops (corporate-action screen) ===\n",
      ca.round(4).to_string())

# The screen above works in one direction only and, crucially, it MISSES
# partially-adjusted actions: Apple's 7:1 split of Jun 2014 and 4:1 split of
# Aug 2020 were scaled by 6 and by 3 instead of by 7 and 4, leaving artefacts
# of -14.3% and -25.0% that are far too small to clear a -30-point threshold.
# So every split and spin-off identifiable for these thirty names over the
# sample is listed and tested individually: for an n:1 split the file's gross
# return is compared against the cross-sectional median after multiplying by
# 1, by n/(n-1) and by n, and the multiplier that brings it into line is the
# adjustment the vendor failed to apply.
KNOWN_ACTIONS = [
    ("PG", "2004-06", 2, "2:1 split"),
    ("CVX", "2004-09", 2, "2:1 split"),
    ("AAPL", "2005-02", 2, "2:1 split"),
    ("UNH", "2005-05", 2, "2:1 split"),
    ("CAT", "2005-07", 2, "2:1 split"),
    ("NKE", "2007-04", 2, "2:1 split"),
    ("KO", "2012-08", 2, "2:1 split"),
    ("NKE", "2012-12", 2, "2:1 split"),
    ("CRM", "2013-04", 4, "4:1 split"),
    ("AAPL", "2014-06", 7, "7:1 split"),
    ("DD", "2015-07", None, "Chemours spin-off"),
    ("HPQ", "2015-11", None, "HPE spin-off"),
    ("NKE", "2015-12", 2, "2:1 split"),
    ("DD", "2017-09", None, "DowDuPont merger"),
    ("DD", "2019-04", None, "Dow/Corteva separation"),
    ("AAPL", "2020-08", 4, "4:1 split"),
]
rows = []
for s_, t, n, ev in KNOWN_ACTIONS:
    tp = pd.Period(t, "M")
    if tp not in R.index:
        continue
    gross, med = 1 + R.loc[tp, s_], 1 + xs_med[tp]
    cands = {"1 (already adjusted)": 1.0}
    if n:
        cands["n/(n-1)"] = n / (n - 1)
        cands["n"] = float(n)
    best = min(cands, key=lambda k: abs(np.log(gross * cands[k]) - np.log(med)))
    applied = c.ACTION_FIXES.get((t, s_))
    rows.append({"Date": t, "Stock": s_, "Event": ev,
                 "Return in file": R.loc[tp, s_],
                 "Idiosyncratic": R.loc[tp, s_] - xs_med[tp],
                 "Implied missing factor": cands[best],
                 "Adjusted in the data": "yes" if applied is None else "no"})
audit = pd.DataFrame(rows).set_index(["Date", "Stock"])
c.save_table(audit, "p3_5_action_audit")
nbad = (audit["Adjusted in the data"] == "no").sum()
print("\n=== Known corporate actions checked individually ===\n",
      audit.round(4).to_string())
print("  -> %d of %d properly adjusted; %d not"
      % (len(audit) - nbad, len(audit), nbad))

# How much the six unreversed actions move the results.  Each flagged
# month's GROSS return is multiplied by the known corporate-action ratio; no
# return is replaced by an estimate.
R_FIX = c.apply_action_fixes(R)
chk = pd.DataFrame({
    "As delivered": {f"{t} {s_}": R.loc[pd.Period(t, "M"), s_] for (t, s_) in c.ACTION_FIXES},
    "Corrected": {f"{t} {s_}": R_FIX.loc[pd.Period(t, "M"), s_] for (t, s_) in c.ACTION_FIXES},
    "Multiplier": {f"{t} {s_}": m for (t, s_), (m, _) in c.ACTION_FIXES.items()},
})
c.save_table(chk, "p3_5_action_corrections", "%.4f")
print("\n=== The six corrections applied in the sensitivity ===\n", chk.round(4).to_string())

imp = {}
for k, v in WT.items():
    a, b = R @ v, R_FIX @ v
    sa, sb = c.perf_stats(a, rf_annual=0.0), c.perf_stats(b, rf_annual=0.0)
    imp[k] = {"Ann. ret., as delivered": sa["Ann. return (arith.)"],
              "Ann. ret., actions reversed": sb["Ann. return (arith.)"],
              "Difference (pp)": (sb["Ann. return (arith.)"] - sa["Ann. return (arith.)"]) * 100,
              "Sharpe, as delivered": sa["Sharpe ratio"],
              "Sharpe, actions reversed": sb["Sharpe ratio"]}
impact = pd.DataFrame(imp).T
c.save_table(impact, "p3_5_corporate_action_impact")
print("\n=== Impact of reversing the six unreversed actions ===\n", impact.round(4).to_string())

PR = pd.DataFrame({k: R @ v for k, v in WT.items()}).dropna()
BENCH = pd.DataFrame({
    # the required benchmark is the column with its original dates
    "DJIA index (as supplied, benchmark)": DJIA_R.reindex(PR.index),
    "DJIA index (shifted +6m, diagnostic)": DJIA_R_REDATED.reindex(PR.index),
    "DJIA proxy (price-weighted 30)": DJIA_PROXY.reindex(PR.index),
})
PR = pd.concat([PR, BENCH], axis=1)
BENCH_COLS = list(BENCH.columns)
c.save_table(PR, "p3_0_portfolio_returns", "%.6f")

perf = pd.DataFrame({k: c.perf_stats(PR[k], rf_annual=0.0, ra=5.0) for k in PR}).T
perf = perf[["N months", "Mean monthly", "Vol monthly", "Ann. return (arith.)",
             "Ann. return (geom.)", "Ann. volatility", "Sharpe ratio", "Skewness",
             "Min monthly", "Max drawdown", "Utility (RA=5)"]]
c.save_table(perf, "p3_3_performance")
print("\n=== Full-sample performance (rf = 0) ===\n", perf.round(4).to_string())

# out-of-sample second half only, for the look-ahead discussion
oos = PR.loc[EST_END + 1:]
perf_oos = pd.DataFrame({k: c.perf_stats(oos[k], rf_annual=0.0, ra=5.0) for k in oos}).T
c.save_table(perf_oos, "p3_3_performance_oos")
print("\n=== Out-of-sample (Jul 2014 - Dec 2024) ===\n",
      perf_oos[["Ann. return (arith.)", "Ann. volatility", "Sharpe ratio",
                "Max drawdown", "Utility (RA=5)"]].round(4).to_string())

# ------------------------------------------- walk-forward, no look-ahead left
# The assignment fixes the weights on the first half of the sample and scores
# them over the full sample, so portfolios v-x contain look-ahead by
# construction.  The table above removes it from the evaluation period, but the
# weights are still one vector chosen with hindsight about 2004-2014 - if that
# window happened to favour a particular scheme, the "out-of-sample" result
# inherits the luck.  The strict test re-estimates every portfolio each month
# from data strictly before that month, so nothing unknowable enters the
# weights.  A ranking that survives this is a property of the method rather
# than of one estimation window.
def estimate(Rw):
    """Weights from an estimation window, used for the walk-forward loop."""
    mu_w = Rw.mean().values
    S_w = Rw.cov().values
    sd_w = np.sqrt(np.diag(S_w))
    iv = (1 / sd_w) / (1 / sd_w).sum()
    Si_w = np.linalg.inv(S_w)
    t_w, m_w = Si_w @ mu_w, Si_w @ ONE

    def erc(w):
        pv = w @ S_w @ w
        return ((w * (S_w @ w) / pv - 1 / N) ** 2).sum()

    def opt(obj):
        # the walk-forward loop re-solves 500+ problems; a silent failure
        # here would be invisible, so each one is checked.
        for s0 in (iv, ONE / N, np.eye(N)[int(np.argmin(sd_w))]):
            r = minimize(obj, s0, method="SLSQP", bounds=BOUNDS,
                         constraints=[SUM1],
                         options={"maxiter": 5000, "ftol": 1e-14})
            if r.success and abs(r.x.sum() - 1) < 1e-8:
                return r.x
        raise RuntimeError("walk-forward optimiser failed: %s" % r.message)

    return {
        "v. Tangency (unconstrained)": t_w / t_w.sum(),
        "v. Tangency (long-only)": opt(lambda w: -(w @ mu_w) / np.sqrt(w @ S_w @ w)),
        "vi. Minimum variance (unconstrained)": m_w / m_w.sum(),
        "vi. Minimum variance (long-only)": opt(lambda w: w @ S_w @ w),
        "vii. Inverse-volatility (naive RP)": iv,
        "viii. Most diversified (unconstrained)": (Si_w @ sd_w) / (Si_w @ sd_w).sum(),
        "viii. Most diversified (long-only)": opt(lambda w: -(w @ sd_w) / np.sqrt(w @ S_w @ w)),
        "x. Equal risk contribution": opt(erc),
    }


WF_START = EST_END + 1
wf_dates = [t for t in R.index if t >= WF_START]
wf_rows = {k: [] for k in estimate(R.loc[:EST_END])}
for t in wf_dates:
    for k, wv in estimate(R.loc[:t - 1]).items():   # strictly past data only
        wf_rows[k].append(float(R.loc[t].values @ wv))
WF = pd.DataFrame(wf_rows, index=pd.PeriodIndex(wf_dates, freq="M"))
c.save_table(WF, "p3_6_walkforward_returns", "%.6f")

bench_oos = DJIA_R.reindex(WF.index).dropna()   # original dates
cmp_rows = {}
for k in WF.columns:
    a = c.perf_stats(WF[k], rf_annual=0.0)
    cmp_rows[k] = {
        "Sharpe, weights fixed Jun 2014": perf_oos.loc[k, "Sharpe ratio"],
        "Sharpe, re-estimated monthly": a["Sharpe ratio"],
        "Difference": a["Sharpe ratio"] - perf_oos.loc[k, "Sharpe ratio"],
        "Ann. return, re-estimated": a["Ann. return (arith.)"],
        "Ann. volatility, re-estimated": a["Ann. volatility"],
    }
wfc = pd.DataFrame(cmp_rows).T
c.save_table(wfc, "p3_6_walkforward")
bs = c.perf_stats(bench_oos, rf_annual=0.0)
print("\n=== Walk-forward: weights re-estimated every month, %s - %s ==="
      % (WF.index[0], WF.index[-1]))
print(wfc.round(4).to_string())
print("DJIA over the same window: ann %.2f%%, vol %.2f%%, Sharpe %.3f"
      % (bs["Ann. return (arith.)"] * 100, bs["Ann. volatility"] * 100, bs["Sharpe ratio"]))
print("beating it with fixed weights: %d/%d; re-estimated monthly: %d/%d"
      % ((wfc["Sharpe, weights fixed Jun 2014"] > bs["Sharpe ratio"]).sum(), len(wfc),
         (wfc["Sharpe, re-estimated monthly"] > bs["Sharpe ratio"]).sum(), len(wfc)))

# --------------------------------------------------------------------- plots
fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True,
                             gridspec_kw={"height_ratios": [2.3, 1]})
cmap = plt.get_cmap("tab20")
# all paths rebased to the first month the supplied DJIA column exists
PLOT_START = PR["DJIA index (as supplied, benchmark)"].first_valid_index()
PLOTCOLS = [k for k in PR.columns if k != "DJIA index (shifted +6m, diagnostic)"]
PP = PR.loc[PLOT_START:, PLOTCOLS]
for i, k in enumerate(PLOTCOLS):
    kw = dict(color="k", lw=2.2, zorder=5) if k.startswith("DJIA index") else dict(
        color=cmap(i % 20), lw=1.2, ls="--" if k.startswith("DJIA proxy") else "-")
    a1.plot(PP.index.to_timestamp(), (1 + PP[k]).cumprod(), label=k, **kw)
a1.set_yscale("log"); a1.set_ylabel("Cumulative value of $1 (log scale)")
a1.axvline(EST_END.to_timestamp(), color="grey", ls=":", lw=1)
a1.legend(fontsize=6.5, ncol=2, loc="upper left")
a1.set_title("Part 3: portfolio performance, %s - %s (dotted line = end of "
             "estimation window).\nThe DJIA is the supplied column with its "
             "original dates; the price-weighted proxy (dashed) is distorted "
             "by unreversed splits." % (PP.index[0], PP.index[-1]))
for i, k in enumerate(PLOTCOLS):
    wlt = (1 + PP[k]).cumprod()
    kw = dict(color="k", lw=1.8, zorder=5) if k.startswith("DJIA index") else dict(
        color=cmap(i % 20), lw=.9, ls="--" if k.startswith("DJIA proxy") else "-")
    a2.plot(PP.index.to_timestamp(), (wlt / wlt.cummax() - 1) * 100, **kw)
a2.set_ylabel("Drawdown (%)")
fig.tight_layout(); fig.savefig(c.fig_path("p3_cumulative")); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 5.5))
LBL = {"DJIA index (as supplied, benchmark)": "DJIA",
       "DJIA index (shifted +6m, diagnostic)": "DJIA (+6m)",
       "DJIA proxy (price-weighted 30)": "proxy"}
for k in perf.index:
    mk = "*" if k in BENCH_COLS else "o"
    ax.scatter(perf.loc[k, "Ann. volatility"] * 100,
               perf.loc[k, "Ann. return (arith.)"] * 100,
               s=150 if mk == "*" else 45, marker=mk, zorder=4)
    ax.annotate(LBL.get(k, k.split(".")[0]),
                (perf.loc[k, "Ann. volatility"] * 100,
                 perf.loc[k, "Ann. return (arith.)"] * 100),
                fontsize=7, xytext=(4, 3), textcoords="offset points")
ax.set_xlabel("Annualised volatility (%)"); ax.set_ylabel("Annualised return (%)")
ax.set_title("Risk-return map of the ten portfolios and the DJIA")
fig.savefig(c.fig_path("p3_risk_return")); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 5))
(WT * 100).T.plot.barh(stacked=True, ax=ax, width=.8, cmap="tab20", legend=False)
ax.set_xlabel("Weight (%)"); ax.axvline(0, color="k", lw=.8)
ax.set_title("Weights at inception by portfolio (30 stocks stacked)")
fig.tight_layout(); fig.savefig(c.fig_path("p3_weights")); plt.close(fig)
