"""Part 1: Hedge Funds (20%).

1. CAPM        2. Carhart four-factor
3. Time-varying (up/down market) beta      4. AR(1) autocorrelation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

import common as c

plt = c.style()

hf, longnames = c.load_hedge_funds()
fac = c.load_factors()

# common sample: HFRI starts 2005-01, factors end 2026-04
sample = hf.index.intersection(fac.index)
hf, fac = hf.loc[sample], fac.loc[sample]
EXC = hf.sub(fac["RF"], axis=0)  # excess returns of each index
FUNDS = list(hf.columns)

print(f"Part 1 sample: {sample[0]} to {sample[-1]}  ({len(sample)} months)")


def coef_block(res, name, extra=()):
    out = {
        "alpha (mth, %)": res.params["const"] * 100,
        # A regression intercept is an arithmetic monthly mean, so it is
        # annualised arithmetically: 12 x alpha.  Compounding it, as an earlier
        # version did, mixes conventions with the betas and with the
        # arithmetic Sharpe numerator used everywhere else.  The two differ by
        # at most 0.03 pp on these estimates, so no conclusion changes.
        "alpha (ann, %)": res.params["const"] * 12 * 100,
        "t(alpha)": res.tvalues["const"],
    }
    for v in ("Mkt-RF",) + tuple(extra):
        out[f"beta {v}"] = res.params[v]
        out[f"t({v})"] = res.tvalues[v]
    out["R2"] = res.rsquared
    out["Adj. R2"] = res.rsquared_adj
    return pd.Series(out, name=name)


# ---------------------------------------------------------------- 1. CAPM
capm = pd.DataFrame(
    {f: coef_block(c.ols(EXC[f], fac[["Mkt-RF"]], nw_lags=6), f) for f in FUNDS}
).T
c.save_table(capm, "p1_1_capm")
print("\n=== 1. CAPM ===\n", capm.round(3).to_string())

fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
for ax, f in zip(axes.ravel(), FUNDS):
    x, y = fac["Mkt-RF"] * 100, EXC[f] * 100
    ax.scatter(x, y, s=7, alpha=0.5, color="#3b6ea5")
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, capm.loc[f, "alpha (mth, %)"] + capm.loc[f, "beta Mkt-RF"] * xs,
            color="#c0392b", lw=1.4)
    ax.set_title(f"{f}\n" + r"$\beta$=%.2f, $R^2$=%.2f" % (
        capm.loc[f, "beta Mkt-RF"], capm.loc[f, "R2"]), fontsize=8)
    ax.axhline(0, lw=.5, color="k"); ax.axvline(0, lw=.5, color="k")
fig.supxlabel("Market excess return (%/month)")
fig.supylabel("Hedge fund excess return (%/month)")
fig.suptitle("CAPM: hedge fund excess returns vs. the market", y=1.0)
fig.tight_layout(); fig.savefig(c.fig_path("p1_capm_scatter")); plt.close(fig)

# ------------------------------------------------- 2. Carhart four-factor
F4 = ["Mkt-RF", "SMB", "HML", "Mom"]
ff4 = pd.DataFrame(
    {f: coef_block(c.ols(EXC[f], fac[F4], nw_lags=6), f, extra=("SMB", "HML", "Mom"))
     for f in FUNDS}
).T
c.save_table(ff4, "p1_2_fourfactor")
print("\n=== 2. Four-factor model ===\n", ff4.round(3).to_string())

comp = pd.DataFrame({
    "CAPM R2": capm["R2"], "4F R2": ff4["R2"],
    "CAPM adj. R2": capm["Adj. R2"], "4F adj. R2": ff4["Adj. R2"],
    "Delta adj. R2": ff4["Adj. R2"] - capm["Adj. R2"],
    "CAPM alpha (ann, %)": capm["alpha (ann, %)"],
    "4F alpha (ann, %)": ff4["alpha (ann, %)"],
})
c.save_table(comp, "p1_2_r2_comparison")
print("\n--- CAPM vs 4F fit ---\n", comp.round(3).to_string())

# fitted vs actual scatter under the four-factor model
fig, axes = plt.subplots(2, 4, figsize=(13, 6))
for ax, f in zip(axes.ravel(), FUNDS):
    res = c.ols(EXC[f], fac[F4])
    ax.scatter(res.fittedvalues * 100, res.model.endog * 100, s=7, alpha=.5,
               color="#2e8b57")
    lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, color="#c0392b", lw=1.2, ls="--")
    ax.set_title(f"{f}\n$R^2$=%.2f" % res.rsquared, fontsize=8)
fig.supxlabel("Fitted excess return, 4-factor model (%/month)")
fig.supylabel("Actual excess return (%/month)")
fig.suptitle("Four-factor model: fitted vs. actual", y=1.0)
fig.tight_layout(); fig.savefig(c.fig_path("p1_ff4_scatter")); plt.close(fig)

# ------------------------------------------------- 3. time-varying beta
# [Q9] Up and down markets are identified by the TOTAL market return
# (Mkt-RF + RF), per the official clarification, not by the excess return.
# The regressor stays Mkt-RF: the split defines the state, the beta is still
# measured against the excess market return.  Five months move from down to up
# (Dec 2005, Feb and Jun 2006, Jan 2020, Nov 2025), where the market was above
# the risk-free rate in level but below it in excess terms.
up, down = fac["Mkt"] > 0, fac["Mkt"] < 0
rows = {}
for f in FUNDS:
    ru = c.ols(EXC[f][up], fac.loc[up, ["Mkt-RF"]], nw_lags=6)
    rd = c.ols(EXC[f][down], fac.loc[down, ["Mkt-RF"]], nw_lags=6)
    # pooled regression with a down-market interaction -> t-stat on the difference
    X = pd.DataFrame({"Mkt-RF": fac["Mkt-RF"],
                      "Mkt-RF x Down": fac["Mkt-RF"] * down.astype(float),
                      "Down": down.astype(float)})
    rp = c.ols(EXC[f], X, nw_lags=6)
    rows[f] = pd.Series({
        "beta UP": ru.params["Mkt-RF"], "t(UP)": ru.tvalues["Mkt-RF"],
        "alpha UP (mth,%)": ru.params["const"] * 100,
        "beta DOWN": rd.params["Mkt-RF"], "t(DOWN)": rd.tvalues["Mkt-RF"],
        "alpha DOWN (mth,%)": rd.params["const"] * 100,
        "beta DOWN - UP": rd.params["Mkt-RF"] - ru.params["Mkt-RF"],
        "t(difference)": rp.tvalues["Mkt-RF x Down"],
        "N up": int(up.sum()), "N down": int(down.sum()),
    })
tvb = pd.DataFrame(rows).T
c.save_table(tvb, "p1_3_timevarying_beta")
print("\n=== 3. Time-varying beta ===\n", tvb.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(FUNDS)); w = .38
ax.bar(x - w/2, tvb["beta UP"], w, label="Up markets (total market return > 0)", color="#2e8b57")
ax.bar(x + w/2, tvb["beta DOWN"], w, label="Down markets (total market return < 0)", color="#c0392b")
ax.set_xticks(x); ax.set_xticklabels(FUNDS, rotation=30, ha="right")
ax.set_ylabel(r"CAPM $\beta$"); ax.legend()
ax.set_title("Market beta conditional on the sign of the market return")
fig.savefig(c.fig_path("p1_updown_beta")); plt.close(fig)

# ------------------------------------------------------ 4. AR(1)
rows = {}
for f in FUNDS:
    y = hf[f].dropna()
    r1 = c.ols(y.iloc[1:], pd.DataFrame({"lag1": y.shift(1).iloc[1:]}), nw_lags=6)
    rho = r1.params["lag1"]
    lb = sm.stats.acorr_ljungbox(y, lags=[1, 3, 6, 12], return_df=True)
    rows[f] = pd.Series({
        "rho(AR1)": r1.params["lag1"], "t(rho)": r1.tvalues["lag1"],
        "p(rho)": r1.pvalues["lag1"], "R2": r1.rsquared,
        "AC(2)": y.autocorr(2), "AC(3)": y.autocorr(3),
        "Ljung-Box p (12 lags)": lb.loc[12, "lb_pvalue"],
        # Long-run volatility inflation factor IMPLIED BY THE FITTED AR(1),
        # sqrt((1+rho)/(1-rho)): the ratio of the true long-horizon annualised
        # volatility to the sqrt(12) scaling of the monthly standard deviation
        # when returns follow an AR(1).  It is reported exactly rather than
        # through the first-order approximation sqrt(1+2*rho).
        #
        # It is NOT a Getmansky-Lo-Makarov unsmoothing estimate.  Unsmoothing
        # recovers the latent return from an assumed MA(q) smoothing filter and
        # needs the filter weights; this factor only rescales the volatility of
        # the REPORTED series under an AR(1) assumption.  The two coincide only
        # under extra assumptions neither of which is testable here.
        "AR(1) LR vol factor": (np.sqrt((1 + rho) / (1 - rho))
                                if -1 < rho < 1 else np.nan),
    })
ar1 = pd.DataFrame(rows).T
c.save_table(ar1, "p1_4_ar1")
print("\n=== 4. AR(1) ===\n", ar1.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 4))
bars = ax.bar(FUNDS, ar1["rho(AR1)"], color=np.where(ar1["p(rho)"] < .05, "#c0392b", "#9aa5b1"))
ax.axhline(0, lw=.8, color="k")
ax.axhline(1.96 / np.sqrt(len(hf)), ls="--", lw=.8, color="k")
ax.set_xticks(range(len(FUNDS))); ax.set_xticklabels(FUNDS, rotation=30, ha="right")
ax.set_ylabel(r"AR(1) coefficient $\rho$")
ax.set_title(r"First-order autocorrelation (red = significant at 5%); dashed = $1.96/\sqrt{T}$")
fig.savefig(c.fig_path("p1_ar1")); plt.close(fig)

# summary descriptives for the report
RF_ANN = fac["RF"].mean() * 12
desc = pd.DataFrame({f: c.perf_stats(hf[f], rf_annual=RF_ANN) for f in FUNDS}).T
# stored in DECIMAL like every other column in every table: make_tables.py owns
# the conversion to percent.  Storing this one in percent and then letting the
# shared converter scale it again is exactly how it came out as 480% once.
desc["Ann. excess return"] = EXC.mean() * 12
c.save_table(desc, "p1_0_descriptives")
print("\n=== Descriptives ===\n", desc.round(4).to_string())

# saved so the report's comparison footnote is generated, not typed by hand
mkt = c.perf_stats(fac["Mkt"], rf_annual=RF_ANN)
mkt["Avg. RF (ann.)"] = RF_ANN
c.save_table(mkt.to_frame("US market").T, "p1_0_market")
print("\nMarket over the same sample:\n", mkt.round(4).to_string())
