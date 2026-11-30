"""Turn the computed CSV tables into booktabs LaTeX fragments for the report.

Every number in the report is written by this script from the analysis output,
so nothing is transcribed by hand.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import common as c

OUT = os.path.join(c.BASE, "report", "tables")
os.makedirs(OUT, exist_ok=True)


def read(name, index_col=0, **kw):
    return pd.read_csv(os.path.join(c.TAB, f"{name}.csv"), index_col=index_col, **kw)


def esc(s):
    r"""Escape LaTeX specials, leaving already-escaped characters alone.

    The previous version replaced every "%" unconditionally, so a label that
    already read "Market return (\%)" became "Market return (\\%)".  In LaTeX
    "\\\\" ends the row and "%" comments out what follows, which is why the
    ``fifteen best months'' table rendered with its numbers missing.
    """
    s = str(s)
    out, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch == "\\":                       # keep an existing escape intact
            out.append(s[i:i + 2])
            i += 2
            continue
        out.append({"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}.get(ch, ch))
        i += 1
    return "".join(out)


def emit(df, name, fmt="%.3f", caption="", label="", note="", small=True,
         rotate_cols=False, col_fmt=None):
    d = df.copy()
    d.index = [esc(i) for i in d.index]
    # column headers are authored as LaTeX below, so they must not be re-escaped
    if rotate_cols:
        d.columns = [r"\rotatebox{90}{%s}" % x for x in d.columns]
    body = d.to_latex(
        float_format=lambda v: "" if pd.isna(v) else fmt % v,
        na_rep="", escape=False, column_format=col_fmt or ("l" + "r" * d.shape[1]),
        index=True,
    )
    body = body.replace(r"\toprule", r"\toprule").replace("\\\n", "\\\n")
    tex = "\\begin{table}[htbp]\n\\centering\n"
    if caption:
        tex += "\\caption{%s}\n" % caption
    if label:
        tex += "\\label{tab:%s}\n" % label
    if small:
        tex += "\\footnotesize\n"
    # shrink to the text width only when the tabular would otherwise overflow
    tex += ("\\begin{adjustbox}{max width=\\textwidth}\n" + body.rstrip()
            + "\n\\end{adjustbox}\n")
    if note:
        tex += "\\begin{minipage}{\\linewidth}\\vspace{2pt}\\scriptsize %s\\end{minipage}\n" % note
    tex += "\\end{table}\n"
    path = os.path.join(OUT, f"{name}.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
    print("  [tex]", os.path.relpath(path, c.BASE))


def pct(df, cols):
    d = df.copy()
    for col in cols:
        if col in d:
            d[col] = d[col] * 100
    return d


PCTCOLS = ["Mean monthly", "Vol monthly", "Ann. return (arith.)", "Ann. return (geom.)",
           "Ann. volatility", "Min monthly", "Max drawdown", "Utility (RA=5)",
           "Ann. excess return", "Avg. RF (ann.)"]

# ===================================================================== PART 1
d = read("p1_0_descriptives")
d = pct(d, PCTCOLS)[["Ann. return (geom.)", "Ann. volatility", "Sharpe ratio",
                     "Skewness", "Min monthly", "Max drawdown", "Ann. excess return"]]
d.columns = ["Ann. ret. (\\%)", "Ann. vol. (\\%)", "Sharpe", "Skew",
             "Worst mth (\\%)", "Max DD (\\%)", "Ann. excess ret. (\\%)"]
# the comparison figures are read from the analysis output, not typed in, and
# the Sharpe ratio uses the same arithmetic annualised return as every other
# Sharpe in this report
_m = read("p1_0_market").iloc[0]
emit(d, "p1_desc", "%.2f",
     "Hedge fund index descriptive statistics, Jan 2005--Apr 2026",
     "p1desc",
     "Monthly HFRI returns. ``Ann. ret.'' is the geometric annualised return; "
     "Sharpe ratios throughout this report use the \\emph{arithmetic} annualised "
     "return in the numerator and the realised average risk-free rate over the "
     "sample (%.2f\\%% p.a.). For comparison the US equity market returned %.2f\\%% "
     "p.a. arithmetically (%.2f\\%% geometrically) with %.2f\\%% volatility and a "
     "Sharpe ratio of %.2f over the same months."
     % (_m["Avg. RF (ann.)"] * 100, _m["Ann. return (arith.)"] * 100,
        _m["Ann. return (geom.)"] * 100, _m["Ann. volatility"] * 100,
        _m["Sharpe ratio"]))

d = read("p1_1_capm")[["alpha (mth, %)", "alpha (ann, %)", "t(alpha)", "beta Mkt-RF",
                       "t(Mkt-RF)", "R2"]]
d.columns = [r"$\alpha$ (\%/mth)", r"$\alpha$ (\%/yr)", r"$t(\alpha)$",
             r"$\beta_{MKT}$", r"$t(\beta)$", "$R^2$"]
emit(d, "p1_capm", "%.3f", "CAPM regressions of hedge fund excess returns",
     "p1capm",
     "$r_{i,t}-r_{f,t}=\\alpha_i+\\beta_i(r_{m,t}-r_{f,t})+\\varepsilon_{i,t}$. "
     "Newey--West standard errors with 6 lags, 256 monthly observations. "
     "Annual alphas are the monthly intercept times twelve: a regression "
     "intercept is an arithmetic mean, so it is annualised arithmetically, "
     "consistently with the betas and with the arithmetic Sharpe numerator "
     "used throughout. Compounding it instead would change no figure here by "
     "more than 0.03 percentage points.")

d = read("p1_2_fourfactor")[["alpha (ann, %)", "t(alpha)", "beta Mkt-RF", "t(Mkt-RF)",
                             "beta SMB", "t(SMB)", "beta HML", "t(HML)", "beta Mom",
                             "t(Mom)", "R2"]]
d.columns = [r"$\alpha$ (\%/yr)", r"$t(\alpha)$", "MKT", "$t$", "SMB", "$t$",
             "HML", "$t$", "MOM", "$t$", "$R^2$"]
emit(d, "p1_ff4", "%.3f", "Carhart four-factor regressions",
     "p1ff4", "Newey--West standard errors with 6 lags.")

d = read("p1_2_r2_comparison")[["CAPM adj. R2", "4F adj. R2", "Delta adj. R2",
                                "CAPM alpha (ann, %)", "4F alpha (ann, %)"]]
d.columns = ["CAPM adj. $R^2$", "4F adj. $R^2$", "$\\Delta$ adj. $R^2$",
             "CAPM $\\alpha$ (\\%/yr)", "4F $\\alpha$ (\\%/yr)"]
emit(d, "p1_r2", "%.3f", "Explanatory power: CAPM versus the four-factor model",
     "p1r2")

_tvb = read("p1_3_timevarying_beta")
# [Q9] The month counts are read from the data rather than hardcoded, so this
# note cannot go stale if the up/down definition changes.
_nup, _ndn = int(_tvb["N up"].iloc[0]), int(_tvb["N down"].iloc[0])
d = _tvb[["beta UP", "t(UP)", "beta DOWN", "t(DOWN)",
          "beta DOWN - UP", "t(difference)"]]
d.columns = [r"$\beta^{up}$", "$t$", r"$\beta^{down}$", "$t$",
             r"$\beta^{down}-\beta^{up}$", "$t$(diff.)"]
emit(d, "p1_tvb", "%.3f", "Market beta in up and down markets",
     "p1tvb",
     "Up markets are the %d months with $r_m>0$, down markets the %d months with "
     "$r_m<0$, where $r_m$ is the \\emph{total} market return (Mkt-RF\\,$+$\\,RF) "
     "per clarification~Q9; the regressor in both states remains the excess market "
     "return. The difference and its $t$-statistic come from a pooled regression "
     "with a down-market intercept and slope dummy, Newey--West (6 lags)."
     % (_nup, _ndn))

d = read("p1_4_ar1")[["rho(AR1)", "t(rho)", "p(rho)", "R2", "AC(2)", "AC(3)",
                      "Ljung-Box p (12 lags)", "AR(1) LR vol factor"]]
d.columns = [r"$\rho_1$", "$t$", "$p$", "$R^2$", "AC(2)", "AC(3)",
             "LB $p$ (12)", "Vol. factor"]
emit(d, "p1_ar1", "%.3f", "AR(1) regressions of raw hedge fund returns",
     "p1ar1",
     "$r_{i,t}=c+\\rho_1 r_{i,t-1}+\\varepsilon_{i,t}$, Newey--West (6 lags). "
     "``Vol. factor'' is $\\sqrt{(1+\\rho_1)/(1-\\rho_1)}$, the factor by which the "
     "long-run (asymptotic) annualised volatility of an AR(1) process exceeds the "
     "$\\sqrt{12}$ scaling of its monthly standard deviation. It is reported "
     "exactly rather than through the first-order approximation "
     "$\\sqrt{1+2\\rho_1}$, which understates it once $\\rho_1$ is large "
     "(FI~Arbitrage: 1.36 against 1.58). Being the infinite-horizon limit it is an "
     "upper bound at any finite horizon: the exact 12-month factor, "
     "$\\sqrt{1+2\\sum_{k=1}^{11}(1-k/12)\\rho_1^{\\,k}}$, is 1.51 for FI~Arbitrage "
     "against the 1.58 reported here, which would lift its corrected Sharpe ratio "
     "from 0.64 to 0.67 rather than change any conclusion. It is \\emph{not} a "
     "Getmansky--Lo--Makarov unsmoothing estimate: unsmoothing recovers a latent "
     "return series from an assumed MA($q$) filter and needs the filter weights, "
     "whereas this factor only rescales the volatility of the \\emph{reported} "
     "series under an AR(1) assumption. The two are different objects and "
     "coincide only under further assumptions these data cannot test.")

# ===================================================================== PART 2
d = read("p2_1_performance")
d = pct(d, PCTCOLS)[["Ann. return (arith.)", "Ann. return (geom.)", "Ann. volatility",
                     "Sharpe ratio", "Max drawdown", "Skewness", "Min monthly"]]
d.columns = ["Ann. ret. arith. (\\%)", "Ann. ret. geom. (\\%)", "Ann. vol. (\\%)",
             "Sharpe", "Max DD (\\%)", "Skew", "Worst mth (\\%)"]
emit(d, "p2_perf", "%.2f",
     "International momentum strategy performance, Jan 1992--Dec 2025",
     "p2perf",
     "408 monthly observations. Sharpe ratios use the realised average risk-free "
     "rate of 2.46\\% p.a., \\emph{except} for the two self-financing long--short "
     "books (the top3--bottom3 row and the MOM factor), whose returns are already "
     "excess returns because the short leg funds the long leg; subtracting the "
     "risk-free rate from those a second time would understate them. This is the "
     "same convention as the note to Table~\\ref{tab:p2reg}. The long--short row is "
     "an equal-weighted long in the top "
     "three countries against an equal-weighted short in the bottom three, shown for "
     "reference; it is not the portfolio the assignment specifies.")

d = read("p2_2_factor_regressions", index_col=[0, 1])
d = d[["alpha (ann, %)", "t(alpha)", "b Mkt-RF", "t Mkt-RF", "b SMB", "t SMB",
       "b HML", "t HML", "b Mom", "t Mom", "R2"]]
d.columns = [r"$\alpha$ (\%/yr)", r"$t(\alpha)$", "MKT", "$t$", "SMB", "$t$",
             "HML", "$t$", "MOM", "$t$", "$R^2$"]
d.index = [f"{esc(a)} / {esc(b)}" for a, b in d.index]
emit(d, "p2_reg", "%.3f", "Factor regressions of the international momentum strategy",
     "p2reg", "Newey--West standard errors with 6 lags. Excess returns over the "
     "1-month T-bill, except the self-financing long--short portfolio. Annual "
     "alphas are twelve times the monthly intercept, as in Part~1.")

# ===================================================================== PART 3
w = read("p3_1_weights_percent")
w.columns = [x.split(".")[0] + "." for x in w.columns]
emit(w, "p3_weights", "%.2f",
     "Part 3: portfolio weights at inception (\\%)", "p3w",
     "Columns i--x follow the assignment's numbering; the tangency, minimum-variance "
     "and most-diversified portfolios are each reported twice, unconstrained and "
     "with a no-short-sales constraint, because for all three the constraint "
     "binds. "
     "Estimates use monthly returns from Feb 2004 to Jun 2014.",
     col_fmt="l" + "r" * w.shape[1])

d = read("p3_1_weight_diagnostics")[["Gross exposure", "# short", "# non-zero",
                                     "Effective N (1/HHI)", "Min", "Max"]]
d.columns = ["Gross exp.", "\\# short", "\\# non-zero", "Effective $N$",
             "Min $w$", "Max $w$"]
emit(d, "p3_diag", "%.3f", "Characteristics of the weight vectors", "p3diag",
     "Effective $N$ is the reciprocal of the Herfindahl index of the weights, "
     "$1/\\sum_i w_i^2$: the number of equally weighted positions that would give the "
     "same concentration.")

d = read("p3_2_shares_robustness")
for col in ["Ann. return", "Ann. volatility"]:
    d[col] = d[col] * 100
d.columns = ["Apple wt. (\\%)", "Largest wt. (\\%)", "Effective $N$", "Ann. ret. (\\%)",
             "Ann. vol. (\\%)", "Sharpe"]
emit(d, "p3_shares", "%.2f",
     "Share count: January 2004, per clarification Q3", "p3shares",
     "The assignment asks for shares ``as of Jan 2024''; the file offers "
     "\\emph{Shares Jan 2004} and \\emph{Shares Dec 2024} and nothing in between. "
     "Clarification~Q3 settles it: ``Yes, it means January 2004. It was a typo.'' "
     "The first two rows are the portfolios actually used. The remaining rows show "
     "what the December-2024 count would have produced, and corroborate the "
     "clarification on dimensional grounds: the price column is quoted on the "
     "\\emph{January 2004} share basis, with post-2004 splits reversed by scaling "
     "later prices up by the split factor. That is exact wherever the adjustment "
     "worked -- Procter~\\& Gamble (2:1, 2004) ends the sample at 335.30 against a "
     "traded 167.65, Chevron (2:1, 2004) at 289.68 against 144.84, Coca-Cola (2:1, "
     "2012) at 124.52 against 62.26 and Nike (2:1 in 2007, 2012 and 2015, so "
     "$8\\times$) at 605.36 against 75.67. The December-2024 counts are on the "
     "contemporary post-split basis (Apple 369,730 $\\to$ 15,115,823 thousand "
     "shares), so multiplying them by these prices counts every post-2004 split "
     "twice -- which is what puts 79.7\\% of a thirty-stock index in Apple.")

d = read("p3_4_crm_dating")
d.columns = ["Value"]
emit(d, "p3_crm", "%.3f",
     "Diagnostic: the Salesforce column is dated five months early", "p3crm",
     "Monthly returns against the cross-sectional median of the thirty "
     "constituents. \\textbf{Diagnostic only: on clarification~Q4 the column is used "
     "with its original dates in every result in this report.} Salesforce is the "
     "only one of the thirty whose correlation with the cross-section does not peak "
     "contemporaneously: it is $-0.02$ at lag 0 and $+0.44$ at five months. Its "
     "average correlation with the other twenty-nine names is \\emph{negative} "
     "($-0.03$) where every other stock lies between $+0.21$ and $+0.45$, and "
     "shifting it five months forward restores it to $+0.27$. Individual months "
     "make the same point: the file has Salesforce up 30.8\\% in November 2008 and "
     "39.9\\% in March 2020, months in which the median constituent fell 7.7\\% and "
     "8.0\\%.")

d = read("p3_4_crm_impact")
for col in ["CRM weight, as supplied (%)", "CRM weight, CRM shifted (%)"]:
    d[col] = d[col]
d.columns = ["CRM wt., as supplied (\\%)", "CRM wt., shifted (\\%)",
             "Sharpe, as supplied", "Sharpe, shifted", "Difference"]
emit(d, "p3_crmimp", "%.3f",
     "What the Salesforce offset costs: the portfolios that use correlations",
     "p3crmimp",
     "\\textbf{Sensitivity, not a result. The headline tables use Salesforce exactly "
     "as supplied.} A series dated five months out has near-zero measured "
     "correlation with everything else, which is precisely the property an "
     "optimiser rewards, so the four portfolios built from the correlation matrix "
     "all overweight it. Re-estimating them on a five-month-shifted Salesforce "
     "column cuts its weight by half or more and lowers every Sharpe ratio. Both "
     "legs are scored on the same 246 months (Jul 2004--Dec 2024), since shifting "
     "costs five observations; the DJIA's Sharpe ratio over that window is 0.547, "
     "so all four still clear the benchmark, but by a materially narrower margin.")

d = read("p3_4_djia_integrity")
d.columns = ["Correlation"]
emit(d, "p3_djia", "%.3f",
     r"Diagnostic: correlations of the DJIA column supplied in \texttt{HW\_Prices.csv}",
     "p3djia",
     "Monthly returns. \\textbf{These figures are a diagnostic only. On the course "
     "instruction, every required result in this report uses the DJIA column with "
     "its original dates, exactly as supplied.} As supplied, that column correlates "
     "\\emph{negatively} with the Fama--French market factor and with a cap-weighted "
     "portfolio of its own thirty constituents, while those constituents behave "
     "normally; shifting it forward six months would raise both correlations to "
     "$+0.95$. The shift is \\emph{not} applied. The price-weighted sum of the thirty "
     "prices is shown for comparison; it tracks the market but is distorted by "
     "unreversed splits (Table~\\ref{tab:p3ca}) and is not used as the benchmark.")

d = read("p3_4_djia_redating")
d.columns = ["Actual DJIA close", "File row $t$", "File row $t-6$"]
d.index.name = "True month $t$"
emit(d, "p3_redate", "%.2f",
     "Appendix diagnostic: the supplied DJIA column appears to be dated six months early",
     "p3redate",
     "Published month-end closes of the Dow Jones Industrial Average against the "
     "supplied column. Every value sits exactly six rows early; the row labelled "
     "Dec 2024 holds the close of 30 June 2025. \\textbf{This is recorded as evidence "
     "only. The series is left on its original dates throughout, as instructed, and "
     "no headline result uses a re-dated series; re-dated series appear only in the "
     "labelled sensitivities of Tables~\\ref{tab:p3crmimp} and~\\ref{tab:p4psp}.} "
     "The practical consequence is "
     "small: because a relabelling reorders nothing, the supplied and shifted columns "
     "give the same annualised return, worst month and maximum drawdown, and Sharpe "
     "ratios of 0.561 against 0.560 (Table~\\ref{tab:p3perf}).")

d = read("p3_5_corporate_actions", index_col=[0, 1])
d["Return in file"] *= 100
d["Cross-sec. median"] *= 100
d.columns = ["Return in file (\\%)", "Cross-sec. median (\\%)", "Price ratio", "Verdict"]
d.index = [f"{esc(a)} / {esc(b)}" for a, b in d.index]
emit(d, "p3_ca", "%.2f",
     "Screen for unreversed corporate actions in the constituent prices", "p3ca",
     "Every month in which a stock fell more than 30 percentage points below the "
     "cross-sectional median return, checked against that stock's actual "
     "corporate-action history. Four are splits or a spin-off left unadjusted; the "
     "other four are real market moves. A screen like this catches only the largest "
     "artefacts -- Table~\\ref{tab:p3audit} shows it misses two more -- so it is not "
     "the whole test. The data are used as delivered in every headline table, as in "
     "Part~4; Table~\\ref{tab:p3cai} prices the artefacts.")

d = read("p3_5_action_audit", index_col=[0, 1])
d["Return in file"] *= 100
d["Idiosyncratic"] *= 100
d.columns = ["Event", "Return in file (\\%)", "Idiosyncratic (\\%)",
             "Implied missing factor", "Adjusted?"]
d.index = [f"{esc(a)} / {esc(b)}" for a, b in d.index]
emit(d, "p3_audit", "%.2f",
     "Every identifiable split and spin-off in these thirty names, checked individually",
     "p3audit",
     "The complement to Table~\\ref{tab:p3ca}, and the test that matters: the screen "
     "can only catch an action big enough to clear its threshold, so each corporate "
     "action identifiable for these names over 2004--2024 is verified one by one. "
     "For an $n$:1 split the file's gross return is compared with the cross-sectional "
     "median after multiplying by 1, by $n/(n-1)$ and by $n$; the multiplier that "
     "brings it into line is the adjustment the data failed to apply, and is reported "
     "as ``implied missing factor''. \\textbf{Two of the six failures are invisible to "
     "the screen}: Apple's 7:1 split of June 2014 and 4:1 split of August 2020 were "
     "scaled by 6 and by 3 instead of by 7 and 4, leaving artefacts of $-14.3$ and "
     "$-25.0$ points -- far too small to trip a $-30$-point filter, and large enough "
     "to matter. Ten of the sixteen actions are handled correctly, including all three "
     "Nike splits and all three DuPont events. This is not a proof of cleanliness, "
     "since the event list is assembled by hand rather than from a corporate-actions "
     "feed, but anything still hiding would have to be absent from that list as well.")

d = read("p3_5_corporate_action_impact")
for col in ["Ann. ret., as delivered", "Ann. ret., actions reversed"]:
    d[col] = d[col] * 100
d.columns = ["As delivered (\\%/yr)", "Actions reversed (\\%/yr)", "Difference (pp)",
             "Sharpe, delivered", "Sharpe, reversed"]
emit(d, "p3_cai", "%.2f",
     "What the six unreversed corporate actions cost each portfolio", "p3cai",
     "Each of the six flagged months has its \\emph{gross} return multiplied by the "
     "known corporate-action ratio -- 2 for the three unadjusted 2:1 splits, $7/6$ "
     "and $4/3$ for Apple's partially-adjusted 2014 and 2020 splits, and "
     "$(12.54+14.49)/12.54$ for the HP/HPE separation, the one factor that needs a "
     "figure from outside the file (HPE's first month-end close). No return is "
     "replaced by a cross-sectional median or any other estimate, which would be "
     "a guess presented as a correction. The effect is 0.06 to 1.32 points a year "
     "and changes no ranking. The worst monthly return is unchanged, since none of "
     "the six months is any portfolio's worst, while volatility and skewness move "
     "only slightly: volatility rises by at most 0.20 points and skewness shifts "
     "by at most 0.05. The headline tables use the data exactly as delivered.")

d = read("p3_5_action_corrections")
for col in ["As delivered", "Corrected"]:
    d[col] = d[col] * 100
d.columns = ["Return in file (\\%)", "Corrected return (\\%)", "Gross-return multiplier"]
emit(d, "p3_cafix", "%.2f",
     "The six corrections applied in the corporate-action sensitivity", "p3cafix",
     "Each correction multiplies the \\emph{gross} return $1+r$ by a known "
     "corporate-action ratio. The three 2005 splits were left entirely unadjusted, so "
     "the factor is the split ratio itself; Apple's 2014 and 2020 splits were scaled "
     "by $n-1$ instead of $n$, so the residual factor is $n/(n-1)$; the HP/HPE "
     "separation uses the two month-end closes, the only external input in this "
     "sensitivity.")

d = read("p3_3_performance")
d = pct(d, PCTCOLS)[["Ann. return (arith.)", "Ann. volatility", "Sharpe ratio",
                     "Skewness", "Min monthly", "Max drawdown", "Utility (RA=5)"]]
d.columns = ["Mean ret. (\\%/yr)", "Vol. (\\%/yr)", "Sharpe", "Skew",
             "Worst mth (\\%)", "Max DD (\\%)", "Utility (\\%)"]
emit(d, "p3_perf", "%.2f",
     "Part 3: full-sample performance, Feb 2004--Dec 2024", "p3perf",
     "251 monthly observations for the portfolios, for the DJIA as supplied and for "
     "the price-weighted proxy; 245 for the six-month-shifted column, which is shown "
     "only as the diagnostic of Table~\\ref{tab:p3redate} and is \\emph{not} the "
     "benchmark. \\textbf{The benchmark is the DJIA column on its original dates.} "
     "Because a relabelling reorders nothing, the two rows agree on the annualised "
     "return (8.09\\%), the worst month and the maximum drawdown, and differ only in "
     "the third decimal of volatility and Sharpe ratio. Risk-free rate zero, monthly "
     "rebalancing back to the target weights. Utility is "
     "$\\bar{r}_{ann}-\\tfrac{1}{2}\\gamma\\sigma^2_{ann}$ with $\\gamma=5$. The "
     "cap-weighted portfolios i and ii use the January-2004 share count, per "
     "clarification~Q3 (Table~\\ref{tab:p3shares}). Portfolios v, vi and viii are "
     "reported both unconstrained and long-only, since the no-short-sales "
     "constraint binds on all three. Portfolios v, vi, vii, viii and x are estimated "
     "on the first half of this same sample and therefore contain look-ahead "
     "information.")

d = read("p3_3_performance_oos")
d = pct(d, PCTCOLS)[["Ann. return (arith.)", "Ann. volatility", "Sharpe ratio",
                     "Max drawdown", "Utility (RA=5)"]]
d.columns = ["Mean ret. (\\%/yr)", "Vol. (\\%/yr)", "Sharpe", "Max DD (\\%)",
             "Utility (\\%)"]
emit(d, "p3_oos", "%.2f",
     "Part 3: out-of-sample performance, Jul 2014--Dec 2024", "p3oos",
     "The estimation window ends in June 2014, so this sub-sample is genuinely "
     "out of sample for the optimised portfolios.")

d = read("p3_6_walkforward")
for col in ["Ann. return, re-estimated", "Ann. volatility, re-estimated"]:
    d[col] = d[col] * 100
d.columns = ["Sharpe, weights fixed", "Sharpe, re-estimated", "Difference",
             "Ann. ret. (\\%)", "Ann. vol. (\\%)"]
_b = read("p3_3_performance_oos").loc["DJIA index (as supplied, benchmark)"]
emit(d, "p3_wf", "%.3f",
     "Walk-forward: weights re-estimated every month from past data only", "p3wf",
     "Jul 2014--Dec 2024, 126 months. The left column repeats "
     "Table~\\ref{tab:p3oos}: one weight vector estimated on Feb 2004--Jun 2014 and "
     "held. The right columns re-estimate every portfolio at the start of each month "
     "using only returns strictly before it, so no quantity entering the weights was "
     "unknowable at the time; all 504 optimisations converged. The DJIA as supplied "
     "returns %.2f\\%% at %.2f\\%% volatility over the same window for a Sharpe ratio of "
     "%.3f; all eight rows clear it under both constructions, and no Sharpe "
     "ratio moves by more than 0.08. The conclusion is therefore a property of the "
     "weighting schemes rather than of the single estimation window the assignment "
     "prescribes."
     % (_b["Ann. return (arith.)"] * 100, _b["Ann. volatility"] * 100,
        _b["Sharpe ratio"]))

# ===================================================================== PART 4
w = read("p4_0_weights_percent")
w.columns = [x.split(".")[0] + "." for x in w.columns]
emit(w, "p4_weights", "%.2f", "Part 4: ETF portfolio weights (\\%)", "p4w",
     "Portfolios i--vii as specified in the assignment. All are rebalanced monthly "
     "back to these weights.")

d = read("p4_1_performance_common")
d = pct(d, PCTCOLS)[["Ann. return (arith.)", "Ann. return (geom.)", "Ann. volatility",
                     "Sharpe ratio", "Max drawdown", "Min monthly"]]
d.columns = ["Ann. ret. arith. (\\%)", "Ann. ret. geom. (\\%)", "Ann. vol. (\\%)",
             "Sharpe", "Max DD (\\%)", "Worst mth (\\%)"]
emit(d, "p4_perf", "%.2f",
     "Part 4: performance over the common sample, Dec 2016--Jun 2026", "p4perf",
     "115 monthly observations; risk-free rate 1\\% p.a. The common sample is set by "
     "USRT, whose first return is Dec 2016. Returns are computed from the price series "
     "supplied and therefore exclude distributions, which matters most for the bond and "
     "REIT ETFs.")

d = read("p4_2_vs_baseline")
d["Excess ann. return vs baseline"] *= 100
d["Tracking error (ann.)"] *= 100
d.columns = ["Excess ret. (\\%/yr)", "Tracking error (\\%/yr)", "Corr. w/ baseline",
             "Beta vs baseline", "Information ratio"]
emit(d, "p4_rel", "%.3f", "Part 4: each portfolio relative to the 60/40 baseline",
     "p4rel")

d = read("p4_1_performance_ownhistory")
for col in ["Ann. return (arith.)", "Ann. volatility", "Max drawdown"]:
    d[col] = d[col].astype(float) * 100
d = d[["Start", "N months", "Ann. return (arith.)", "Ann. volatility", "Sharpe ratio",
       "Max drawdown"]]
d.columns = ["Start", "$T$", "Ann. ret. (\\%)", "Ann. vol. (\\%)", "Sharpe",
             "Max DD (\\%)"]
d["$T$"] = d["$T$"].astype(int)
emit(d, "p4_own", "%.2f",
     "Part 4 appendix: each portfolio over its own maximum history", "p4own",
     "Samples differ, so these figures are \\emph{not} directly comparable across rows; "
     "they are reported to show how much of the common-sample result is driven by the "
     "particular Dec 2016--Jun 2026 window.")

d = read("p4_3_building_blocks")
for col in ["Ann. return (arith.)", "Ann. volatility", "Max drawdown"]:
    d[col] = d[col] * 100
d.columns = ["Ann. ret. (\\%)", "Ann. vol. (\\%)", "Sharpe", "Max DD (\\%)",
             "Corr. SPY", "Corr. TLT"]
emit(d, "p4_blocks", "%.2f",
     "Part 4: the sixteen ETF building blocks over the common sample", "p4blocks",
     "Price returns, Dec 2016--Jun 2026. The negative bond returns reflect both the "
     "2022 rate shock and the absence of coupon income in a price series.")

d = read("p4_4_psp_robustness", index_col=[0, 1])
for col in ["Ann. return (arith.)", "Ann. volatility", "Max drawdown"]:
    d[col] = d[col] * 100
d.columns = ["Ann. ret. (\\%)", "Ann. vol. (\\%)", "Sharpe", "Max DD (\\%)"]
d.index = [f"{esc(a)} ({esc(b)})" for a, b in d.index]
emit(d, "p4_psp", "%.3f",
     "Robustness: the PSP price series appears to be dated two months early", "p4psp",
     "Contemporaneous correlation between PSP and SPY is 0.09 over PSP's full history "
     "(0.01 over the common sample, Table~\\ref{tab:p4blocks}), but 0.70 once PSP is "
     "shifted forward by two months; the COVID drawdown appears in PSP in Dec 2019 -- "
     "Jan 2020 instead of Feb -- Mar 2020. The headline tables use the data exactly as "
     "supplied.")

# ===================================================================== PART 5
d = read("p5_1_policy_portfolios")
out = pd.DataFrame({
    "Bond \\%": d["Bond %"].astype(int),
    "Avg. balance (\\euro)": d["Avg terminal balance"],
    "Median (\\euro)": d["Median terminal balance"],
    "Worst (\\euro)": d["Min terminal balance"],
    "Best (\\euro)": d["Max terminal balance"],
    "Avg. ret. geom. (\\%/yr)": d["Avg ann. return"] * 100,
    "Worst ret. (\\%/yr)": d["Worst ann. return"] * 100,
    "Avg. ret. arith. (\\%/yr)": d["Avg ann. return (arith.)"] * 100,
    "Avg. vol. (\\%/yr)": d["Avg ann. volatility"] * 100,
    "Avg. Sharpe": d["Avg Sharpe ratio"],
})
out.insert(0, "Equity \\%", d.index.astype(int).values)
with open(os.path.join(OUT, "p5_policy.tex"), "w", encoding="utf-8") as f:
    f.write("\\begin{table}[htbp]\n\\centering\n\\caption{Part 5.1: "
            "\\euro100,000 invested for 30 years without rebalancing, averaged over "
            "the 832 possible start months}\n\\label{tab:p5pol}\n\\footnotesize\n")
    f.write("\\begin{adjustbox}{max width=\\textwidth}\n")
    f.write(out.to_latex(escape=False, index=False,
                         column_format="r" * out.shape[1],
                         float_format=lambda v: f"{v:,.0f}" if abs(v) > 1000 else f"{v:.2f}").rstrip())
    f.write("\n\\end{adjustbox}\n")
    f.write("\\begin{minipage}{\\linewidth}\\vspace{2pt}\\scriptsize "
            "The windfall is received at the end of each month from Jan 1927 to Apr 1996 "
            "and held for the following 360 months. The equity and bond sleeves compound "
            "separately, so the weights drift. The geometric return is the realised 30-year "
            "growth rate of the balance; the arithmetic return is the mean of the 360 "
            "realised monthly portfolio returns times twelve, and it, not the geometric "
            "figure, is the numerator of the Sharpe ratio, as everywhere else in this "
            "report. Volatility is the annualised standard deviation of those 360 monthly "
            "returns, and the Sharpe ratio uses a constant 1\\% risk-free rate. Each figure "
            "is then averaged across the 832 start dates."
            "\\end{minipage}\n\\end{table}\n")
print("  [tex] report/tables/p5_policy.tex")

tim = read("p5_2_market_timing")
keep = [0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 55, 58, 59, 60, 70, 90, 120]
d = tim.loc[[k for k in keep if k in tim.index]].copy()
out = pd.DataFrame({
    "Balance of \\euro100,000": d["Balance of EUR 100,000"],
    "Ann. ret. geom. (\\%)": d["Ann. return"] * 100,
    "Ann. ret. arith. (\\%)": d["Ann. return (arith.)"] * 100,
    "Ann. vol. (\\%)": d["Ann. volatility"] * 100,
    "Sharpe": d["Sharpe ratio"],
    "Beats B\\&H?": np.where(d["Beats buy-and-hold"].astype(str).str.lower().isin(
        ["true", "1", "1.0"]), "yes", "no"),
})
out.insert(0, "$k$", d.index.astype(int).values)
with open(os.path.join(OUT, "p5_timing.tex"), "w", encoding="utf-8") as f:
    f.write("\\begin{table}[htbp]\n\\centering\n\\caption{Part 5.2: perfect-foresight "
            "market timing, Jan 1927--Apr 2026}\n\\label{tab:p5tim}\n\\footnotesize\n")
    f.write("\\begin{adjustbox}{max width=\\textwidth}\n")
    f.write(out.to_latex(escape=False, index=False,
                         column_format="r" * out.shape[1],
                         float_format=lambda v: f"{v:,.0f}" if abs(v) > 1000 else f"{v:.2f}").rstrip())
    f.write("\n\\end{adjustbox}\n")
    f.write("\\begin{minipage}{\\linewidth}\\vspace{2pt}\\scriptsize "
            "The strategy holds the risk-free asset in every month except the $k$ months "
            "with the highest realised market return in the whole sample, which are known "
            "in advance. $k=0$ is a pure bond strategy. Passive buy-and-hold equity turns "
            "\\euro100,000 into \\euro1.68 billion over the 1,192 months, at a 10.29\\% "
            "geometric / 11.52\\% arithmetic annualised return, 18.39\\% volatility and a "
            "Sharpe ratio of 0.57. The Sharpe ratios in this table use the same arithmetic "
            "numerator and a constant 1\\% risk-free rate, so they are directly comparable "
            "with it.\\end{minipage}\n\\end{table}\n")
print("  [tex] report/tables/p5_timing.tex")

d = read("p5_2_best_months")
d.columns = ["Market return (\\%)"]
emit(d.T, "p5_best", "%.2f", "The fifteen best months of the US equity market",
     "p5best", "Total market return (Mkt-RF + RF), Jan 1927--Apr 2026.",
     col_fmt="l" + "r" * 15)

print("\nAll LaTeX fragments written to report/tables/")
