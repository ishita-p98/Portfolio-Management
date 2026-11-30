"""Shared loaders and performance utilities for the Portfolio Management homework.

Convention enforced everywhere downstream: every return series returned by a
loader is in DECIMAL units (0.01 == 1%), and every index is a monthly
PeriodIndex (freq='M').  The raw files mix percent and decimal, which is the
trap flagged in the assignment.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "Data")
TAB = os.path.join(BASE, "output", "tables")
FIG = os.path.join(BASE, "output", "figures")
for _d in (TAB, FIG):
    os.makedirs(_d, exist_ok=True)

MONTHS_PER_YEAR = 12

# Every price-to-return conversion passes fill_method=None.  Pandas < 3.0
# forward-fills missing prices inside pct_change by default, which turns a
# data gap into a spurious 0% return and then a spurious jump in the next
# month, quietly depressing volatility.  Neither delivered price file has an
# interior gap, so this changes no number here, but it makes the assumption
# explicit and keeps the result stable when the pandas default changes.


# --------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------
def _yyyymm_to_period(idx) -> pd.PeriodIndex:
    return pd.PeriodIndex(
        pd.to_datetime(pd.Index(idx).astype(int).astype(str), format="%Y%m"), freq="M"
    )


def load_factors() -> pd.DataFrame:
    """Fama-French/Carhart factors + risk-free rate, decimal, PeriodIndex.

    Columns: Mkt-RF, SMB, HML, Mom, RF, Mkt (= Mkt-RF + RF, the total market
    return used whenever a *level* of equity wealth is needed).
    """
    df = pd.read_csv(os.path.join(DATA, "HW_Factors.csv"), index_col=0)
    df.index = _yyyymm_to_period(df.index)
    df.index.name = "Date"
    df = df.astype(float) / 100.0
    df["Mkt"] = df["Mkt-RF"] + df["RF"]
    return df


def load_hedge_funds() -> tuple[pd.DataFrame, pd.Series]:
    """Eight HFRI indices.  Returns (returns_decimal, long_name_lookup)."""
    raw = pd.read_csv(os.path.join(DATA, "HW_Hedge Fund.csv"), header=None)
    short = raw.iloc[0, 1:].tolist()
    longn = raw.iloc[1, 1:].tolist()
    body = raw.iloc[2:].copy()
    idx = pd.PeriodIndex(pd.to_datetime(body.iloc[:, 0], format="%b-%y"), freq="M")
    vals = (
        body.iloc[:, 1:]
        .apply(lambda c: c.astype(str).str.replace("%", "", regex=False))
        .apply(pd.to_numeric, errors="coerce")
        / 100.0
    )
    vals.index = idx
    vals.index.name = "Date"
    vals.columns = short
    return vals, pd.Series(longn, index=short, name="Index")


def load_world() -> pd.DataFrame:
    """Monthly USD equity returns of 20 developed countries, decimal."""
    df = pd.read_csv(os.path.join(DATA, "HW_World.csv"), index_col=0)
    df.index = _yyyymm_to_period(df.index)
    df.index.name = "Date"
    return df.astype(float) / 100.0


DJIA_LAG = 6  # months by which the supplied DJIA column appears to be dated early


def load_prices() -> dict:
    """DJIA constituent prices + metadata.

    The DJIA column is used with the dates EXACTLY AS SUPPLIED, on the
    course instruction to leave the series' original dating untouched.  The
    benchmark everywhere in Part 3 is `djia_ret`, which is the unmodified
    column.  A re-dated copy (`djia_ret_redated`, shifted by +DJIA_LAG months)
    is returned only so that the appendix can document the apparent offset;
    nothing in the required analysis uses it.

    Returns dict with keys:
      prices           (DataFrame, 30 tickers, monthly close)
      djia             (Series, index level, EXACTLY AS SUPPLIED)
      djia_ret         (Series, returns of the column as supplied) <- benchmark
      djia_redated     (Series, level shifted +DJIA_LAG months, appendix only)
      djia_ret_redated (Series, appendix only)
      rets             (DataFrame, simple monthly returns, decimal)
      meta             (DataFrame indexed by ticker: name, group, shares_2004,
                        shares_2024)
    """
    raw = pd.read_csv(os.path.join(DATA, "HW_Prices.csv"), header=None)
    names = raw.iloc[0, 1:31].tolist()
    groups = raw.iloc[1, 1:31].tolist()
    sh04 = pd.to_numeric(raw.iloc[2, 1:31]).tolist()
    sh24 = pd.to_numeric(raw.iloc[3, 1:31]).tolist()
    tickers = raw.iloc[4, 1:31].tolist()

    body = raw.iloc[5:].copy()
    idx = _yyyymm_to_period(body.iloc[:, 0])
    data = body.iloc[:, 1:32].apply(pd.to_numeric, errors="coerce")
    data.index = idx
    data.index.name = "Date"
    data.columns = tickers + ["DJIA"]

    meta = pd.DataFrame(
        {"name": names, "group": groups, "shares_2004": sh04, "shares_2024": sh24},
        index=pd.Index(tickers, name="Ticker"),
    )
    prices = data[tickers]
    djia = data["DJIA"]                      # used exactly as supplied
    djia_redated = djia.copy()
    djia_redated.index = djia.index + DJIA_LAG   # appendix diagnostic only
    return {
        "prices": prices,
        "djia": djia,
        "djia_ret": djia.pct_change(fill_method=None).dropna(),
        "djia_redated": djia_redated,
        "djia_ret_redated": djia_redated.pct_change(fill_method=None).dropna(),
        "rets": prices.pct_change(fill_method=None).dropna(how="all"),
        "meta": meta,
    }


# --------------------------------------------------------------------------
# Corporate actions the price file failed to reverse
# --------------------------------------------------------------------------
# The price column is quoted on the JANUARY 2004 share basis: every split after
# Jan 2004 is meant to be reversed by scaling the later prices UP by the split
# ratio.  Verified exactly on the names where it worked -- Procter & Gamble
# (2:1 2004) ends at 335.30 against a traded 167.65, Chevron (2:1 2004) at
# 289.68 against 144.84, Coca-Cola (2:1 2012) at 124.52 against 62.26, and Nike
# (2:1 in 2007, 2012 and 2015, so 8x) at 605.36 against 75.67.
#
# Six months are wrong.  For an n:1 split the vendor scaled by (n-1) instead of
# n, so the file return has to be multiplied by n/(n-1) to undo it; for a 2:1
# split (n-1)=1, i.e. no adjustment at all was applied and the raw ~-50% drop
# survives.  Each factor below is confirmed against the cross-section in
# part3_replication.py.
#
#   (month, ticker): (gross-return multiplier, description)
ACTION_FIXES = {
    ("2005-02", "AAPL"): (2.0, "2:1 split 28 Feb 2005, not reversed"),
    ("2005-05", "UNH"): (2.0, "2:1 split 27 May 2005, not reversed"),
    ("2005-07", "CAT"): (2.0, "2:1 split 13 Jul 2005, not reversed"),
    ("2014-06", "AAPL"): (7.0 / 6.0, "7:1 split 9 Jun 2014, scaled by 6 not 7"),
    ("2020-08", "AAPL"): (4.0 / 3.0, "4:1 split 31 Aug 2020, scaled by 3 not 4"),
    # HP Inc / Hewlett Packard Enterprise separation, 1 Nov 2015, 1 HPE per HPQ.
    # Month-end closes were HPQ 12.54 and HPE 14.49 against HPQ 26.96 on 30 Oct,
    # so the cum-distribution gross return is (12.54+14.49)/12.54 = 2.1555 times
    # the file's price-only ratio.  This is the one factor that needs a number
    # from outside the file (the HPE close) and it is flagged as such.
    ("2015-11", "HPQ"): ((12.54 + 14.49) / 12.54, "HPE spin-off 1 Nov 2015"),
}


def apply_action_fixes(rets: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `rets` with the six documented actions reversed.

    Each fix multiplies the gross return 1+r by a known corporate-action ratio;
    no return is replaced by a median or any other estimate.  Used only for the
    clearly labelled sensitivity analysis -- the headline results use the file
    exactly as delivered.
    """
    out = rets.copy()
    for (t, s), (mult, _) in ACTION_FIXES.items():
        tp = pd.Period(t, "M")
        if tp in out.index and s in out.columns:
            out.loc[tp, s] = (1.0 + out.loc[tp, s]) * mult - 1.0
    return out


ETF_TICKERS = {
    "SPDR S&P 500 ETF Trust (SPY)": "SPY",
    "iShares Russell 2000 ETF (IWM) $": "IWM",
    "SPDR EURO STOXX 50 ETF (FEZ) $": "FEZ",
    "iShares MSCI Emerging Markets ETF (EEM) $": "EEM",
    "iShares 20+ Year Treasury Bond ETF (TLT) $": "TLT",
    "iShares Core U.S. Aggregate Bond ETF (AGG) $": "AGG",
    "SPDR Bloomberg Barclays High Yield Bond ETF (JNK) $": "JNK",
    "iShares iBoxx $ Investment Grade Corporate Bond ETF (LQD) $": "LQD",
    "iShares Edge MSCI USA Momentum Factor ETF (MTUM) $": "MTUM",
    "iShares Edge MSCI USA Size Factor ETF (SIZE) $": "SIZE",
    "iShares Edge MSCI USA Value Factor ETF (VLUE) $": "VLUE",
    "iShares Edge MSCI Min Vol USA ETF (USMV) $": "USMV",
    "iShares Core U.S. REIT ETF (USRT) $": "USRT",
    "IQ Hedge Multi-Strategy Tracker ETF (QAI) $": "QAI",
    "iShares Global Infrastructure ETF (IGF) $": "IGF",
    "Invesco Global Listed Private Equity ETF (PSP) $": "PSP",
}


def load_etfs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(prices, returns) for the 16 ETFs, columns renamed to tickers."""
    df = pd.read_csv(os.path.join(DATA, "HW_ETFs.csv"), index_col=0)
    df.index = _yyyymm_to_period(df.index)
    df.index.name = "Date"
    df = df.rename(columns=ETF_TICKERS).astype(float)
    return df, df.pct_change(fill_method=None)


# --------------------------------------------------------------------------
# performance statistics
# --------------------------------------------------------------------------
def max_drawdown(r: pd.Series) -> float:
    """Worst peak-to-trough decline of the cumulative wealth index (negative).

    The wealth path starts at 1.0 BEFORE the first return, so a loss in
    the very first month counts as a drawdown from initial capital.  Without
    the leading 1.0 the running peak starts at (1+r_0) and a first-month loss
    is invisible: for returns [-0.20, +0.125] the old version returned 0.0
    where the true figure is -20%.
    """
    r = pd.Series(r).dropna()
    if len(r) == 0:
        return float("nan")
    w = np.concatenate(([1.0], (1.0 + r.to_numpy(dtype=float)).cumprod()))
    return float((w / np.maximum.accumulate(w) - 1.0).min())


def perf_stats(r: pd.Series, rf_annual: float = 0.0, ra: float = 5.0) -> pd.Series:
    """Standard monthly-return performance block, annualised where sensible.

    rf_annual is a *constant* annual risk-free rate used for the Sharpe ratio.
    """
    r = pd.Series(r).dropna()
    n = len(r)
    mu_m, sd_m = r.mean(), r.std(ddof=1)
    ann_arith = mu_m * MONTHS_PER_YEAR
    ann_geo = (1.0 + r).prod() ** (MONTHS_PER_YEAR / n) - 1.0
    ann_vol = sd_m * np.sqrt(MONTHS_PER_YEAR)
    return pd.Series(
        {
            "N months": n,
            "Mean monthly": mu_m,
            "Vol monthly": sd_m,
            "Ann. return (arith.)": ann_arith,
            "Ann. return (geom.)": ann_geo,
            "Ann. volatility": ann_vol,
            "Sharpe ratio": (ann_arith - rf_annual) / ann_vol if ann_vol > 0 else np.nan,
            "Skewness": r.skew(),
            "Min monthly": r.min(),
            "Max drawdown": max_drawdown(r),
            "Utility (RA=%g)" % ra: ann_arith - 0.5 * ra * ann_vol**2,
        }
    )


def ols(y: pd.Series, X: pd.DataFrame, nw_lags: int | None = None):
    """OLS with a constant.  nw_lags -> Newey-West HAC standard errors."""
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    mod = sm.OLS(d["y"], sm.add_constant(d[X.columns]))
    if nw_lags is None:
        return mod.fit()
    return mod.fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})


def save_table(df: pd.DataFrame, name: str, float_fmt: str | None = None) -> pd.DataFrame:
    """Write an analysis table to CSV.

    Stored at ~10 significant digits regardless of what the caller asks
    for.  These CSVs are intermediate artefacts that make_tables.py reads back
    and rounds once for display; storing them pre-rounded caused DOUBLE
    rounding, which put nine weights in the Part 3 table 0.01 pp off their
    true value (Goldman Sachs in portfolio i: 1.59538, stored as 1.595, then
    printed as 1.59 instead of 1.60).  All display rounding now happens in
    exactly one place.  The float_fmt argument is accepted and ignored so the
    call sites do not have to change.
    """
    path = os.path.join(TAB, f"{name}.csv")
    df.to_csv(path, float_format="%.10g")
    print(f"  [table] {os.path.relpath(path, BASE)}")
    return df


def fig_path(name: str) -> str:
    return os.path.join(FIG, f"{name}.png")


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 140,
            "savefig.bbox": "tight",
            # Rendered at 11pt rather than 9pt so the figures stay legible
            # when embedded below full text width (report_30 uses 0.78\linewidth).
            "font.size": 11,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    return plt
