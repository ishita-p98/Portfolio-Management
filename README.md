# Portfolio Management | Five Applied Research Studies

**Portfolio Management · Fall 2026 · Frankfurt School of Finance & Management**

A collaborative quantitative research project covering hedge-fund risk exposures, international momentum, equity portfolio replication, retirement allocations and long-horizon investment decisions. The work was submitted as **one five-part homework report**, not five independent assignments.

## Research projects

| Study | Research question | Technical focus |
| --- | --- | --- |
| [01 · Hedge Funds](01-hedge-funds/README.md) | Does apparent hedge-fund alpha survive multifactor risk attribution? | CAPM, four-factor regressions, regime beta, AR(1) |
| [02 · International Momentum](02-international-momentum/README.md) | Can lagged country performance predict subsequent returns? | 12–2 signals, monthly rebalancing, factor alpha, turnover |
| [03 · Portfolio Replication](03-portfolio-replication/README.md) | How do portfolio weighting and optimization choices affect index replication? | Market-cap, equal weight, mean–variance, out-of-sample risk |
| [04 · Retirement Portfolios](04-retirement-portfolios/README.md) | How do diversified ETF portfolios compare with a 60/40 benchmark? | Risk-adjusted returns, drawdown, tracking error |
| [05 · Windfall Investment](05-windfall-investment/README.md) | What happens when a lump sum is invested for 30 years without rebalancing? | Buy-and-hold drift, historical windows, timing counterfactual |

## Reproduction

The **prepared downloadable package** contains five case-study folders, a shared `code/` directory, `Data/`, figures and tables. **The GitHub repository currently contains the written case studies and dependency list only**; the Python code, datasets, tables and figures are still in the prepared ZIP and have not yet been committed. Once the package is uploaded, the scripts use NumPy, pandas, SciPy, statsmodels and Matplotlib and are designed to run with:

```bash
python code/run_all.py
```

**Validation limitation:** A complete run of the final script was not verified during packaging; the first four modules completed and the fifth generated its initial tables before the local execution time limit.

**Methodological cautions:** Raw returns use mixed units, the actual file dates differ from the assignment description, and three price series have documented date-alignment anomalies. The analysis retains the assignment clarification's original alignment. See each study's methodological limitations. Educational research, not investment advice.

## Acknowledgements

This project was completed collaboratively as part of the *Portfolio Management* course. Thanks to **Kira Pedersen and Jonas Hoelscher** for their contributions.
