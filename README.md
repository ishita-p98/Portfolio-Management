# Portfolio Management | Five Applied Research Studies

**Portfolio Management · Fall 2026 · Frankfurt School of Finance & Management**

A collaborative quantitative research project covering hedge-fund risk exposures, international momentum, equity portfolio replication, retirement allocations and long-horizon investment decisions. The work was submitted as one five-part homework report, not five independent assignments.

## Research projects

| Study | Research question | Technical focus |
| --- | --- | --- |
| [01 · Hedge Funds](01-hedge-funds/README.md) | Does apparent hedge-fund alpha survive multifactor risk attribution? | CAPM, four-factor regressions, regime beta, AR(1) |
| [02 · International Momentum](02-international-momentum/README.md) | Can lagged country performance predict subsequent returns? | 12–2 signals, monthly rebalancing, factor alpha, turnover |
| [03 · Portfolio Replication](03-portfolio-replication/README.md) | How do portfolio weighting and optimization choices affect index replication? | Market-cap, equal weight, mean–variance, out-of-sample risk |
| [04 · Retirement Portfolios](04-retirement-portfolios/README.md) | How do diversified ETF portfolios compare with a 60/40 benchmark? | Risk-adjusted returns, drawdown, tracking error |
| [05 · Windfall Investment](05-windfall-investment/README.md) | What happens when a lump sum is invested for 30 years without rebalancing? | Buy-and-hold drift, historical windows, timing counterfactual |

## Reproduction

All five source CSVs are in [`Data/`](Data/) and the original commented analysis scripts are in [`code/`](code/). The scripts expect these exact folder names. Install dependencies from [`requirements.txt`](requirements.txt), then run:

```bash
python code/run_all.py
```

This produces analysis tables and figures in `output/`. Curated copies of generated figures and tables are also included under each study. A complete run of the final script was **not verified** during packaging; the first four modules completed and the fifth generated its initial tables before the local execution time limit. Do not treat this as an end-to-end certified build.

**Methodological cautions:** Raw returns use mixed units, the actual file dates differ from the assignment description, and three price series have documented date alignment anomalies. The analysis retains the assignment clarification's original alignment. See each case's limitations and the group's report for exact conventions. No claim is made that the numerical outputs represent current investment advice.

## Acknowledgements

This project was completed collaboratively as part of the *Portfolio Management* course. Thanks to **Kira Pedersen and Jonas Hoelscher** for their contributions.
