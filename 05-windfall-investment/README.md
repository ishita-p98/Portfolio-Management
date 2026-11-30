# 05 | Windfall Investment: Thirty-Year Asset Allocation and Timing

[← Portfolio Management overview](../README.md)

## Research design

A hypothetical €100,000 windfall is invested in eleven initial stock/bond allocations, from 0/100 to 100/0. For each of 832 eligible starting months, the holdings compound for 360 months with no rebalancing. The assignment also considers a perfect-foresight timing counterfactual.

## Findings and interpretation

For a 60/40 starting mix, the report finds the average terminal equity weight rises to about 90.1% because the portfolio is never rebalanced. The report emphasizes the difference between initial asset allocation and realized risk exposure.

## Methodological qualifications

Returns use US factors but balances are denominated in euros without EUR/USD modelling. The timing analysis assumes hindsight and is not an executable forecasting strategy.

## Original quantitative implementation

[Inspect the group Python script](../code/part5_windfall.py). Results below were generated from the supplied data by the group analysis scripts.

## Figures

![Thirty-year portfolio outcomes by starting month](figures/p5_by_startdate.png)

*Original model output: the wide dispersion of terminal wealth, return and volatility across 30-year investment windows demonstrates sequence and starting-date risk.*

![Buy-and-hold allocation trade-offs](figures/p5_policy_summary.png)

*Original model output: terminal wealth, volatility and Sharpe ratio across initial equity allocations. Weights drift after inception because there is no rebalancing.*

![Perfect-foresight timing versus buy-and-hold](figures/p5_timing.png)

*Original model output: hypothetical market timing assumes advance knowledge of the best months and is not an implementable forecast.*



## Reproduced tables

- [p5 1 paths 00](tables/p5_1_paths_00.csv)
- [p5 1 paths 10](tables/p5_1_paths_10.csv)
- [p5 1 paths 100](tables/p5_1_paths_100.csv)
- [p5 1 paths 20](tables/p5_1_paths_20.csv)
- [p5 1 paths 30](tables/p5_1_paths_30.csv)
- [p5 1 paths 40](tables/p5_1_paths_40.csv)
- [p5 1 paths 50](tables/p5_1_paths_50.csv)
- [p5 1 paths 60](tables/p5_1_paths_60.csv)
- [p5 1 paths 70](tables/p5_1_paths_70.csv)
- [p5 1 paths 80](tables/p5_1_paths_80.csv)
- [p5 1 paths 90](tables/p5_1_paths_90.csv)
- [p5 1 policy portfolios](tables/p5_1_policy_portfolios.csv)

## Collaboration

Developed collaboratively for the Portfolio Management course. Thanks to Kira Pedersen and Jonas Hoelscher for their contributions.
