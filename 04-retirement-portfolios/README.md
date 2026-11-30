# 04 | Retirement Management: ETF Allocation and Benchmarking

[← Portfolio Management overview](../README.md)

## Research design

Seven monthly rebalanced ETF portfolios are compared against a 60/40 SPY/TLT benchmark, with a common comparison period of Dec 2016–Jun 2026. Allocations cover global equities, credit, equity factors, alternatives and equal-weight ETFs.

## Findings and interpretation

The alternatives portfolio reports an information ratio of 0.563 versus 60/40 over the common sample, but the analysis flags that the PSP ETF has a two-month dating anomaly and that this affects robustness.

## Methodological qualifications

Different ETF inception dates make own-history comparisons non-comparable; the common sample is the primary ranking window. The assignment assumes costless monthly rebalancing.

## Original quantitative implementation

[Inspect the group Python script](../code/part4_retirement.py). Results below were generated from the supplied data by the group analysis scripts.

## Figures

### P4 Bars

![p4_bars](figures/p4_bars.png)

*Original group model output; see the report and source script for calculation assumptions.*

### P4 Cumulative

![p4_cumulative](figures/p4_cumulative.png)

*Original group model output; see the report and source script for calculation assumptions.*

### P4 Risk Return

![p4_risk_return](figures/p4_risk_return.png)

*Original group model output; see the report and source script for calculation assumptions.*

## Reproduced tables

- [p4 0 portfolio returns](tables/p4_0_portfolio_returns.csv)
- [p4 0 weights percent](tables/p4_0_weights_percent.csv)
- [p4 1 performance common](tables/p4_1_performance_common.csv)
- [p4 1 performance ownhistory](tables/p4_1_performance_ownhistory.csv)
- [p4 2 vs baseline](tables/p4_2_vs_baseline.csv)
- [p4 3 building blocks](tables/p4_3_building_blocks.csv)
- [p4 4 psp robustness](tables/p4_4_psp_robustness.csv)

## Collaboration

Developed collaboratively for the Portfolio Management course. Thanks to Kira Pedersen and Jonas Hoelscher for their contributions.
