# 02 | International Momentum: Country Rotation and Factor Attribution

[← Portfolio Management overview](../README.md)

## Research design

Jan 1992–Dec 2025; 408 months. Each month countries are ranked on t−12 through t−2 cumulative returns, skipping the most recent month. The top three receive 80% in equal portions; the middle fourteen receive 20%; the bottom three receive zero.

## Findings and interpretation

The report describes a modest strategy improvement but no statistically significant four-factor alpha. Mean one-way monthly turnover is 22.7%, so trading costs could materially weaken the gross return result.

## Methodological qualifications

The assigned strategy is long-only; a long–short reference portfolio is separately labelled. No transaction costs are assumed. The strategy is backtested, not live-traded.

## Original quantitative implementation

[Inspect the group Python script](../code/part2_momentum.py). Results below were generated from the supplied data by the group analysis scripts.

## Figures

### P2 Cumulative

![p2_cumulative](figures/p2_cumulative.png)

*Original group model output; see the report and source script for calculation assumptions.*

### P2 Rolling Alpha

![p2_rolling_alpha](figures/p2_rolling_alpha.png)

*Original group model output; see the report and source script for calculation assumptions.*

### P2 Top3 Frequency

![p2_top3_frequency](figures/p2_top3_frequency.png)

*Original group model output; see the report and source script for calculation assumptions.*

## Reproduced tables

- [p2 0 returns](tables/p2_0_returns.csv)
- [p2 0 weights first12](tables/p2_0_weights_first12.csv)
- [p2 1 performance](tables/p2_1_performance.csv)
- [p2 2 factor regressions](tables/p2_2_factor_regressions.csv)
- [p2 3 top3 frequency](tables/p2_3_top3_frequency.csv)

## Collaboration

Developed collaboratively for the Portfolio Management course. Thanks to Kira Pedersen and Jonas Hoelscher for their contributions.
