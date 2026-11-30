# 01 | Hedge Funds: Alpha, Factor Exposures and Serial Dependence

[← Portfolio Management overview](../README.md)

## Research design

Jan 2005–Apr 2026; 256 common monthly observations. Eight HFRI indices are evaluated using excess returns, CAPM, Carhart four-factor regressions, up/down-market beta and AR(1) dependence.

## Findings and interpretation

The aggregate hedge-fund index earned a reported 6.52% geometric annual return at 5.71% annualized volatility; CAPM market beta was 0.302 and CAPM alpha 1.812% annually. The report cautions that negative skew and return smoothing complicate naive Sharpe comparisons.

## Methodological qualifications

HFRI return strings are converted from percentages; risk-free subtraction is performed only after conversion. Newey–West errors use six lags. Alpha is a model intercept, not evidence of investable skill without considering data and model limitations.

## Original quantitative implementation

[Inspect the group Python script](../code/part1_hedgefunds.py). Results below were generated from the supplied data by the group analysis scripts.

## Figures

### P1 Ar1

![p1_ar1](figures/p1_ar1.png)

*Original group model output; see the report and source script for calculation assumptions.*

### P1 Capm Scatter

![p1_capm_scatter](figures/p1_capm_scatter.png)

*Original group model output; see the report and source script for calculation assumptions.*

### P1 Ff4 Scatter

![p1_ff4_scatter](figures/p1_ff4_scatter.png)

*Original group model output; see the report and source script for calculation assumptions.*

### P1 Updown Beta

![p1_updown_beta](figures/p1_updown_beta.png)

*Original group model output; see the report and source script for calculation assumptions.*

## Reproduced tables

- [p1 0 descriptives](tables/p1_0_descriptives.csv)
- [p1 0 market](tables/p1_0_market.csv)
- [p1 1 capm](tables/p1_1_capm.csv)
- [p1 2 fourfactor](tables/p1_2_fourfactor.csv)
- [p1 2 r2 comparison](tables/p1_2_r2_comparison.csv)
- [p1 3 timevarying beta](tables/p1_3_timevarying_beta.csv)
- [p1 4 ar1](tables/p1_4_ar1.csv)

## Collaboration

Developed collaboratively for the Portfolio Management course. Thanks to Kira Pedersen and Jonas Hoelscher for their contributions.
