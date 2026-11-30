# 03 | Portfolio Replication: Weighting, Risk and Robustness

[← Portfolio Management overview](../README.md)

## Research design

Feb 2004–Dec 2024; 251 monthly returns from the supplied DJIA constituent price file. The report compares capitalization proxies, equal-weight allocations, alphabetical splits and optimized portfolios, with in-sample estimation and out-of-sample evaluation.

## Findings and interpretation

The report finds that apparently strong optimized allocations can depend heavily on the delivered data alignment and corporate-action conventions. The Salesforce and DJIA date offsets are explicitly discussed rather than silently corrected.

## Methodological qualifications

January 2004 shares are used under the course clarification. All results retain delivered dates, including documented anomalous series; optimized in-sample performance should not be confused with investable out-of-sample performance.

## Original quantitative implementation

[Inspect the group Python script](../code/part3_replication.py). Results below were generated from the supplied data by the group analysis scripts.

## Figures

### P3 Cumulative

![p3_cumulative](figures/p3_cumulative.png)

*Original group model output; see the report and source script for calculation assumptions.*

### P3 Risk Return

![p3_risk_return](figures/p3_risk_return.png)

*Original group model output; see the report and source script for calculation assumptions.*

### P3 Weights

![p3_weights](figures/p3_weights.png)

*Original group model output; see the report and source script for calculation assumptions.*

## Reproduced tables

- [p3 0 portfolio returns](tables/p3_0_portfolio_returns.csv)
- [p3 1 weight diagnostics](tables/p3_1_weight_diagnostics.csv)
- [p3 1 weights percent](tables/p3_1_weights_percent.csv)
- [p3 2 shares robustness](tables/p3_2_shares_robustness.csv)
- [p3 3 performance](tables/p3_3_performance.csv)
- [p3 3 performance oos](tables/p3_3_performance_oos.csv)
- [p3 4 crm dating](tables/p3_4_crm_dating.csv)
- [p3 4 crm impact](tables/p3_4_crm_impact.csv)
- [p3 4 djia integrity](tables/p3_4_djia_integrity.csv)
- [p3 4 djia redating](tables/p3_4_djia_redating.csv)
- [p3 5 action audit](tables/p3_5_action_audit.csv)
- [p3 5 action corrections](tables/p3_5_action_corrections.csv)
- [p3 5 corporate action impact](tables/p3_5_corporate_action_impact.csv)
- [p3 5 corporate actions](tables/p3_5_corporate_actions.csv)
- [p3 6 walkforward](tables/p3_6_walkforward.csv)
- [p3 6 walkforward returns](tables/p3_6_walkforward_returns.csv)

## Collaboration

Developed collaboratively for the Portfolio Management course. Thanks to Kira Pedersen and Jonas Hoelscher for their contributions.
