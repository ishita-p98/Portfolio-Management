# Validation and methodology notes

## Reproducibility status

**End-to-end execution passed.** The five original research modules and the LaTeX table generator ran successfully from a clean GitHub Actions checkout with the five supplied CSV datasets. The workflow verified that each module produced non-empty result tables and figures.

- [Successful full validation run](https://github.com/ishita-p98/Portfolio-Management/actions/runs/46441021901)
- [Automated validation workflow](.github/workflows/validate.yml)
- [Source code](code/)
- [Original datasets](Data/)

The workflow uses Python 3.11 and installs the declared dependencies. It runs each of the five modules separately so failures are attributable to a particular study. It also uploads derived output artifacts. The windfall figures and result tables, previously missing from the repository, are now committed under the fifth study.

## What was checked

| Research area | Execution | Output |
| --- | --- | --- |
| Hedge funds | Passed | Descriptive statistics, factor models, time-varying beta, serial dependence |
| International momentum | Passed | Strategy returns, factor regressions, country rotation |
| Portfolio replication | Passed | Weighting, performance, data-integrity and out-of-sample tables |
| Retirement allocation | Passed | Portfolio benchmarks, allocation and risk comparisons |
| Windfall investment | Passed | Thirty-year policy outcomes and perfect-foresight timing |
| Report table generation | Passed | LaTeX fragments generated from computed results |

All 16 case-study images referenced by the Markdown READMEs were checked against paths committed to the repository. Links to the supporting scripts and tables were also checked.

## Methodological boundaries

- **Return units:** source files mix percentage and decimal formats. Shared loaders convert returns to decimal units before modelling.
- **Sample dates:** the supplied data dates may differ from dates described in the assignment brief. Reported findings follow the delivered data.
- **Data alignment:** the original DJIA, CRM and PSP series have documented date discrepancies. The group retains supplied dates for its primary analyses and distinguishes sensitivity checks.
- **Corporate actions:** adjusted and unadjusted versions of constituent returns are not interchangeable. The group documents six specific corporate-action corrections separately.
- **Trading frictions:** momentum and retirement simulations assume simplified or zero transaction costs; live turnover and slippage may change results.
- **Windfall timing:** the perfect-foresight experiment is a hindsight counterfactual, not a practical trading signal.
- **Currency:** euro-denominated illustrative wealth balances based on US market factors do not model currency conversion or FX hedging.

## Scope of verification

A successful run confirms that the implementation executes and produces internally structured outputs from the supplied data. It does **not** establish that the datasets are free of errors, the models are suitable for live investment decisions, or every statistic has been independently audited against external market data.

The work is collaborative university research, not personalized investment advice.
