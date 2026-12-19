# Kronos historical pilot (isolated, research only)

This experiment references official [Kronos](https://github.com/shiyu-coder/Kronos)
instead of vendoring or forking the project. The source commit and both official
Hugging Face full snapshot revision SHAs are pinned in `config.json`. Inference
resolves and records the full revision SHAs; model files are downloaded as
safetensors, not committed. The pilot uses CPU, no training and no secrets.

## Run and design

The `Kronos Research Pilot V1` workflow is restricted to
`research/kronos-pilot-v1`. During Actions recovery it runs only on explicit manual dispatch of this branch, after the main-branch Recovery Cache Preflight passes. It restores
the existing BaoStock V3 parquet cache read-only, verifies the existing repair
gate, and uses the original walk-forward features, eligibility rules, ridge
training, next-open return proxies and transaction cost assumptions. Missing
cache or data fails the job; the workflow never rebuilds or saves the main cache.

- Fixed pilot months June–August 2026, after publication of these checkpoint
  revisions (September 2025); no retraining.
- At each month-end, choose a deterministic hash-ordered sample of 30 of the
  eligible stocks with valid prior 64 observations. No sampling on future labels.
- A: original walk-forward factor scores restricted to that cohort.
- B: Kronos-small forecast of opening-price return from the first session after
  signal through the next rebalance entry session, averaged over three paths
  using the predictor's normal averaging; the return is from the averaged
  opening prices. Only historical values through signal date are inputs.
- C: equally weighted within-cohort percentile ranks of A and B.
- Each arm uses ten names, fictitious initial CNY 1m, same proxy outcomes/costs,
  independent turnover and deterministic ties. No orders, share quantities or
  ledger writes; these are returns proxies, not executable portfolios.
- Scores and realized outcomes are saved apart from the production state, in
  an Actions artifact only. Unknown outcomes fail rather than pruning names.
  Drawdown is measured at monthly marks including the initial balance.

Artifacts: `summary.json`, `comparison.csv`, `scores_and_outcomes.csv`,
and `baseline_audit/`. The summary identifies exact weights and source
revisions. A completed run is not approval for promotion.

## Boundaries

Only 3 periods and 30 stock candidates per period, not the full-universe
strategy, and not sufficient evidence to judge alpha. Frozen historical
universe, historical adjusted prices, and observed anchor market calendar
are not verified point-in-time. The paper specifies a June 2024 cutoff
(https://arxiv.org/html/2508.02739v1); the specific released weights' complete
training provenance remains unconfirmed
(https://github.com/shiyu-coder/Kronos/issues/265).
No prospective timestamps or current signal claims are made. Existing return
proxy retains a blocked exit's marked close without trapped-capital carry;
T+1, limits, rounded lots and corporate actions are not fully simulated.
The cost model matches the existing research proxy, not actual broker fees.
Monthly Sharpe is descriptive and unstable for 3 periods.

Run offline tests: `python -m unittest -v quant_research.kronos.test_experiment`
(Python 3.11, NumPy and pandas). Real model/cache verification is performed
by the separate workflow. Rollback: leave/delete the research branch; no
production state or workflow changes are needed. Before larger experiments,
review actual artifacts and expand post-publication and forward shadow
evaluation, retaining all execution and data-quality gates.
