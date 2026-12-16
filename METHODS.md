# Study protocol and interpretation

## Question

Does borrower-specific severity improve portfolio loss estimates after holding the charge-off probabilities fixed? Is a nonlinear model useful for ranking loans beyond the benchmark? Both questions are retrospective. Years previously reviewed are reused. No untouched prospective validation set exists.

## Scope and labels

[Accepted Lending Club loans](https://www.kaggle.com/datasets/wordsforthewise/lending-club), 2007–2018 Q4. The reader selects a single uncompressed accepted-loan CSV within the ZIP, avoiding duplicate compressed copies. Restrict to 36-month contracts. Six complete issuance variables are required. Negative DTI and income are excluded. Only exact Fully Paid and Charged Off statuses enter supervised evaluation. The later monitoring population includes active loans.

For a charged-off loan, fractional shortfall equals max(funded principal − principal repaid − reported recoveries, 0) / funded principal. This uses original principal, not exposure at the time of charge-off. Interest, fees, recovery timing and discounting are omitted. Recoveries are a snapshot and can arrive later. The conditional severity target is undefined for fully paid loans. Their portfolio shortfall is zero.

The expected portfolio shortfall proxy sums funded principal × charge-off probability × conditional shortfall fraction. Conditional RMSE and MAE are calculated only on charged-off loans and weighted by funded principal. Dollar errors are predicted minus recorded. Absolute dollar error determines which estimate is closer.

## Two experiments

1. Fixed 2015 retrospective. Lock the six-input scoring artifact and 283,024 scored loans. Fit severity only on 886 charged-off loans from the original 2007–09 training cohort. The original penalty was selected using 2014 final labels and would not have been available at January 2015. This comparison isolates severity for that existing model.
2. Four separate refits. For January of 2012, 2013, 2014 and 2015 require training issuance at least 48 months earlier and a recorded last payment before January. Use the entire subsequent origination year for evaluation. Final status dates and complete dated recoveries are unavailable. The gap and payment filter reduce timing risk but cannot guarantee information availability. The payment filter can also select against loans with no payment. See audit.json for affected counts. All refits use a fixed six-feature ridge score for loss comparisons. No tuning on the scoring year.

## Candidates

| Task | Specification |
|---|---|
| Charge-off benchmark | Ridge logistic regression on log amount, log income, FICO low, DTI, issued rate and recent inquiries. Fold training statistics only. Penalty 20, clipped standardized inputs within ±6. |
| Charge-off challenger | XGBoost binary logistic on the expanded 16-feature matrix with native missing handling. |
| Constant severity | Ratio of training shortfall to total charged-off funded principal. |
| Fractional logit | Six-input logistic conditional mean trained on continuous shortfall fractions. Principal weights scaled to mean one. Intercept unpenalized. Penalty 20. |
| Tree severity | XGBoost logistic regression objective for continuous fractions, same weights and 16 issuance variables. |

Tree settings are fixed at 80 rounds, depth 3, learning rate 0.06, minimum child weight 10, lambda 10, histogram splits and seed 42. A comparison against the core model changes both algorithm and feature set. For the separate logistic ablation see audit.json. The 2012 severity fit is particularly weak with 76 training charge-offs. Near ties below $1 or 1e-7 RMSE do not count as wins.

TreeSHAP uses native booster contributions with bias removed from rankings. Verify that bias plus contributions equals raw margin before reporting average absolute contributions on a deterministic 2,000-loan sample per year. Effects are associations in a fitted model. The issued rate embeds prior lender decisions. Predictions cannot be transferred to applicants who were denied.

## Screening rules

Advance a severity challenger for further review only with lower weighted RMSE in at least three folds, lower absolute dollar error in at least three folds and a smaller final-year absolute error. The PD rule requires at least three AUC wins and three Brier wins. These are project heuristics. A pass never deploys a model. Inspect the complete results and require new data before release.

For each severity comparison resample 12 origination months with replacement 5,000 times. Keep the two competing errors paired on the same loans. Recompute the weighted squared error difference, including its denominator, for each draw. Percentiles are conditional on the fitted models. Twelve clusters, overlapping training samples across folds and possible serial dependence limit inference.

## Boundaries

The macro scenarios in comparison.json apply explicit odds changes and are separate from the challenger tests. They do not estimate a causal response. A serious next study would use longitudinal payment histories, dated delinquency and recovery events, historical releases of macroeconomic data and new vintages.
