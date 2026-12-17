# Study protocol and interpretation

## Question

Does borrower-specific severity improve portfolio loss estimates after holding the charge-off probabilities fixed? Is a nonlinear model useful for ranking loans beyond the benchmark? Both questions are retrospective. Years previously reviewed are reused. No untouched prospective validation set exists.

## Scope and labels

[Accepted Lending Club loans](https://www.kaggle.com/datasets/wordsforthewise/lending-club), 2007–2018 Q4. The reader selects a single uncompressed accepted-loan CSV within the ZIP, avoiding duplicate compressed copies. Restrict to 36-month contracts. Six complete issuance variables are required. Negative DTI and income are excluded. Only exact Fully Paid and Charged Off statuses enter supervised evaluation. The later monitoring population includes active loans.

For a charged-off loan, fractional shortfall equals max(funded principal − principal repaid − reported recoveries, 0) / funded principal. This uses original principal, not exposure at the time of charge-off. Interest, fees, recovery timing and discounting are omitted. Recoveries are a snapshot and can arrive later. The conditional severity target is undefined for fully paid loans. Their portfolio shortfall is zero.

The expected portfolio shortfall proxy sums funded principal × charge-off probability × conditional shortfall fraction. Conditional RMSE and MAE are calculated only on charged-off loans and weighted by funded principal. Dollar errors are predicted minus recorded. Three measures are reported separately: weighted RMSE on charged-off loans, conditional dollar error using actual charge-offs, and portfolio dollar error using predicted probabilities. The archived screening rules below ranked models by absolute portfolio error. The revised analysis applies no single ranking rule.

## Revised analysis

The main comparison in the README comes from [reassessment.py](creditstress/reassessment.py). The file study/reassessment.json contains annual fits for 2012 through 2015. Training issuance must be strictly before January four years earlier, with a last payment before the evaluation year. This excludes the single boundary month included in the archived refits. The ridge penalty is 0.002 times the training row count for standardized logistic and principal-weighted fractional logit. Weights have mean one. I chose this sensitivity specification after seeing the earlier study. It has no independent validation claim.

For each year I fit the same models twice, first on ordinary resolved loans, then adding complete out-of-policy loans with explicit outcomes. Evaluation stays on the same ordinary resolved loans. Conditional error uses actual charged-off balances at origination as weights. Portfolio error replaces the charge-off indicator with the fitted probability. Weighted RMSE measures individual fraction errors. The three measures answer different questions. No new selection rule was tuned on these results. A tree with zero splits supplies no evidence for individualized predictions.

Principal repaid can include payments at different times. Reported recoveries are capped at residual principal for reconciliation. Neither field provides a dated default balance. A decline in residual balance share cannot establish an improvement in collections. The API and feature-only batch jobs use requested amount as a proxy when funded amount is absent. Historical reconciliation uses funded amount. In resolved 2015 records the two amounts coincide.

The separate registry exercise uses unclipped six-input regression with a fixed penalty rate, training through 2009 or 2010, and the same 2015 cohort. It verifies release behavior retrospectively. A higher AUC alone cannot compensate for a worse Brier score or calibration gap.

## Archived experiments

1. Fixed 2015 retrospective. Lock the six-input scoring artifact and 283,024 scored loans. Fit severity only on 886 charged-off loans from the original 2007–09 training cohort. The served model uses penalty 100 and no standardized feature clipping. Its sigmoid bounds the logit at +/-35. The original penalty was selected using 2014 final labels and would not have been available at January 2015. This comparison isolates severity for that existing model.
2. Four separate refits. For January of 2012, 2013, 2014 and 2015 require training issuance at least 48 months earlier and a recorded last payment before January. Use the entire subsequent origination year for evaluation. Final status dates and complete dated recoveries are unavailable. The gap and payment filter reduce timing risk but cannot guarantee information availability. The payment filter can also select against loans with no payment. See audit.json for affected counts. All refits use a fixed six-feature ridge score for loss comparisons. No tuning on the scoring year.

## Archived rolling candidates

| Task | Specification |
|---|---|
| Charge-off benchmark | Ridge logistic regression on log amount, log income, FICO low, DTI, issued rate and recent inquiries. Fold training statistics only. Penalty 20, clipped standardized inputs within ±6. |
| Charge-off challenger | XGBoost binary logistic on the expanded 16-feature matrix with native missing handling. |
| Constant severity | Ratio of training shortfall to total charged-off funded principal. |
| Fractional logit | Six-input logistic conditional mean trained on continuous shortfall fractions. Principal weights scaled to mean one. Intercept unpenalized. Penalty 20. |
| Tree severity | XGBoost logistic regression objective for continuous fractions, same weights and 16 issuance variables. |

Tree settings are fixed at 80 rounds, depth 3, learning rate 0.06, minimum child weight 10, lambda 10, histogram splits and seed 42. A comparison against the core model changes both algorithm and feature set. For the separate logistic ablation see audit.json. The 2012 severity fit is particularly weak with 76 training charge-offs. Near ties below $1 or 1e-7 RMSE do not count as wins.

TreeSHAP uses native booster contributions with bias removed from rankings. Verify that bias plus contributions equals raw margin before reporting average absolute contributions on a deterministic 2,000-loan sample per year. Effects are associations in a fitted model. The issued rate embeds prior lender decisions. Predictions cannot be transferred to applicants who were denied.

## Historical screening rules

Advance a severity challenger for further review only with lower weighted RMSE in at least three folds, lower absolute dollar error in at least three folds and a smaller final-year absolute error. The PD rule requires at least three AUC wins and three Brier wins. These are project heuristics. A pass never deploys a model. Inspect the complete results and require new data before release.

For each severity comparison resample 12 origination months with replacement 5,000 times. Keep the two competing errors paired on the same loans. Recompute the weighted squared error difference, including its denominator, for each draw. Percentiles are conditional on the fitted models. Twelve clusters, overlapping training samples across folds and possible serial dependence limit inference.

## Boundaries

The scenarios in comparison.json apply to the original served model on the 2015 cohort, so the unshocked baseline equals the original forecast. They vary charge-off odds and the shortfall fraction and are separate from the challenger tests. They do not estimate a causal response. A serious next study would use longitudinal payment histories, dated delinquency and recovery events, historical releases of macroeconomic data and new vintages.
