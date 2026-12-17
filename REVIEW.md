# Changes after reviewing the first experiment

The original snapshot is commit b066670. Its arithmetic was reproducible, but several of my conclusions depended on the measure I chose. These notes follow the numbered review. Some limits need different data or a separate deployment.

| Item | What changed or remains open |
|---|---|
| 1 | Shortfall is split into unpaid principal and capped recoveries as shares of original funded principal. The default-date balance is unknown. |
| 2 | The revised table compares conditional dollar errors, weighted RMSE and combined portfolio errors separately. |
| 3 | Signed errors distinguish the frozen overestimate from the rolling underestimate. |
| 4 | The README identifies the reversal in 2015 and quantifies its relatively small dollar-weighted charge-off miss. |
| 5 | The decile plot shows offsetting errors. The aggregate decomposition cannot explain every segment. |
| 6 | Expanded training includes out-of-policy loans with complete inputs. The evaluation population stays fixed. |
| 7 | Training counts and tree split counts are recorded. The early constant tree is uninformative. |
| 8 | The revised fits apply the same ridge penalty per row. The earlier fixed penalties remain available for comparison. |
| 9 | The new comparison uses a four-year exclusion period and a fixed penalty. No 2013 final labels select a 2014 challenger. |
| 10 | Scenario inputs are odds multipliers and conditional shortfall shifts. No macroeconomic response is inferred. |
| 11 | The report includes annual changes alongside long-run PSI. No operational threshold has been calibrated. |
| 12 | Rate-only and rate-excluded models provide controls for embedded lender information. |
| 13 | Recovery horizons are unequal. A common horizon requires dated cash flows. |
| 14 | The HTTP replay uses a separate log-probability implementation for every score. Monitor parity still exercises shared code. |
| 15 | The original EMR run aggregated grouped logits. The new row job applies all six coefficients before aggregating. See PLATFORM.md for execution status. |
| 16 | Alternating warm trials report latency ranges by size. No sustained-throughput or cluster extrapolation. |
| 17 | An isolated registry promotes different weights, rejects a worse candidate and restores predictions. `lifecycle.py retrain ARCHIVE --end YEAR` now trains different weights in the main registry and evaluates them on the same fingerprinted 2015 cohort. On the archive, the 2010 candidate was rejected for a worse Brier score and calibration gap. |
| 18 | CI runs a generated fold with embargo and outcome perturbations. Full archive verification runs locally because the data are private to the checkout. |
| 19 | The manifest covers the notebook, tests, evidence, code and configuration without rewriting inputs. It checks consistency, not authorship. |
| 20 | Reproduction compares model, report, revision IDs, replay counts and numerical differences. Latency varies and is excluded. Spark timing files are copied as historical evidence. |
| 21 | Fractional logit is compared on individual and aggregate errors. Its advantage changes across years. |
| 22 | The original tree's $7.68M gain was an aggregate shift. Its paired individual MSE range includes zero. |
| 23 | Excessive nesting returns HTTP 400. |
| 24 | Requests run in separate threads with socket timeouts, at most 32 at once. Further connections receive HTTP 503. The demo is for trusted local use. |
| 25 | HTTP range checks reject implausible DTI, inquiry count and amount values. With runs/real/bounds.json the API also rejects any value outside the range observed in 1,608,719 eligible 2007–18 loans. Incomes down to $0 remain accepted because the data contain them. |
| 26 | The original API uses penalty 100 without standardized clipping. The archived rolling fits use 20 and clipping. |
| 27 | MLflow opt-out variables are set before import. This does not certify that the entire runtime is offline. |
| 28 | Use funded amount where available. Feature-only scoring labels requested amount as a proxy. |
| 29 | Both reports derive signed errors, ranking wins, headlines, sample sizes and model summaries from saved values. |
| 30 | The AUC comparison enumerates all better years including 2012. |
| 31 | Cohort and model selection are explicit in the audit, comparison and reassessment scripts. |
| 32 | Replay counts monitor responses independently. |
| 33 | Monthly keys use YYYY-MM. |
| 34 | The frozen comparison skips the unused refit. |
| 35 | Direct imports replace wildcard and indirect pandas imports. |
| 36 | The grouped check uses report counts and a derivative bound computed from rounding precision. |
| 37 | Serving and Docker share pinned NumPy and pandas. The separate Spark environment retains its tested versions. |
| 38 | Tests mutate excluded training years and change test recoveries while checking unchanged charge-off estimates. |
| 39 | Python 3.12 runs the research code and Python 3.11 runs the Spark benchmarks. |
| 40 | The 2015 study uses 283,024 of 283,173 loans. |
| 41 | The original count-rate difference is accompanied by its dollar effect. |
| 42 | The notebook defines the shortfall fraction and cautions against interpreting it as a default-date loss rate. |
| 43 | METHODS.md distinguishes the three penalty conventions. |
| 44 | No reuse license is granted here. Data and third-party software retain their respective terms. |

## Follow-up after the second review

| Item | Change |
|---|---|
| N1 | The scenarios in comparison.json apply to the original served model. The unshocked baseline equals the $303.50M forecast. |
| N2 | reassessment.py names the six-input probabilities used for portfolio error. Its output is unchanged. |
| N3 | The decision memo states that replay probabilities were checked against a separately written equation. |
| N4 | METHODS.md describes the three error measures consistently. |
| N5 | The stale tracking-receipt.json is removed. tracking.py writes tracking/receipt.json. |
| N6 | Every release report carries an evaluation fingerprint, and the gate refuses a report without one. The original report's fingerprint matches the registry exercise. |
| N7 | Manifest checks recognize the repository by its files rather than the folder name and list any differing files. |
| N8 | The CI step that could not fail is removed. test_manifest checks the manifest. |
| N9 | The server limits concurrent connections. |

The fitted coefficients reproduce on Linux with NumPy 2.5.4 and pandas 3.1.0, but three differ in the last floating-point digits. The 12-character model ID hashes those digits, so it changes between machines: 319d6a2a5149 became ad2955143bdc. The served artifact and all saved results keep the original ID. reproduce.py compares coefficients within 1e-12 relative tolerance and reports any differing IDs.
