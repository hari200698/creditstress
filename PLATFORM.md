# How I ran the same score five ways

I started with a six-feature logistic model. Could I translate it into Spark SQL without changing the probabilities? I ran each path once to warm it up, then timed three trials on the same shuffled inputs. Every timed result had to match the NumPy reference within 1e-12.

| Method | Median rows/s on 1,270,605 rows |
|---|---:|
| NumPy | 7,504,620 |
| Spark SQL | 2,114,955 |
| Scalar Python | 785,280 |
| Spark Pandas UDF | 268,765 |
| HTTP, batches of 10,000 | 163,743 |

These rates summarize one batch size. I would use NumPy for this in-memory workload. Spark ran locally with two threads and four cached partitions. The enterprise-scale tradeoff remains an open question.

I included result collection and ordering checks for Spark, and JSON plus transport for HTTP. I excluded data loading, Spark startup, cache construction, and the final reference comparison. The service shared the benchmark process. RSS is sampled for the driver only and can miss short spikes. The JVM and worker memory are excluded. See [Python trials](creditstress/evidence/python.json) and [Spark trials](creditstress/evidence/spark.json).

## Repeat timing check

I alternated the order of Spark SQL and Pandas UDF jobs, discarded two runs per method, then measured seven materializations on each cached input. Each result was collected, reordered and compared with NumPy at absolute tolerance 1e-12. Other local work ran concurrently. Times include per-job overhead. The experiment does not measure steady-state cluster throughput or isolate Python worker startup.

| Rows | SQL median seconds (range) | Pandas UDF median seconds (range) |
|---:|---:|---:|
| 10,000 | 0.146 (0.068–0.252) | 5.583 (4.238–10.440) |
| 100,000 | 0.156 (0.141–0.206) | 9.656 (8.207–11.099) |
| 1,270,605 | 0.498 (0.337–0.799) | 8.009 (4.845–10.653) |

[Trial times](creditstress/evidence/warm.json) show large UDF variation even with warm-ups. The original five-way run used a different timing protocol.

## Reproduce

Use Java 21 and Python 3.11 for the Spark benchmark. My Windows Python 3.12 worker crashed on the UDF. The timing environment used PySpark 4.0.1, pandas 2.2.3, NumPy 2.2.6, PyArrow 20 and one OpenBLAS thread. In the creditstress directory run

~~~sh
python -m pip install -r platform.txt
python build_features.py /path/to/archive.zip ../../lake
python bench.py ../../lake/features python
python bench.py ../../lake/features spark
python bench.py ../../lake/features warm
~~~

The importer streams the ZIP in chunks, strips known nonloan lines, and caches the projected columns by archive digest. Spark SQL filters the 2,260,668 accepted records. On my run the ID and feature check against pandas passed on all 1,608,719 eligible rows. The driver collects the projected features for exact comparison and Parquet publication. This step must fit in RAM. The manifest points to immutable annual files. A changed snapshot gets rescanned but only changed partitions are replaced. The benchmark uses resolved 2015 loans and complete 2016–18 records.

## Model lifecycle

Run the registry checks in the separate Python 3.12 research environment. The Python 3.11 environment above is for the Spark worker compatibility test.

[Distinct model check](creditstress/evidence/registry-check.json) uses an isolated MLflow model name. Run `python registry_check.py /path/to/archive.zip`. The price-only baseline and six-input candidate used 6,514 training loans. All 283,024 scores changed on promotion. The next candidate used 14,960 training loans and improved ranking, but failed the Brier and calibration checks. The test restored every baseline prediction. The gate checks a fingerprint of evaluation IDs, features and labels on these revisions. This is a release simulation on an already examined cohort. The same path is available in the main registry with `python lifecycle.py retrain /path/to/archive.zip --end 2010`. Every release report carries the evaluation fingerprint, and the gate refuses a report without one.

### Original reproducibility check

The original service stays pinned to its file bundle. The optional local single-writer release controller uses the CreditStress-Benchmark registry, initialized by tracking.py. The commands in lifecycle.py are initialize, retrain ARCHIVE, rollback, batch FEATURES, schedule FEATURES, and serve. Schedule runs immediately and every 24 hours while the process remains open. No background task is installed.

The controller checks schema and artifact identity, AUC, Brier score, calibration gap, outcome rate and evaluation count. It refuses a different model without a Brier improvement. A same-model rebuild can produce another registry revision. Rollback restores a previous revision. Restart the service to load a changed alias. Reports include PSI and checksums. The batch cache is keyed by the model and partition hashes. The unit tests use a synthetic registry.

I also ran [an end-to-end check](creditstress/evidence/lifecycle.json) against the local MLflow file store. Retraining on the original archive produced revision 3. It passed the release checks on 283,024 held-out loans and became active. I checked every saved loan ID and probability against a fresh calculation for 1,270,605 rows, restored revision 1, and replayed the batch from cache. Both revisions had model ID `319d6a2a5149`. This verifies a reproducible rebuild and alias rollback. Revision 2 was an interrupted earlier attempt. Its model matched revision 1 before I restored the original alias. The monitoring report flagged debt-to-income ratio and interest rate for review in every year.

To repeat from the creditstress directory with the benchmark active, run `python verify_lifecycle.py /path/to/archive.zip ../../lake`. This adds a registry revision, updates candidate and previous aliases, restores the active benchmark and writes the aggregate verification results. Use a dedicated local registry with no concurrent writers.

## Scoring individual loans on EMR Serverless

I reran the cloud check with 1,270,605 individual rows. Each year partition contained six numeric issuance features in shuffled order. I excluded IDs, labels, payments and recoveries. Removing IDs does not guarantee anonymity. The protected S3 bucket held the inputs only during the run. Do not upload data without appropriate rights.

Spark calculated log transforms, standardization, the linear predictor and a bounded sigmoid for each loan. It then aggregated counts, mean probability and the requested-amount shortfall proxy by year. The [AWS receipt](creditstress/evidence/aws-rows.json) records Athena results in that order following the year. The independent local equation matched all four counts exactly and the annual floating-point outputs within 1e-10 relative and 1e-12 absolute tolerance. Only aggregates were reconciled across environments. This is separate from per-row validation on the local Spark and HTTP paths.

EMR reported 0.066 vCPU-hours. Athena scanned 226 bytes of summary data. Terraform destroyed eight resources and the state check was empty. The temporary access stack is managed separately. The local launcher `python aws_check.py ../../lake/features --live` now sends individual feature rows. It creates billable resources and requires an authorized AWS account and data transfer.

## First cloud check with grouped scores

I ran the aggregation on EMR Serverless using grouped scores and principal totals for 1,270,605 loans. I rounded the model logits locally before grouping. Spark converted each rounded logit back to a probability. Athena read the resulting Parquet file through Glue.

For each year from 2015 through 2018, loan counts matched exactly. Mean probability and the loss proxy matched the local calculation within a relative tolerance of 1e-10 and an absolute tolerance of 1e-12. Both calculations use the rounded inputs. The [local comparison](creditstress/evidence/cloud-local.json) measures the separate effect of rounding.

The [AWS results](creditstress/evidence/aws.json) list year, loan count, mean probability and loss proxy in that order. EMR reported 0.064 vCPU-hours. Athena scanned 232 bytes for the four summary rows. Terraform removed all eight resources and reported empty state. Model training and the five-way speed comparison ran locally.

The Terraform files define a temporary private bucket, a capped EMR Serverless application, a Glue table and an Athena workgroup. The separate access.yaml template creates temporary permissions for creditstress-runner and a service role. It requires account-owner review. Use a dedicated account without unrelated resources matching the project prefixes. The AWS runner requires an authenticated creditstress profile, AWS CLI v2 and Terraform on PATH. It refuses root, creates fresh state, submits one job with a 10-minute timeout, and attempts teardown in a finally block. A hard interruption may require manual teardown using terraform -chdir=tracking/aws-RUN_ID destroy in the printed state directory. Remove the separately created access stack after teardown. These controls do not guarantee a billing cap.
