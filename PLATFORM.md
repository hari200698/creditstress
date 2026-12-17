# How I ran the same score five ways

I started with a six-feature logistic model. Could I translate it into Spark SQL without changing the probabilities? I ran each path once to warm it up, then timed three trials on the same shuffled inputs. Every timed result had to match the NumPy reference within 1e-12.

| Method | Median rows/s on 1,270,605 rows |
|---|---:|
| NumPy | 7,504,620 |
| Spark SQL | 2,114,955 |
| Scalar Python | 785,280 |
| Spark Pandas UDF | 268,765 |
| HTTP, batches of 10,000 | 163,743 |

Native SQL was 7.87 times as fast as the UDF on this laptop. NumPy won when the features fit in memory. Spark ran locally with two threads and four cached partitions. The enterprise-scale tradeoff remains an open question.

I included result collection and ordering checks for Spark, and JSON plus transport for HTTP. I excluded data loading, Spark startup, cache construction, and the final reference comparison. The service shared the benchmark process. RSS is sampled for the driver only and can miss short spikes. The JVM and worker memory are excluded. See [Python trials](creditstress/evidence/python.json) and [Spark trials](creditstress/evidence/spark.json).

## Reproduce

Use Java 21 and Python 3.11 for the Spark benchmark. My Windows Python 3.12 worker crashed on the UDF. The timing environment used PySpark 4.0.1, pandas 2.2.3, NumPy 2.2.6, PyArrow 20 and one OpenBLAS thread. In the creditstress directory run

~~~sh
python -m pip install -r platform.txt pandas==2.2.3 numpy==2.2.6 pyarrow==20.0.0
python build_features.py /path/to/archive.zip ../../lake
python bench.py ../../lake/features python
python bench.py ../../lake/features spark
python -m unittest test_platform
~~~

The importer streams the ZIP in chunks, strips known nonloan lines, and caches the projected columns by archive digest. Spark SQL filters the 2,260,668 accepted records. On my run the ID and feature check against pandas passed on all 1,608,719 eligible rows. The driver collects the projected features for exact comparison and Parquet publication. This step must fit in RAM. The manifest points to immutable annual files. A changed snapshot gets rescanned but only changed partitions are replaced. The benchmark uses resolved 2015 loans and complete 2016–18 records.

## Model lifecycle

The original service stays pinned to its file bundle. The optional local single-writer release controller uses the CreditStress-Benchmark registry, initialized by tracking.py. The commands in lifecycle.py are initialize, retrain ARCHIVE, rollback, batch FEATURES, schedule FEATURES, and serve. Schedule runs immediately and every 24 hours while the process remains open. No background task is installed.

The controller checks schema and artifact identity, AUC, Brier score, calibration gap, outcome rate and evaluation count. It refuses a different model without a Brier improvement. A same-model rebuild can produce another registry revision. Rollback restores a previous revision. Restart the service to load a changed alias. Reports include PSI and checksums. The batch cache is keyed by the model and partition hashes. The unit tests use a synthetic registry.

I also ran [an end-to-end check](creditstress/evidence/lifecycle.json) against the local MLflow file store. Retraining on the original archive produced revision 3. It passed the release checks on 283,024 held-out loans and became active. I checked every saved loan ID and probability against a fresh calculation for 1,270,605 rows, restored revision 1, and replayed the batch from cache. Both revisions had model ID `319d6a2a5149`. This verifies a reproducible rebuild and alias rollback. Switching between different model weights remains untested. The monitoring report flagged debt-to-income ratio and interest rate for review in every year.

To repeat from the creditstress directory with the benchmark active, run `python verify_lifecycle.py /path/to/archive.zip ../../lake`. This adds a registry revision, updates candidate and previous aliases, restores the active benchmark and writes the aggregate verification results. Use a dedicated local registry with no concurrent writers.

## Cloud check

I ran the aggregation on EMR Serverless using grouped scores and principal totals for 1,270,605 loans. I rounded the model logits locally before grouping. Spark converted each rounded logit back to a probability. Athena read the resulting Parquet file through Glue.

For each year from 2015 through 2018, loan counts matched exactly. Mean probability and the loss proxy matched the local calculation within a relative tolerance of 1e-10 and an absolute tolerance of 1e-12. Both calculations use the rounded inputs. The [local comparison](creditstress/evidence/cloud-local.json) measures the separate effect of rounding.

The [AWS results](creditstress/evidence/aws.json) list year, loan count, mean probability and loss proxy in that order. EMR reported 0.064 vCPU-hours. Athena scanned 232 bytes for the four summary rows. Terraform removed all eight resources and reported empty state. Model training and the five-way speed comparison ran locally.

The Terraform files define a temporary private bucket, a capped EMR Serverless application, a Glue table and an Athena workgroup. The separate access.yaml template creates temporary permissions for creditstress-runner and a service role. It requires account-owner review. Use a dedicated account without unrelated resources matching the project prefixes. The AWS runner requires an authenticated creditstress profile, AWS CLI v2 and Terraform on PATH. It refuses root, creates fresh state, submits one job with a 10-minute timeout, and attempts teardown in a finally block. A hard interruption may require manual teardown using terraform -chdir=tracking/aws-RUN_ID destroy in the printed state directory. Remove the separately created access stack after teardown. These controls do not guarantee a billing cap.
