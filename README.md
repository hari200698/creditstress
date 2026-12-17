# CreditStress

I used Lending Club data to look at a question that came up while checking my first model. **How did I predict too few charge-offs and still overestimate losses by $36.6 million?**

[Read the notebook](notebooks/where_the_loss_estimate_went_wrong.ipynb) · [Data and methods](METHODS.md) · [Backtest code](creditstress/audit.py)

## Scoring the same loans five ways

[Benchmark and execution notes](PLATFORM.md) compare Python, NumPy, HTTP, Spark SQL and a Pandas UDF. Spark SQL was 7.87x faster than the UDF on the largest local batch. NumPy was fastest overall.

I also checked the annual results on AWS. An EMR Serverless job aggregated grouped scores for 1,270,605 loans. [Athena results](creditstress/evidence/aws.json) matched the local counts, mean probabilities and loss estimates for all four years.

## Where the estimate went wrong

For 283,024 loans issued in 2015, I predicted a 14.16% charge-off rate. The actual rate was 14.89%. I expected the model to underestimate losses too.

![Predicted and observed charge-offs by risk decile alongside the dollar error in each group](notebooks/deciles.png)

The model underestimated losses in the two highest-risk groups. In the other eight groups, it overestimated them by enough to more than offset that difference.

I went back to the calculation and changed one input at a time.

| 2015 portfolio | Principal shortfall |
| --- | ---: |
| Model estimate | $303.50M |
| Use the actual charge-offs and keep the original severity assumption | $306.77M |
| Use the principal payments and recoveries in the data | $266.90M |

The biggest miss was **severity**, the share of funded principal lost on a loan that charged off. I had used 58.49% from the training data. The 2015 figure was 50.89%.

## Did a more complicated model help?

With the original charge-off predictions held fixed, XGBoost reduced the 2015 dollar error by $7.68M. I then refit the models for each year from 2012 through 2015. Each training set only included loans issued at least four years before the start of that year.

| Severity model | 2012 | 2013 | 2014 | 2015 |
| --- | ---: | ---: | ---: | ---: |
| Constant | $38.57M | $85.55M | $49.35M | $36.13M |
| Fractional logit | $36.26M | $90.85M | $53.57M | $34.57M |
| XGBoost | $38.57M | $89.55M | $50.51M | $40.65M |

These are absolute errors. The 2015 column uses a different training cutoff from the first experiment. I kept constant severity as my benchmark because the tree never beat it in the rolling comparisons.

The biggest limitation is the timing of the data. I can see how much was recovered by the end of the file, but I don't know how much had been recovered on each historical scoring date. I also used final 2014 outcomes when selecting the original model. I treat this as a retrospective study.

## Running it

The notebook has saved outputs and runs from the aggregate files in this repo. No Kaggle download is needed to inspect the results. I used Python 3.12.

~~~sh
python -m pip install -r creditstress/requirements.txt matplotlib jupyterlab
python -m jupyterlab notebooks/where_the_loss_estimate_went_wrong.ipynb
~~~

To run the tests and compare the local HTTP service with offline scoring, start at the repo root in a separate terminal.

~~~sh
cd creditstress
python -m pip install -r research.txt pyarrow psutil
python -m unittest -v
python parity.py
~~~

For a full rebuild, download the [Lending Club archive](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and leave it zipped. From the creditstress folder, supply the archive path and a new output directory.

~~~sh
python reproduce.py /path/to/archive.zip ../../creditstress-rebuilt --track
~~~

The rebuild fits the models, checks the saved results and records the experiments in a local MLflow file store. The raw loan records stay on your machine.

## Other files

- [study.py](creditstress/study.py) compares the severity models and checks TreeSHAP contributions.
- [replay.py](creditstress/replay.py) sent 1,270,605 loan records through the local scoring and monitoring endpoints in 128 batches. [The recorded run](creditstress/replay.json) matched offline predictions exactly.
- [serve.py](creditstress/serve.py) serves the original six-input logistic model. Run `python serve.py runs/real` from the creditstress folder, or use [the Docker setup](RUNNING.md).
- [compare.py](creditstress/compare.py) explores assumed unemployment shocks. The response to unemployment is an assumption, not an estimated economic relationship.
