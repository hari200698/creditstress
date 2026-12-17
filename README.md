# CreditStress

I used Lending Club data to look at a question that came up while checking my first model. **How did I predict too few charge-offs and still overestimate losses by $36.6 million?**

[Read the notebook](notebooks/where_the_loss_estimate_went_wrong.ipynb) · [Data and methods](METHODS.md) · [Backtest code](creditstress/audit.py)

## The 2015 estimate

The original model predicted a 14.16% charge-off rate on 283,024 resolved, complete 36-month loans. The observed rate was 14.89%. The same frozen model overpredicted charge-offs in each year from 2010 through 2014. Of 283,173 loans issued in 2015, 147 were unresolved and two lacked complete inputs.

![Charge-off rates and signed dollar errors by risk decile](notebooks/deciles.png)

The model underestimated shortfalls in the two highest-risk groups. The other eight groups more than offset them. The lowest decile had 6.2% predicted versus 3.9% observed charge-offs. In the highest decile the figures were 27.5% and 31.0%. The small portfolio-level charge-off error hides both misses. Here is what happens when I replace one assumption at a time.

| Frozen 2015 calculation | Principal shortfall |
|---|---:|
| Original forecast | $303.50M |
| Use actual charge-offs at the training shortfall fraction | $306.77M |
| Use reported principal payments and recoveries | $266.90M |

Replacing charge-off predictions added $3.27M, about 1% of the forecast. Changing the fraction lost subtracted $39.87M. This decomposition depends on replacement order.

On charged-off loans the unpaid share of original principal fell from 64.16% in training to 58.52% in 2015. Recoveries capped at remaining principal rose from 5.67% to 7.63% of original principal. Together these figures explain the decline in shortfall from 58.49% to 50.89%. Payment timing, recovery windows and borrower mix can all affect these figures. The snapshot cannot isolate collections performance or measure exposure on the exact date of default.

## When two errors cancel

I repeated the study with a fixed penalty per observation and a four-year training gap. The table shows **estimated minus observed shortfall**, in millions, for the revised 2015 refit. The original model above used a different cutoff and hindsight to choose its penalty.

| Shortfall model | Weighted RMSE on charge-offs | Using actual charge-offs | Using predicted probabilities |
|---|---:|---:|---:|
| Constant | 0.23338 | +$27.85M | −$34.68M |
| Fractional logit | 0.23121 | +$30.22M | −$32.53M |
| XGBoost | 0.23249 | +$23.85M | −$38.15M |

Fractional logit had the smallest individual error. XGBoost came closest in dollars on actual charge-offs. Both lagged the constant on individual error in the preceding two years. The 2012 tree made zero splits. I use the constant as a reference because it is easy to interpret. No single model won consistently.

The strongest sensitivity was the training population. The 2007–09 archive included 1,748 loans outside the credit policy, of which 1,719 passed the input filters. Their charge-off rate was 28.39%, versus 13.57% in the retained group. Including eligible out-of-policy loans across training years shrank the 2015 constant portfolio miss to −$4.08M while increasing its conditional error to +$36.00M. A smaller total error hid a worse estimate on charged-off loans.

Issued interest rate alone reached 0.6784 AUC against 0.6844 for all six features. The same model without rate reached 0.6361. The results apply to accepted loans after pricing.

[Revised results](creditstress/study/reassessment.json) · [Original comparisons](creditstress/study/results.json) · [Review and limitations](REVIEW.md)

## Scoring and validation

[Execution notes](PLATFORM.md) cover Spark SQL, Python, NumPy, HTTP and a Pandas UDF. The local registry test promoted a different set of coefficients, rejected a later candidate and verified rollback across 283,024 predictions. The Docker service remains pinned to the original model.

I scored 1,270,605 individual rows with Spark SQL on EMR Serverless. The [four annual summaries read by Athena](creditstress/evidence/aws-rows.json) matched an independent local calculation. The earlier grouped-score experiment is documented separately.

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
- [replay.py](creditstress/replay.py) sent 1,270,605 loan records through the local scoring and monitoring endpoints in 128 batches. [The recorded run](creditstress/replay.json) matched an independent scoring equation within 1e-12.
- [serve.py](creditstress/serve.py) serves the original six-input logistic model. Run `python serve.py runs/real` from the creditstress folder, or use [the Docker setup](RUNNING.md).
- [compare.py](creditstress/compare.py) varies charge-off odds and shortfall fractions independently.

## Rights

I have not granted a reuse license for the original code or documentation in this repository. The dataset and third-party software remain subject to their respective terms.
