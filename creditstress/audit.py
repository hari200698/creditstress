"""Expanding vintage backtest and independent snapshot reconciliation."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from risk import FIELDS, META, features, fit, metrics, read, score, sigmoid

EXTRA = [
    "last_pymnt_d",
    "revol_util",
    "delinq_2yrs",
    "open_acc",
    "total_acc",
    "pub_rec",
    "earliest_cr_line",
    "purpose",
    "home_ownership",
    "installment",
]


def matrix(d):
    # No repayment or status fields. Impute added variables inside each fold.
    x = pd.DataFrame(features(d), columns=FIELDS, index=d.index)
    x["revol_util"] = pd.to_numeric(d.revol_util, errors="coerce").clip(0, 150)
    x["missing_revol"] = x.revol_util.isna().astype(float)
    x["log_payment_burden"] = np.log1p(
        12 * d.installment / d.annual_inc.clip(lower=1000)
    )
    x["open_share"] = d.open_acc / d.total_acc.clip(lower=1)
    x["delinq"] = d.delinq_2yrs.clip(0, 4)
    x["public_record"] = (d.pub_rec > 0).astype(float)
    first = pd.to_datetime(d.earliest_cr_line, format="%b-%Y", errors="coerce")
    x["history"] = np.log1p(((d.issued - first).dt.days / 365.25).clip(0, 80))
    x["rent"] = d.home_ownership.eq("RENT").astype(float)
    x["consolidation"] = d.purpose.eq("debt_consolidation").astype(float)
    x["revolving"] = d.purpose.eq("credit_card").astype(float)
    return x


def estimate(a, b, cols, y, penalty=20):
    med = a[cols].median().fillna(0)
    x = a[cols].fillna(med).to_numpy()
    v = b[cols].fillna(med).to_numpy()
    mu, sd = x.mean(0), x.std(0).clip(1e-6)
    w = fit(((x - mu) / sd).clip(-6, 6), y, penalty)
    return sigmoid(w[0] + ((v - mu) / sd).clip(-6, 6) @ w[1:])


def evaluate(y, p):
    r = metrics(y, p)
    logit = np.log(p / (1 - p))
    intercept, slope = fit(logit[:, None], y, 0)
    ordered = np.argsort(-p, kind="stable")
    top = ordered[: int(np.ceil(len(y) / 10))]
    r.update(
        slope=slope,
        intercept=intercept,
        top_decile_capture=float(y[top].sum() / y.sum()),
        log_loss=float(np.logaddexp(0, logit).mean() - np.mean(y * logit)),
    )
    return r


def shortfall(g):
    cols = ["funded_amnt", "total_rec_prncp", "recoveries"]
    if g[cols].isna().any().any():
        raise ValueError("Incomplete principal reconciliation")
    return (g.funded_amnt - g.total_rec_prncp - g.recoveries).clip(lower=0) * g.bad


def run(raw):
    if raw.id.isna().any() or raw.id.astype(str).duplicated().any():
        raise ValueError("Nonunique or null loan id")
    report = dict(records=len(raw), cohorts={}, folds={})
    resolved = raw.loan_status.isin(["Fully Paid", "Charged Off"])
    complete = raw[FIELDS].notna().all(axis=1) & raw.dti.ge(0) & raw.annual_inc.ge(0)
    for yr, g in raw.groupby("year"):
        report["cohorts"][int(yr)] = dict(
            total=len(g),
            complete=int(complete[g.index].sum()),
            resolved_complete=int((resolved[g.index] & complete[g.index]).sum()),
            status=g.loan_status.value_counts().to_dict(),
        )
    d = raw[resolved & complete & (raw.year <= 2015)].copy()
    d["issued"] = pd.to_datetime(d.issue_d, format="%b-%Y")
    d["paid"] = pd.to_datetime(d.last_pymnt_d, format="%b-%Y", errors="coerce")
    d["bad"] = d.loan_status.eq("Charged Off").astype(int)
    x = matrix(d)
    specs = {
        "price": ["int_rate"],
        "core": FIELDS,
        "expanded": list(x),
        "no_rate": [k for k in x if k != "int_rate"],
    }
    report["inputs"] = specs
    for yr in range(2012, 2016):
        cutoff = pd.Timestamp(yr, 1, 1)
        eligible = d[d.issued <= cutoff - pd.DateOffset(months=48)]
        tr = eligible[eligible.paid < cutoff]
        te = d[d.year == yr]
        assert tr.issued.max() + pd.DateOffset(months=48) <= te.issued.min()
        y = te.bad.to_numpy()
        preds = {
            k: estimate(x.loc[tr.index], x.loc[te.index], cols, tr.bad.to_numpy())
            for k, cols in specs.items()
        }
        fold = dict(
            train=len(tr),
            latest=str(tr.issued.max().date()),
            last_payment_exclusions=len(eligible) - len(tr),
            unknown_last_payment=int(eligible.paid.isna().sum()),
            test=len(te),
            base_brier=float(np.mean((y - tr.bad.mean()) ** 2)),
            models={k: evaluate(y, p) for k, p in preds.items()},
        )
        # Paired resampling of issue months, preserving loan counts within each sampled month.
        diff = (preds["expanded"] - y) ** 2 - (preds["core"] - y) ** 2
        by = pd.Series(diff, index=te.index).groupby(te.issued).agg(["sum", "size"])
        draws = np.random.default_rng(yr).integers(0, len(by), (5000, len(by)))
        boot = by["sum"].to_numpy()[draws].sum(1) / by["size"].to_numpy()[draws].sum(1)
        fold["brier_delta"] = float(diff.mean())
        fold["month_resampling_range"] = np.quantile(boot, [0.025, 0.975]).tolist()
        # Snapshot recoveries are final-to-file, so severity is an ex-post diagnostic.
        severity = shortfall(tr).sum() / tr.loc[tr.bad == 1, "funded_amnt"].sum()
        dollars = te.funded_amnt.to_numpy()
        fold["shortfall"] = dict(
            severity=float(severity),
            observed=float(shortfall(te).sum()),
            predicted={k: float(p @ dollars * severity) for k, p in preds.items()},
        )
        report["folds"][yr] = fold
        print(
            yr,
            len(tr),
            len(te),
            {k: round(v["auc"], 4) for k, v in fold["models"].items()},
            fold["brier_delta"],
            fold["month_resampling_range"],
        )
    te = d[d.year == 2015]
    y = te.bad.to_numpy()
    m = json.loads(Path("runs/real/model.json").read_text())
    prior = json.loads(Path("runs/real/report.json").read_text())
    p = score(m, te)
    r = evaluate(y, p)
    for k, v in prior["test"].items():
        np.testing.assert_allclose(r[k], v, rtol=1e-10)
    amount = te.funded_amnt.to_numpy()
    actual = shortfall(te).to_numpy()
    estimate_loss = p * amount * m["severity"]
    bins = []
    for i, idx in enumerate(np.array_split(np.argsort(p), 10), 1):
        bins.append(
            dict(
                decile=i,
                n=len(idx),
                pd=float(p[idx].mean()),
                rate=float(y[idx].mean()),
                expected=float(estimate_loss[idx].sum()),
                actual=float(actual[idx].sum()),
            )
        )
    remaining = raw[complete & ~resolved & raw.year.eq(2015)]
    report["original"] = dict(
        version=m["version"],
        metrics=r,
        deciles=bins,
        at_observed_chargeoffs=float(amount[y == 1].sum() * m["severity"]),
        exposure=float(amount.sum()),
        estimated=float(estimate_loss.sum()),
        actual=float(actual.sum()),
        realized_severity=float(actual.sum() / amount[y == 1].sum()),
        train_severity=m["severity"],
        unresolved=len(remaining),
        rate_bounds=[
            float((y.sum() + a) / (len(y) + len(remaining)))
            for a in (0, len(remaining))
        ],
    )
    Path("audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print({k: v for k, v in report["original"].items() if k != "deciles"})


if __name__ == "__main__":
    run(read(sys.argv[1], extra=EXTRA))
