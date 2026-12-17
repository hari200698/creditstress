"""Retrospective sensitivity analysis. Only aggregate statistics leave memory."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from audit import EXTRA, FIELDS, estimate, matrix, read, shortfall
from study import paired_months, ridge_fraction, trees
from risk import metrics

RATE = 0.002  # penalty on mean negative log likelihood, fixed across folds


def breakdown(frame):
    bad = frame[frame.bad == 1]
    amount = bad.funded_amnt.sum()
    balance = (bad.funded_amnt - bad.total_rec_prncp).clip(lower=0).sum()
    lost = shortfall(bad).sum()
    return dict(n=len(frame), charged=len(bad), funded_bad=float(amount),
                balance_share=float(balance / amount),
                recovery_share=float((balance - lost) / amount),
                shortfall_share=float(lost / amount))


def split(d, year):
    cutoff = pd.Timestamp(year, 1, 1)
    return d[(d.issued < cutoff - pd.DateOffset(months=48)) & (d.paid < cutoff)]


def analyze(d, x, year, include):
    tr = split(d if include else d[~d.outside], year)
    te = d[(d.year == year) & ~d.outside]
    a, b = x.loc[tr.index], x.loc[te.index]
    y, z = tr.bad.to_numpy(), te.bad.to_numpy()
    pd_results, probabilities = {}, {}
    for key, cols in [('rate', ['int_rate']), ('without_rate', [k for k in FIELDS if k != 'int_rate']), ('core', FIELDS)]:
        probabilities[key] = estimate(a, b, cols, y, RATE * len(y))
        pd_results[key] = metrics(z, probabilities[key])
    p = probabilities['core']  # portfolio errors use the six-input charge-off model
    bad = tr[tr.bad == 1]
    u = a.loc[bad.index]
    weights = bad.funded_amnt.to_numpy()
    target = shortfall(bad).to_numpy() / weights
    weights = weights / weights.mean()
    model, boost, _ = trees(u, target, b, 'severity', weights)
    split_count = int(sum(model.get_score(importance_type='weight').values()))
    predictions = dict(constant=np.full(len(b), np.average(target, weights=weights)),
                       fractional=ridge_fraction(u[FIELDS].to_numpy(), target, weights,
                                                 b[FIELDS].to_numpy(), RATE * len(u)),
                       xgb=boost)
    amt = te.funded_amnt.to_numpy()
    actual = shortfall(te).to_numpy()
    idx = z == 1
    w = amt[idx]
    losses = {}
    for name, s in predictions.items():
        error = s[idx] - actual[idx] / w
        squared = w * error**2
        if name == 'constant':
            reference = squared
        losses[name] = dict(rmse=float(np.sqrt(squared.sum()/w.sum())),
                            mse_delta_interval=paired_months(squared-reference, te.issued[idx], year, w),
                            conditional_error=float(w @ error),
                            portfolio_error=float((amt * p) @ s - actual.sum()))
    return dict(training=breakdown(tr), test=breakdown(te), pd=pd_results,
                tree_splits=split_count, losses=losses)


def run(raw):
    status = raw.loan_status.fillna('')
    resolved = status.str.split(':').str[-1].str.strip()
    good = raw[FIELDS].notna().all(axis=1) & raw.dti.ge(0) & raw.annual_inc.ge(0)
    d = raw[good & resolved.isin(['Fully Paid', 'Charged Off']) & (raw.year <= 2015)].copy()
    d['outside'] = status.loc[d.index].str.contains('credit policy', case=False)
    d['bad'] = resolved.loc[d.index].eq('Charged Off').astype(int)
    d['issued'] = pd.to_datetime(d.issue_d, format='%b-%Y')
    d['paid'] = pd.to_datetime(d.last_pymnt_d, format='%b-%Y', errors='coerce')
    x = matrix(d)
    early = d[d.year <= 2009]
    results = dict(penalty_rate=RATE, included=breakdown(early[~early.outside]),
                   excluded=breakdown(early[early.outside]), pooled=breakdown(early))
    for key, flag in [('standard', False), ('expanded_training', True)]:
        results[key] = {year: analyze(d,x,year,flag) for year in range(2012,2016)}
    Path('study').mkdir(exist_ok=True)
    Path('study/reassessment.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(results['included'], results['excluded'])


if __name__ == '__main__':
    run(read(sys.argv[1], extra=EXTRA))
