"""Fixed-cutoff rebuild and explicit odds/shortfall sensitivity on 2015 loans."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from risk import FIELDS, features, read, fit, metrics, score, sigmoid, distribution, evaluation_fingerprint
from audit import shortfall
from reassessment import RATE, split


def prepare(raw):
    d = raw.loc[(raw.year <= 2015) & raw.loan_status.isin(["Fully Paid","Charged Off"])
                & raw[FIELDS].notna().all(axis=1) & raw.dti.ge(0) & raw.annual_inc.ge(0)].copy()
    d["issued"] = pd.to_datetime(d.issue_d,format="%b-%Y")
    d["paid"] = pd.to_datetime(d.last_pymnt_d,format="%b-%Y",errors="coerce")
    d["bad"] = d.loan_status.eq("Charged Off").astype(int)
    return d


def train_revision(d, end, price_only=False):
    if end > 2010:
        raise ValueError("Training window too recent for 2015")
    tr = split(d[d.year <= end], 2015)
    te = d[d.year == 2015].sort_values("id", key=lambda v:v.astype(str))
    if te.id.isna().any() or te.id.astype(str).duplicated().any():
        raise ValueError("Invalid evaluation IDs")
    x = features(tr)
    mu, sd = x.mean(0), x.std(0).clip(1e-6)
    standardized = (x-mu)/sd
    if price_only:
        standardized[:, [i for i,k in enumerate(FIELDS) if k != "int_rate"]] = 0
    w = fit(standardized,tr.bad.to_numpy(),RATE*len(tr))
    m = dict(source="USER CSV", features=FIELDS, mean=mu.tolist(),scale=sd.tolist(),
             weights=w,reference={},severity=float(shortfall(tr).sum()/tr.loc[tr.bad==1,"funded_amnt"].sum()))
    for k in FIELDS+["score"]:
        v = score(m,tr) if k == "score" else tr[k]
        cuts = np.unique(np.quantile(v,np.arange(1,10)/10)).tolist()
        m["reference"][k] = [cuts,distribution(v,cuts).tolist()]
    m["version"] = hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()[:12]
    test = metrics(te.bad.to_numpy(),score(m,te))
    baseline = float(np.mean((te.bad-tr.bad.mean())**2))
    fingerprint = evaluation_fingerprint(te, te.bad)
    report = dict(source=m["source"], version=m["version"], train_rows=len(tr), end=end,
                  evaluation=fingerprint,test=test,constant_brier=baseline,
                  passed=test["auc"]>0.5 and test["brier"]<baseline)
    return m, report


def evaluate(raw):
    d = prepare(raw)
    candidates = {}
    for year in (2009, 2010):
        _, report = train_revision(d, year)
        candidates[year] = report
    # Scenarios apply to the original served model, so the baseline equals the $303.50M forecast.
    base = json.loads(Path("runs/real/model.json").read_text())
    g = d[d.year == 2015]
    p = score(base, g)
    scenarios = []
    for odds in (1, 1.5, 2):
        q = sigmoid(np.log(p / (1 - p)) + np.log(odds))
        for shift in (-0.05, 0, 0.05):
            fraction = float(np.clip(base["severity"] + shift, 0, 1))
            scenarios.append(dict(odds_multiplier=odds, shortfall_fraction=fraction,
                                  loss_proxy=float(q @ g.funded_amnt * fraction)))
    result = dict(candidates=candidates,
                  sensitivity=dict(model=base["version"], loans=len(g), scenarios=scenarios))
    Path("comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(candidates)


if __name__=="__main__":
    evaluate(read(sys.argv[1],extra=["last_pymnt_d"]))
