"""Offline challenger and unemployment sensitivity. Never promotes automatically."""

from risk import FIELDS, features, read, fit, metrics, score, sigmoid
import json, sys
import numpy as np
import pandas as pd
from pathlib import Path


def evaluate(d):
    base = json.loads(Path("runs/real/model.json").read_text())
    d = d[(d.year <= 2015) & d.loan_status.isin(["Fully Paid", "Charged Off"])].copy()
    for k in FIELDS:
        d[k] = pd.to_numeric(d[k].astype(str).str.rstrip("%"), errors="coerce")
    d = d.dropna(subset=FIELDS + ["id"])
    d = d[(d.dti >= 0) & (d.annual_inc >= 0)].copy()
    u = pd.read_csv("unemployment.csv", index_col="month").unemployment.sort_index()
    assert u.index.tolist() == list(
        pd.period_range("2006-01", "2018-12", freq="M").astype(str)
    )
    months = pd.to_datetime(d.issue_d, format="%b-%Y").dt.to_period("M")
    d["lagged_rate"] = (months - 2).astype(str).map(u)
    assert d.lagged_rate.notna().all()
    d["bad"] = d.loan_status.eq("Charged Off").astype(int)
    tr = d[d.year <= 2012]
    val = d[d.year == 2013]
    x = features(tr)
    mu = x.mean(0)
    sd = x.std(0)
    candidates = []
    for penalty in [1, 20, 100]:
        w = fit((x - mu) / sd, tr.bad.to_numpy(), penalty)
        m = dict(mean=mu.tolist(), scale=sd.tolist(), weights=w)
        candidates.append(
            dict(model=m, penalty=penalty, **metrics(val.bad.to_numpy(), score(m, val)))
        )
    winner = min(candidates, key=lambda v: v["brier"])
    report = dict(
        training=len(tr),
        validation=candidates,
        selected=winner["penalty"],
        comparison={},
    )
    for year in [2014, 2015]:
        g = d[d.year == year]
        y = g.bad.to_numpy()
        report["comparison"][year] = dict(
            deployed=metrics(y, score(base, g)),
            challenger=metrics(y, score(winner["model"], g)),
        )
    # Assumed odds elasticity. Hold original severity and exposure fixed.
    p = score(base, g)
    amount = g.loan_amnt.to_numpy() * base["severity"]
    scenarios = []
    for shock in [0, 2, 4]:
        for elasticity in ([1] if shock == 0 else [1.05, 1.10, 1.20]):
            stressed = (g.lagged_rate + shock).clip(upper=100)
            shift = (stressed - g.lagged_rate).to_numpy() * np.log(elasticity)
            q = sigmoid(np.log(p / (1 - p)) + shift)
            scenarios.append(
                dict(
                    shock_pp=shock,
                    odds_factor_per_point=elasticity,
                    unemployment=float(stressed.mean()),
                    mean_pd=float(q.mean()),
                    loss_proxy=float(q @ amount),
                )
            )
    assert scenarios[-1]["loss_proxy"] > scenarios[0]["loss_proxy"]
    report["sensitivity"] = scenarios
    Path("comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(len(tr), report["comparison"], scenarios[0], scenarios[5])


if __name__ == "__main__":
    evaluate(read(sys.argv[1]))
