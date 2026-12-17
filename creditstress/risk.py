"""Lending Club cohort study. All features must be available at issuance."""

import json, sys, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

FIELDS = [
    "loan_amnt",
    "annual_inc",
    "fico_range_low",
    "dti",
    "int_rate",
    "inq_last_6mths",
]
META = [
    "issue_d",
    "loan_status",
    "term",
    "total_rec_prncp",
    "recoveries",
    "funded_amnt",
    "id",
]


def read(path, extra=()):
    def parse(stream):
        for chunk in pd.read_csv(
            stream,
            usecols=FIELDS + META + list(extra),
            chunksize=50000,
            low_memory=False,
        ):
            years = pd.to_datetime(
                chunk.issue_d, format="%b-%Y", errors="coerce"
            ).dt.year
            keep = years.between(2007, 2018) & chunk.term.astype(str).str.strip().eq(
                "36 months"
            )
            yield chunk.assign(year=years)[keep]

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [
                n
                for n in z.namelist()
                if "accepted" in n.lower() and n.endswith(".csv")
            ]
            if len(names) != 1:
                raise ValueError("Expected one accepted loans CSV")
            with z.open(names[0]) as f:
                return pd.concat(parse(f), ignore_index=True)
    return pd.concat(parse(path), ignore_index=True)


def features(df):
    x = df[FIELDS].astype(float).to_numpy(copy=True)
    if (
        not np.isfinite(x).all()
        or (x[:, 0] <= 0).any()
        or (x[:, 1] < 0).any()
        or ((x[:, 2] < 300) | (x[:, 2] > 850)).any()
        or (x[:, 3:] < 0).any()
        or (x[:, 4] > 100).any()
    ):
        raise ValueError("Invalid feature values")
    x[:, :2] = np.log1p(x[:, :2])
    return x


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def fit(x, y, penalty):
    a = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(a.shape[1])
    reg = np.eye(len(w)) * penalty
    reg[0, 0] = 0
    for _ in range(50):
        p = sigmoid(a @ w)
        h = (a.T * (p * (1 - p))) @ a + reg
        step = np.linalg.solve(h, a.T @ (p - y) + reg @ w)
        w -= step
        if np.max(abs(step)) < 1e-7:
            return w.tolist()
    raise ValueError("No convergence")


def score(model, df):
    x = (features(df) - model["mean"]) / model["scale"]
    w = model["weights"]
    return sigmoid(w[0] + x @ w[1:])


def evaluation_fingerprint(frame, labels):
    """SHA-256 of the evaluation cohort: IDs, outcome labels and the six inputs, sorted by ID."""
    table = pd.DataFrame({"id": frame["id"].astype(str).to_numpy(),
                          "bad": np.asarray(labels).astype(int)})
    for k in FIELDS:
        table[k] = frame[k].astype(float).to_numpy()
    if table.id.duplicated().any():
        raise ValueError("Duplicate evaluation IDs")
    table = table.sort_values("id", kind="stable")
    return hashlib.sha256(table.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def metrics(y, p):
    n = y.sum()
    if n == 0 or n == len(y):
        raise ValueError("Both classes required")
    ranks = pd.Series(p).rank().to_numpy()
    return dict(
        rows=len(y),
        auc=float((ranks @ y - n * (n + 1) / 2) / (n * (len(y) - n))),
        brier=float(np.mean((p - y) ** 2)),
        predicted=float(p.mean()),
        observed=float(y.mean()),
    )


def distribution(v, cuts):
    counts = (
        np.bincount(np.searchsorted(cuts, v, side="right"), minlength=len(cuts) + 1)
        + 0.5
    )
    return counts / counts.sum()


def monitor(m, df):
    p = score(m, df)
    psi = {}
    for key, (cuts, base) in m["reference"].items():
        current = distribution(p if key == "score" else df[key].astype(float), cuts)
        psi[key] = float(((current - base) * np.log(current / base)).sum())
    return dict(
        rows=len(df),
        psi=psi,
        review=[k for k, v in psi.items() if v >= 0.2],
        mean_pd=float(p.mean()),
        loss_proxy=float(p @ (df.get("funded_amnt", df.loan_amnt).astype(float) * m["severity"])),
    )


def train(path, out, fixture=False):
    d = read(path)
    watch = d[d.year >= 2016].copy()
    for k in FIELDS:
        watch[k] = pd.to_numeric(watch[k].astype(str).str.rstrip("%"), errors="coerce")
    raw_watch = len(watch)
    watch = watch.dropna(subset=FIELDS)
    watch = watch[(watch.dti >= 0) & (watch.annual_inc >= 0)]
    d = d[d.year <= 2015].copy()
    initial = len(d)
    d = d[d.loan_status.isin(["Fully Paid", "Charged Off"])].copy()
    for k in FIELDS + META[3:6]:
        d[k] = pd.to_numeric(d[k].astype(str).str.rstrip("%"), errors="coerce")
    d = d.dropna(subset=FIELDS + ["id"])
    d = d[(d.dti >= 0) & (d.annual_inc >= 0)]
    if d.id.astype(str).duplicated().any():
        raise ValueError("Duplicate loan IDs")
    d["target"] = d.loan_status.eq("Charged Off").astype(int)
    # Allow four years after last training vintage before validation.
    tr, va, te = [d.loc[ix] for ix in (d.year <= 2009, d.year == 2014, d.year == 2015)]
    x = features(tr)
    mean, scale = x.mean(0), x.std(0).clip(1e-6)
    bad = tr[tr.target.eq(1)].dropna(subset=META[3:6])
    if bad.empty or bad.funded_amnt.sum() <= 0:
        raise ValueError("Missing loss observations")
    loss = (bad.funded_amnt - bad.total_rec_prncp - bad.recoveries).clip(lower=0)
    m = dict(
        source="FIXTURE" if fixture else "USER CSV",
        mean=mean.tolist(),
        scale=scale.tolist(),
        severity=float(loss.sum() / bad.funded_amnt.sum()),
        features=FIELDS,
    )
    candidates = []
    for penalty in (1, 20, 100):
        w = fit((x - mean) / scale, tr.target.to_numpy(), penalty)
        result = metrics(va.target.to_numpy(), score(dict(m, weights=w), va))
        candidates.append(dict(penalty=penalty, weights=w, **result))
    best = min(candidates, key=lambda r: r["brier"])
    m.update(weights=best["weights"], reference={})
    for k in FIELDS + ["score"]:
        v = score(m, tr) if k == "score" else tr[k]
        cuts = np.unique(np.quantile(v, np.arange(1, 10) / 10)).tolist()
        m["reference"][k] = [cuts, distribution(v, cuts).tolist()]
    m["version"] = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[
        :12
    ]
    p = score(m, te)
    test = metrics(te.target.to_numpy(), p)
    baseline = float(np.mean((te.target - tr.target.mean()) ** 2))
    passed = bool(test["auc"] > 0.5 and test["brier"] < baseline)
    scenarios = {
        str(mult): float(
            sigmoid(np.log(p / (1 - p)) + np.log(mult))
            @ te.funded_amnt.to_numpy()
            * m["severity"]
        )
        for mult in [1, 1.5, 2]
    }
    def chronological(frame):
        period = pd.to_datetime(frame.issue_d, format="%b-%Y").dt.strftime("%Y-%m")
        return {k: monitor(m,g) for k,g in frame.groupby(period)}

    changes = {}
    prior = None
    for yr, frame in watch.groupby("year"):
        if prior is not None:
            recent = {}
            for key,(cuts,_) in m["reference"].items():
                values = score(m,prior) if key=="score" else prior[key].astype(float)
                recent[key] = [cuts, distribution(values,cuts)]
            changes[str(int(yr))] = monitor(dict(m,reference=recent),frame)
        prior = frame
    report = dict(
        versus_previous_year=changes,
        evaluation=evaluation_fingerprint(te, te.target),
        source=m["source"],
        version=m["version"],
        eligible_term_year=initial,
        excluded=initial - len(d),
        train_rows=len(tr),
        validation=candidates,
        selected=best["penalty"],
        test=test,
        constant_brier=baseline,
        passed=passed,
        monitor=monitor(m, te),
        loss_by_odds_multiplier=scenarios,
        later_rows=raw_watch,
        later_complete=len(watch),
        drift_by_year={str(int(k)): monitor(m, g) for k, g in watch.groupby("year")},
        drift_by_month=chronological(watch),
        historical={
            str(int(k)): dict(monitor(m, g), observed=float(g.target.mean()))
            for k, g in d.groupby("year")
        },
        monthly=chronological(te),
    )
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    for key, value in [("report", report), ("model", m)]:
        (out / (key + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False))
    print(m["source"], test, "Gate", passed)
    return report


if __name__ == "__main__":
    train(sys.argv[1], sys.argv[2])
