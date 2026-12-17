"""Fixed-specification, retrospective challenger evaluation. Does not change serving."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from risk import score
from audit import matrix, estimate, evaluate, shortfall, EXTRA, FIELDS, read, sigmoid

OUT = Path("study")
CONFIG = dict(
    max_depth=3,
    eta=0.06,
    min_child_weight=10,
    reg_lambda=10,
    tree_method="hist",
    seed=42,
    nthread=3,
)
ROUNDS = 80


def ridge_fraction(a, y, weights, b, penalty=20):
    """Logistic conditional mean, weighted by funded amount. No clipping of targets."""
    mu, scale = a.mean(0), a.std(0).clip(1e-6)
    x = np.column_stack([np.ones(len(a)), ((a - mu) / scale).clip(-6, 6)])
    beta = np.zeros(x.shape[1])
    reg = np.diag([0] + [penalty] * (x.shape[1] - 1))
    for _ in range(60):
        p = sigmoid(x @ beta)
        h = (x.T * (weights * p * (1 - p))) @ x + reg
        step = np.linalg.solve(h, x.T @ (weights * (p - y)) + reg @ beta)
        beta -= step
        if abs(step).max() < 1e-8:
            return sigmoid(beta[0] + ((b - mu) / scale).clip(-6, 6) @ beta[1:])
    raise ArithmeticError("Fractional regression failed")


def trees(a, y, b, kind, weights=None):
    # Keep native missing-value handling. Use the same splits and inputs for both tree tasks.
    params = dict(
        CONFIG, objective="binary:logistic" if kind == "pd" else "reg:logistic"
    )
    data = xgb.DMatrix(a, label=y, weight=weights, nthread=3)
    model = xgb.train(params, data, num_boost_round=ROUNDS)
    pred = model.inplace_predict(b).astype(float)
    sample = b.sample(n=min(2000, len(b)), random_state=42)
    dm = xgb.DMatrix(sample, nthread=3)
    shap = model.predict(dm, pred_contribs=True)
    np.testing.assert_allclose(
        shap.sum(1), model.predict(dm, output_margin=True), atol=1e-5
    )
    importance = dict(
        zip(b.columns, np.abs(shap[:, :-1]).mean(0).astype(float).tolist())
    )
    return model, pred, importance


def paired_months(delta, dates, seed, amount):
    sums = (
        pd.DataFrame({"delta": delta, "month": dates.to_numpy()})
        .groupby("month")
        .delta.sum()
    )
    assert len(sums) == 12
    draws = np.random.default_rng(seed).integers(0, 12, (5000, 12))
    denom = (
        pd.Series(amount, index=dates.to_numpy())
        .groupby(level=0)
        .sum()
        .to_numpy()[draws]
        .sum(1)
    )
    return np.quantile(sums.to_numpy()[draws].sum(1) / denom, [0.025, 0.975]).tolist()


def fold(d, x, yr, original=None):
    cutoff = pd.Timestamp(yr, 1, 1)
    tr = d[(d.issued <= cutoff - pd.DateOffset(months=48)) & (d.paid < cutoff)]
    if original is not None:
        tr = d[d.year <= 2009]
    te = d[d.year == yr]
    a, b = x.loc[tr.index], x.loc[te.index]
    y, z = tr.bad.to_numpy(), te.bad.to_numpy()
    if original is None:
        core = estimate(a, b, FIELDS, y)
        classifier, tree, imp = trees(a, y, b, "pd")
    else:
        core = score(original, te)
    bad = tr[tr.bad == 1]
    exposure = bad.funded_amnt.to_numpy()
    target = shortfall(bad).to_numpy() / exposure
    assert np.isfinite(target).all() and target.min() >= 0 and target.max() <= 1
    weights = exposure / exposure.mean()
    u = a.loc[bad.index]
    severity_model, boost, imp_s = trees(u, target, b, "severity", weights)
    frac = ridge_fraction(u[FIELDS].to_numpy(), target, weights, b[FIELDS].to_numpy())
    sev = dict(
        constant=np.full(len(te), np.average(target, weights=weights)),
        fractional=frac,
        xgb=boost,
    )
    observed = shortfall(te).to_numpy()
    amt = te.funded_amnt.to_numpy()
    idx = z == 1
    losses = {}
    for name, s in sev.items():
        residual = s[idx] - observed[idx] / amt[idx]
        weighted = amt[idx] * residual**2
        base = amt[idx] * (sev["constant"][idx] - observed[idx] / amt[idx]) ** 2
        forecast = amt * core * s
        losses[name] = dict(
            weighted_rmse=float(np.sqrt(weighted.sum() / amt[idx].sum())),
            weighted_mae=float(np.average(abs(residual), weights=amt[idx])),
            mse_delta_range=paired_months(
                weighted - base, te.issued[idx], yr, amt[idx]
            ),
            estimate=float(forecast.sum()),
            signed_error=float(forecast.sum() - observed.sum()),
            conditional_error=float(amt[idx] @ residual),
        )
    if original is not None:
        return dict(training_chargeoffs=len(bad), severity=losses)
    if yr == 2015:
        for task, model in [("pd", classifier), ("severity", severity_model)]:
            model.save_model(OUT / (task + ".ubj"))
            loaded = xgb.Booster()
            loaded.load_model(OUT / (task + ".ubj"))
            np.testing.assert_allclose(
                loaded.inplace_predict(b), model.inplace_predict(b)
            )
    return dict(
        train=len(tr),
        training_chargeoffs=len(bad),
        test=len(te),
        test_chargeoffs=int(z.sum()),
        observed=float(observed.sum()),
        core=evaluate(z, core),
        tree=evaluate(z, tree),
        severity=losses,
        mean_abs_shap=dict(pd=imp, severity=imp_s),
    )


def decisions(folds):
    gate = {}
    for name in ["fractional", "xgb"]:
        pairs = [
            (f["severity"][name], f["severity"]["constant"]) for f in folds.values()
        ]
        wins = sum(a["weighted_rmse"] < b["weighted_rmse"] - 1e-7 for a, b in pairs)
        better = sum(
            abs(a["signed_error"]) < abs(b["signed_error"]) - 1.0 for a, b in pairs
        )
        gate[name] = dict(
            rmse_wins=wins,
            dollar_wins=better,
            advance_to_review=wins >= 3
            and better >= 3
            and abs(pairs[-1][0]["signed_error"]) < abs(pairs[-1][1]["signed_error"]),
        )
    auc = sum(f["tree"]["auc"] > f["core"]["auc"] for f in folds.values())
    brier = sum(f["tree"]["brier"] < f["core"]["brier"] for f in folds.values())
    gate["pd_tree"] = dict(
        auc_wins=auc, brier_wins=brier, advance_to_review=auc >= 3 and brier >= 3
    )
    return gate


def run(raw):
    OUT.mkdir(exist_ok=True)
    ok = raw[FIELDS].notna().all(axis=1) & raw.dti.ge(0) & raw.annual_inc.ge(0)
    d = raw[
        ok & raw.loan_status.isin(["Fully Paid", "Charged Off"]) & (raw.year <= 2015)
    ].copy()
    assert d.id.notna().all() and not d.id.astype(str).duplicated().any()
    d["issued"] = pd.to_datetime(d.issue_d, format="%b-%Y")
    d["paid"] = pd.to_datetime(d.last_pymnt_d, format="%b-%Y", errors="coerce")
    d["bad"] = d.loan_status.eq("Charged Off").astype(int)
    x = matrix(d)
    audit = json.loads(Path("audit.json").read_text())
    folds = {}
    for yr in range(2012, 2016):
        f = fold(d, x, yr)
        ref = audit["folds"][str(yr)]
        assert (f["train"], f["test"]) == (ref["train"], ref["test"])
        np.testing.assert_allclose(
            f["severity"]["constant"]["estimate"], ref["shortfall"]["predicted"]["core"]
        )
        np.testing.assert_allclose(f["core"]["auc"], ref["models"]["core"]["auc"])
        folds[yr] = f
    original = json.loads(Path("runs/real/model.json").read_text())
    frozen = fold(d, x, 2015, original)
    np.testing.assert_allclose(
        frozen["severity"]["constant"]["estimate"], audit["original"]["estimated"]
    )
    results = dict(
        frozen=frozen,
        version=xgb.__version__,
        config=CONFIG,
        rounds=ROUNDS,
        folds=folds,
        gates=decisions(folds),
    )
    (OUT / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(results["gates"])


if __name__ == "__main__":
    run(read(sys.argv[1], extra=EXTRA))
