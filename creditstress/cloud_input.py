import json, sys
from pathlib import Path
import pandas as pd
import numpy as np
from bench import files
from risk import score, features


def build(root, output):
    model = json.loads(Path("runs/real/model.json").read_text())
    report = json.loads(Path("runs/real/report.json").read_text())
    expected_rows = report["test"]["rows"] + report["later_complete"]
    decimals = 3
    bound = 0.25 * 0.5 * 10**(-decimals) + 1e-12
    bins = []
    results = {}
    for yr, path in files(root):
        if yr < 2015:
            continue
        x = pd.read_parquet(path)
        if yr == 2015:
            x = x[x.resolved]
        m = ((features(x) - model["mean"]) / model["scale"]) @ model["weights"][
            1:
        ] + model["weights"][0]
        p = score(model, x)
        a = x.loan_amnt.to_numpy() * model["severity"]
        f = pd.DataFrame(
            dict(
                vintage=yr,
                margin=np.clip(m, -35, 35).round(decimals),
                principal_at_risk=a,
                n=1,
            )
        )
        b = f.groupby(["vintage", "margin"], as_index=False).sum()
        bins.append(b)
        q = 1 / (1 + np.exp(-b.margin))
        mean = float(q @ b.n / len(p))
        loss = float(q @ b.principal_at_risk)
        if abs(mean - p.mean()) > bound or abs(loss - p @ a) > a.sum() * bound:
            raise ArithmeticError("Rounding bound exceeded")
        results[yr] = dict(
            loans=len(x), mean_pd=mean, loss_proxy=loss, unrounded=float(p @ a)
        )
    if (
        set(results) != {2015, 2016, 2017, 2018}
        or sum(r["loans"] for r in results.values()) != expected_rows
    ):
        raise ValueError("Incorrect scoring population")
    output.mkdir(exist_ok=True, parents=True)
    pd.concat(bins, ignore_index=True).to_parquet(output / "bins.parquet", index=False)
    (output / "expected.json").write_text(json.dumps(results, indent=2))
    return results


def reconcile(expected, rows):
    if len(rows) != len(expected) or {str(r[0]) for r in rows} != set(expected):
        raise ValueError("Missing or duplicate vintage")
    for yr, n, p, loss in rows:
        ref = expected[str(yr)]
        if int(n) != ref["loans"]:
            raise ValueError("Count mismatch")
        np.testing.assert_allclose(
            [float(p), float(loss)],
            [ref["mean_pd"], ref["loss_proxy"]],
            rtol=1e-10,
            atol=1e-12,
            equal_nan=False,
        )


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
