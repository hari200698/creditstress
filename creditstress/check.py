"""Deterministic integration test only. No real borrowers."""

import json, threading, sys, zipfile
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import numpy as np
import pandas as pd
from risk import FIELDS, sigmoid, train, score, metrics
from serve import service

root = Path("fixture")
root.mkdir(exist_ok=True)
rng = np.random.default_rng(76)
n = 24000
rate = rng.uniform(5, 26, n)
fico = rng.integers(600, 820, n)
bad = rng.random(n) < sigmoid(-2 + 0.15 * (rate - 13) - 0.009 * (fico - 700))
amt = rng.integers(1000, 35000, n)
d = pd.DataFrame(
    dict(
        loan_amnt=amt,
        annual_inc=rng.integers(20000, 170000, n),
        fico_range_low=fico,
        dti=rng.uniform(0, 40, n),
        int_rate=rate,
        inq_last_6mths=rng.integers(0, 6, n),
        id=np.arange(n),
        issue_d=np.repeat(["Jan-2009", "Feb-2014", "Mar-2015"], n // 3),
        term=" 36 months",
        loan_status=np.where(bad, "Charged Off", "Fully Paid"),
        funded_amnt=amt,
        total_rec_prncp=np.where(bad, amt * 0.35, amt),
        recoveries=np.where(bad, amt * 0.08, 0),
    )
)
archive = root / "test.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("accepted.csv", d.to_csv(index=False))
report = train(archive, root, True)
assert report["passed"] and report["test"]["rows"] == 8000
assert np.all(np.diff(list(report["loss_by_odds_multiplier"].values())) > 0)
m = json.loads((root / "model.json").read_text())
assert np.allclose(score(m, d), score(m, d.assign(recoveries=999999)))
assert metrics(np.array([0, 1]), np.array([0.5, 0.5]))["auc"] == 0.5
server = service(root, 0)
threading.Thread(target=server.serve_forever, daemon=True).start()


def call(route, rows=None):
    data = None if rows is None else json.dumps(rows).encode()
    with urlopen(
        Request("http://127.0.0.1:" + str(server.server_port) + "/" + route, data),
        timeout=5,
    ) as res:
        return json.load(res)


try:
    assert call("health")["source"] == "FIXTURE"
    batch = d[FIELDS].tail(8000)
    assert np.allclose(call("score", batch.to_dict("records"))["pd"], score(m, batch))
    assert "dti" in call("monitor", batch.assign(dti=60).to_dict("records"))["review"]
    try:
        call("score", [{"recoveries": 50}])
        raise AssertionError("invalid request accepted")
    except HTTPError as err:
        assert err.code == 400
finally:
    server.shutdown()
    server.server_close()
print(
    "PASS: ingestion, holdout, stress, leakage, ties, health, 8000-score parity, drift, rejection"
)
