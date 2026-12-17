"""Full local HTTP replay. Exports aggregate counters only."""

import json
import sys
import threading
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request
import numpy as np
from risk import FIELDS, read, monitor
from serve import service


def independent(model, batch):
    # Reconstruct the equation by named column, without the service feature pipeline.
    margin = np.full(len(batch), model["weights"][0], dtype=float)
    for i, key in enumerate(model["features"]):
        values = batch[key].to_numpy(dtype=float)
        if key in ("loan_amnt", "annual_inc"):
            values = np.log1p(values)
        margin += model["weights"][i+1] * ((values-model["mean"][i])/model["scale"][i])
    return np.exp(-np.logaddexp(0, -np.clip(margin, -35, 35)))


def replay(d):
    model = json.loads(Path("runs/real/model.json").read_text())
    valid = d[FIELDS].notna().all(axis=1) & d.dti.ge(0) & d.annual_inc.ge(0)
    keep = valid & (
        (d.year == 2015) & d.loan_status.isin(["Fully Paid", "Charged Off"])
        | (d.year >= 2016)
    )
    frame = d.loc[keep, FIELDS]
    audit = json.loads(Path("runs/real/report.json").read_text())
    assert len(frame) == audit["test"]["rows"] + audit["later_complete"]
    server = service("runs/real", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.RequestHandlerClass.log_message = lambda *args: None
    url = "http://127.0.0.1:" + str(server.server_port)
    client = build_opener(ProxyHandler({}))
    times = []
    largest = 0.0
    monitors = 0
    checked = 0
    try:
        for start in range(0, len(frame), 10000):
            batch = frame.iloc[start : start + 10000]
            expected = independent(model, batch)
            body = json.dumps(batch.to_dict("records"), allow_nan=False).encode()
            for route in ("score", "monitor"):
                t0 = time.perf_counter()
                with client.open(
                    Request(
                        url + "/" + route, body, {"Content-Type": "application/json"}
                    ),
                    timeout=60,
                ) as resp:
                    result = json.load(resp)
                assert result["version"] == model["version"]
                if route == "score":
                    times.append(time.perf_counter() - t0)
                    np.testing.assert_allclose(
                        result["pd"], expected, rtol=0, atol=1e-12
                    )
                    largest = max(largest, float(np.max(abs(expected - result["pd"]))))
                else:
                    monitors += 1
                    ref = monitor(model, batch)
                    assert result["psi"] == ref["psi"] and result["rows"] == len(batch)
                    np.testing.assert_allclose(
                        result["loss_proxy"], ref["loss_proxy"], rtol=1e-10
                    )
            checked += len(batch)
    finally:
        server.shutdown()
        server.server_close()
    stats = dict(
        version=model["version"],
        rows=checked,
        score_calls=len(times),
        monitor_calls=monitors,
        max_abs_pd_difference=largest,
        p50_score_ms=float(np.median(times) * 1000),
        p95_score_ms=float(np.quantile(times, 0.95) * 1000),
    )
    print(stats)
    Path("replay.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    replay(read(sys.argv[1]))
