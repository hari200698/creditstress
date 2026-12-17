"""End-to-end scoring from resident features to materialized probabilities."""

import json, math, statistics, sys, threading, time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request
import numpy as np
import pandas as pd
import psutil
from risk import FIELDS, score
from serve import service
from ingest import digest


def files(root):
    doc = json.loads((root / "current.json").read_text())
    for year, info in doc["parts"].items():
        path = root / info["path"]
        if digest(path) != info["sha256"]:
            raise ValueError("Feature checksum failure")
        yield int(year), path


def dataset(root):
    pieces = []
    for yr, p in files(root):
        if yr < 2015:
            continue
        x = pd.read_parquet(p)
        if yr == 2015:
            x = x[x.resolved]
        pieces.append(x[["id"] + FIELDS])
    df = pd.concat(pieces, ignore_index=True)
    return df.sample(frac=1, random_state=214).reset_index(drop=True)


def scalar(df, m):
    w = m["weights"]

    def one(row):
        z = w[0]
        for j, x in enumerate(row):
            val = math.log1p(x) if j < 2 else x
            z += w[j + 1] * (val - m["mean"][j]) / m["scale"][j]
        return 1 / (1 + math.exp(-min(35, max(-35, z))))

    return np.fromiter(
        (one(row) for row in df[FIELDS].itertuples(index=False, name=None)), dtype=float
    )


def http(df, url, size):
    client = build_opener(ProxyHandler({}))
    out = []
    for i in range(0, len(df), size):
        data = df.iloc[i : i + size][FIELDS].to_dict("records")
        with client.open(
            Request(
                url, json.dumps(data).encode(), {"Content-Type": "application/json"}
            ),
            timeout=60,
        ) as res:
            out.extend(json.load(res)["pd"])
    return np.asarray(out)


def trial(fn):
    proc = psutil.Process()
    high = [proc.memory_info().rss]
    done = threading.Event()

    def sample():
        while not done.wait(0.02):
            high[0] = max(high[0], proc.memory_info().rss)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
    finally:
        done.set()
        thread.join()
    return result, elapsed, round(max(high[0], proc.memory_info().rss) / 2**20, 1)


def run(root, mode):
    if mode not in ("python", "spark", "sql", "warm"):
        raise ValueError(mode)
    m = json.loads(Path("runs/real/model.json").read_text())
    all_data = dataset(root)
    stats = []
    if mode == "python":
        server = service("runs/real", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        server.RequestHandlerClass.log_message = lambda *args: None
        url = "http://127.0.0.1:" + str(server.server_port) + "/score"
    else:
        from spark_engine import local, expression, arrow_score
        from pyspark.sql import functions as F

        spark = local()
    try:
        for n in [10000, 100000, len(all_data)]:
            df = all_data.iloc[:n].copy()
            ref = score(m, df)
            if mode == "python":
                ops = {
                    "scalar": lambda: scalar(df, m),
                    "numpy": lambda: score(m, df),
                    "rest_10000": lambda: http(df, url, 10000),
                }
                if n == 100000:
                    ops["rest_1000"] = lambda: http(df, url, 1000)
            else:
                # Input order fixed by a row ordinal, checked on every materialization.
                sdf = (
                    spark.createDataFrame(df.assign(ordinal=np.arange(n)))
                    .repartition(4)
                    .cache()
                )
                if sdf.count() != n:
                    raise ValueError("Spark staging count")

                def materialize(expr):
                    out = sdf.select("ordinal", expr.alias("pd")).toPandas()
                    if len(out) != n or not np.array_equal(
                        np.sort(out.ordinal), np.arange(n)
                    ):
                        raise ValueError("Dropped or duplicate ordinal")
                    return out.pd.to_numpy()[np.argsort(out.ordinal.to_numpy())]

                ops = {"spark_sql": lambda: materialize(F.expr(expression(m)))}
                if mode in ("spark", "warm"):
                    udf = arrow_score(m)
                    ops["pandas_udf"] = lambda: materialize(udf(*FIELDS))
            if mode == "warm":
                # Alternate order across trials; keep the same input cache and session.
                samples = {method: [] for method in ops}
                for turn in range(9):
                    for method in list(ops)[::1 if turn % 2 == 0 else -1]:
                        start = time.perf_counter()
                        got = ops[method]()
                        elapsed = time.perf_counter() - start
                        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)
                        if turn >= 2:
                            samples[method].append(elapsed)
                stats.append(dict(rows=n, seconds=samples))
                print(stats[-1], flush=True)
                sdf.unpersist(blocking=True)
                if n == len(all_data):
                    Path("evidence/warm.json").write_text(json.dumps(stats, indent=2))
                continue
            for name, fn in ops.items():
                got = fn()
                np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)
                times = []
                peaks = []
                errors = []
                for rep in range(3):
                    got, elapsed, rss = trial(fn)
                    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)
                    times.append(elapsed)
                    peaks.append(rss)
                    errors.append(float(np.max(abs(got - ref))))
                row = dict(
                    method=name,
                    rows=n,
                    seconds=times,
                    median_rows_s=round(n / statistics.median(times)),
                    peak_driver_mib=max(peaks),
                    max_abs_error=max(errors),
                )
                print(row, flush=True)
                stats.append(row)
                Path("evidence", mode + ".json").write_text(
                    json.dumps(
                        dict(
                            version=m["version"],
                            runtime=sys.version.split()[0],
                            numpy=np.__version__,
                            pandas=pd.__version__,
                            measurements=stats,
                        ),
                        indent=2,
                    )
                )
            if mode != "python":
                sdf.unpersist(blocking=True)
    finally:
        if mode == "python":
            server.shutdown()
            server.server_close()
        else:
            spark.stop()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
