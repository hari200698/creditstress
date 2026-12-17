"""Build four shuffled, ID-free six-column inputs and independent local references."""
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from bench import files
from risk import FIELDS
from replay import independent
from spark_engine import expression


def build(root, output):
    model = json.loads(Path("runs/real/model.json").read_text())
    report = json.loads(Path("runs/real/report.json").read_text())
    results = {}
    for year, path in files(root):
        if year not in range(2015, 2019):
            continue
        df = pd.read_parquet(path, columns=FIELDS + ["resolved"])
        if year == 2015:
            df = df[df.resolved]
        frame = df[FIELDS].astype(float).sample(frac=1, random_state=year)
        if frame.isna().any().any():
            raise ValueError("Missing feature")
        target = output / f"{year}.parquet"
        frame.to_parquet(target, index=False)
        if pq.read_schema(target).names != FIELDS:
            raise ValueError("Unexpected upload schema")
        p = independent(model, frame)
        results[year] = dict(loans=len(frame), mean_pd=float(p.mean()),
                             loss_proxy=float(p @ frame.loan_amnt * model['severity']))
    if set(results) != set(range(2015,2019)) or sum(r['loans'] for r in results.values()) != report['test']['rows'] + report['later_complete']:
        raise ValueError("Population mismatch")
    (output / "expected.json").write_text(json.dumps(results, allow_nan=False))
    (output / "row_job.py").write_text(
        f"SQL = {expression(model)!r}\nFRACTION = {model['severity']!r}\n"
        + Path("row_job.py").read_text())
    return results
