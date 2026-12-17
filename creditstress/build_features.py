"""Rebuild immutable yearly Parquet shards only when their contents change."""

import json, sys, hashlib, tempfile, os
from pathlib import Path
import numpy as np
import pandas as pd
from ingest import prepare, digest
from spark_engine import local, view, FIELDS
from risk import features


def publish(df, root, source, version):
    if df.empty or df.id.duplicated().any():
        raise ValueError("Missing data or duplicate ID")
    parts = {}
    for yr, g in df.groupby("vintage"):
        g = g.drop(columns="vintage").sort_values("id").reset_index(drop=True)
        directory = root / f"vintage={int(yr)}"
        directory.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            p = Path(tmp) / "data.parquet"
            g.to_parquet(p, index=False, compression="snappy")
            h = digest(p)
            out = directory / (h + ".parquet")
            if out.exists():
                if digest(out) != h:
                    raise ValueError("Corrupt partition")
            else:
                p.replace(out)
        parts[str(int(yr))] = dict(
            rows=len(g), path=out.relative_to(root).as_posix(), sha256=h
        )
    doc = dict(source=source, sql=digest("features.sql"), spark=version, parts=parts)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        p = Path(tmp) / "current.json"
        p.write_text(json.dumps(doc, indent=2))
        p.replace(root / "current.json")
    return doc


def build(archive, root):
    src = prepare(archive, root / "input")
    meta = json.loads((src / "source.json").read_text())
    spark = local()
    try:
        raw, filtered = view(spark, src)
        raw.createOrReplaceTempView("issued")
        n, unique = spark.sql("SELECT count(*), count(distinct id) FROM issued").first()
        if n != unique or n != meta["counts"]["raw"] - meta["counts"]["footer"]:
            raise ValueError("Source count or uniqueness failure")
        actual = filtered.toPandas().sort_values("id").reset_index(drop=True)
        version = spark.version
    finally:
        spark.stop()
    ref = (
        pd.concat([pd.read_parquet(p) for p in src.glob("ref-*.parquet")])
        .sort_values("id")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        actual[ref.columns], ref, check_exact=True, check_dtype=False
    )
    np.testing.assert_allclose(
        actual[["log_amount", "log_income"]], features(ref)[:, :2], rtol=0, atol=1e-12
    )
    out = root / "features"
    doc = publish(actual, out, meta["source"], version)
    summary = dict(
        **meta["counts"],
        accepted=n,
        spark=version,
        partitions=len(doc["parts"]),
        verified=len(actual),
        replay=int(
            (
                (actual.vintage >= 2016) | ((actual.vintage == 2015) & actual.resolved)
            ).sum()
        ),
    )
    print(summary)
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/ingest.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
