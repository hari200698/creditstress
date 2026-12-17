"""SQL-native and Arrow paths sharing the fitted benchmark parameters."""

import os, sys, json
from pathlib import Path
import pandas as pd
import numpy as np
from risk import FIELDS


def local():
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[2]")
        .appName("CreditStress")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.fallback.enabled", "false")
        .config("spark.python.worker.faulthandler.enabled", "true")
        .config("spark.sql.execution.pyspark.udf.faulthandler.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def expression(m):
    if m["features"] != FIELDS or len(m["weights"]) != len(FIELDS) + 1:
        raise ValueError("Wrong feature order")

    def literal(value):
        v = float(value)
        if not np.isfinite(v):
            raise ValueError("Nonfinite parameter")
        return f"({v!r}D)"

    terms = [literal(m["weights"][0])]
    for i, k in enumerate(FIELDS):
        value = f"log1p({k})" if i < 2 else k
        if m["scale"][i] <= 0:
            raise ValueError("Nonpositive scale")
        terms.append(
            f"(({value}-{literal(m['mean'][i])})/{literal(m['scale'][i])})*{literal(m['weights'][i+1])}"
        )
    return f"1D/(1D+exp(-greatest(-35D,least(35D, {' + '.join(terms)}))))"


def arrow_score(m):
    from pyspark.sql.functions import pandas_udf

    @pandas_udf("double")
    def predict(*cols):
        import numpy as np
        import pandas as pd

        raw = np.column_stack(cols).astype(float)
        raw[:, :2] = np.log1p(raw[:, :2])
        z = ((raw - m["mean"]) / m["scale"]) @ m["weights"][1:] + m["weights"][0]
        return pd.Series(1 / (1 + np.exp(-np.clip(z, -35, 35))))

    return predict


def view(spark, src):
    raw = spark.read.parquet(
        *[p.resolve().as_uri() for p in Path(src).glob("part-*.parquet")]
    )
    raw.createOrReplaceTempView("issued")
    df = spark.sql(Path("features.sql").read_text())
    return raw, df
