# row_input.py prepends SQL and FRACTION from the validated artifact.
from pyspark.sql import SparkSession, functions as F
import sys


def aggregate(spark, root, sql, fraction):
    frame = spark.read.option("basePath", root).parquet(root + "/vintage=*")
    scored = frame.selectExpr("vintage", "loan_amnt", sql + " as pd")
    return scored.groupBy("vintage").agg(
        F.count("pd").alias("loans"), F.avg("pd").alias("mean_pd"),
        F.sum(F.col("pd") * F.col("loan_amnt") * fraction).alias("loss_proxy"))


if __name__ == "__main__":
    session = SparkSession.builder.appName("CreditStressRows").getOrCreate()
    try:
        aggregate(session, sys.argv[1], SQL, FRACTION).coalesce(1).write.parquet(sys.argv[2])
    finally:
        session.stop()
