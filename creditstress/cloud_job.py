"""Portable Spark SQL aggregation. Only aggregated, rounded margin bins leave the workstation."""

from pyspark.sql import SparkSession
import sys


def aggregate(spark, path):
    spark.read.parquet(path).createOrReplaceTempView("bins")
    return spark.sql("""
        SELECT CAST(vintage AS INT) vintage, CAST(sum(n) AS BIGINT) loans,
               sum(n * probability) / sum(n) mean_pd,
               sum(principal_at_risk * probability) loss_proxy
        FROM (SELECT *, 1D/(1D+exp(-margin)) probability FROM bins)
        GROUP BY vintage
    """)


if __name__ == "__main__":
    s = SparkSession.builder.appName("CreditStress").getOrCreate()
    try:
        aggregate(s, sys.argv[1]).coalesce(1).write.mode("errorifexists").parquet(
            sys.argv[2]
        )
    finally:
        s.stop()
