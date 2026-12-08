from statistics import median
from time import perf_counter

from pyspark.sql import functions as F

from src.config import targetColumn


CSV_OPTIONS = {"header": True, "nullValue": "__SPARK_READMISSION_NULL__"}


def timed(operation):
    start = perf_counter()
    result = operation()
    return perf_counter() - start, result


def benchmarkStorage(spark, cleaned, csvPath, parquetPath, repeats):
    """Write one cleaned frame to both formats and compare the same Spark actions."""
    if repeats < 1:
        raise ValueError("The benchmark needs at least one timed repeat.")

    writeTimes = {
        "csv": timed(lambda: cleaned.write.mode("overwrite").options(**CSV_OPTIONS).csv(csvPath))[0],
        "parquet": timed(
            lambda: cleaned.write.mode("overwrite").option("compression", "uncompressed").parquet(parquetPath)
        )[0],
    }
    readers = {
        "csv": lambda: spark.read.schema(cleaned.schema).options(**CSV_OPTIONS).csv(csvPath),
        "parquet": lambda: spark.read.parquet(parquetPath),
    }
    if readers["parquet"]().schema.simpleString() != cleaned.schema.simpleString():
        raise ValueError("Parquet schema does not match the cleaned input.")

    actions = {
        "count": lambda frame: frame.count(),
        "filter": lambda frame: frame.filter(F.col(targetColumn) == 1).count(),
        "aggregation": lambda frame: frame.groupBy("age").count().collect(),
    }
    samples = {operation: {"csv": [], "parquet": []} for operation in actions}
    expected = {}

    # Pass zero warms each format. Alternate format order on the measured passes.
    for trial in range(repeats + 1):
        formats = ("parquet", "csv") if trial % 2 else ("csv", "parquet")
        for operation, action in actions.items():
            for fmt in formats:
                elapsed, result = timed(lambda: action(readers[fmt]()))
                if operation == "aggregation":
                    result = {row["age"]: row["count"] for row in result}
                if result != expected.setdefault(operation, result):
                    raise ValueError(f"{fmt} returned different results for the {operation} benchmark.")
                if trial:
                    samples[operation][fmt].append(elapsed)

    metrics = {
        "count": "median_read_time_sec",
        "filter": "median_filter_time_sec",
        "aggregation": "median_agg_time_sec",
    }
    rows = [
        {"format": fmt, "metric": metrics[operation], "value": median(times)}
        for operation, byFormat in samples.items()
        for fmt, times in byFormat.items()
    ]
    rows.extend(
        {"format": fmt, "metric": "write_time_sec", "value": elapsed}
        for fmt, elapsed in writeTimes.items()
    )
    return rows, {
        "spark_version": spark.version,
        "master": spark.sparkContext.master,
        "repeats": repeats,
        "warmup_passes_per_format": 1,
        "compression": "uncompressed",
        "query_results": expected,
        "query_runs_sec": samples,
        "write_times_sec": writeTimes,
    }
