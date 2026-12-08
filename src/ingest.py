import os
import platform
import socket
import subprocess
from typing import Any

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.config import (
    activeRawCsvPath,
    allRequiredInputColumns,
    hdfsBaseDir,
    hdfsProcessedDir,
    rawCsvPath,
    mode,
    hdfsRawDir,
    logsDir,
    outputsDir,
    buildSparkSession,
    getSparkConfDict,
    saveCsv,
    saveJson,
    saveText,
)


def runCommand(command: list[str]) -> str:
    # Run a command and return a readable log.
    result = subprocess.run(command, capture_output=True, text=True, check=True)

    logParts = [
        f"$ {' '.join(command)}",
        f"return_code: {result.returncode}",
    ]

    if result.stdout.strip():
        logParts.append("\nSTDOUT:\n" + result.stdout.strip())

    if result.stderr.strip():
        logParts.append("\nSTDERR:\n" + result.stderr.strip())

    return "\n".join(logParts)


def getMemoryGb() -> float | None:
    # Estimate available physical memory in GB.
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        pageSize = os.sysconf("SC_PAGE_SIZE")
        return round((pages * pageSize) / (1024 ** 3), 2)
    except Exception:
        return None


def buildClusterProbe(spark) -> dict[str, Any]:
    # Collect basic cluster and Spark runtime details.
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "memory_gb": getMemoryGb(),
        "spark_version": spark.version,
        "default_parallelism": spark.sparkContext.defaultParallelism,
        "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
        "application_id": spark.sparkContext.applicationId,
        "master": spark.sparkContext.master,
    }


def saveClusterProbe(clusterProbe: dict[str, Any]) -> None:
    # Save cluster details as a simple text file.
    probeText = "\n".join(f"{key}: {value}" for key, value in clusterProbe.items())
    saveText(probeText, logsDir / "cluster_probe.txt")


def uploadRawCsvToHdfs() -> None:
    # Create HDFS folders and upload the raw CSV.
    hdfsLog = [
        runCommand(["hdfs", "dfs", "-mkdir", "-p", str(hdfsRawDir)]),
        runCommand(["hdfs", "dfs", "-mkdir", "-p", str(hdfsProcessedDir)]),
        runCommand(["hdfs", "dfs", "-put", "-f", str(activeRawCsvPath), rawCsvPath]),
        runCommand(["hdfs", "dfs", "-ls", "-R", str(hdfsBaseDir)]),
    ]

    saveText("\n\n".join(hdfsLog), logsDir / "hdfs_report.txt")


def selectAvailableRequiredColumns(rawDf: DataFrame) -> DataFrame:
    # Keep required columns that exist in the raw dataset.
    availableColumns = [
        columnName
        for columnName in allRequiredInputColumns
        if columnName in rawDf.columns
    ]

    return rawDf.select(*availableColumns)


def saveSchemaSummary(df: DataFrame) -> None:
    # Save column names, Spark types, and nullability.
    schemaRows = [
        (field.name, str(field.dataType), field.nullable)
        for field in df.schema.fields
    ]

    schemaDf = pd.DataFrame(
        schemaRows,
        columns=["column_name", "spark_type", "nullable"],
    )

    saveCsv(schemaDf, outputsDir / "raw_schema.csv")


def saveTargetDistribution(df: DataFrame, totalRows: int) -> None:
    # Save the original readmission class distribution.
    if "readmitted" not in df.columns:
        return

    targetDistribution = (
        df.groupBy("readmitted")
        .count()
        .withColumn("pct", F.round(F.col("count") / F.lit(totalRows) * 100, 4))
        .orderBy("readmitted")
        .toPandas()
    )

    saveCsv(targetDistribution, outputsDir / "raw_target_distribution.csv")


def missingValueCondition(columnName: str):
    # Treat null, blank, and '?' as missing values.
    columnAsString = F.trim(F.col(columnName).cast("string"))

    return (
        F.col(columnName).isNull()
        | (columnAsString == "")
        | (columnAsString == "?")
    )


def saveMissingValueSummary(df: DataFrame, totalRows: int) -> None:
    # Save missing-value counts for each selected column.
    missingRows = []

    for columnName in df.columns:
        missingCount = df.filter(missingValueCondition(columnName)).count()

        missingRows.append(
            {
                "column_name": columnName,
                "missing_or_question_count": missingCount,
                "missing_or_question_pct": round((missingCount / totalRows) * 100, 4)
                if totalRows
                else 0.0,
            }
        )

    saveCsv(pd.DataFrame(missingRows), outputsDir / "missing_value_summary.csv")


def main() -> None:
    # Upload the raw data to HDFS and save raw profiling outputs.
    spark = buildSparkSession("BDA_01_IngestAndProfile")

    try:
        clusterProbe = buildClusterProbe(spark)
        saveClusterProbe(clusterProbe)
        saveJson(getSparkConfDict(spark), logsDir / "spark_conf_dump.json")

        if not activeRawCsvPath.exists():
            raise FileNotFoundError(f"Raw CSV not found at {activeRawCsvPath}")

        if mode == "cluster":
            uploadRawCsvToHdfs()

        rawDf = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(rawCsvPath)
        )

        df = selectAvailableRequiredColumns(rawDf)

        saveSchemaSummary(df)

        totalRows = df.count()

        saveTargetDistribution(df, totalRows)
        saveMissingValueSummary(df, totalRows)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()