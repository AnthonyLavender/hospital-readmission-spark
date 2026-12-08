import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import functions as F

from src.benchmark import benchmarkStorage
from src.config import (
    categoricalColumns,
    classWeightColumn,
    analyticalCsvPath,
    analyticalParquetPath,
    modelInputParquetPath,
    rawCsvPath,
    logsDir,
    numericColumns,
    outputsDir,
    positiveTargetValue,
    storageRepeatCount,
    mode,
    targetColumn,
    targetSourceColumn,
    trainRatio,
    trainTestSplitSeed,
    buildSparkSession,
    saveChart,
    saveCsv,
    saveJson,
)


def readRawCsv(spark):
    # Read the raw CSV from the selected storage backend.
    return (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(rawCsvPath))
    )


def selectProjectColumns(rawDf):
    # Keep the columns needed for analysis and modelling.
    requiredColumns = set(
        numericColumns
        + categoricalColumns
        + [targetSourceColumn, "medical_specialty"]
    )

    keepColumns = [
        columnName
        for columnName in rawDf.columns
        if columnName in requiredColumns
    ]

    return rawDf.select(*keepColumns)


def cleanStringPlaceholders(df):
    # Trim strings and convert '?' placeholders to null.
    dtypeLookup = dict(df.dtypes)

    for columnName in df.columns:
        if dtypeLookup.get(columnName) == "string":
            df = df.withColumn(
                columnName,
                F.when(F.trim(F.col(columnName)) == "?", None)
                .otherwise(F.trim(F.col(columnName))),
            )

    return df


def createBinaryTarget(df):
    # Create the binary readmission label.
    return df.withColumn(
        targetColumn,
        F.when(F.col(targetSourceColumn) == positiveTargetValue, 1).otherwise(0),
    )


def castNumericColumns(df):
    # Cast numeric inputs to double for Spark MLlib.
    for columnName in numericColumns:
        if columnName in df.columns:
            df = df.withColumn(columnName, F.col(columnName).cast("double"))

    return df


def fillUnknownCategories(df):
    # Fill missing categorical values with Unknown.
    unknownColumns = [
        columnName
        for columnName in [
            "race",
            "gender",
            "age",
            "max_glu_serum",
            "A1Cresult",
            "change",
            "diabetesMed",
            "insulin",
            "diag_1",
            "diag_2",
            "diag_3",
            "medical_specialty",
        ]
        if columnName in df.columns
    ]

    for columnName in unknownColumns:
        df = df.withColumn(
            columnName,
            F.coalesce(F.col(columnName), F.lit("Unknown")),
        )

    return df


def addClassWeights(trainDf, testDf):
    # Add inverse-frequency class weights using the training split only.
    labelCounts = {
        int(row[targetColumn]): row["count"]
        for row in trainDf.groupBy(targetColumn).count().collect()
    }

    if 0 not in labelCounts or 1 not in labelCounts:
        raise ValueError(f"Both target classes must exist. Found: {labelCounts}")

    totalRows = labelCounts[0] + labelCounts[1]
    negativeWeight = totalRows / (2 * labelCounts[0])
    positiveWeight = totalRows / (2 * labelCounts[1])

    def withWeights(df):
        return df.withColumn(
            classWeightColumn,
            F.when(F.col(targetColumn) == 1, F.lit(positiveWeight))
            .otherwise(F.lit(negativeWeight)),
        )

    classWeightSummary = {
        "negative_class_count": labelCounts[0],
        "positive_class_count": labelCounts[1],
        "negative_class_weight": negativeWeight,
        "positive_class_weight": positiveWeight,
    }

    return withWeights(trainDf), withWeights(testDf), classWeightSummary


def saveEtlSummary(analyticalDf, selectedModelColumns):
    # Save a short summary of the cleaned dataset.
    rowCount = analyticalDf.count()

    etlSummary = pd.DataFrame(
        [
            {"metric": "row_count", "value": rowCount},
            {"metric": "selected_model_columns", "value": len(selectedModelColumns)},
            {
                "metric": "numeric_columns_used",
                "value": len([col for col in numericColumns if col in analyticalDf.columns]),
            },
            {
                "metric": "categorical_columns_used",
                "value": len([col for col in categoricalColumns if col in analyticalDf.columns]),
            },
        ]
    )

    saveCsv(etlSummary, outputsDir / "etl_summary.csv")

    return rowCount


def saveDistributedQueryOutputs(analyticalDf):
    # Save Spark aggregation outputs for the report.
    if "age" in analyticalDf.columns:
        queryOne = (
            analyticalDf.groupBy("age")
            .agg(
                F.count("*").alias("n"),
                F.avg(targetColumn).alias("readmission_rate"),
            )
            .orderBy("age")
            .toPandas()
        )
        saveCsv(queryOne, outputsDir / "query_01_readmission_by_age.csv")

    if "admission_type_id" in analyticalDf.columns:
        queryTwo = (
            analyticalDf.groupBy("admission_type_id")
            .agg(
                F.count("*").alias("n"),
                F.avg(targetColumn).alias("readmission_rate"),
            )
            .orderBy("admission_type_id")
            .toPandas()
        )
        saveCsv(queryTwo, outputsDir / "query_02_readmission_by_admission_type.csv")

    if "time_in_hospital" in analyticalDf.columns:
        queryThree = (
            analyticalDf.groupBy(targetColumn)
            .agg(F.avg("time_in_hospital").alias("avg_time_in_hospital"))
            .orderBy(targetColumn)
            .toPandas()
        )
        saveCsv(queryThree, outputsDir / "query_03_time_in_hospital_by_label.csv")

    if "number_inpatient" in analyticalDf.columns:
        queryFour = (
            analyticalDf.withColumn(
                "inpatient_bucket",
                F.when(F.col("number_inpatient") == 0, "0")
                .when(F.col("number_inpatient") <= 2, "1_2")
                .when(F.col("number_inpatient") <= 5, "3_5")
                .otherwise("6_plus"),
            )
            .groupBy("inpatient_bucket")
            .agg(
                F.count("*").alias("n"),
                F.avg(targetColumn).alias("readmission_rate"),
            )
            .orderBy("inpatient_bucket")
            .toPandas()
        )
        saveCsv(queryFour, outputsDir / "query_04_readmission_by_inpatient_bucket.csv")

    if "medical_specialty" in analyticalDf.columns:
        queryFive = (
            analyticalDf.groupBy("medical_specialty")
            .agg(F.sum(targetColumn).alias("readmission_count"))
            .orderBy(F.desc("readmission_count"))
            .limit(20)
            .toPandas()
        )
        saveCsv(queryFive, outputsDir / "query_05_top_specialties_by_readmission_count.csv")


def saveStorageComparisonOutputs(storageComparison, storageRuns):
    # Save storage comparison tables, logs, and chart.
    saveCsv(storageComparison, outputsDir / "storage_benchmark.csv")
    saveJson(storageRuns, logsDir / "storage_benchmark_runs.json")

    fig, ax = plt.subplots(figsize=(8, 5))

    pivot = (
        storageComparison[
            storageComparison["metric"].isin(
                [
                    "median_read_time_sec",
                    "median_filter_time_sec",
                    "median_agg_time_sec",
                ]
            )
        ]
        .pivot(index="metric", columns="format", values="value")
    )

    pivot.plot(kind="bar", ax=ax)
    ax.set_title("CSV vs Parquet Storage Comparison")
    ax.set_ylabel("Seconds")
    ax.set_xlabel("Operation")

    saveChart(fig, outputsDir / "storage_benchmark_bar.png")


def writeModelInputParquet(analyticalDf):
    # Build MLlib features and write the train/test Parquet.
    categoricalPresent = [
        columnName
        for columnName in categoricalColumns
        if columnName in analyticalDf.columns
    ]

    numericPresent = [
        columnName
        for columnName in numericColumns
        if columnName in analyticalDf.columns
    ]

    baseDf = analyticalDf.select(
        *numericPresent,
        *categoricalPresent,
        targetColumn,
    )

    trainDf, testDf = baseDf.randomSplit(
        [trainRatio, 1 - trainRatio],
        seed=trainTestSplitSeed,
    )

    trainDf, testDf, classWeightSummary = addClassWeights(trainDf, testDf)

    saveJson(classWeightSummary, logsDir / "class_weight_summary.json")

    indexers = [
        StringIndexer(
            inputCol=columnName,
            outputCol=f"{columnName}_idx",
            handleInvalid="keep",
        )
        for columnName in categoricalPresent
    ]

    encoders = [
        OneHotEncoder(
            inputCol=f"{columnName}_idx",
            outputCol=f"{columnName}_ohe",
            handleInvalid="keep",
        )
        for columnName in categoricalPresent
    ]

    assembler = VectorAssembler(
        inputCols=numericPresent + [f"{columnName}_ohe" for columnName in categoricalPresent],
        outputCol="features",
        handleInvalid="keep",
    )

    pipeline = Pipeline(stages=indexers + encoders + [assembler])
    fittedPipeline = pipeline.fit(trainDf)

    trainPrepared = (
        fittedPipeline.transform(trainDf)
        .select(targetColumn, "features", classWeightColumn)
        .withColumn("split", F.lit("train"))
    )

    testPrepared = (
        fittedPipeline.transform(testDf)
        .select(targetColumn, "features", classWeightColumn)
        .withColumn("split", F.lit("test"))
    )

    (
        trainPrepared
        .unionByName(testPrepared)
        .write
        .mode("overwrite")
        .parquet(str(modelInputParquetPath))
    )


def main():
    # Clean the data, run analysis queries, and prepare modelling input.
    spark = buildSparkSession("BDA_02_PreprocessQueriesAndParquet")

    try:
        rawDf = readRawCsv(spark)

        df = selectProjectColumns(rawDf)
        df = cleanStringPlaceholders(df)
        df = createBinaryTarget(df)
        df = castNumericColumns(df)
        df = fillUnknownCategories(df)

        selectedModelColumns = [
            columnName
            for columnName in numericColumns + categoricalColumns + [targetColumn]
            if columnName in df.columns
        ]

        extraColumns = [
            columnName
            for columnName in ["medical_specialty"]
            if columnName in df.columns
        ]

        analyticalDf = df.select(*selectedModelColumns, *extraColumns).cache()

        try:
            saveEtlSummary(analyticalDf, selectedModelColumns)
            saveDistributedQueryOutputs(analyticalDf)

            comparisonRows, storageRuns = benchmarkStorage(
                spark, analyticalDf, analyticalCsvPath, analyticalParquetPath, storageRepeatCount
            )
            storageRuns["mode"] = mode
            saveStorageComparisonOutputs(pd.DataFrame(comparisonRows), storageRuns)

            writeModelInputParquet(analyticalDf)

        finally:
            analyticalDf.unpersist()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()