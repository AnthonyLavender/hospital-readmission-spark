from pathlib import Path
import json
import os
from getpass import getuser
from urllib.parse import unquote

import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import SparkSession

# Local mode is the default. Cluster mode uses HDFS and a YARN client by default.
mode = os.getenv("BDA_MODE", "local")
if mode not in {"local", "cluster"}:
    raise ValueError("BDA_MODE must be 'local' or 'cluster'")

baseDir = Path(os.getenv("BDA_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
dataDir = baseDir / "data"
outputsDir = baseDir / "outputs" / mode
logsDir = baseDir / "logs" / mode

rawCsvFilename = "diabetic_data.csv"
activeRawCsvPath = Path(
    os.getenv("BDA_RAW_CSV_PATH", os.getenv("BDA_CLUSTER_RAW_CSV_PATH", dataDir / "raw" / rawCsvFilename))
).resolve()
hdfsBaseDir = os.getenv("BDA_HDFS_BASE_DIR", f"/user/{getuser()}/big_data_diabetes_project").rstrip("/")
hdfsRawDir = f"{hdfsBaseDir}/raw"
hdfsProcessedDir = f"{hdfsBaseDir}/processed"


def sparkLocalPath(path: Path) -> str:
    # Hadoop Path escapes the path itself, including spaces.
    return unquote(path.as_uri())


if mode == "cluster":
    rawCsvPath = f"{hdfsRawDir}/{rawCsvFilename}"
    storageDir = hdfsProcessedDir
    predictionsDir = f"{hdfsBaseDir}/predictions"
else:
    rawCsvPath = sparkLocalPath(activeRawCsvPath)
    storageDir = sparkLocalPath(dataDir / "processed")
    predictionsDir = sparkLocalPath(outputsDir)

analyticalCsvPath = f"{storageDir}/csv/diabetes_analytical"
analyticalParquetPath = f"{storageDir}/parquet/diabetes_analytical"
modelInputParquetPath = f"{storageDir}/parquet/diabetes_model_input"

# Reproducibility settings.
randomSeed = 42
trainTestSplitSeed = 42
trainRatio = 0.8
testRatio = 0.2

# Number of repeats for the CSV-vs-Parquet storage comparison.
storageRepeatCount = 5

# Target settings.
targetSourceColumn = "readmitted"
targetColumn = "label"
positiveTargetValue = "<30"

# Used by weighted Spark Logistic Regression.
classWeightColumn = "classWeightCol"

# Columns used for modelling.
modellingColumns = [
    "race",
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "diag_1",
    "diag_2",
    "diag_3",
    "number_diagnoses",
    "max_glu_serum",
    "A1Cresult",
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "insulin",
    "change",
    "diabetesMed",
]

# Extra columns used for analysis outputs, not model training.
analysisExtraColumns = ["medical_specialty"]

allRequiredInputColumns = modellingColumns + analysisExtraColumns + [targetSourceColumn]

numericColumns = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

categoricalColumns = [
    "race",
    "gender",
    "age",
    "diag_1",
    "diag_2",
    "diag_3",
    "max_glu_serum",
    "A1Cresult",
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "insulin",
    "change",
    "diabetesMed",
]

# Model settings.
logRegParams = {
    "maxIter": 50,
    "regParam": 0.0,
    "elasticNetParam": 0.0,
    "weightCol": classWeightColumn,
}

rfParams = {
    "numTrees": 100,
    "maxDepth": 8,
    "seed": randomSeed,
}

gbtParams = {
    "maxIter": 50,
    "maxDepth": 5,
    "seed": randomSeed,
}


def ensureDir(path: Path) -> None:
    # Create a folder if it does not already exist.
    path.mkdir(parents=True, exist_ok=True)


def saveJson(data, path: Path) -> None:
    # Save data as a readable JSON file.
    ensureDir(path.parent)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=str)


def saveText(text: str, path: Path) -> None:
    # Save plain text output.
    ensureDir(path.parent)

    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def saveCsv(df: pd.DataFrame, path: Path) -> None:
    # Save a pandas DataFrame as CSV.
    ensureDir(path.parent)
    df.to_csv(path, index=False)


def saveChart(fig, path: Path) -> None:
    # Save and close a matplotlib figure.
    ensureDir(path.parent)
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def buildSparkSession(appName: str) -> SparkSession:
    # Build a Spark session with shared project settings.
    defaultMaster = "yarn" if mode == "cluster" else "local[2]"
    builder = SparkSession.builder.appName(appName).master(os.getenv("BDA_SPARK_MASTER", defaultMaster))

    commonConfigs = {
        "spark.sql.shuffle.partitions": "16",
        "spark.sql.adaptive.enabled": "true",
        "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
        "spark.sql.execution.arrow.pyspark.enabled": "false",
        "spark.driver.maxResultSize": "2g",
    }

    for key, value in commonConfigs.items():
        builder = builder.config(key, value)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    return spark


def getSparkConfDict(spark: SparkSession) -> dict:
    # Return the active Spark configuration.
    return dict(spark.sparkContext.getConf().getAll())