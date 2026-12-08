import time

import pandas as pd
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    classWeightColumn,
    gbtParams,
    modelInputParquetPath,
    logRegParams,
    logsDir,
    outputsDir,
    predictionsDir,
    rfParams,
    targetColumn,
    buildSparkSession,
    saveCsv,
    saveJson,
)


requiredInputColumns = {
    targetColumn,
    "features",
    "split",
    classWeightColumn,
}


def validateModelInput(modelInput):
    # Check that the prepared modelling file has the needed columns.
    missingColumns = requiredInputColumns - set(modelInput.columns)

    if missingColumns:
        raise ValueError(f"Model input is missing columns: {sorted(missingColumns)}")


def validateTrainTestSplit(trainDf, testDf):
    # Check that both train and test splits contain rows.
    trainCount = trainDf.count()
    testCount = testDf.count()

    if trainCount == 0:
        raise ValueError("Training split is empty.")

    if testCount == 0:
        raise ValueError("Test split is empty.")

    return trainCount, testCount


def computeMetrics(predictionPdf):
    # Calculate binary classification metrics.
    yTrue = predictionPdf[targetColumn].astype(int).values
    yPred = predictionPdf["prediction"].astype(int).values
    yScore = predictionPdf["prob_1"].values

    return {
        "average_precision": float(average_precision_score(yTrue, yScore)),
        "precision": float(precision_score(yTrue, yPred, zero_division=0)),
        "recall": float(recall_score(yTrue, yPred, zero_division=0)),
        "f1": float(f1_score(yTrue, yPred, zero_division=0)),
        "confusion_matrix": confusion_matrix(
            yTrue,
            yPred,
            labels=[0, 1],
        ).tolist(),
    }


def buildConfusionDf(confusionMatrixValues):
    # Convert a confusion matrix into a labelled table.
    return pd.DataFrame(
        confusionMatrixValues,
        index=["actual_0", "actual_1"],
        columns=["pred_0", "pred_1"],
    )


def simplifyParamMap(paramMap):
    # Convert Spark parameters into a JSON-friendly dictionary.
    return {
        str(param.name): str(value)
        for param, value in paramMap.items()
    }


def saveFeatureImportance(importances, path):
    # Save tree feature importances by assembled feature index.
    values = list(importances)

    importanceDf = (
        pd.DataFrame(
            {
                "feature_index": list(range(len(values))),
                "importance": values,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    saveCsv(importanceDf, path)


def extractPredictionPdf(predictions):
    # Pull label, prediction, and positive probability into pandas.
    return (
        predictions
        .withColumn("prob_1", vector_to_array("probability")[1])
        .select(targetColumn, "prediction", "prob_1")
        .toPandas()
    )


def trainAndEvaluate(modelName, estimator, trainDf, testDf):
    # Fit one model, evaluate it, and save its outputs.
    fitStart = time.perf_counter()
    model = estimator.fit(trainDf)
    fitTime = time.perf_counter() - fitStart

    predStart = time.perf_counter()
    predictions = model.transform(testDf).cache()
    predictions.count()
    predTime = time.perf_counter() - predStart

    try:
        predictionPdf = extractPredictionPdf(predictions)

        metrics = computeMetrics(predictionPdf)
        metrics["training_time_sec"] = fitTime
        metrics["prediction_time_sec"] = predTime
        metrics["hyperparameters"] = simplifyParamMap(estimator.extractParamMap())

        saveJson(metrics, outputsDir / f"{modelName}_metrics.json")

        saveCsv(
            buildConfusionDf(metrics["confusion_matrix"]).rename_axis("actual").reset_index(),
            outputsDir / f"{modelName}_confusion_matrix.csv",
        )

        predictions.write.mode("overwrite").parquet(
            f"{predictionsDir}/{modelName}_predictions.parquet"
        )

        saveJson(
            {
                "model": modelName,
                "training_time_sec": fitTime,
                "prediction_time_sec": predTime,
            },
            logsDir / f"{modelName}_timing.json",
        )

        if hasattr(model, "featureImportances"):
            saveFeatureImportance(
                model.featureImportances,
                outputsDir / f"{modelName}_feature_importance.csv",
            )

        return {
            "model": modelName,
            "average_precision": metrics["average_precision"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "training_time_sec": fitTime,
            "prediction_time_sec": predTime,
        }

    finally:
        predictions.unpersist()


def buildEstimators():
    # Build the three Spark MLlib models for comparison.
    return [
        (
            "logreg_spark",
            LogisticRegression(
                labelCol=targetColumn,
                featuresCol="features",
                **logRegParams,
            ),
        ),
        (
            "rf_spark",
            RandomForestClassifier(
                labelCol=targetColumn,
                featuresCol="features",
                **rfParams,
            ),
        ),
        (
            "gbt_spark",
            GBTClassifier(
                labelCol=targetColumn,
                featuresCol="features",
                **gbtParams,
            ),
        ),
    ]


def main():
    # Train and compare LR, RF, and GBT on the prepared Spark dataset.
    spark = buildSparkSession("BDA_03_TrainModels")

    try:
        modelInput = spark.read.parquet(str(modelInputParquetPath))
        validateModelInput(modelInput)

        trainDf = modelInput.filter(F.col("split") == "train").cache()
        testDf = modelInput.filter(F.col("split") == "test").cache()

        try:
            trainCount, testCount = validateTrainTestSplit(trainDf, testDf)

            saveJson(
                {
                    "train_rows": trainCount,
                    "test_rows": testCount,
                    "target_column": targetColumn,
                    "features_column": "features",
                    "class_weight_column": classWeightColumn,
                    "logistic_regression_uses_class_weighting": (
                        logRegParams.get("weightCol") == classWeightColumn
                    ),
                },
                logsDir / "model_input_summary.json",
            )

            rows = []

            for modelName, estimator in buildEstimators():
                rows.append(
                    trainAndEvaluate(
                        modelName=modelName,
                        estimator=estimator,
                        trainDf=trainDf,
                        testDf=testDf,
                    )
                )

            comparison = (
                pd.DataFrame(rows)
                .sort_values("average_precision", ascending=False)
                .reset_index(drop=True)
            )

            saveCsv(comparison, outputsDir / "model_comparison_master.csv")

        finally:
            trainDf.unpersist()
            testDf.unpersist()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()