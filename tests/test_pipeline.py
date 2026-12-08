import tempfile
import unittest
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession

from src.benchmark import benchmarkStorage
from src.config import sparkLocalPath
from src.preprocess import cleanStringPlaceholders, createBinaryTarget, fillUnknownCategories
from src.train import computeMetrics


class EvaluationTests(unittest.TestCase):
    def test_average_precision_is_distinct_from_threshold_metrics(self):
        scores = pd.DataFrame({
            "label": [0, 1, 1, 0],
            "prediction": [0, 0, 0, 0],
            "prob_1": [0.10, 0.40, 0.30, 0.20],
        })
        metrics = computeMetrics(scores)
        self.assertEqual(metrics["average_precision"], 1.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [2, 0]])


class SparkPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[2]")
            .appName("readmission-pipeline-tests")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_cleaning_preserves_encounters_and_maps_early_readmission(self):
        raw = self.spark.createDataFrame(
            [(" [20-30) ", "?", "<30"), ("[30-40)", "White", ">30"), ("[40-50)", None, "NO")],
            "age string, race string, readmitted string",
        )
        cleaned = fillUnknownCategories(createBinaryTarget(cleanStringPlaceholders(raw)))
        self.assertEqual(
            [(row.age, row.race, row.label) for row in cleaned.orderBy("age").collect()],
            [("[20-30)", "Unknown", 1), ("[30-40)", "White", 0), ("[40-50)", "Unknown", 0)],
        )

    def test_benchmark_matches_query_results_from_both_formats(self):
        cleaned = self.spark.createDataFrame(
            [("[20-30)", 1, 4.5), ("[20-30)", 0, None), ("[30-40)", 1, 3.0)],
            "age string, label int, num_lab_procedures double",
        )
        with tempfile.TemporaryDirectory(prefix="spark benchmark ") as folder:
            path = sparkLocalPath(Path(folder))
            rows, details = benchmarkStorage(self.spark, cleaned, f"{path}/csv", f"{path}/parquet", repeats=2)

        self.assertEqual(details["query_results"], {
            "count": 3,
            "filter": 2,
            "aggregation": {"[20-30)": 2, "[30-40)": 1},
        })
        self.assertEqual({row["format"] for row in rows}, {"csv", "parquet"})
        self.assertEqual(len(rows), 8)
        for byFormat in details["query_runs_sec"].values():
            self.assertEqual([len(times) for times in byFormat.values()], [2, 2])
