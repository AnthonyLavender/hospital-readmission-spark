# Hospital Readmission Analysis with Spark

A PySpark pipeline that profiles hospital encounters, builds a cleaned analytical dataset and compares three Spark MLlib classifiers for 30-day readmission. Anthony Lavender wrote the pipeline for the University of Portsmouth MSc Artificial Intelligence & Machine Learning programme.

## Pipeline

| Stage | Module | Outputs |
| --- | --- | --- |
| Ingest and profile | `src.ingest` | Schema, missing-value profile and target distribution. Cluster mode stages the raw CSV in HDFS. |
| Preprocess and benchmark | `src.preprocess` | Cleaned data in CSV and Parquet, exploratory query summaries, a storage benchmark and Spark ML features in Parquet. |
| Train and evaluate | `src.train` | Weighted logistic regression, random forest and gradient-boosted trees, with average precision, precision, recall and F1. |

The target is positive when the source label is `<30`. The feature pipeline is fitted on the training split, and class weights are calculated from training labels and applied to logistic regression.

## Run locally

The tested environment used Python 3.12, OpenJDK 21 and Spark 4.0.1. The commands use Bash and work from the repository root. On Windows, the same commands can be run in WSL with Java and Python installed there.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
```

Download the [UCI dataset](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) and extract `diabetic_data.csv` into `data/raw/`.

```bash
export PYSPARK_SUBMIT_ARGS='--driver-memory 3g pyspark-shell'
python -m src.ingest
python -m src.preprocess
python -m src.train
python -m unittest discover -s tests -v
```

Local mode uses two Spark worker threads by default. Set `BDA_SPARK_MASTER='local[4]'` to use the same Spark master setting as the recorded run. Tables and charts go to `outputs/local/` and run logs go to `logs/local/`. Spark-generated data is written under `data/processed/`. The tests use small fixtures and can run without the UCI download.

## Run on a cluster

Use a Spark 4.0.1-compatible client environment with YARN and HDFS configured and the `hdfs` command on your path. Set `BDA_MODE=cluster`, optionally set `BDA_RAW_CSV_PATH` to the dataset on the client, and run the same three modules. The default HDFS destination is `/user/<username>/big_data_diabetes_project` and can be changed with `BDA_HDFS_BASE_DIR`. Use a dedicated output directory because the stages overwrite files at their configured destinations. The client writes summary tables and logs locally, and the cluster writes staged data, model inputs and predictions to HDFS.

## Benchmark and model results

See [recorded results](results/README.md) for the corrected local benchmark and model comparison.

The benchmark writes the same cleaned Spark DataFrame to uncompressed CSV and Parquet. Both reads use the cleaned column names and types. It warms each format once, alternates which format runs first, and reports the median of five timed passes for each query. It checks that the formats return the same total count, positive-label count and age-group counts. The timing includes creation of the file-backed DataFrame and execution of the Spark action. OS and filesystem caches can affect the timings. Treat the write timings as single observations. The original coursework compared raw CSV with cleaned Parquet and used a different cluster environment.

The model split is by encounter. Encounters from one patient may appear on both sides of the split, so the scores do not establish performance on unseen patients. Precision, recall and F1 use the models’ default predictions. The ranking metric is scikit-learn average precision. This is a coursework analysis and the results apply to the evaluation described here.

## Dataset citation

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008*. UCI Machine Learning Repository. [DOI 10.24432/C5230J](https://doi.org/10.24432/C5230J). Dataset licence is CC BY 4.0.
