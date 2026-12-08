# Recorded local run

Python 3.12, OpenJDK 21, Spark 4.0.1, four local worker threads and a 3 GB driver heap. The [source distribution](raw_target_distribution.csv) contains 101,766 encounters, including 11,357 labelled as readmitted within 30 days.

## CSV and Parquet

Both formats received the same cleaned DataFrame. They returned the same row count, positive-label count and all ten age-group counts.

| Spark action | CSV (s) | Parquet (s) |
| --- | ---: | ---: |
| Full count | 0.077 | 0.100 |
| Count positive labels | 0.134 | 0.110 |
| Group by age and count | 0.138 | 0.118 |
| Write once | 0.498 | 0.832 |

Each query value is the median of five timed passes. CSV was faster for the unfiltered count here. Parquet was faster for the filter and grouped count. These are local measurements for this workload.

[Benchmark summary](storage_benchmark.csv) · [Individual timings and query results](storage_benchmark_runs.json)

## MLlib models

The encounter-level split produced 81,647 training encounters and 20,119 test encounters.

| Model | Average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Gradient-boosted trees | 0.215 | 0.414 | 0.013 | 0.025 |
| Random forest | 0.189 | 0.000 | 0.000 | 0.000 |
| Weighted logistic regression | 0.183 | 0.161 | 0.533 | 0.247 |

[Full model comparison](model_comparison.csv) · [Split and weighting details](model_input_summary.json)
