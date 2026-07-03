# Notebook Guide

These notebooks document the project from raw data to trained model. Run them in the following order from the repository root.

| Order | Notebook | Purpose | Main concepts |
| --- | --- | --- | --- |
| 1 | `data-cleaning.ipynb` | Converts the raw Kaggle-style flight data into clean train, validation, and test sets | profiling, deduplication, type conversion, string normalization, reproducible splitting |
| 2 | `eda.ipynb` | Investigates distributions, relationships, missingness, and anomalies | univariate/bivariate analysis, Pearson/Spearman correlation, Cramér's V, hypothesis testing, Isolation Forest |
| 3 | `feature-engineering.ipynb` | Builds and inspects the reusable preprocessing graph | pipelines, column-wise transforms, feature unions, custom transformers, encoding, scaling, winsorization, feature selection |
| 4 | `model-training.ipynb` | Fits, tunes, evaluates, and serializes XGBoost; records a SageMaker experiment | cross-validation, grid search, regression metrics, Joblib, S3 channels, managed training, Bayesian tuning |

## Data-cleaning decisions

The cleaning notebook:

- removes duplicate records and one malformed five-minute duration row;
- trims text and standardizes column names;
- consolidates airline premium/business labels;
- parses journey dates and departure/arrival times;
- converts duration strings such as `2h 50m` into minutes;
- converts `non-stop`, `1 stop`, and similar values into numeric stop counts;
- normalizes `No info` to `No Info`;
- removes the route field, which overlaps strongly with source/destination information;
- creates deterministic train/validation/test splits with `random_state=42`.

Output sizes are 6,695 training rows, 1,674 validation rows, and 2,093 test rows.

## EDA coverage

`eda_helper_functions.py` provides reusable analysis utilities for:

- numeric and categorical summaries;
- histograms, ECDFs, KDEs, QQ plots, box plots, violin plots, pair plots, and heatmaps;
- Pearson and Spearman tests for numeric relationships;
- ANOVA and Kruskal-Wallis tests for numeric/categorical relationships;
- chi-square tests and bias-corrected Cramér's V for categorical relationships;
- IQR outlier inspection and missing-value reporting.

The EDA notebook also uses Isolation Forest for multivariate anomaly detection and includes an optional ydata-profiling report.

## Training experiment

The preprocessing pipeline is fitted on the training split. XGBoost is then tuned over 972 hyperparameter combinations with five-fold cross-validation. The saved notebook output reports:

| Metric | Result |
| --- | ---: |
| Mean cross-validation R² | 0.7776 |
| Validation R² | 0.7594 |
| Validation RMSE | ₹2,314.19 |
| Validation MAE | ₹1,411.66 |

The notebook saves `best_xgboost_model.pkl`. The project root also contains the fitted `preprocessor.joblib` consumed by the Streamlit app.

## AWS SageMaker section

The final notebook section demonstrates a separate cloud-training path:

1. transform the splits and export label-first, headerless CSV files;
2. upload them to an S3 prefix;
3. configure SageMaker's managed XGBoost image;
4. use an `ml.m4.xlarge` Spot training instance;
5. expose integer and continuous hyperparameter ranges;
6. minimize validation RMSE with Bayesian tuning;
7. load the best training artifact for evaluation.

This section depends on AWS credentials, IAM execution-role permissions, an existing S3 bucket, and the `sagemaker`/`boto3` packages. It is not required to run the local Streamlit app.

## Additional notebook dependencies

Install the root runtime dependencies first, then add the analysis tools:

```bash
pip install jupyter matplotlib seaborn scipy statsmodels wordcloud ydata-profiling
```

For the optional AWS experiment:

```bash
pip install boto3 sagemaker
```

Some notebook cells contain machine-specific absolute paths. Update their project-directory variables before executing them on another machine.
