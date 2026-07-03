# Flight Price Prediction

An end-to-end machine learning project that predicts Indian domestic flight fares from itinerary details. The repository covers data cleaning, statistical exploratory analysis, feature engineering, XGBoost model selection, artifact persistence, a Streamlit prediction interface, and an AWS SageMaker training experiment.

## Project at a glance

| Area | Implementation |
| --- | --- |
| Problem | Supervised regression: predict ticket price in INR |
| Data | 10,683 raw flight records; 10,462 records after cleaning and deduplication |
| Split | 6,695 training, 1,674 validation, and 2,093 test rows |
| Model | `XGBRegressor` tuned with 5-fold `GridSearchCV` |
| Local validation | R² **0.7594**, RMSE **₹2,314.19**, MAE **₹1,411.66** |
| Serving | Interactive Streamlit application |
| Cloud experiment | Amazon S3 + SageMaker managed XGBoost + Bayesian hyperparameter tuning |

The reported metrics are the saved outputs of the local validation experiment in `notebooks/model-training.ipynb`. They are not test-set or production monitoring results.

## What this project demonstrates

- Reproducible cleaning of inconsistent text, dates, times, durations, stop counts, duplicates, and missing values.
- Statistical EDA using distribution analysis, correlation measures, outlier detection, and hypothesis tests.
- Leakage-aware preprocessing fitted on training data and reused for validation/inference.
- Mixed-type feature engineering composed with scikit-learn `Pipeline`, `ColumnTransformer`, and `FeatureUnion`.
- Custom scikit-learn-compatible transformations via `BaseEstimator`, `TransformerMixin`, and `FunctionTransformer`.
- Gradient-boosted regression and a 972-configuration, 5-fold grid search (4,860 fits).
- Serialization of preprocessing and model artifacts with Joblib.
- A user-facing inference workflow built with Streamlit.
- A notebook-based SageMaker experiment using S3 data channels, Spot instances, managed XGBoost, and Bayesian tuning.

## System workflow

```mermaid
flowchart LR
    A[Raw flight CSV] --> B[Cleaning and validation]
    B --> C[Train / validation / test split]
    C --> D[Feature engineering pipeline]
    D --> E[Feature selection]
    E --> F[XGBoost grid search]
    F --> G[Saved model artifact]
    D --> H[Saved preprocessor artifact]
    H --> I[Streamlit form]
    G --> I
    I --> J[Predicted fare in INR]
```

## Feature engineering

The preprocessing pipeline applies transformations by semantic feature group:

| Input | Engineered representation |
| --- | --- |
| Airline | Mode imputation, rare-label grouping, one-hot encoding |
| Journey date | Month, week, day of week, and day of year; min-max scaling |
| Source and destination | Rare-label grouping, target mean encoding, power transformation, north-city indicators |
| Departure and arrival time | Hour/minute extraction, part-of-day categories, frequency encoding |
| Duration | IQR winsorization, median imputation, standardized duration, short/medium/long category, long-flight flag, RBF similarity to duration quartiles |
| Stops | Mode imputation and direct-flight indicator |
| Additional information | Constant imputation, rare-label grouping, one-hot encoding, information-present flag |

`SelectBySingleFeaturePerformance` then evaluates individual transformed features with a small Random Forest regressor and retains features above an R² threshold of `0.1`.

## Model training

The local experiment tunes XGBoost across:

- number of estimators, tree depth, and learning rate;
- row and column subsampling;
- L1 (`reg_alpha`) and L2 (`reg_lambda`) regularization.

The best saved configuration was:

```text
colsample_bytree = 0.8
learning_rate    = 0.05
max_depth        = 7
n_estimators     = 300
reg_alpha        = 1
reg_lambda       = 10
subsample        = 0.8
```

Its mean cross-validation R² was `0.7776`.

## Technology stack

**Core ML:** Python, pandas, NumPy, scikit-learn, XGBoost, Feature-engine  
**Analysis:** Jupyter, SciPy, statsmodels, Matplotlib, Seaborn, ydata-profiling, WordCloud  
**Application:** Streamlit  
**Persistence:** Joblib, Pickle  
**Cloud concepts:** AWS SageMaker, Amazon S3, managed training, Spot instances, Bayesian hyperparameter tuning

## Repository structure

```text
.
├── app.py                         # Streamlit UI and inference workflow
├── best_xgboost_model.pkl         # Trained XGBoost artifact
├── preprocessor.joblib            # Fitted feature pipeline
├── requirements.txt               # Runtime dependencies
├── train.csv                      # App-side training data
├── data/
│   ├── flight_price.csv           # Raw dataset
│   ├── train.csv                  # Clean training split
│   ├── val.csv                    # Clean validation split
│   └── test.csv                   # Clean held-out split
└── notebooks/
    ├── data-cleaning.ipynb
    ├── eda.ipynb
    ├── eda_helper_functions.py
    ├── feature-engineering.ipynb
    ├── model-training.ipynb
    └── README.md                  # Notebook workflow and concepts
```

## Run the application

Prerequisites: Python 3.10+ and a terminal opened at the repository root.

```bash
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux, use `source .venv/bin/activate`.

Install dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Enter an airline, journey date, route, times, duration, stops, and additional flight information. The app applies the persisted preprocessing pipeline and returns a predicted fare in INR.

## Implementation notes

- Run the app from the repository root because `app.py` uses relative artifact and data paths.
- The checked-in `requirements.txt` covers the Streamlit runtime. Re-running every analysis notebook also requires Jupyter, Matplotlib, Seaborn, SciPy, statsmodels, WordCloud, ydata-profiling, and optionally the SageMaker SDK.
- `app.py` currently refits and rewrites `preprocessor.joblib` at startup before loading it for inference. A production deployment should build artifacts offline and keep the serving process read-only.
- The SageMaker section is an experiment recorded in the training notebook; it requires an AWS account, IAM permissions, an S3 bucket, and SageMaker-specific configuration.


