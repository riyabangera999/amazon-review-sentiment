# Amazon Reviews Sentiment Classification

**STAT GR5293 · Fall 2026 · Riya Bangera**  
ML Pipeline (Project Version 2)

This project combines cloud-scale data engineering and statistical NLP to classify Amazon customer reviews as negative, neutral, or positive. It uses the four assigned product categories: Beauty, Health & Personal Care (`Health_Personal_Care`), `Mobile_Apps`, and Music.

## Architecture

Raw gzip TSV files in S3 → Athena external table → Partitioned Parquet → Full-data EDA → Deterministic 1% sample → Chronological split → TF-IDF and classifiers → Validation-based model selection → Held-out test evaluation and learning curves.

MLflow records training parameters and validation results. Pytest, Ruff, GitHub Actions, and a reproducible `uv.lock` support software quality and reproducibility.

## Dataset and Splits

| Category | Full Reviews | Hash Sample |
|---|---:|---:|
| Beauty | 5,115,666 | 50,991 |
| Health & Personal Care | 5,331,449 | 53,804 |
| Mobile Apps | 5,033,376 | 50,327 |
| Music | 4,751,577 | 47,525 |
| **Total** | **20,232,068** | **202,647** |

The four Amazon Customer Reviews category archives were downloaded separately. The original TSV files were compressed with gzip, uploaded to S3, and converted to partitioned Parquet using Athena. Full-data analyses were performed in Athena, while model training used the deterministic sample.

### Exploratory Data Analysis

- Review volume and average ratings by product category.
- Exact and approximate distinct customer and product counts.
- Star-rating and sentiment distributions.
- Review length and temporal trends.
- Verified versus unverified purchase ratings.
- Data quality and missing-value checks.
- TSV versus Parquet query performance.

The grouped-count query ran approximately 29.9 times faster on Parquet than TSV in the recorded benchmark.

### Sentiment Labels

| Star Rating | Sentiment | Label |
|---|---|---:|
| 1–2 | Negative | 0 |
| 3 | Neutral | 1 |
| 4–5 | Positive | 2 |

Review headlines and bodies are concatenated, nulls and invalid values are handled, duplicate review IDs are removed, and whitespace is normalized. Star ratings are used only to construct the target, not as model features.

### Chronological Split

| Split | Reviews | Review Dates |
|---|---:|---|
| Train | 162,063 | 1995-11-11 – 2015-03-05 |
| Validation | 20,254 | 2015-03-06 – 2015-06-03 |
| Test | 20,330 | 2015-06-04 – 2015-08-31 |

Split boundaries are determined using date quantiles corresponding to approximately 80% and 90% of the sample. Entire dates remain in one split, ensuring that later reviews are held out for evaluation.

## Feature Engineering

The pipeline uses TF-IDF text vectorization with:

- Maximum of 50,000 features
- Unigrams and bigrams
- Minimum document frequency of 5
- Sublinear term-frequency scaling

The vectorizer is fitted only on training data to prevent validation and test data leakage. Class weighting is used where appropriate to address sentiment imbalance.

## Model Results

| Model | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **0.8944** | **0.7697** | **0.8874** | **0.7657** |
| Multinomial Naive Bayes | 0.8541 | 0.7240 | 0.8459 | 0.7195 |
| LightGBM + SVD | 0.8405 | 0.7028 | 0.8303 | 0.6926 |
| Majority Baseline | 0.7941 | 0.2951 | 0.7892 | 0.2941 |

Logistic regression was selected based on validation macro-F1 before evaluating the later test period. The neutral class remains the most difficult, with a test F1 of 0.5341, while positive sentiment reaches an F1 of 0.9445.

Accuracy alone is insufficient because most reviews are positive. Macro-F1 provides a more balanced evaluation across the three sentiment classes.

### Model Comparison

![Validation and test macro-F1](reports/figures/model_comparison.png)

### Confusion Matrix

![Logistic regression confusion matrix](reports/figures/confusion_logistic_regression.png)

### Learning Curve

![Learning curve](reports/figures/learning_curve.png)

Validation macro-F1 plateaus around 0.77 as the training sample increases, while the gap between training and validation performance narrows.

## Experiment Tracking and Reproducibility

MLflow records model names, training parameters, validation accuracy, macro-F1, and training runtimes in a local SQLite tracking database.

The complete automated pipeline was successfully rerun after moving the hyperparameters into `configs/config.yaml`. All four models reproduced their original validation and test metrics at the recorded precision. Eight completed MLflow runs were recorded across the two executions, with differences in training runtimes.

The committed CSV files and figures reflect the original execution.

## Software Quality

- 11 unit and integration tests passed.
- Ruff linting and formatting checks passed.
- GitHub Actions CI completed successfully.
- Dependencies are locked using `uv.lock`.
- The complete automated ML pipeline executed successfully.

## Reproduce the Project

### Prerequisites

- Python 3.12
- uv
- AWS CLI
- AWS permissions to access the dataset
- Amazon Athena with a configured query output location

The original execution used an AWS Academy SageMaker notebook instance (`ml.t3.medium`).

### 1. Prepare the Data

Place the four gzip-compressed TSV files in an S3 prefix ending in `final_project/raw/`.

In Athena, run the statements in the following SQL files one at a time:

- `sql/01_ingest.sql`
- `sql/02_eda.sql`
- `sql/03_sample.sql`

Replace `YOUR_BUCKET` with your S3 bucket name. These are reconstructed reproducibility queries; the aggregate CSVs in `reports/athena/` are the original exported outputs.

Use empty CTAS destination prefixes for new tables and avoid rerunning into existing destinations. Athena data scans can incur charges.

### 2. Install Dependencies and Run Tests

From the repository root:

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

### 3. Run the Complete Pipeline

```bash
export SAMPLE_S3_URI="s3://YOUR_BUCKET/final_project/sample/"
bash scripts/run_pipeline.sh
```

If the sample is already available in `data/samples/`, run:

```bash
unset SAMPLE_S3_URI
bash scripts/run_pipeline.sh
```

The script handles dependency setup, code quality checks, automated testing, data preprocessing, model training, evaluation, learning curve analysis, and MLflow experiment export.

Athena data preparation remains a separate cloud-side step. Running the pipeline again retrains the models and appends new MLflow runs.

### 4. Verify Existing Artifacts

To verify an existing execution without retraining, run the following in the workspace containing the saved models:

```bash
bash scripts/run_pipeline.sh --verify-only
```

## Project Structure

```text
amazon-review-sentiment/
├── .github/
│   └── workflows/
│       └── ci.yml
├── configs/
│   └── config.yaml
├── reports/
│   ├── athena/
│   │   ├── category_summary.csv
│   │   ├── data_quality.csv
│   │   ├── review_length.csv
│   │   ├── sample_summary.csv
│   │   ├── temporal_trends.csv
│   │   └── verified_purchase_rating.csv
│   ├── figures/
│   │   ├── confusion_dummy.png
│   │   ├── confusion_lightgbm.png
│   │   ├── confusion_logistic_regression.png
│   │   ├── confusion_naive_bayes.png
│   │   ├── learning_curve.png
│   │   └── model_comparison.png
│   ├── category_metrics.csv
│   ├── learning_curve.csv
│   ├── mlflow_runs.csv
│   ├── model_test.csv
│   ├── model_validation.csv
│   ├── per_class_metrics.csv
│   └── split_summary.csv
├── scripts/
│   ├── download_sample.sh
│   └── run_pipeline.sh
├── sql/
│   ├── 01_ingest.sql
│   ├── 02_eda.sql
│   └── 03_sample.sql
├── src/
│   └── amazon_review_sentiment/
│       ├── __init__.py
│       ├── config.py
│       ├── evaluate.py
│       ├── export_runs.py
│       ├── learning_curve.py
│       ├── preprocess.py
│       └── train.py
├── tests/
│   ├── integration/
│   │   └── test_pipeline.py
│   └── unit/
│       └── test_preprocess.py
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
└── uv.lock
```

Raw datasets, production credentials, model binaries, the MLflow database, and the virtual environment are excluded from public version control.

## Limitations

- Sentiment labels are proxies based on star ratings rather than independent human annotations.
- Historical reviews and class imbalance limit generalizability to contemporary reviews and new products.
- The classifier uses text features only.
- Transformer and online-learning extensions were not implemented.
- MLflow experiment tracking was verified through its Python client because the dashboard did not load reliably in the lab environment.

## Conclusion

This project demonstrates an end-to-end, reproducible machine learning pipeline combining AWS data engineering, statistical NLP, experiment tracking, and automated software testing.

Logistic regression achieved the strongest held-out performance, with **88.74% test accuracy and 0.7657 macro-F1** across 20,330 test reviews.

---

**Riya Bangera**  
MA in Statistics, Columbia University  
STAT GR5293 · Fall 2026
