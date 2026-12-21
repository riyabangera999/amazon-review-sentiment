# Amazon Reviews Sentiment Classification

**STAT GR5293 · Fall 2026 · Riya Bangera**  
ML Pipeline (Project Version 2)

This project combines cloud-scale data engineering and statistical NLP to classify Amazon customer reviews as negative, neutral, or positive. It uses the four assigned product categories: Beauty, Health & Personal Care (file category Health_Personal_Care), Mobile_Apps, and Music.

## Architecture

Raw gzip TSV files in S3 → Athena external table → partitioned Parquet → full-data EDA → deterministic 1% sample → chronological split → TF-IDF and classifiers → validation-based model selection → held-out test metrics and learning curves.

MLflow records training parameters and validation results. Pytest, Ruff, and a reproducible `uv.lock` support software quality.

## Dataset and splits

| Category | Full reviews | Hash sample |
|---|---:|---:|
| Beauty | 5,115,666 | 50,991 |
| Health & Personal Care | 5,331,449 | 53,804 |
| Mobile_Apps | 5,033,376 | 50,327 |
| Music | 4,751,577 | 47,525 |
| Total | 20,232,068 | 202,647 |

The four Amazon Customer Reviews category archives were downloaded separately. The original TSV files were compressed with gzip, uploaded to S3, and converted with Athena. Full-data analyses were performed in Athena; model training uses the sample.

Stars 1–2 map to negative (0), star 3 to neutral (1), and stars 4–5 to positive (2). Headline and body are concatenated, nulls and invalid values handled, duplicate review IDs removed, and whitespace normalized. The star rating is used only for the target, not as a model feature.

| Split | Reviews | Review dates |
|---|---:|---|
| Train | 162,063 | 1995-11-11 – 2015-03-05 |
| Validation | 20,254 | 2015-03-06 – 2015-06-03 |
| Test | 20,330 | 2015-06-04 – 2015-08-31 |

Split boundaries are determined using date quantiles corresponding to approximately 80% and 90% of the sample. Entire dates remain in one split.

## Recorded results

| Model | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 0.8944 | 0.7697 | 0.8874 | 0.7657 |
| Multinomial Naive Bayes | 0.8541 | 0.7240 | 0.8459 | 0.7195 |
| LightGBM + SVD | 0.8405 | 0.7028 | 0.8303 | 0.6926 |
| Majority baseline | 0.7941 | 0.2951 | 0.7892 | 0.2941 |

Logistic regression was selected on validation macro-F1 before evaluating the later test period. The neutral class remains the most difficult (test F1 0.5341), while positive F1 reaches 0.9445. Accuracy alone is not sufficient because most reviews are positive. The learning curve shows validation macro-F1 plateauing around 0.77.

![Validation and test macro-F1](reports/figures/model_comparison.png)

![Logistic regression confusion matrix](reports/figures/confusion_logistic_regression.png)

![Learning curve](reports/figures/learning_curve.png)

The attached numerical outputs and images are from the original SageMaker experiment. The hyperparameters were subsequently moved into `configs/config.yaml` without intentionally changing their values. Re-execution can produce slightly different runtimes and floating-point results.

## Reproduce

Prerequisites: Python 3.12, uv, AWS CLI (for S3), AWS permissions to access your dataset, and Athena with an appropriately configured query output location. The original run used an AWS Academy SageMaker notebook instance (ml.t3.medium).

1. Place the four gzip-compressed TSV files in an S3 prefix ending in `final_project/raw/`.
2. In Athena, run the statements in `sql/01_ingest.sql`, `sql/02_eda.sql`, and `sql/03_sample.sql` one at a time, replacing `YOUR_BUCKET` with your bucket name. These are reconstructed reproducibility queries; the aggregate CSVs in `reports/athena/` are the original exported outputs. Use empty CTAS destination prefixes for new tables; avoid rerunning into existing destinations. Athena data scans can incur charges.
3. From the repository root, install the locked dependencies and run tests:

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

4. Download your sample into `data/samples/` (or place equivalent Parquet files there) and run the pipeline:

```bash
export SAMPLE_S3_URI="s3://YOUR_BUCKET/final_project/sample/"
bash scripts/run_pipeline.sh
```

If the sample is already local, omit the environment variable. The shell script handles the local ML pipeline and experiment export; Athena preparation remains a separate cloud-side step. It runs model training again and appends MLflow runs. To verify an existing run without retraining, use `bash scripts/run_pipeline.sh --verify-only` in the workspace containing saved models.

## Project layout

- `src/amazon_review_sentiment/` — cleaning, feature generation, training, evaluation, learning curve and MLflow export
- `configs/config.yaml` — model parameters, seed and temporal split settings
- `sql/` — Athena setup, EDA and deterministic sampling queries
- `scripts/` — sample retrieval and pipeline automation
- `tests/` — unit and integration tests using synthetic data
- `reports/` — original aggregate results, confusion matrices, learning curve, and Athena EDA exports
- `pyproject.toml` and `uv.lock` — dependencies
- `.github/workflows/ci.yml` — optional GitHub Actions lint/test workflow

Raw datasets, production credentials, model binaries, the MLflow database and the virtual environment are excluded from public version control.

## Scope and limitations

The labels are proxies based on star ratings, rather than independent human sentiment annotations. Historical reviews and class imbalance limit generalizability to new products or current text. The final classifier uses text features only. The four-model comparison includes a compressed LightGBM representation; transformer and online-learning extensions were not run. MLflow experiment tracking was verified via its Python client; the dashboard did not load reliably on the lab notebook.
