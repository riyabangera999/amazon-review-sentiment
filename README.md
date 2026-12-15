# Amazon Reviews Sentiment Analysis

STAT GR5293 — Lectures 22–23: Machine Learning Pipeline (November 30, 2026).

This repository demonstrates a small, reproducible sentiment classification workflow using Python and scikit-learn. It implements rating-based labels, review text preprocessing, chronological train/test splitting, a dummy baseline, TF-IDF with logistic regression, and model evaluation using macro-F1 and a confusion matrix.

## Dataset

The included CSV contains 24 **synthetic, illustrative reviews**, not actual Amazon customer data. The columns follow the lecture's review schema. Star ratings are proxy labels: 1–2 = negative (0), 3 = neutral (1), 4–5 = positive (2). Only review headline and body are model inputs. The first 18 records are used for training and the final six for testing by date. Results are a demonstration, not evidence of real-world model accuracy.

## Run locally

With Python 3.10 or later and uv installed:

```bash
uv sync
uv run python train.py
uv run python -m unittest -v
```

Alternatively:

```bash
python -m pip install -r requirements.txt
python train.py
python -m unittest -v
```

Use an authorized, locally stored CSV with the same column names by passing `--data path/to/reviews.csv --cutoff YYYY-MM-DD` to `train.py`. Do not publish private data or credentials.

## Files

- `preprocess.py`: review loading and sentiment encoding
- `train.py`: model training and evaluation
- `test_preprocess.py`: unit tests
- `data/samples/reviews.csv`: synthetic demonstration dataset
- `pyproject.toml` and `requirements.txt`: Python dependencies

## Reference

STAT GR5293, Iordan Slavov, Lectures 22–23 (November 30, 2026), ML Pipeline. This is a simplified local implementation of the lecture workflow, without AWS or large-scale data processing.
