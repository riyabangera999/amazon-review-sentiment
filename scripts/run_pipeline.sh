#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MPLBACKEND=Agg

echo "=== Dependency setup ==="
uv sync --locked

echo "=== Code quality checks ==="
uv run ruff check .
uv run ruff format --check .

echo "=== Automated tests ==="
uv run pytest -v

if [[ "${1:-}" == "--verify-only" ]]; then
    echo "Existing pipeline artifacts:"
    ls -lh models/ reports/ reports/figures/
    echo "Verification completed successfully."
    exit 0
fi

if [[ -n "${SAMPLE_S3_URI:-}" ]]; then
    echo "=== Download Athena sample ==="
    bash scripts/download_sample.sh
fi

if [[ ! -d data/samples ]] || [[ -z "$(find data/samples -type f -print -quit)" ]]; then
    echo "No local sample found. Set SAMPLE_S3_URI or populate data/samples/."
    exit 1
fi

echo "=== Data preprocessing ==="
uv run python -m amazon_review_sentiment.preprocess

echo "=== Model training ==="
uv run python -m amazon_review_sentiment.train

echo "=== Model evaluation ==="
uv run python -m amazon_review_sentiment.evaluate

echo "=== Learning curve analysis ==="
uv run python -m amazon_review_sentiment.learning_curve

echo "=== Export MLflow experiments ==="
uv run python -m amazon_review_sentiment.export_runs

echo "=== Pipeline completed successfully ==="
