#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SAMPLE_S3_URI:?Set SAMPLE_S3_URI to the Athena sample S3 prefix.}"
mkdir -p data/samples
aws s3 sync "$SAMPLE_S3_URI" data/samples/
