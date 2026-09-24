#!/usr/bin/env bash
# Reproduce every number and figure in the README from a clean checkout.
set -euo pipefail

echo "==> installing"
pip install -e ".[dev]" --quiet

echo "==> linting"
ruff check src tests

echo "==> running the test suite"
pytest -q

echo "==> running the experiment (this takes about 30 seconds)"
python -m rtad evaluate --out results --figures

echo
echo "Done. Tables in results/*.csv, figures in results/*.png"
