#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

echo "===================================="
echo "DetoxSocMed-MD Research Environment"
echo "===================================="

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
fi

mkdir -p data processed logs
mkdir -p results/tables results/figures

echo "Checking GitHub connection..."
git remote -v

echo "Synchronizing GitHub..."
git pull --ff-only origin main

echo "Checking Python environment..."
python --version

echo "Checking source code..."
python -m compileall -q scripts/

echo "Checking research scripts..."
find scripts -name "*.py"

echo "Running Objective 1 analysis..."

if [ -f scripts/analyze_objective1.py ]; then
    python -u scripts/analyze_objective1.py
else
    echo "ERROR: Analysis script not found."
    exit 1
fi

echo "Available analysis results:"
find results -type f

echo "Research analysis completed."
