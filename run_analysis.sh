#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

mkdir -p results/tables
mkdir -p results/figures
mkdir -p logs
mkdir -p processed

echo "=================================="
echo "DetoxSocMed-MD Research Analysis"
echo "=================================="

run_step() {
    if [ ! -f "$1" ]; then
        echo "ERROR: Missing script $1"
        exit 1
    fi

    echo "Executing: $1"
    python -u "$1"
}

echo "Checking Python syntax..."
python -m compileall -q scripts/

echo "Stage 1: Dataset preparation"
run_step scripts/prepare_data.py

echo "Stage 2: Label mapping"
run_step scripts/tree_label_mapping.py

echo "Stage 3: Objective 1 analysis"
run_step scripts/analyze_objective1.py

echo "Stage 4: Model training"
run_step scripts/train_models.py

echo "Stage 5: Model evaluation"
run_step scripts/evaluate_publication.py

echo "Generated research files:"
find results -type f

echo "Research pipeline completed."
