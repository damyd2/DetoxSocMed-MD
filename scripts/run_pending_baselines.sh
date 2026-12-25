#!/usr/bin/env bash

set -euo pipefail

OUTPUT="${1:-results/baselines}"

mkdir -p "$OUTPUT/logs"

SEEDS=(42 123 2024 2025 2026)
MODELS=(roberta deberta)
CLASSES=(3 6)

for MODEL in "${MODELS[@]}"; do
    for CLASS in "${CLASSES[@]}"; do
        for SEED in "${SEEDS[@]}"; do

            echo "================================"
            echo "Model: $MODEL"
            echo "Classes: $CLASS"
            echo "Seed: $SEED"
            echo "================================"

            python -u scripts/train_transformer_baselines.py \
                --model "$MODEL" \
                --classes "$CLASS" \
                --seed "$SEED" \
                --epochs 5 \
                --batch-size 2 \
                --output "$OUTPUT" \
                2>&1 | tee "$OUTPUT/logs/${MODEL}_${CLASS}_${SEED}.log"

        done
    done
done

echo "All transformer experiments completed."
