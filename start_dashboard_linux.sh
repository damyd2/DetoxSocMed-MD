#!/usr/bin/env bash

set -e

cd "$(dirname "$0")"

source .venv/bin/activate

echo "LIAR2 Lab - Research Results Explorer"
echo "DetoxSocMed-MD"
echo "Dashboard port: 8600"

exec python -m streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port 8600 \
    --browser.serverPort 8600 \
    --server.headless true
