#!/bin/bash

IND_TEST_FILE="${1:-./data/ind_test_set.jsonl}"
OOD_TEST_FILE="${2:-./data/ood_test_set.jsonl}"
EVAL_BATCH_SIZE="${3:-8}"
API_KEY="${4:-token-abc123}"
BASE_URL="${5:-http://localhost:6544/v1/}"
MODEL_NAME="${6:-base_model}"
MAX_WORKERS="${7:-30}"

if [ ! -f "$IND_TEST_FILE" ] || [ ! -f "$OOD_TEST_FILE" ]; then
    echo "Usage: $0 <ind_test_file> <ood_test_file> [eval_batch_size] [api_key] [base_url] [model_name] [max_workers]"
    exit 1
fi

python eval_api.py \
    "$IND_TEST_FILE" \
    "$OOD_TEST_FILE" \
    --eval_batch_size "$EVAL_BATCH_SIZE" \
    --openai_api_key "$API_KEY" \
    --openai_base_url "$BASE_URL" \
    --openai_model "$MODEL_NAME" \
    --max_workers "$MAX_WORKERS" 