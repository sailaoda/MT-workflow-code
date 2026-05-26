#!/bin/bash

set -e

RESULTS_DIR="${1:-./eval_results}"
BATCH_SIZE="${2:-64}"
TIMEOUT_MINUTES="${3:-30}"
NUM_GPUS="${4:-8}"

TIMEOUT_SECONDS=$((TIMEOUT_MINUTES * 60))

if [ ! -d "$RESULTS_DIR" ]; then
    echo "Error: Results directory not found: $RESULTS_DIR"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v nvidia-smi &> /dev/null; then
    echo "Error: nvidia-smi command not available"
    exit 1
fi

GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)

if [ "$GPU_COUNT" -lt "$NUM_GPUS" ]; then
    NUM_GPUS=$GPU_COUNT
fi

python "$SCRIPT_DIR/multi_gpu_eval.py" \
    --results_dir "$RESULTS_DIR" \
    --num_gpus "$NUM_GPUS" \
    --batch_size "$BATCH_SIZE" \
    --timeout "$TIMEOUT_SECONDS"

exit_code=$?

if [ $exit_code -eq 0 ]; then
    python "$SCRIPT_DIR/merge_gpu_shards.py" \
        --results_dir "$RESULTS_DIR" \
        --total_shards "$NUM_GPUS"
    
    merge_exit_code=$?
    
    if [ $merge_exit_code -eq 0 ]; then
        echo "8GPU evaluation and merge completed"
    else
        echo "8GPU evaluation completed, but merge failed"
        echo "Manually run: python merge_gpu_shards.py --results_dir $RESULTS_DIR --total_shards $NUM_GPUS"
    fi
else
    echo "8GPU evaluation failed"
    echo "Check log file: multi_gpu_eval.log"
fi

exit $exit_code