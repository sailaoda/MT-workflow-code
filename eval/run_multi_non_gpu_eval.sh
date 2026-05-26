#!/bin/bash

set -e

RESULTS_DIR="${1:-./eval_results}"
TIMEOUT_SECONDS="${2:-300}"
MAX_WORKERS="${3:-0}"
MAX_MODELS="${4:-}"

if [ ! -d "$RESULTS_DIR" ]; then
    echo "Error: Results directory not found: $RESULTS_DIR"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python -c "import crystalbleu" 2>/dev/null || {
    echo "Error: crystalbleu package not available"
    echo "Please install: pip install crystalbleu"
    exit 1
}

python -c "import sys; sys.path.append('./TSED'); from TSED import Calculate" 2>/dev/null || {
    echo "Error: TSED package not available"
    echo "Please check TSED path: ./TSED"
    exit 1
}

for pkg in numpy pandas tqdm nltk; do
    python -c "import $pkg" 2>/dev/null || {
        echo "Error: $pkg package not installed"
        exit 1
    }
done

CMD_ARGS="--results_dir $RESULTS_DIR --timeout $TIMEOUT_SECONDS"

if [ "$MAX_WORKERS" -ne 0 ]; then
    CMD_ARGS="$CMD_ARGS --max_workers $MAX_WORKERS"
fi

if [ -n "$MAX_MODELS" ]; then
    CMD_ARGS="$CMD_ARGS --max_models $MAX_MODELS"
fi

python "$SCRIPT_DIR/multi_non_gpu_eval.py" $CMD_ARGS

exit_code=$?

if [ $exit_code -eq 0 ]; then
    echo "Multi-process non-GPU evaluation completed"
else
    echo "Multi-process non-GPU evaluation failed"
    echo "Check log file: multi_non_gpu_eval.log"
fi

exit $exit_code 