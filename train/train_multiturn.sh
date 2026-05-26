#!/bin/bash

MODEL_ID_OR_PATH="${1}"
IND_TRAIN_FILE="${2}"
IND_TEST_FILE="${3}"
OOD_TEST_FILE="${4}"

EPOCHS=${EPOCHS:-3}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-16384}
BATCH_SIZE_PER_DEVICE=${BATCH_SIZE_PER_DEVICE:-1}
EVAL_BATCH_SIZE_PER_DEVICE=${EVAL_BATCH_SIZE_PER_DEVICE:-1}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-4}
LEARNING_RATE=${LEARNING_RATE:-1e-5}
WARMUP_RATIO=${WARMUP_RATIO:-0.1}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-0.3}

SAVE_STRATEGY="epoch"
SAVE_TOTAL_LIMIT=2
OUTPUT_SUBDIR_NAME="${OUTPUT_SUBDIR_NAME:-optimized_run}"

NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
if [ "$NUM_GPUS" -eq 0 ]; then
    NUM_GPUS=1
fi

if [ -z "$MODEL_ID_OR_PATH" ] || [ -z "$IND_TRAIN_FILE" ] || [ -z "$IND_TEST_FILE" ] || [ -z "$OOD_TEST_FILE" ]; then
    echo "Usage: $0 <model_id_or_path> <ind_train_file> <ind_test_file> <ood_test_file>"
    exit 1
fi

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
WORKFLOWLLM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${WORKFLOWLLM_DIR}" || { echo "Error: Cannot change directory"; exit 1; }

TRAIN_SCRIPT_PATH="./train_optimized.py"

for file in "${TRAIN_SCRIPT_PATH}" "${IND_TRAIN_FILE}" "${IND_TEST_FILE}" "${OOD_TEST_FILE}"; do
    if [ ! -f "${file}" ]; then 
        echo "Error: File not found ${file}"
        exit 1
    fi
done

CMD_ARGS=""
CMD_ARGS+=" --model_id ${MODEL_ID_OR_PATH}"
CMD_ARGS+=" --ind_train_file ${IND_TRAIN_FILE}"
CMD_ARGS+=" --ind_test_file ${IND_TEST_FILE}"
CMD_ARGS+=" --ood_test_file ${OOD_TEST_FILE}"
CMD_ARGS+=" --epochs ${EPOCHS}"
CMD_ARGS+=" --max_seq_length ${MAX_SEQ_LEN}"
CMD_ARGS+=" --batch_size ${BATCH_SIZE_PER_DEVICE}"
CMD_ARGS+=" --eval_batch_size ${EVAL_BATCH_SIZE_PER_DEVICE}"
CMD_ARGS+=" --learning_rate ${LEARNING_RATE}"
CMD_ARGS+=" --warmup_ratio ${WARMUP_RATIO}"
CMD_ARGS+=" --max_grad_norm ${MAX_GRAD_NORM}"
CMD_ARGS+=" --gradient_accumulation_steps ${GRAD_ACCUM_STEPS}"
CMD_ARGS+=" --save_total_limit ${SAVE_TOTAL_LIMIT}"
CMD_ARGS+=" --output_dir_name ${OUTPUT_SUBDIR_NAME}"
CMD_ARGS+=" --do_train --do_eval"

LOG_DIR="./logs"
mkdir -p "${LOG_DIR}"
MODEL_NAME=$(basename "${MODEL_ID_OR_PATH}" | sed 's/[^a-zA-Z0-9_.-]/_/g')
TRAIN_DATA_NAME=$(basename "${IND_TRAIN_FILE%.jsonl}")
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
LOG_FILE="${LOG_DIR}/train_${MODEL_NAME}_${TRAIN_DATA_NAME}_${TIMESTAMP}.log"

DEEPSPEED_CONFIG="./config/ds_config.json"
if [ ! -f "${DEEPSPEED_CONFIG}" ]; then
    accelerate launch --num_processes "${NUM_GPUS}" --main_process_port 29502 "${TRAIN_SCRIPT_PATH}" ${CMD_ARGS} > "${LOG_FILE}" 2>&1 &
else
    accelerate launch --num_processes "${NUM_GPUS}" --main_process_port 29502 "${TRAIN_SCRIPT_PATH}" ${CMD_ARGS} > "${LOG_FILE}" 2>&1 &
fi

BG_PID=$!

exit $? 