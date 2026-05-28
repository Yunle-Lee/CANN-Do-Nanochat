#!/bin/bash

# nanochat-CANN speedrun for Huawei Ascend NPU
# This is an adapted version of speedrun.sh for the Ascend NPU platform.
# Designed to run on a single Ascend 910B3 NPU node.
# 
# Note: With 1 NPU (vs 8 GPUs), training will be ~8x slower (~24 hours for GPT-2 grade).

# Launch examples:
# bash runs/speedrun_npu.sh
# screen -L -Logfile runs/speedrun_npu.log -S speedrun bash runs/speedrun_npu.sh

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-cann"
mkdir -p $NANOCHAT_BASE_DIR

# -----------------------------------------------------------------------------
# Python venv setup (no uv needed - use system torch_npu)

# Activate the existing environment with torch_npu installed
# (adjust path if needed)
# source .venv/bin/activate

# -----------------------------------------------------------------------------
# wandb setup
if [ -z "$WANDB_RUN" ]; then
    WANDB_RUN=dummy
fi

# -----------------------------------------------------------------------------
# Report
python -m nanochat.report reset

# -----------------------------------------------------------------------------
# Tokenizer

# Download pretraining dataset shards
python -m nanochat.dataset -n 8
python -m nanochat.dataset -n 170 &
DATASET_DOWNLOAD_PID=$!

# Train tokenizer
python -m scripts.tok_train
python -m scripts.tok_eval

# -----------------------------------------------------------------------------
# Base model (pretraining)

echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

# Single NPU training - use --device-type=npu
# Use a smaller model (d4-d6) for quick testing or d20+ for full GPT-2 grade
# Adjust --device-batch-size if OOM, e.g. 16, 8, 4
torchrun --standalone --nproc_per_node=1 -m scripts.base_train -- \
    --depth=12 \
    --device-type=npu \
    --device-batch-size=8 \
    --run=$WANDB_RUN

# Evaluate
torchrun --standalone --nproc_per_node=1 -m scripts.base_eval -- \
    --device-type=npu \
    --device-batch-size=8

# -----------------------------------------------------------------------------
# SFT

curl -L -o $NANOCHAT_BASE_DIR/identity_conversations.jsonl \
    https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl

torchrun --standalone --nproc_per_node=1 -m scripts.chat_sft -- \
    --device-type=npu \
    --device-batch-size=8 \
    --run=$WANDB_RUN

torchrun --standalone --nproc_per_node=1 -m scripts.chat_eval -- \
    --device-type=npu \
    -i sft

# python -m scripts.chat_cli --device-type=npu -p "Why is the sky blue?"
# python -m scripts.chat_web --device-type=npu

# -----------------------------------------------------------------------------
# Report
python -m nanochat.report generate
