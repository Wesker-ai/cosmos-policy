#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash run_verify_lora_runtime.sh
#
# Notes:
# - Keep the verification command in a workspace script to avoid terminal line-wrap corruption.
# - Use a bash array so each CLI argument is passed exactly once.

# Runtime verification should load the local DCP `model/` directory used by inference.
CKPT_PATH="/workspace/cosmos_policy/cosmos_v2_lora/robocasa_lora_run1/checkpoints/iter_000000500/model"

# Fail fast with a clear message if the target checkpoint directory is missing.
if [[ ! -d "${CKPT_PATH}" ]]; then
  echo "Checkpoint directory not found: ${CKPT_PATH}" >&2
  echo "Please update CKPT_PATH in run_verify_lora_runtime.sh to an existing DCP model directory." >&2
  exit 1
fi

# Keep arguments in an array to prevent copy/paste or shell parsing issues around `-m`-style options.
ARGS=(
  verify_lora_runtime.py
  --ckpt_path "${CKPT_PATH}"
  --config cosmos_predict2_2b_480p_robocasa_lora_single_gpu__inference
  --config_file cosmos_policy/config/config.py
)

# Reuse the same uv environment layout as training/eval to verify the loaded LoRA weights at runtime.
uv run --extra cu128 --group robocasa --python 3.10 python "${ARGS[@]}"
