#!/usr/bin/env bash
set -euo pipefail

# Keep checkpoints/logs on the mounted workspace instead of `/tmp/imaginaire4-output`.
export IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-/workspace}"
# Reuse the dataset layout expected by the RoboCasa config unless the caller overrides it.
export BASE_DATASETS_DIR="${BASE_DATASETS_DIR:-/workspace}"

# Centralize the launch arguments so shell line-wrapping cannot split `-m` or config overrides.
ARGS=(
  torchrun
  --nproc_per_node=1
  --master_port "${MASTER_PORT:-12341}"
  -m cosmos_policy.scripts.train
  --config=cosmos_policy/config/config.py
  --
  experiment=cosmos_predict2_2b_480p_robocasa_lora_single_gpu
  trainer.grad_accum_iter="${GRAD_ACCUM_ITER:-8}"
  job.name="${JOB_NAME:-robocasa_lora_run1}"
)

# Reuse the same uv environment layout as the existing training command.
uv run --extra cu128 --group robocasa --python 3.10 "${ARGS[@]}"
