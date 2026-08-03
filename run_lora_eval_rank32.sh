#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash run_lora_eval_rank32.sh
#
# Notes:
# - This script is dedicated to rank-32 LoRA checkpoints so inference adapter shapes stay
#   aligned with training.
# - We build CLI args as a bash array to avoid line-break / copy-paste corruption.

# Checkpoint path for rank-32 LoRA evaluation.
# Update the iteration directory after the training run reaches your target checkpoint.
CKPT_PATH="${CKPT_PATH:-/workspace/cosmos_policy/cosmos_v2_lora/robocasa_lora_F_rank32_lr1e4/checkpoints/iter_000030000/model}"

# Fail fast with a clear message if checkpoint is missing.
if [[ ! -d "${CKPT_PATH}" ]]; then
  echo "Checkpoint not found: ${CKPT_PATH}" >&2
  echo "Available checkpoints:" >&2
  ls /workspace/cosmos_policy/cosmos_v2_lora/robocasa_lora_F_rank32_lr1e4/checkpoints/ 2>/dev/null >&2
  exit 1
fi

ARGS=(
  -m cosmos_policy.experiments.robot.robocasa.run_robocasa_eval
  # Keep inference LoRA shapes aligned with rank-32 training.
  --config cosmos_predict2_2b_480p_robocasa_lora_rank32_single_gpu__inference
  --ckpt_path "${CKPT_PATH}"
  --config_file cosmos_policy/config/config.py
  --use_wrist_image True
  --num_wrist_images 1
  --use_proprio True
  --normalize_proprio True
  --unnormalize_actions True
  --dataset_stats_path /workspace/models/Cosmos-Policy-RoboCasa-Predict2-2B/robocasa_dataset_statistics.json
  --t5_text_embeddings_path /workspace/models/Cosmos-Policy-RoboCasa-Predict2-2B/robocasa_t5_embeddings.pkl
  --trained_with_image_aug True
  --chunk_size 32
  --num_open_loop_steps 8
  --task_name TurnOffMicrowave
  --num_trials_per_task 50
  --run_id_note lora_rank32_eval
  --local_log_dir /workspace/cosmos_policy/experiments/robot/robocasa/logs/
  --seed 195
  --randomize_seed False
  --deterministic True
  --num_denoising_steps_action 5
  --num_denoising_steps_future_state 1
  --num_denoising_steps_value 1
  --data_collection False
)

# Run with the same dependency group/extra as the training environment.
uv run --extra cu128 --group robocasa --python 3.10 python "${ARGS[@]}"
