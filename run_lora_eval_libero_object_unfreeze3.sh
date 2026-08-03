#!/usr/bin/env bash
set -euo pipefail

# Evaluate the LIBERO-Object rank-32 LoRA checkpoint with the final three
# transformer blocks unfrozen during training. Run from /workspace inside the
# LIBERO GPU container.
#
# Default: 1 trial per task (10 episodes) smoke test.
# Full benchmark: NUM_TRIALS_PER_TASK=50 bash run_lora_eval_libero_object_unfreeze3.sh

cd "$(dirname "$0")"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

DATASET_ROOT="${DATASET_ROOT:-/workspace/LIBERO-Cosmos-Policy}"
CKPT_PATH="${CKPT_PATH:-/workspace/cosmos_policy/cosmos_v2_lora/libero_object_lora_r32_unfreeze3_base3e6_a2_wrist2_lr3e5/checkpoints/iter_000020000/model}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-1}"
RUN_ID_NOTE="${RUN_ID_NOTE:-libero_object_lora_r32_unfreeze3_base3e6_a2_wrist2_lr3e5_iter20000_smoke_${NUM_TRIALS_PER_TASK}trial_egl}"

for path in \
  "${CKPT_PATH}" \
  "${DATASET_ROOT}/success_only/dataset_statistics.json" \
  "${DATASET_ROOT}/success_only/t5_embeddings.pkl"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing required path: ${path}" >&2
    exit 1
  fi
done

ARGS=(
  -m cosmos_policy.experiments.robot.libero.run_libero_eval
  --config cosmos_predict2_2b_480p_libero_lora_rank32_single_gpu__inference
  --ckpt_path "${CKPT_PATH}"
  --config_file cosmos_policy/config/config.py
  --use_wrist_image True
  --num_wrist_images 1
  --use_proprio True
  --normalize_proprio True
  --unnormalize_actions True
  --dataset_stats_path "${DATASET_ROOT}/success_only/dataset_statistics.json"
  --t5_text_embeddings_path "${DATASET_ROOT}/success_only/t5_embeddings.pkl"
  --trained_with_image_aug True
  --chunk_size 16
  --num_open_loop_steps 16
  --task_suite_name libero_object
  --num_trials_per_task "${NUM_TRIALS_PER_TASK}"
  --local_log_dir cosmos_policy/experiments/robot/libero/logs/
  --available_gpus "${AVAILABLE_GPUS:-0}"
  --seed "${SEED:-195}"
  --randomize_seed False
  --deterministic True
  --use_variance_scale False
  --ar_future_prediction False
  --ar_value_prediction False
  --use_jpeg_compression True
  --flip_images True
  --num_denoising_steps_action 5
  --num_denoising_steps_future_state 1
  --num_denoising_steps_value 1
  --data_collection False
  --run_id_note "${RUN_ID_NOTE}"
)

echo "Evaluating checkpoint: ${CKPT_PATH}"
echo "LIBERO-Object trials per task: ${NUM_TRIALS_PER_TASK}"
echo "Run ID: ${RUN_ID_NOTE}"

uv run --extra cu128 --group libero --python 3.10 python "${ARGS[@]}"
