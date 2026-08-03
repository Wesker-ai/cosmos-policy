#!/usr/bin/env bash
set -euo pipefail

# Method A: Action-first LIBERO LoRA training from the general Video2World base model.
#
# This keeps the general world-model initialization, but shifts the training
# objective toward action prediction by increasing action loss and reducing
# future-state/image loss pressure.
#
# Usage:
#   cd /workspace
#   WANDB_MODE=online bash run_lora_train_libero_action_first.sh
#
# Common overrides:
#   TRAIN_ITERS=10000 SAVE_ITER=2000 bash run_lora_train_libero_action_first.sh
#   LORA_RANK=32 LORA_ALPHA=64 LR=5e-5 bash run_lora_train_libero_action_first.sh
#   UNFREEZE_LAST_N_BLOCKS=3 UNFREEZE_BASE_LR=3e-6 bash run_lora_train_libero_action_first.sh

cd "$(dirname "$0")"

export IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-/workspace}"
export BASE_DATASETS_DIR="${BASE_DATASETS_DIR:-/workspace}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/workspace/.venv-libero}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB__SERVICE_WAIT="${WANDB__SERVICE_WAIT:-300}"

DATASET_ROOT="${DATASET_ROOT:-${BASE_DATASETS_DIR}/LIBERO-Cosmos-Policy}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${BASE_DATASETS_DIR}/models/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${BASE_DATASETS_DIR}/models/Cosmos-Predict2-2B-Video2World/tokenizer/tokenizer.pth}"
JOB_NAME="${JOB_NAME:-libero_lora_action_first_r16}"
UNFREEZE_LAST_N_BLOCKS="${UNFREEZE_LAST_N_BLOCKS:-0}"
UNFREEZE_FINAL_LAYER="${UNFREEZE_FINAL_LAYER:-False}"

if [[ "${UNFREEZE_LAST_N_BLOCKS}" != "0" || "${UNFREEZE_FINAL_LAYER}" == "True" || "${UNFREEZE_FINAL_LAYER}" == "true" ]]; then
  UNFREEZE_BASE_LR="${UNFREEZE_BASE_LR:-3e-6}"
fi

for path in \
  "${DATASET_ROOT}/success_only" \
  "${DATASET_ROOT}/all_episodes" \
  "${DATASET_ROOT}/success_only/t5_embeddings.pkl" \
  "${DATASET_ROOT}/success_only/dataset_statistics.json" \
  "${DATASET_ROOT}/success_only/dataset_statistics_post_norm.json" \
  "${BASE_MODEL_PATH}" \
  "${TOKENIZER_PATH}"; do
  if [[ ! -e "${path}" ]]; then
    echo "Missing required path: ${path}" >&2
    exit 1
  fi
done

ARGS=(
  torchrun
  --nproc_per_node="${NPROC_PER_NODE:-1}"
  --master_port "${MASTER_PORT:-12342}"
  -m cosmos_policy.scripts.train
  --config=cosmos_policy/config/config.py
  --
  experiment=cosmos_predict2_2b_480p_libero_lora_single_gpu
  job.name="${JOB_NAME}"
  job.wandb_mode="${WANDB_MODE}"
  checkpoint.load_path="${BASE_MODEL_PATH}"
  dataloader_train.dataset.data_dir="${DATASET_ROOT}/success_only"
  dataloader_train.dataset.rollout_data_dir="${DATASET_ROOT}/all_episodes"
  dataloader_train.dataset.t5_text_embeddings_path="${DATASET_ROOT}/success_only/t5_embeddings.pkl"
  dataloader_train.dataset.lazy_load_demos="${LAZY_LOAD_DEMOS:-True}"
  dataloader_train.dataset.target_suites="${LIBERO_SUITES:-}"
  dataloader_train.dataset.demonstration_sampling_prob="${DEMONSTRATION_SAMPLING_PROB:-0.9}"
  dataloader_train.dataset.success_rollout_sampling_prob="${SUCCESS_ROLLOUT_SAMPLING_PROB:-0.1}"
  dataloader_train.batch_size="${BATCH_SIZE:-1}"
  trainer.grad_accum_iter="${GRAD_ACCUM_ITER:-8}"
  trainer.max_iter="${TRAIN_ITERS:-20000}"
  checkpoint.save_iter="${SAVE_ITER:-2000}"
  checkpoint.max_to_keep="${MAX_TO_KEEP:-8}"
  model.config.lora_rank="${LORA_RANK:-16}"
  model.config.lora_alpha="${LORA_ALPHA:-32}"
  "model.config.lora_target_modules='${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2}'"
  model.config.mask_loss_for_action_future_state_prediction="${MASK_LOSS_FOR_ACTION_FUTURE_STATE_PREDICTION:-True}"
  model.config.action_loss_multiplier="${ACTION_LOSS_MULTIPLIER:-10}"
  model.config.world_model_future_state_loss_multiplier="${WORLD_MODEL_FUTURE_STATE_LOSS_MULTIPLIER:-0.1}"
  model.config.world_model_future_wrist_image_loss_multiplier="${WORLD_MODEL_FUTURE_WRIST_IMAGE_LOSS_MULTIPLIER:-0.1}"
  model.config.unfreeze_last_n_blocks="${UNFREEZE_LAST_N_BLOCKS}"
  model.config.unfreeze_final_layer="${UNFREEZE_FINAL_LAYER}"
  model.config.tokenizer.vae_pth="${TOKENIZER_PATH}"
  optimizer.lr="${LR:-1e-4}"
)

if [[ -n "${UNFREEZE_BASE_LR:-}" ]]; then
  ARGS+=(optimizer.unfrozen_base_lr="${UNFREEZE_BASE_LR}")
fi

echo "Running LIBERO action-first LoRA training"
echo "  dataset: ${DATASET_ROOT}"
echo "  job: ${JOB_NAME}"
echo "  base model: ${BASE_MODEL_PATH}"
echo "  libero suites: ${LIBERO_SUITES:-all}"
echo "  lora rank/alpha: ${LORA_RANK:-16}/${LORA_ALPHA:-32}"
echo "  lora targets: ${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2}"
echo "  unfreeze last blocks/final layer: ${UNFREEZE_LAST_N_BLOCKS}/${UNFREEZE_FINAL_LAYER}"
echo "  unfrozen base lr: ${UNFREEZE_BASE_LR:-disabled}"
echo "  action loss multiplier: ${ACTION_LOSS_MULTIPLIER:-10}"
echo "  future-state multiplier: ${WORLD_MODEL_FUTURE_STATE_LOSS_MULTIPLIER:-0.1}"
echo "  future-wrist-image multiplier: ${WORLD_MODEL_FUTURE_WRIST_IMAGE_LOSS_MULTIPLIER:-0.1}"
echo "  demo/rollout sampling: ${DEMONSTRATION_SAMPLING_PROB:-0.9}/${SUCCESS_ROLLOUT_SAMPLING_PROB:-0.1}"
echo "  batch/grad accum: ${BATCH_SIZE:-1}/${GRAD_ACCUM_ITER:-8}"
echo "  max iter: ${TRAIN_ITERS:-20000}"
echo "  save iter: ${SAVE_ITER:-2000}"

uv run --extra cu128 --group libero --python 3.10 "${ARGS[@]}"
