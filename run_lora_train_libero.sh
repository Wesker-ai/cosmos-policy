#!/usr/bin/env bash
set -euo pipefail

# LoRA fine-tuning for the mixed LIBERO-Cosmos-Policy dataset.
#
# Default dataset layout:
#   /workspace/LIBERO-Cosmos-Policy/success_only
#   /workspace/LIBERO-Cosmos-Policy/all_episodes
#
# Common overrides:
#   TRAIN_ITERS=10000 SAVE_ITER=1000 bash run_lora_train_libero.sh
#   LORA_RANK=16 LORA_ALPHA=32 LR=1e-4 JOB_NAME=libero_lora_rank16 bash run_lora_train_libero.sh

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
JOB_NAME="${JOB_NAME:-libero_lora_run1}"

for path in \
  "${DATASET_ROOT}/success_only" \
  "${DATASET_ROOT}/all_episodes" \
  "${DATASET_ROOT}/success_only/t5_embeddings.pkl" \
  "${DATASET_ROOT}/success_only/dataset_statistics.json" \
  "${DATASET_ROOT}/success_only/dataset_statistics_post_norm.json" \
  "${BASE_MODEL_PATH}" \
  "${TOKENIZER_PATH}"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

ARGS=(
  torchrun
  --nproc_per_node="${NPROC_PER_NODE:-1}"
  --master_port "${MASTER_PORT:-12341}"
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
  dataloader_train.batch_size="${BATCH_SIZE:-1}"
  trainer.grad_accum_iter="${GRAD_ACCUM_ITER:-8}"
  trainer.max_iter="${TRAIN_ITERS:-20000}"
  checkpoint.save_iter="${SAVE_ITER:-2000}"
  checkpoint.max_to_keep="${MAX_TO_KEEP:-8}"
  model.config.lora_rank="${LORA_RANK:-8}"
  model.config.lora_alpha="${LORA_ALPHA:-16}"
  model.config.tokenizer.vae_pth="${TOKENIZER_PATH}"
  optimizer.lr="${LR:-2e-4}"
)

echo "Running LIBERO LoRA training"
echo "  dataset: ${DATASET_ROOT}"
echo "  job: ${JOB_NAME}"
echo "  lora rank/alpha: ${LORA_RANK:-16}/${LORA_ALPHA:-32}"
echo "  batch/grad accum: ${BATCH_SIZE:-1}/${GRAD_ACCUM_ITER:-8}"
echo "  max iter: ${TRAIN_ITERS:-15000}"
echo "  save iter: ${SAVE_ITER:-2000}"

uv run --extra cu128 --group libero --python 3.10 "${ARGS[@]}"
