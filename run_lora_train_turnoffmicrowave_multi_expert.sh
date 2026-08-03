#!/usr/bin/env bash
set -euo pipefail

# Convenience entrypoint for orthogonal multi-expert LoRA training.
# Delegates to the MoG/regularized LoRA script, whose current implementation
# supports K LoRA experts plus expert orthogonality.

export LORA_NUM_EXPERTS="${LORA_NUM_EXPERTS:-8}"
export LORA_EXPERT_COMBINE_STRATEGY="${LORA_EXPERT_COMBINE_STRATEGY:-mean}"
export LORA_EXPERT_ORTH_WEIGHT="${LORA_EXPERT_ORTH_WEIGHT:-1e-4}"
export LORA_EXPERT_ORTH_APPLY_TO="${LORA_EXPERT_ORTH_APPLY_TO:-delta_w}"
export LORA_MOG_WEIGHT="${LORA_MOG_WEIGHT:-0.0}"

exec bash run_lora_train_turnoffmicrowave_mog_reg.sh "$@"
