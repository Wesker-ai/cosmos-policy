# LIBERO Lightweight Adaptation Plan

## Goal

Test whether a general Cosmos Video2World model can acquire LIBERO robot-control behavior through lightweight adaptation, instead of starting from an already LIBERO-adapted policy checkpoint.

Base model:

```text
/workspace/models/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt
```

## Current Understanding

Action and proprio are injected into special latent frames, not through a conventional standalone action head:

- `replace_latent_with_action_chunk(...)`
- `replace_latent_with_proprio(...)`

The model predicts one latent sequence containing current images/proprio, action, future state, future images, and value targets. Therefore control quality depends on both:

- action-frame prediction quality;
- future visual/state prediction quality, especially wrist-camera future prediction around grasping.

The latest rollout behavior suggests that the policy is not suffering from catastrophic action collapse. Motion is smoother and more stable than the earlier action-first run, but end-effector grasp pose is still unreliable. The likely bottleneck is weak fine-grained future-state planning, especially local wrist-camera geometry near the object and gripper.

## Completed Experiments

### 1. Mixed LIBERO Attention-Only LoRA Baseline

Setup:

- Dataset: mixed `LIBERO-Cosmos-Policy` across `libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`
- LoRA: rank 8, attention projections only
- Targets: `q_proj,k_proj,v_proj,output_proj`
- Eval: `libero_10`, 1 trial per task

Results:

- `iter_000020000`: `0 / 10`
- `iter_000030000`: `0 / 10`

Conclusion:

- The naive attention-only setup did not produce usable LIBERO-10 behavior.
- More adaptation capacity and better action/world-model objective balance were needed.

### 2. Action-First Rank-32 MLP Run

Command used:

```bash
TRAIN_ITERS=20000 SAVE_ITER=2000 LORA_RANK=32 LORA_ALPHA=64 LR=5e-5 \
  LIBEROB_SUITES=libero_10 bash run_lora_train_libero_action_first.sh
```

Important issue:

- `LIBEROB_SUITES` was a typo.
- The script reads `LIBERO_SUITES`, so this run did not train on LIBERO-10 only.
- The saved config confirms `target_suites: ''`.

Actual setup:

- Dataset: mixed LIBERO, not LIBERO-10-only
- LoRA targets: `q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2`
- LoRA rank/alpha: `32/64`
- LR: `5e-5`
- `action_loss_multiplier=10`
- `world_model_future_state_loss_multiplier=0.1`
- `world_model_future_wrist_image_loss_multiplier=0.1`
- `demonstration_sampling_prob=0.9`
- `success_rollout_sampling_prob=0.1`

Eval:

- Checkpoint: `iter_000020000`
- Eval suite: `libero_10`
- Trials: 1 per task, 10 total
- Result: `0 / 10`
- Log:

```text
/workspace/cosmos_policy/experiments/robot/libero/logs/ENV_EVAL-libero_10-cosmos-2026_07_02-01_39_53--lora_action_first_iter20000_smoke_libero10_1trial.txt
```

Observed behavior:

- Future image/video prediction looked distorted and did not change meaningfully.
- Actions appeared collapsed toward repetitive trajectories.
- Episodes generally ran to the time limit and failed.

Conclusion:

- This setting over-corrected toward action loss.
- Downweighting future-state and wrist-image objectives to `0.1` likely damaged visual grounding.
- This branch should not be continued.

### 3. LIBERO-10 Balanced Rank-16 Run

Launch:

```bash
TRAIN_ITERS=20000 SAVE_ITER=2000 \
LORA_RANK=16 LORA_ALPHA=32 LR=2e-5 \
LIBERO_SUITES=libero_10 \
ACTION_LOSS_MULTIPLIER=3 \
WORLD_MODEL_FUTURE_STATE_LOSS_MULTIPLIER=1.0 \
WORLD_MODEL_FUTURE_WRIST_IMAGE_LOSS_MULTIPLIER=1.0 \
JOB_NAME=libero10_lora_balanced_r16_lr2e5 \
WANDB_MODE=online \
bash run_lora_train_libero_action_first.sh
```

Confirmed setup:

- Dataset filter: `dataloader_train.dataset.target_suites=libero_10`
- LoRA rank/alpha: `16/32`
- LR: `2e-5`
- Final checkpoint:

```text
/workspace/cosmos_policy/cosmos_v2_lora/libero10_lora_balanced_r16_lr2e5/checkpoints/iter_000020000/model
```

Training result:

- Training completed at `iter_000020000`.
- Final W&B summary had no NaN/unstable indication.
- `train/train_video_unstable_count=0`
- `train/demo_sample_action_mse_loss ~= 0.0270`
- `train/loss ~= 0.0909`
- NCCL `destroy_process_group()` warning was shutdown cleanup noise, not a training failure.

Eval notes:

- A rank-16 inference config was needed so LoRA adapter shapes matched the checkpoint.
- LIBERO assets were copied into the container cache to fix missing XML assets.
- Smoke eval completed normally with action queries and rollout MP4s saved.

Smoke eval result:

- Eval suite: `libero_10`
- Trials: 1 per task, 10 total
- Result: `0 / 10`
- Log:

```text
/workspace/cosmos_policy/experiments/robot/libero/logs/ENV_EVAL-libero_10-cosmos-2026_07_04-07_21_44--lora_balanced_r16_lr2e5_iter20000_smoke_1trial_rank16_assetsfixed.txt
```

Rollout videos:

```text
/workspace/rollouts/2026_07_04/
```

Result analysis:

- Compared with the action-first run, behavior is more stable and no longer looks like catastrophic collapse.
- Motion is smoother, but final end-effector grasp pose remains unreliable.
- The failure mode appears closer to weak future planning and weak local wrist-camera geometry than to pure action smoothness.
- The model likely needs stronger future wrist-image supervision and/or more adaptation capacity, rather than a more aggressive action-loss multiplier.
- Full LIBERO-10 evaluation is not useful yet because the 1-trial-per-task smoke eval is still `0 / 10`.

### 4. LIBERO-Object Rank-32 Wrist-Heavy LoRA

Launch:

```bash
TRAIN_ITERS=20000 SAVE_ITER=2000 \
LORA_RANK=32 LORA_ALPHA=64 LR=3e-5 \
LIBERO_SUITES=libero_object \
ACTION_LOSS_MULTIPLIER=2 \
WORLD_MODEL_FUTURE_STATE_LOSS_MULTIPLIER=1.0 \
WORLD_MODEL_FUTURE_WRIST_IMAGE_LOSS_MULTIPLIER=2.0 \
DEMONSTRATION_SAMPLING_PROB=0.9 \
SUCCESS_ROLLOUT_SAMPLING_PROB=0.1 \
JOB_NAME=libero_object_lora_r32_a2_wrist2_lr3e5 \
WANDB_MODE=online \
bash run_lora_train_libero_action_first.sh
```

Confirmed setup:

- Dataset filter: `dataloader_train.dataset.target_suites=libero_object`
- LoRA rank/alpha: `32/64`
- LR: `3e-5`
- `action_loss_multiplier=2`
- `world_model_future_state_loss_multiplier=1.0`
- `world_model_future_wrist_image_loss_multiplier=2.0`
- Inference config: `cosmos_predict2_2b_480p_libero_lora_rank32_single_gpu__inference`
- Final checkpoint:

```text
/workspace/cosmos_policy/cosmos_v2_lora/libero_object_lora_r32_a2_wrist2_lr3e5/checkpoints/iter_000020000/model
```

Smoke evals:

- `iter_000014000`, 1 trial per task: `6 / 10 = 60.0%`
- `iter_000020000`, 1 trial per task: `6 / 10 = 60.0%`

Full eval:

- Checkpoint: `iter_000020000`
- Eval suite: `libero_object`
- Trials: 50 per task, 500 total
- Overall result: `286 / 500 = 57.2%`
- Log:

```text
/workspace/cosmos_policy/experiments/robot/libero/logs/ENV_EVAL-libero_object-cosmos-2026_07_07-15_07_59--libero_object_lora_r32_a2_wrist2_lr3e5_iter20000_full_50trial_egl_bg.txt
```

- Stdout:

```text
/workspace/eval_outputs/libero_object_iter20000_full_50trial_egl_bg.stdout.log
```

Per-task full eval result:

| Task | Success |
| --- | ---: |
| pick up the alphabet soup and place it in the basket | `26 / 50 = 52.0%` |
| pick up the cream cheese and place it in the basket | `12 / 50 = 24.0%` |
| pick up the salad dressing and place it in the basket | `50 / 50 = 100.0%` |
| pick up the bbq sauce and place it in the basket | `48 / 50 = 96.0%` |
| pick up the ketchup and place it in the basket | `21 / 50 = 42.0%` |
| pick up the tomato sauce and place it in the basket | `0 / 50 = 0.0%` |
| pick up the butter and place it in the basket | `16 / 50 = 32.0%` |
| pick up the milk and place it in the basket | `45 / 50 = 90.0%` |
| pick up the chocolate pudding and place it in the basket | `21 / 50 = 42.0%` |
| pick up the orange juice and place it in the basket | `47 / 50 = 94.0%` |

Rollouts:

```text
/workspace/rollouts/2026_07_07/
```

Result analysis:

- The full eval confirms the smoke result's overall scale: `57.2%` full eval versus `60.0%` smoke.
- This is the first clearly meaningful nonzero success result in the current lightweight-adaptation sequence.
- Compared with the earlier LIBERO-10 rank-16 run, moving to the simpler `libero_object` distribution with rank 32, action multiplier 2, and wrist-future multiplier 2 produces substantial partial task competence.
- The model is not globally collapsed. It can execute smooth pick/place behavior on several objects, especially salad dressing, bbq sauce, milk, and orange juice.
- Capability is strongly object-dependent. Tomato sauce is a complete failure case at `0 / 50`; cream cheese and butter are also weak.
- The remaining bottleneck still looks closer to object-specific grasp pose and local visual/future prediction than to action smoothness.
- The 1-trial smoke eval is useful for promotion decisions but can misrepresent individual tasks. Orange juice failed in one smoke trial but reached `94.0%` in full eval.

## Current State

The current best confirmed result is `libero_object_lora_r32_a2_wrist2_lr3e5` at `57.2%` over 500 episodes on `libero_object`.

The active direction is now:

- inspect failure cases before changing the training recipe again;
- keep `ACTION_LOSS_MULTIPLIER=2` as a reasonable default because action smoothness is already acceptable;
- keep future wrist-image prediction as the likely improvement target;
- compare against `libero_spatial` to separate object-grasp failures from spatial-reasoning failures;
- consider partial final-block unfreezing only after failure videos show that LoRA-only capacity is the limiting factor.

Available simple training suites in the current dataset:

- `LIBERO_SUITES=libero_object`
- `LIBERO_SUITES=libero_spatial`

Although demo directories are named `libero_object_regen` and `libero_spatial_regen`, the dataset code removes the `_regen` suffix for demo suite matching. Use `libero_object` or `libero_spatial` in `LIBERO_SUITES`.

## Next Step 1: Inspect LIBERO-Object Failure Cases

Purpose:

- Inspect why tomato sauce is `0 / 50`.
- Compare weak objects: cream cheese, butter, ketchup, chocolate pudding.
- Verify whether failures are caused by pre-grasp pose, gripper closure timing, object localization, or future wrist-image mismatch.

Primary checks:

- Rollout MP4s for failed tomato sauce trials.
- `with_future_img` MP4s for the same failed trials.
- Whether successful objects show clearer local wrist-camera predictions than failed objects.
- Whether failed objects share shape, scale, occlusion, or contact-geometry issues.

## Next Experiment 2: LIBERO-Spatial Rank-32 Wrist-Heavy LoRA

Run this after the LIBERO-Object failure cases are inspected.

Launch:

```bash
TRAIN_ITERS=20000 SAVE_ITER=2000 \
LORA_RANK=32 LORA_ALPHA=64 LR=3e-5 \
LIBERO_SUITES=libero_spatial \
ACTION_LOSS_MULTIPLIER=2 \
WORLD_MODEL_FUTURE_STATE_LOSS_MULTIPLIER=1.0 \
WORLD_MODEL_FUTURE_WRIST_IMAGE_LOSS_MULTIPLIER=2.0 \
DEMONSTRATION_SAMPLING_PROB=0.9 \
SUCCESS_ROLLOUT_SAMPLING_PROB=0.1 \
JOB_NAME=libero_spatial_lora_r32_a2_wrist2_lr3e5 \
WANDB_MODE=online \
bash run_lora_train_libero_action_first.sh
```

Purpose:

- Test whether the same objective improves spatial placement and target-relative control.
- Compare whether failures are object-grasp specific or spatial-reasoning specific.
- Keep the recipe close to the current best `libero_object` setup so the comparison is interpretable.

## Next Experiment 3: LIBERO-Object LoRA + Last-3-Block Unfreeze

Implemented on branch:

```text
libero-unfreeze-last-blocks
```

Rationale:

- Unfreezing the final 3 transformer blocks may strengthen output-side action/future-state representations.
- It may also destabilize the pretrained Video2World prior if trained with the same LR as LoRA.
- Keep LoRA as the main adaptation path and train the unfrozen base blocks with a smaller LR.

Recommended condition:

- This condition is now partially met: rank-32 LoRA-only on `libero_object` reached `57.2%`, but precise object-specific grasping remains weak.
- Do not start unfreezing before inspecting the failed `libero_object` rollouts and comparing with one `libero_spatial` result, unless the videos clearly show output-capacity limits rather than data/task-specific grasp ambiguity.

Implemented design:

- `model.config.unfreeze_last_n_blocks=3` opens base-weight gradients for the final 3 DiT blocks.
- LoRA remains active on all configured LoRA target modules, including the final 3 blocks.
- Optimizer parameter groups separate LoRA parameters from unfrozen base parameters.
- `optimizer.lr` is used for LoRA parameters.
- `optimizer.unfrozen_base_lr` is used for the unfrozen base block parameters.
- Checkpoints continue to save full `model.state_dict()`, so the saved result includes both LoRA weights and updated base weights.

Recommended launch:

```bash
TRAIN_ITERS=20000 SAVE_ITER=2000 \
LORA_RANK=32 LORA_ALPHA=64 LR=3e-5 \
UNFREEZE_LAST_N_BLOCKS=3 UNFREEZE_BASE_LR=3e-6 \
LIBERO_SUITES=libero_object \
ACTION_LOSS_MULTIPLIER=2 \
WORLD_MODEL_FUTURE_STATE_LOSS_MULTIPLIER=1.0 \
WORLD_MODEL_FUTURE_WRIST_IMAGE_LOSS_MULTIPLIER=2.0 \
DEMONSTRATION_SAMPLING_PROB=0.9 \
SUCCESS_ROLLOUT_SAMPLING_PROB=0.1 \
JOB_NAME=libero_object_lora_r32_unfreeze3_base3e6_a2_wrist2_lr3e5 \
WANDB_MODE=online \
bash run_lora_train_libero_action_first.sh
```

Suggested LR scale:

```text
LoRA parameters: 3e-5
last 3 transformer blocks: 3e-6 to 1e-5
```

Primary comparison:

- Compare against `libero_object_lora_r32_a2_wrist2_lr3e5` at `57.2%`.
- The success criterion is not only higher average success, but also reduced object-specific brittleness on tomato sauce, cream cheese, butter, ketchup, and chocolate pudding.

### Result: LIBERO-Object LoRA + Last-3-Block Unfreeze

Training configuration:

- Dataset: `libero_object`
- LoRA rank/alpha: `32/64`
- LoRA LR: `3e-5`
- Unfrozen base weights: final 3 DiT blocks at LR `3e-6`
- Loss multipliers: action `2`, future state `1`, future wrist image `2`
- Checkpoint: `iter_000020000`

Evaluation used the same 50 trials per task, seed `195`, and rank-32 inference configuration as the LoRA-only baseline.

Full evaluation result:

- Overall: `409 / 500 = 81.8%`
- LoRA-only baseline: `286 / 500 = 57.2%`
- Absolute improvement: `+24.6` percentage points (`+123` successful episodes)

| Task | LoRA-only | Last-3-block unfreeze |
| --- | ---: | ---: |
| alphabet soup | `26 / 50 = 52%` | `50 / 50 = 100%` |
| cream cheese | `12 / 50 = 24%` | `36 / 50 = 72%` |
| salad dressing | `50 / 50 = 100%` | `50 / 50 = 100%` |
| bbq sauce | `48 / 50 = 96%` | `48 / 50 = 96%` |
| ketchup | `21 / 50 = 42%` | `24 / 50 = 48%` |
| tomato sauce | `0 / 50 = 0%` | `35 / 50 = 70%` |
| butter | `16 / 50 = 32%` | `50 / 50 = 100%` |
| milk | `45 / 50 = 90%` | `47 / 50 = 94%` |
| chocolate pudding | `21 / 50 = 42%` | `50 / 50 = 100%` |
| orange juice | `47 / 50 = 94%` | `19 / 50 = 38%` |

Logs and rollouts:

```text
/workspace/cosmos_policy/experiments/robot/libero/logs/ENV_EVAL-libero_object-cosmos-2026_07_10-05_47_01--libero_object_lora_r32_unfreeze3_base3e6_a2_wrist2_lr3e5_iter20000_full_50trial_egl.txt
/workspace/eval_outputs/libero_object_unfreeze3_iter20000_full_50trial_egl.stdout.log
/workspace/rollouts/2026_07_10/
```

Conclusion:

- Partial unfreezing is strongly beneficial on this distribution and is the current best confirmed result.
- The prior weak cases tomato sauce, butter, and chocolate pudding improved substantially, so the change is not merely a gain on already easy objects.
- Orange juice regressed by `56` percentage points. Inspect its failed rollout and future-image videos before treating the new recipe as uniformly better or carrying it to another suite.

## Evaluation Policy

For each new checkpoint:

- First run 1 trial per task on the same suite used for training.
- Inspect both rollout MP4 and `with_future_img` MP4.
- Promote to 5 or 10 trials per task if smoke eval is nonzero or qualitatively close to success.
- Promote to 50 trials per task when the short eval is stable enough to measure a real distribution.
- Treat 1-trial smoke eval as a checkpoint sanity test only; do not use it for per-object conclusions.
- Return to LIBERO-10 only after `libero_object` or `libero_spatial` shows reliable partial success and the main failure modes are understood.

## W&B Requirements

Training:

- `run_lora_train_libero_action_first.sh` defaults to `WANDB_MODE=online`.
- Container W&B login is required before online logging works.

Check login:

```bash
/workspace/.venv-libero/bin/wandb status
```

Login:

```bash
/workspace/.venv-libero/bin/wandb login
```

Evaluation:

- LIBERO eval defaults `use_wandb=False`.
- Pass `--use_wandb True --wandb_entity <ENTITY> --wandb_project <PROJECT>` for eval runs that should sync to W&B.
