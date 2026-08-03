# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Cosmos Policy LoRA 训练配置 —— 面向单卡低显存场景

设计原则
--------
原始全参微调代码 **完全不修改**。LoRA 注入已内置于
DiffusionModel.build_net()（text2world_model.py:213-220），只需在 config
中打开 use_lora=True 即可触���，其余全量训练路径不受影响。

单卡低显存的关键改动
--------------------
1. distributed_parallelism="ddp"
   parallel_model_wrapper() 检测 dist.is_initialized()，单卡启动时
   torch.distributed 未初始化，该函数直接返回裸 model，不包 DDP wrapper。
   因此同一套 config 既支持单卡（python -m ...），也支持多卡（torchrun）。

2. fsdp_shard_size=1（默认）
   不启用 FSDP，避免 FSDP 与 peft.inject_adapter_in_model 的兼容性问题。

3. ema.enabled=False
   关闭 EMA：EMA 会额外复制一份完整 net（~2B 参数），在 bfloat16 下约占
   4 GB，对低显存场景代价很高。LoRA 参数量极少，不需要 EMA 稳定训练。

4. batch_size=1 + grad_accum_iter=8（等效 batch=8）
   单卡 24 GB 下，batch_size=1 是安全起点，用梯度累积模拟大批量。

5. lora_rank=8，只注入 attention 层（去掉 MLP）
   减少可训练参数量，同时降低激活显存（MLP 层激活在反传时占用较大）。

6. precision="bfloat16"（继承父 config，无需改动）
   base 权重以 bfloat16 存储，LoRA 权重在 add_lora() 内部会上转为 fp32，
   混合精度训练，稳定且省显存。

启动命令
--------
单卡（低显存，24 GB）：
  export BASE_DATASETS_DIR=/PATH/TO/BASE/DATASETS/DIRECTORY
  export IMAGINAIRE_OUTPUT_ROOT=/workspace
  uv run --extra cu128 --group robocasa --python 3.10 \\
    #python -m cosmos_policy.scripts.train \\
    torchrun --nproc_per_node=1 --master_port=12341 -m cosmos_policy.scripts.train \\
    --config=cosmos_policy/config/config.py -- \\
    experiment="cosmos_predict2_2b_480p_robocasa_lora_single_gpu" \\
    trainer.grad_accum_iter=8

多卡扩展（相同 config，只改启动方式）：
  torchrun --nproc_per_node=4 --master_port=12341 -m cosmos_policy.scripts.train \\
    --config=cosmos_policy/config/config.py -- \\
    experiment="cosmos_predict2_2b_480p_robocasa_lora_single_gpu" \\
    trainer.grad_accum_iter=2 \\
    dataloader_train.batch_size=4
  export BASE_DATASETS_DIR=/workspace
  export IMAGINAIRE_OUTPUT_ROOT=/workspace
  uv run --extra cu128 --group robocasa --python 3.10 \
    torchrun --nproc_per_node=1 --master_port=12341 -m cosmos_policy.scripts.train \
    --config=cosmos_policy/config/config.py -- \
    experiment="cosmos_predict2_2b_480p_robocasa_lora_single_gpu" \
    trainer.grad_accum_iter=8 \
    job.name="robocasa_lora_run1"
"""

import os

from hydra.core.config_store import ConfigStore
from megatron.core import parallel_state
from torch.utils.data import DataLoader, DistributedSampler

from cosmos_policy._src.imaginaire.lazy_config import LazyCall as L
from cosmos_policy._src.imaginaire.lazy_config import LazyDict
from cosmos_policy._src.imaginaire.utils import log
from cosmos_policy._src.imaginaire.utils.checkpoint_db import get_checkpoint_path  # noqa: F401
from cosmos_policy.datasets.libero_dataset import LIBERODataset
from cosmos_policy.datasets.robocasa_dataset import RoboCasaDataset
from cosmos_policy.models.policy_video2world_model import CosmosPolicyVideo2WorldModel
from cosmos_policy.modules.hybrid_edm_sde import HybridEDMSDE

BASE_DATASETS_DIR = os.environ.get("BASE_DATASETS_DIR", ".")

# ---------------------------------------------------------------------------
# Dataset  —— 与官方全参微调相同，直接复用字段
# ---------------------------------------------------------------------------
_robocasa_dataset = L(RoboCasaDataset)(
    data_dir=os.path.join(BASE_DATASETS_DIR, "RoboCasa-Cosmos-Policy", "success_only"),
    t5_text_embeddings_path=os.path.join(
        BASE_DATASETS_DIR, "RoboCasa-Cosmos-Policy", "success_only", "t5_embeddings.pkl"
    ),
    chunk_size=32,
    use_image_aug=True,
    use_wrist_images=True,
    use_third_person_images=True,
    use_proprio=True,
    normalize_proprio=True,
    normalize_actions=True,
    num_duplicates_per_image=4,  # WAN 2.1 tokenizer: 4 images per latent frame
    use_stronger_image_aug=True,
    rollout_data_dir=os.path.join(BASE_DATASETS_DIR, "RoboCasa-Cosmos-Policy", "all_episodes"),
    demonstration_sampling_prob=0.5,
    success_rollout_sampling_prob=0.5,
    return_value_function_returns=True,
    gamma=0.99,
    lazy_load_demos=True,  # 按需从 HDF5 读取，避免全量数据加载进 RAM
                           # 默认 False 会在 __init__ 把所有帧一次性读入 self.data 字典，
                           # 数据集较大时会耗尽内存。True 时只加载元数据（文件路径、步数等），
                           # 实际图像/动作在 __getitem__ 被调用时才从磁盘读取。
                           # 前提：data_dir 下已存在 dataset_statistics.json（首次用 False 跑一次即可生成）。
)

_libero_dataset = L(LIBERODataset)(
    data_dir=os.path.join(BASE_DATASETS_DIR, "LIBERO-Cosmos-Policy", "success_only"),
    t5_text_embeddings_path=os.path.join(BASE_DATASETS_DIR, "LIBERO-Cosmos-Policy", "success_only", "t5_embeddings.pkl"),
    chunk_size=16,
    use_image_aug=True,
    use_wrist_images=True,
    use_proprio=True,
    normalize_proprio=True,
    normalize_actions=True,
    num_duplicates_per_image=4,
    use_stronger_image_aug=True,
    rollout_data_dir=os.path.join(BASE_DATASETS_DIR, "LIBERO-Cosmos-Policy", "all_episodes"),
    demonstration_sampling_prob=0.5,
    success_rollout_sampling_prob=0.5,
    return_value_function_returns=True,
    gamma=0.99,
    lazy_load_demos=True,
)

# ---------------------------------------------------------------------------
# LIBERO 单卡 LoRA 训练 config
#
# 继承官方 LIBERO 全参配置，保留 LIBERO 专用维度：
#   state_t=9, min/max conditional frames=4, action chunk=16, tokenizer chunk_duration=33
# 本 config 只覆盖 LoRA、单卡训练参数、dataloader batch 和 checkpoint/job。
# ---------------------------------------------------------------------------
cosmos_predict2_2b_480p_libero_lora_single_gpu = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_libero",
            {"override /callbacks": ["basic", "wandb_callback_actions_single_gpu"]},
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                use_lora=True,
                lora_rank=8,
                lora_alpha=16,
                lora_target_modules="q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2",
                init_lora_weights=True,
                ema=dict(enabled=False),
                fsdp_shard_size=1,
            ),
        ),
        trainer=dict(
            distributed_parallelism="ddp",
            run_validation=False,
            logging_iter=5,
            max_iter=30000,
            grad_accum_iter=8,
            straggler_detection=dict(enabled=False),
        ),
        dataloader_train=L(DataLoader)(
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
            dataset=_libero_dataset,
            sampler=L(DistributedSampler)(
                dataset=_libero_dataset,
                num_replicas=L(parallel_state.get_data_parallel_world_size)(),
                rank=L(parallel_state.get_data_parallel_rank)(),
                shuffle=True,
                seed=0,
            ),
            batch_size=1,
            drop_last=True,
        ),
        optimizer=dict(
            lr=2e-4,
            weight_decay=0.01,
            betas=[0.9, 0.999],
        ),
        scheduler=dict(
            cycle_lengths=[10000, 100000000000000],
            warm_up_steps=[500, 0],
            f_start=[1e-6, 0.1],
            f_max=[1.0, 0.1],
            f_min=[0.1, 0.1],
        ),
        checkpoint=dict(
            load_path=get_checkpoint_path("/workspace/models/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt"),
            load_training_state=False,
            strict_resume=False,
            save_iter=2000,
            max_to_keep=8,
            load_ema_to_reg=True,
            load_from_object_store=dict(enabled=False),
            save_to_object_store=dict(enabled=False),
        ),
        job=dict(
            group="cosmos_v2_lora",
            name="libero_lora_run1",
        ),
    )
)

cosmos_predict2_2b_480p_libero_lora_single_gpu__inference = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_libero_lora_single_gpu",
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                sde=L(HybridEDMSDE)(
                    sigma_max=80,
                    sigma_min=4,
                ),
            )
        ),
        job=dict(
            group="cosmos_v2_lora_inference",
            name="cosmos_predict2_2b_480p_libero_lora_single_gpu__inference",
        ),
    )
)

cosmos_predict2_2b_480p_libero_lora_rank16_single_gpu__inference = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_libero_lora_single_gpu",
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                lora_rank=16,
                lora_alpha=32,
                sde=L(HybridEDMSDE)(
                    sigma_max=80,
                    sigma_min=4,
                ),
            )
        ),
        job=dict(
            group="cosmos_v2_lora_inference",
            name="cosmos_predict2_2b_480p_libero_lora_rank16_single_gpu__inference",
        ),
    )
)

cosmos_predict2_2b_480p_libero_lora_rank32_single_gpu__inference = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_libero_lora_single_gpu",
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                lora_rank=32,
                lora_alpha=64,
                sde=L(HybridEDMSDE)(
                    sigma_max=80,
                    sigma_min=4,
                ),
            )
        ),
        job=dict(
            group="cosmos_v2_lora_inference",
            name="cosmos_predict2_2b_480p_libero_lora_rank32_single_gpu__inference",
        ),
    )
)

# ---------------------------------------------------------------------------
# 单卡低显存 LoRA 训练 config
#
# 继承链（defaults 从上到下依次加载，后者覆盖前者）：
#   Stage-c_pt_...（预训练 DiT checkpoint）
#   └─ cosmos_predict2_2b_480p_libero（基础 policy config，含 scheduler/optimizer 默认值）
#      └─ cosmos_predict2_2b_480p_robocasa_50_demos_per_task（robocasa 数据/model 维度覆盖）
#         └─ 本 config（LoRA + 单卡低显存覆盖，_self_ 最后生效）
# ---------------------------------------------------------------------------
cosmos_predict2_2b_480p_robocasa_lora_single_gpu = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_robocasa_50_demos_per_task",
            # [LoRA/单卡] 覆盖父 config 的 callbacks。
            # 父 config（cosmos_predict2_2b_480p_libero）defaults 中包含：
            #   ["basic", "long", "cluster_speed", "wandb", "wandb_callback_actions"]
            # 其中 "wandb" 和 "wandb_callback_actions" 内部调用 dist.all_reduce，
            # 单卡时 torch.distributed 未初始化会报 RuntimeError。
            # 这里改为：
            #   - "basic"：梯度裁剪、速度监控等基础 callback，无 all_reduce
            #   - "wandb_callback_actions_single_gpu"：policy 专用 wandb callback
            #     的单卡安全版（cosmos_policy/config/callbacks.py），
            #     在 dist 未初始化时跳过 all_reduce，多卡时行为与原版完全一致
            # 去掉 "long"、"cluster_speed" 是因为它们依赖集群监控工具，单机不需要。
            {"override /callbacks": ["basic", "wandb_callback_actions_single_gpu"]},
            "_self_",
        ],

        # ----------------------------------------------------------------
        # Model：打开 LoRA，关闭 EMA，禁用 FSDP sharding
        # ----------------------------------------------------------------
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                # --- LoRA ---
                use_lora=True,
                # rank=8：每个 LoRA 层可训练参数 = 2 * hidden_dim * rank
                # 对 DiT hidden_dim=3072 的 q_proj：2 * 3072 * 8 = 49152 参数
                # 全部 attention 层合计约 14M 参数（vs 全参 ~2B）
                lora_rank=8,
                # alpha=16：缩放比例 = alpha/rank = 2，适当放大 LoRA 输出
                # 经验：alpha 设为 rank 的 1-2 倍通常效果较好
                lora_alpha=16,
                # 只注入 attention 的 q/k/v/out，**不注入 MLP**
                # 原因：MLP 激活图在反传时占显存最大，去掉可节省约 20% 激活显存
                # 若显存充足可加回 "mlp.layer1,mlp.layer2"
                lora_target_modules="q_proj,k_proj,v_proj,output_proj",
                # lora_B 初始化为 0，训练起点与原始模型完全等价，避免初始损失突变
                init_lora_weights=True,

                # --- 关闭 EMA ---
                # EMA 会额外克隆整个 net��~2B 参数，bfloat16 约 4 GB），
                # 单卡低显存下代价太高；LoRA 参数量极少，不需要 EMA 稳定。
                ema=dict(enabled=False),

                # --- 禁用 FSDP 内部 sharding ---
                # fsdp_shard_size=1：build_net() 不创建 fsdp_device_mesh，
                # net 以普通 nn.Module 存在，避免 FSDP 与 peft 的兼容性问题。
                fsdp_shard_size=1,

                # --- 继承父 config 的 video 维度配置 ---
                state_t=11,
                min_num_conditional_frames=5,
                max_num_conditional_frames=5,
                tokenizer=dict(chunk_duration=41),
            ),
        ),

        # ----------------------------------------------------------------
        # 分布式并行：ddp 模式
        # parallel_model_wrapper() 会检测 dist.is_initialized()：
        #   - 单卡（python -m ...）：dist 未初始化 → 返回裸 model，无 DDP 开销
        #   - 多卡（torchrun）：正常包 DDP wrapper
        # 同一套 config 自动适配，无需为单/多卡分别写 config。
        # ----------------------------------------------------------------
        trainer=dict(
            distributed_parallelism="ddp",
            run_validation=False,
            logging_iter=5,
            # LoRA 收敛比全参微调快得多（参数少、lr 更大）
            # RoboCasa 50 demos/task 场景，1-3 万步通常足够
            max_iter=30000, # 3 万步，3090单卡约 12 天（视具体硬件而定）
            # grad_accum_iter 建议通过命令行设置（见启动命令），
            # 这里给一个合理的单卡默认值：等效 batch = 1 * 8 = 8
            grad_accum_iter=8,
            straggler_detection=dict(enabled=False),
        ),

        # ----------------------------------------------------------------
        # Dataloader：单卡 batch_size=1
        # 单卡 24 GB 显存下，模型 bfloat16 约占 4 GB（LoRA，无 EMA），
        # 激活显存和 optimizer state 约 8-12 GB，batch=1 留足余量。
        # 通过 grad_accum_iter=8 等效 batch=8。
        # ----------------------------------------------------------------
        dataloader_train=L(DataLoader)(
            num_workers=4,       # 单卡不需要太多 worker
            persistent_workers=True,
            pin_memory=True,
            dataset=_robocasa_dataset,
            sampler=L(DistributedSampler)(
                dataset=_robocasa_dataset,
                num_replicas=L(parallel_state.get_data_parallel_world_size)(),
                rank=L(parallel_state.get_data_parallel_rank)(),
                shuffle=True,
                seed=0,
            ),
            # 单卡低显存起点，可通过命令行覆盖
            batch_size=1,
            drop_last=True,
        ),

        # ----------------------------------------------------------------
        # Optimizer：LoRA 专用超参
        #
        # 参数传递链路：
        #   config_v2.py defaults={"optimizer":"fusedadamw"} 先加载 FusedAdamWConfig
        #   (lr=1e-4, weight_decay=0.1, betas=[0.9,0.99])，然后此处 dict 字段级覆盖。
        #   实际调用：FusedAdam(params, lr=lr, weight_decay=weight_decay, betas=betas, ...)
        #
        # --- lr=2e-4 ---
        #   LoRA 的 loss landscape 曲率比全参微调更大（参数空间小、低秩约束强），
        #   通常需要 lr_lora ≥ lr_full。
        #   父 config 全参微调 lr=1e-4，lora scaling=alpha/rank=16/8=2，
        #   推荐 lr_lora = 1~5 × lr_full，取 2×=2e-4 作为安全起点。
        #   历史问题：lr=1e-3 太高震荡；lr=1e-9 太低（信号被随机 sigma 噪声淹没）。
        #
        # --- weight_decay=0.01 ---
        #   FusedAdam adam_w_mode=True，每步对参数施加 (1 - lr×wd) 衰减。
        #   lora_B 初始化为 0，weight_decay=0.1（默认）会持续把 lora_B 压向 0，
        #   抵消学习信号。降低 10× 到 0.01，减少对 lora_B 的干扰。
        #
        # --- betas=[0.9, 0.999] ---
        #   β₂ 从默认 0.99 提高到 0.999（Adam 标准推荐值）。
        #   β₂=0.99 对历史梯度遗忘快，二阶矩估计在 batch_size=1 时过于嘈杂，
        #   加剧每步 loss 的震荡幅度。β₂=0.999 让估计更平滑稳定。
        # ----------------------------------------------------------------
        optimizer=dict(
            lr=2e-4,
            weight_decay=0.01,
            betas=[0.9, 0.999],
        ),

        # ----------------------------------------------------------------
        # Scheduler：线性 warmup + 余弦衰减
        #
        # 实际 lr 轨迹 = base_lr × schedule(step)：
        #   step 0：          lr = 2e-4 × f_start[0] = 2e-4 × 1e-6 = 2e-10（warmup 起点）
        #   step 500：        lr = 2e-4 × 1.0        = 2e-4（warmup 终点，峰值）
        #   step 500~10000：  lr 从 2e-4 余弦衰减到 2e-4 × f_min[0] = 2e-5
        #   step 10000+：     lr = 2e-4 × 0.1        = 2e-5（常数，cycle #2）
        #
        # warm_up_steps=500：足够长的线性 warmup，避免冷启动时梯度过大。
        # f_min=0.1：第一 cycle 结束 lr 降至峰值的 10%，让模型在训练后期精细收敛。
        # ----------------------------------------------------------------
        scheduler=dict(
            cycle_lengths=[10000, 100000000000000],
            warm_up_steps=[500, 0],
            f_start=[1e-6, 0.1],
            f_max=[1.0, 0.1],
            f_min=[0.1, 0.1],
        ),

        # ----------------------------------------------------------------
        # Checkpoint：继承父 config 的 load_path（预训练权重），
        # strict_resume=False 允许 base 权重缺少 lora_A/lora_B key。
        # 保存频率设为每 500 步，并配合 max_to_keep 在保存后自动清理旧 DCP 目录。
        # ----------------------------------------------------------------
        checkpoint=dict(
            load_path=get_checkpoint_path("/workspace/models/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt"),
            load_training_state=False,
            strict_resume=False,
            save_iter=2000,
            # Keep only latest 3 checkpoint iterations to cap disk usage.
            max_to_keep=8,
            load_ema_to_reg=True,
            load_from_object_store=dict(enabled=False),
            save_to_object_store=dict(enabled=False),
        ),

        job=dict(
            group="cosmos_v2_lora",
            name="robocasa_lora_run1",
        ),
    )
)

# ---------------------------------------------------------------------------
# 推理版本（与全参微调的 inference config 格式保持一致）
# 注意：推理时同样需要 use_lora=True 才能正确加载 LoRA 权重结构
# ---------------------------------------------------------------------------
cosmos_predict2_2b_480p_robocasa_lora_single_gpu__inference = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_robocasa_lora_single_gpu",
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                sde=L(HybridEDMSDE)(
                    sigma_max=80,
                    sigma_min=4,
                )
            )
        ),
        job=dict(
            group="cosmos_v2_lora_inference",
            name="cosmos_predict2_2b_480p_robocasa_lora_single_gpu__inference",
        ),
    )
)

# ---------------------------------------------------------------------------
# Rank-16 推理版本
# 用于评估通过命令行覆盖成 rank=16 / alpha=32 训练出来的 LoRA checkpoint。
# 训练端若扩大了 LoRA 容量，推理端也必须实例化相同的 LoRA 结构，否则会出现
# checkpoint 中的 LoRA 权重与模型当前 LoRA 层形状不一致，导致加载不完整。
# ---------------------------------------------------------------------------
cosmos_predict2_2b_480p_robocasa_lora_rank16_single_gpu__inference = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_robocasa_lora_single_gpu",
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                # Match the rank-16 training recipe exactly so LoRA weights load into the
                # correct adapter shapes during evaluation.
                lora_rank=16,
                lora_alpha=32,
                sde=L(HybridEDMSDE)(
                    sigma_max=80,
                    sigma_min=4,
                ),
            )
        ),
        job=dict(
            group="cosmos_v2_lora_inference",
            name="cosmos_predict2_2b_480p_robocasa_lora_rank16_single_gpu__inference",
        ),
    )
)

# ---------------------------------------------------------------------------
# Rank-32 推理版本
# 用于评估更大 LoRA 容量（rank=32 / alpha=64）的 checkpoint。
# 当训练端继续增大 LoRA 容量时，推理端必须构造同形状的 LoRA adapter，
# 否则 checkpoint 中的 lora_A / lora_B 会因为形状不一致而无法完整加载。
# ---------------------------------------------------------------------------
cosmos_predict2_2b_480p_robocasa_lora_rank32_single_gpu__inference = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_robocasa_lora_single_gpu",
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                # Keep inference adapter dimensions aligned with rank-32 training.
                lora_rank=32,
                lora_alpha=64,
                sde=L(HybridEDMSDE)(
                    sigma_max=80,
                    sigma_min=4,
                ),
            )
        ),
        job=dict(
            group="cosmos_v2_lora_inference",
            name="cosmos_predict2_2b_480p_robocasa_lora_rank32_single_gpu__inference",
        ),
    )
)

# ---------------------------------------------------------------------------
# Rank-64 推理版本
# 用于评估继续放大 LoRA 容量（rank=64 / alpha=128）的 checkpoint。
# 这里保持 alpha = 2 * rank，与 rank-8/16/32 的缩放习惯一致，方便按容量档位切换。
# ---------------------------------------------------------------------------
cosmos_predict2_2b_480p_robocasa_lora_rank64_single_gpu__inference = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_robocasa_lora_single_gpu",
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                # Keep inference adapter dimensions aligned with rank-64 training.
                lora_rank=64,
                lora_alpha=128,
                sde=L(HybridEDMSDE)(
                    sigma_max=80,
                    sigma_min=4,
                ),
            )
        ),
        job=dict(
            group="cosmos_v2_lora_inference",
            name="cosmos_predict2_2b_480p_robocasa_lora_rank64_single_gpu__inference",
        ),
    )
)

# ---------------------------------------------------------------------------
# Rank-32 multi-expert LoRA 推理版本
# 训练端若启用 lora_num_experts>1，推理端必须构造同样数量的 LoRA expert adapter，
# 否则 checkpoint 中 expert_1/expert_2/... 的权重无法加载。
# ---------------------------------------------------------------------------
cosmos_predict2_2b_480p_robocasa_lora_rank32_multi_expert8_single_gpu__inference = LazyDict(
    dict(
        defaults=[
            "/experiment/cosmos_predict2_2b_480p_robocasa_lora_single_gpu",
            "_self_",
        ],
        model=L(CosmosPolicyVideo2WorldModel)(
            config=dict(
                lora_rank=32,
                lora_alpha=64,
                lora_num_experts=8,
                lora_expert_combine_strategy="mean",
                lora_expert_orthogonal_weight=0.0,
                lora_mog_regularization_weight=0.0,
                sde=L(HybridEDMSDE)(
                    sigma_max=80,
                    sigma_min=4,
                ),
            )
        ),
        job=dict(
            group="cosmos_v2_lora_inference",
            name="cosmos_predict2_2b_480p_robocasa_lora_rank32_multi_expert8_single_gpu__inference",
        ),
    )
)


# ---------------------------------------------------------------------------
# 注册函数 —— 与 cosmos_policy_experiment_configs.py 中的 register_configs()
# 保持相同模式，将本文件定义的 config 存入 Hydra ConfigStore，
# 使其可被 experiment="..." 命令行参数引用。
# 在 config_v2.py 的 make_config_v2() 中显式调用本函数。
# ---------------------------------------------------------------------------
def register_configs():
    cs = ConfigStore.instance()
    # experiment_name 是 Hydra 查找配置的 key，必须与 experiment= 启动参数一致，
    # 用固定的变量名而不是 job.name，这样改 job.name 不会影响启动命令。
    _registry = [
        ("cosmos_predict2_2b_480p_libero_lora_single_gpu", cosmos_predict2_2b_480p_libero_lora_single_gpu),
        (
            "cosmos_predict2_2b_480p_libero_lora_single_gpu__inference",
            cosmos_predict2_2b_480p_libero_lora_single_gpu__inference,
        ),
        (
            "cosmos_predict2_2b_480p_libero_lora_rank16_single_gpu__inference",
            cosmos_predict2_2b_480p_libero_lora_rank16_single_gpu__inference,
        ),
        (
            "cosmos_predict2_2b_480p_libero_lora_rank32_single_gpu__inference",
            cosmos_predict2_2b_480p_libero_lora_rank32_single_gpu__inference,
        ),
        ("cosmos_predict2_2b_480p_robocasa_lora_single_gpu", cosmos_predict2_2b_480p_robocasa_lora_single_gpu),
        ("cosmos_predict2_2b_480p_robocasa_lora_single_gpu__inference", cosmos_predict2_2b_480p_robocasa_lora_single_gpu__inference),
        (
            "cosmos_predict2_2b_480p_robocasa_lora_rank16_single_gpu__inference",
            cosmos_predict2_2b_480p_robocasa_lora_rank16_single_gpu__inference,
        ),
        (
            "cosmos_predict2_2b_480p_robocasa_lora_rank32_single_gpu__inference",
            cosmos_predict2_2b_480p_robocasa_lora_rank32_single_gpu__inference,
        ),
        (
            "cosmos_predict2_2b_480p_robocasa_lora_rank64_single_gpu__inference",
            cosmos_predict2_2b_480p_robocasa_lora_rank64_single_gpu__inference,
        ),
        (
            "cosmos_predict2_2b_480p_robocasa_lora_rank32_multi_expert8_single_gpu__inference",
            cosmos_predict2_2b_480p_robocasa_lora_rank32_multi_expert8_single_gpu__inference,
        ),
    ]
    for experiment_name, _item in _registry:
        log.info(f"Registering LoRA experiment: {experiment_name}")
        cs.store(
            group="experiment",
            package="_global_",
            name=experiment_name,
            node=_item,
        )
