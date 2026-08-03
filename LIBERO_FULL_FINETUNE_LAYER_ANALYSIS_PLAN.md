# LIBERO Full Fine-Tuning and Layer-Update Analysis Plan

更新日期：2026-07-14

## 1. 目标

本实验用于回答三个不同层次的问题：

1. 从通用 `Cosmos-Predict2-2B-Video2World` 适配到 LIBERO 控制策略时，哪些层和参数类型发生了最显著的更新？
2. 这些更新是否能由固定 rank 的 LoRA 近似，还是部分层需要高秩或全参数更新？
3. 哪些层的更新对闭环成功率具有因果贡献，而不只是梯度较大或参数变化较大？

最终目标是为一种预算约束的混合适配方法提供依据：

```text
低适配需求层             -> Frozen
显著但低秩的更新层       -> LoRA
显著、高秩且有因果贡献层 -> Full update
高遗忘风险层             -> LoRA/Full + anchoring
```

## 2. 核心假设

### H1：层间更新需求具有异质性

中前层主要保留通用视觉时空先验，更新较小且接近低秩；后层需要建立 action、proprio、future state 和 future image 的联合输出语义，更新更大且有效秩更高。

### H2：标准 uniform-rank LoRA 的容量分配不合理

所有 block 使用相同 rank 不能反映层间更新需求。部分后层可能无法被 rank 32 充分近似，而部分前层可能根本不需要 rank 32。

### H3：多目标梯度冲突集中在部分层

action、future state 和 future wrist image 共享 DiT。它们可能在后层产生负梯度余弦相似度，使有限 LoRA 子空间同时承担相互冲突的方向。

### H4：更新显著不等于更新有效

梯度大或参数变化大可能来自优化不稳定、损失尺度或任务冲突。只有通过 layer reset、delta injection 和闭环评估，才能确认某层更新的因果价值。

## 3. 当前仓库能力审计

### 已支持

- 官方 full-FT 实验入口：`cosmos_predict2_2b_480p_libero`。
- FSDP2/DTensor 参数分片。
- 定期保存模型、optimizer 和 scheduler checkpoint。
- W&B loss、速度、显存和整体梯度范数记录。
- `on_before_optimizer_step` callback 扩展点，可在梯度裁剪和 optimizer step 附近采集数据。
- 本地官方 LIBERO policy checkpoint，可用于初步 `Delta W` 分析：
  `models/Cosmos-Policy-LIBERO-Predict2-2B/Cosmos-Policy-LIBERO-Predict2-2B.pt`。

### 尚不支持

- 逐 block、attention、MLP、AdaLN 的梯度范数。
- 相对梯度范数和 update-to-weight ratio。
- 梯度或参数更新的奇异值谱、stable rank、effective rank。
- action/state/wrist 三类 loss 的独立梯度和两两余弦相似度。
- FSDP shard 的分布式统计合并和选择性矩阵 gather。
- checkpoint delta 的标准化离线分析脚本。
- layer reset、delta injection 和 truncated-delta checkpoint 构造工具。
- 将层级统计与 LIBERO 闭环成功率关联的汇总工具。

结论：当前仓库可以承载该实验，但现有日志本身不足以支持研究结论。必须在 full-FT 长跑前补齐最小记录系统。

## 4. 实验边界和公平基线

第一阶段只使用 `libero_object`，不要一开始训练全部四个 suite。原因是当前已有可比较结果：

```text
LoRA rank 32                                      57.2%
LoRA rank 32 + last 3 blocks full update          81.8%
```

full-FT oracle 必须与该实验对齐：

```text
base checkpoint                 Cosmos-Predict2-2B-Video2World 480p 16fps
suite                           libero_object
action loss multiplier          2
future state multiplier         1
future wrist image multiplier   2
demonstration sampling          0.9
success rollout sampling        0.1
resolution                      224
per-GPU batch                   1
global effective batch          8
EMA                             disabled
evaluation seed                 195
```

设备对应的梯度累积：

```text
4 GPUs: batch 1 x 4 x grad_accum 2 = global batch 8
8 GPUs: batch 1 x 8 x grad_accum 1 = global batch 8
```

full-FT 学习率先做 `3e-6` 与 `1e-5` 短跑筛选。不能直接使用 LoRA LR，也不应直接照搬官方大 batch 配置中的 `1e-4`。

## 5. 必须记录的原始数据

### 5.1 Run manifest

每次训练开始时保存不可变 manifest：

```text
git commit / git diff summary
base checkpoint SHA256
dataset path and dataset manifest/hash
suite and sampling probabilities
all loss multipliers
optimizer, LR, scheduler, weight decay
batch, grad accumulation, world size
seed
GPU name, memory, driver, CUDA, PyTorch, Transformer Engine
FSDP shard size and NCCL environment
```

意义：防止不同数据过滤、有效 batch、基础模型或软件环境被误当成方法差异。

### 5.2 常规训练标量

每 5 至 10 个 optimizer step 记录：

| 数据 | 分辨率 | 意义 |
| --- | --- | --- |
| total/action/state/wrist loss | 全局 | 判断收敛及目标失衡 |
| learning rate | param group | 还原真实优化轨迹 |
| global pre-clip grad norm | 全局 | 判断爆炸和裁剪频率 |
| clip coefficient | 全局 | 判断分析到的是原始梯度还是长期被裁剪的梯度 |
| step time/data time | 全局 | 计算训练成本与诊断开销 |
| allocated/reserved/NVML memory | 每卡 | 判断配置余量和偶发峰值 |
| samples/tokens processed | 全局 | 跨 GPU 数量公平比较 |

梯度分析必须使用裁剪前梯度；同时记录裁剪系数，避免把裁剪后的统一范数误判为真实结构。

### 5.3 逐层梯度统计

每 10 个 optimizer step 记录以下分组：

```text
block_00 ... block_27
  attention: q_proj, k_proj, v_proj, output_proj
  mlp: layer1, layer2
  adaln / normalization / positional parameters
final/output layer
```

对每个参数组记录：

```text
parameter count
weight Frobenius norm
gradient Frobenius norm
relative gradient norm
gradient max absolute value
gradient finite ratio
```

相对梯度范数定义为：

```text
relative_grad_l = ||g_l||_F / (||W_l||_F + eps)
```

意义：原始梯度范数会随矩阵大小增长，不能直接跨层比较；相对梯度范数更接近该层的更新压力。

### 5.4 optimizer 实际更新统计

在关键 step 或每 50 至 100 step，记录 optimizer step 前后的参数差：

```text
U_l(t) = W_l(t + 1) - W_l(t)
update_norm_l = ||U_l(t)||_F
update_to_weight_l = ||U_l(t)||_F / (||W_l(t)||_F + eps)
gradient_update_cosine_l = cos(g_l(t), U_l(t))
```

意义：Adam 的 momentum、二阶归一化、weight decay 和不同 LR 会使实际更新不同于原始梯度。选择适配层时，实际更新量比单纯梯度范数更可靠。

不要为此长期复制完整 2B 模型。实现时按参数逐个计算 step 前后差异并立即归约和释放，或者只在稀疏 calibration step 执行。

### 5.5 梯度谱统计

在以下建议 step 对主要二维矩阵采样：

```text
10, 50, 100, 250, 500, 1000, 2000, 4000, 8000, final
```

记录：

```text
top-32 singular values
Frobenius norm
spectral norm
stable rank
entropy effective rank
rank needed for 50%, 80%, 90%, 95% energy
```

定义：

```text
stable_rank(G) = ||G||_F^2 / ||G||_2^2
energy(r) = sum_{i<=r}(sigma_i^2) / sum_i(sigma_i^2)
r90 = min r such that energy(r) >= 0.90
```

意义：判断 rank 8/16/32 是否能覆盖该层的主要更新方向，以及高秩需求是否集中在最后若干 block。

使用 randomized SVD 或 power iteration，不对所有矩阵频繁执行完整 SVD。

### 5.6 分目标梯度统计

使用固定的 calibration batch，分别计算：

```text
g_action
g_future_state
g_future_wrist
```

建议在 `50, 250, 500, 1000, 2000, 4000, final` 执行。记录每层：

```text
cos(action, future_state)
cos(action, future_wrist)
cos(future_state, future_wrist)
norm ratio between objectives
projected conflicting-gradient ratio
```

意义：

- cosine 接近 `1`：两个目标共享方向；
- cosine 接近 `0`：目标占用不同子空间；
- cosine 小于 `0`：目标存在直接冲突；
- 后层持续负 cosine：支持“有限 LoRA 子空间被多目标竞争”的假设。

calibration batch 必须固定样本 ID、augmentation seed、diffusion timestep/noise seed，否则时间变化会混入采样噪声。

### 5.7 Checkpoint 和模型快照

建议永久保留：

```text
step 0/base
step 100
step 250
step 500
step 1000
step 2000
step 4000
step 8000
step 12000
final/best
```

训练恢复 checkpoint 和分析用 model-only snapshot 分开管理。optimizer state 很大，不应为每个分析点永久保留完整恢复状态。

意义：支持参数轨迹分析，并允许从 2k step 诊断实验无损继续到收敛。

### 5.8 闭环评估数据

每个提升到正式评估的 checkpoint 保存：

```text
overall success
per-task success
trial seed and initial-state ID
episode length
failure stage: approach / pre-grasp / closure / lift / transport / place
action trajectory
rollout video
future-image video
```

评估层级：

```text
1 trial/task   -> checkpoint sanity only
5 trials/task  -> 早期趋势
10 trials/task -> 中期筛选
50 trials/task -> 正式结果
```

意义：训练 loss 和视频质量不能替代 closed-loop success。分任务结果还能识别平均性能提升下的能力回退，例如 orange juice 回退。

## 6. 必须离线计算的数据

### 6.1 Checkpoint delta

对每个 checkpoint 和每层计算：

```text
Delta W_l(t) = W_l(t) - W_l(0)
relative_delta_l(t) = ||Delta W_l(t)||_F / (||W_l(0)||_F + eps)
```

分析意义：回答哪些层最终发生了显著迁移，以及更新位置如何随训练时间变化。

### 6.2 Full-FT delta spectrum

对收敛 full-FT 的 `Delta W` 做 SVD，并记录 `r50/r80/r90/r95`。

分析意义：这是检验 LoRA rank 假设的主要证据。如果后层 `r90 >> 32`，而前层 `r90 <= 16`，则支持非均匀 rank 分配。

### 6.3 LoRA 对 full-FT delta 的可解释能量

计算 rank-r 最优近似误差：

```text
approx_error_l(r) = ||Delta W_l - Delta W_l^(r)||_F / ||Delta W_l||_F
```

分析意义：区分“LoRA 优化失败”和“rank 32 表达能力本身不足”。

### 6.4 层排名相关性

比较以下排名的 Spearman/Kendall correlation：

```text
gradient norm rank
relative gradient rank
update-to-weight rank
delta norm rank
delta effective-rank rank
causal success contribution rank
```

分析意义：验证廉价 calibration 指标是否能够预测真正有效的适配层，为自动选层方法提供依据。

### 6.5 训练阶段稳定性

计算：

```text
gradient clipping frequency
NaN/Inf frequency
action variance and repeated-action ratio
future latent variance
per-task regression count
worst-task success
```

分析意义：避免只按平均成功率选择一个对部分任务已经坍塌的模型。

## 7. 因果层有效性实验

梯度和 delta 只能说明相关性。以下实验用于确认哪些层真正有效。

### 7.1 Layer reset

从收敛 full-FT checkpoint 出发，将某一层或某一组层恢复成 base 权重：

```text
W_l = W_l(0)
```

然后运行相同 seed 的 LIBERO 评估。

```text
reset_score_l = success_full_ft - success_reset_l
```

意义：如果 reset 某层导致明显性能下降，该层的 full-FT 更新具有必要性。

### 7.2 Delta injection

从 base checkpoint 出发，只注入选定层的 full-FT delta：

```text
W_l = W_l(0) + Delta W_l(full_ft)
```

```text
injection_score_l = success_injected_l - success_base
```

意义：判断某层更新是否具有独立的充分性，并测试后层更新能否在保留前层 base 表示时产生控制能力。

### 7.3 Truncated-rank delta injection

将 full-FT delta 截断到 rank `8/16/32/64/128` 后注入：

```text
Delta W_l^(r) = truncated_svd(Delta W_l, r)
```

意义：直接测量不同 rank 保留多少闭环性能。这比只看奇异值能量更接近 LoRA 的实际能力上限。

### 7.4 层组实验

不要一开始逐层跑 28 个完整评估。先使用层组：

```text
blocks 0-6
blocks 7-13
blocks 14-20
blocks 21-24
blocks 25-27
attention only
MLP only
AdaLN/final projection only
```

筛出敏感层组后再逐层分析。正式因果实验至少 10 trials/task；进入主表的关键配置使用 50 trials/task。

## 8. 代码实现规划

建议新增以下模块，避免把分析逻辑塞入现有 `GradClip`：

```text
cosmos_policy/analysis/layer_update/
  __init__.py
  parameter_groups.py
  distributed_stats.py
  spectral.py
  schemas.py

cosmos_policy/_src/predict2/callbacks/
  layer_update_analysis.py

scripts/
  analyze_checkpoint_deltas.py
  analyze_official_policy_delta.py
  build_layer_reset_checkpoint.py
  build_delta_injection_checkpoint.py
  summarize_layer_analysis.py

run_full_train_libero_layer_analysis.sh
```

### `parameter_groups.py`

- 将稳定的参数名映射到 block、attention、MLP、AdaLN、final groups。
- 对未知参数名报错或写入 `unclassified`，不能静默遗漏。

### `distributed_stats.py`

- 对 FSDP/DTensor local shard 计算局部平方和和点积。
- 使用 `all_reduce` 得到全局 norm/cosine。
- 只允许 rank 0 写文件和 W&B。

### `spectral.py`

- 支持 selected matrix gather。
- 支持 randomized SVD、stable rank 和能量 rank。
- 明确记录分析的是完整矩阵还是 shard；禁止把 shard rank 当成全局 rank。

### `layer_update_analysis.py`

- 在梯度裁剪前采集 gradient metrics。
- 在 optimizer step 前后采集稀疏 update metrics。
- 根据配置控制采样 step，避免持续增加训练开销。
- 异常时只跳过当前分析，不应终止主训练；异常必须写入日志。

### 离线脚本

- 流式读取 checkpoint，逐矩阵分析，避免同时保存两份完整模型到 GPU。
- 原始结果保存为 JSONL/Parquet/NPZ。
- 自动生成 CSV 汇总和 layer heatmap 所需表格。

## 9. 本地数据目录规范

不要只依赖 W&B。原始分析结果必须保存在本地：

```text
analysis_outputs/<run_id>/
  manifest.json
  resolved_config.yaml
  environment.txt
  topology.txt
  online/
    training_metrics.jsonl
    layer_grad_metrics.jsonl
    layer_update_metrics.jsonl
    loss_gradient_cosines.jsonl
  spectra/
    grad_step_000000100.npz
    delta_step_000002000.npz
  checkpoints/
    model_only_step_*.pt-or-dcp
  causal/
    reset_manifest.jsonl
    injection_manifest.jsonl
    truncated_delta_manifest.jsonl
  eval/
    checkpoint_metrics.jsonl
    per_task_success.csv
  summary/
    layer_summary.csv
    rank_budget_curve.csv
    pareto.csv
```

每条记录至少带：

```text
run_id, iteration, global_samples, rank, parameter_name,
parameter_group, block_index, dtype, local/global flag
```

标量和谱统计通常小于 1GB。真正占空间的是 checkpoint。应保留少量恢复 checkpoint，并为分析点另外保存 model-only snapshot。

## 10. 实施步骤

### Phase 0：官方 checkpoint 预分析

1. 对 base 与本地官方 LIBERO policy checkpoint 做 key/shape 一致性检查。
2. 计算逐层 relative delta 和最终 delta spectrum。
3. 输出第一版 layer-rank heatmap 数据。
4. 结果只作为先验，不作为公平 `libero_object` oracle。

退出条件：分析脚本能够流式处理 2B checkpoint，并正确处理所有目标矩阵。

### Phase 1：实现最小在线记录系统

1. 实现参数分组。
2. 实现 FSDP global norm 和 cosine。
3. 接入 pre-clip layer gradient metrics。
4. 接入稀疏 update-to-weight metrics。
5. 添加 toy model 单卡与 2/4 卡一致性测试。

退出条件：单卡与 FSDP 对同一模型产生一致的 global norm，误差处于 BF16 可接受范围。

### Phase 2：设备 dry run

1. 记录 GPU topology、驱动、CUDA 和 NCCL 信息。
2. 运行 10 step，不启用重型谱分析。
3. 运行到 100 step，启用一次 gradient spectrum 和 loss-gradient cosine。
4. 保存并恢复 checkpoint。

退出条件：无 OOM/NCCL timeout/NaN，checkpoint 可恢复，分析额外耗时可测量。

### Phase 3：2k-step full-FT 诊断

1. 比较 LR `3e-6` 与 `1e-5`，每个至少 500 step。
2. 选择稳定配置继续到 2000 step。
3. 保存规定的梯度、更新、谱和 checkpoint 数据。
4. 在 500/1000/2000 做短闭环评估。

退出条件：选定 full-FT LR；确认层级指标不是 NaN、全零或由 FSDP shard 误算。

### Phase 4：继续到收敛

1. 从 2k checkpoint 继续，不重新启动实验。
2. 在 4k/8k/12k/16k/20k 保存模型并评估。
3. 当至少连续两个 checkpoint 的正式趋势进入平台期，定义收敛点。
4. 对 best/final 运行 50 trials/task。

退出条件：得到与 LoRA 和 hybrid 完全可比的 full-FT 性能上界。

### Phase 5：最终 delta 和相关性分析

1. 计算训练过程中逐层 delta 轨迹。
2. 计算 final delta rank。
3. 比较梯度、更新、delta、有效秩排名。
4. 生成候选高价值层组。

### Phase 6：因果验证

1. 先做 5 个层组的 reset/injection。
2. 对敏感层组做逐层分析。
3. 对关键层做 rank 8/16/32/64/128 截断注入。
4. 将 causal score 与廉价 calibration 指标做相关性分析。

### Phase 7：构造混合适配方法

1. 根据 calibration score 在预算内选择 Frozen/LoRA/Full。
2. 与 uniform LoRA、last-3 unfreeze、random-3 unfreeze、DoRA/AdaLoRA 比较。
3. 加入 anchoring/replay，验证能否降低任务级回退。
4. 在 `libero_spatial` 复验，再决定是否扩展到全部 LIBERO suite。

## 11. 最小实验矩阵

| ID | 方法 | 用途 |
| --- | --- | --- |
| B0 | Base Video2World | 零适配基线 |
| B1 | LoRA r32 | 当前 PEFT 基线 |
| B2 | Last-3 full only | 拆分 LoRA 贡献 |
| B3 | LoRA r32 + last-3 full | 当前最佳基线 |
| F1 | Full FT LR 3e-6 short | LR 筛选 |
| F2 | Full FT LR 1e-5 short | LR 筛选 |
| F-best | Full FT to convergence | 性能和 delta oracle |
| R3 | LoRA + random-3 full | 排除参数量解释 |
| S3 | LoRA + score-selected-3 full | 验证选层指标 |
| H | Rank-guided hybrid | 最终方法 |

full-FT 无需一开始跑多个完整 seed。先完成一个带全记录的 oracle；方法确定后，对主比较补 3 seeds。

## 12. 分析判据

### 支持 H1/H2 的证据

- 后层 relative delta 和 `r90` 显著高于前层。
- rank-32 truncated delta 在后层丢失明显闭环成功率。
- 相同参数预算下，score-selected hybrid 优于 uniform-rank LoRA。

### 支持 H3 的证据

- action 与 wrist/state 梯度在特定层持续负 cosine。
- 提高 action loss 后，这些层的冲突增强并伴随 future prediction 或闭环退化。
- 分支 adapter 或增加这些层的容量能缓解冲突。

### 支持“有效层”的证据

- layer reset 导致可重复的成功率下降。
- delta injection 能恢复部分能力。
- causal score 在多个 seed/task 上稳定，而不只是单个物体偶然相关。

### 不能单独作为结论的证据

- 某层梯度最大。
- 某层 delta norm 最大。
- 某层奇异值衰减更慢。
- 单次 1-trial smoke eval 成功或失败。

## 13. 8x RTX 6000D 设备评估

以下判断假设 AutoDL 的“RTX 6000D”指 96GB Blackwell 工作站/服务器卡。租用前必须用 `nvidia-smi -L` 和 `nvidia-smi --query-gpu=name,memory.total` 确认；如果实际是 48GB Ada 型号，结论需要下调。

### 与其他配置比较

| 配置 | 总显存 | 单卡余量 | 软件成熟度 | FSDP 通信风险 | 本实验评价 |
| --- | ---: | ---: | --- | --- | --- |
| 8x RTX 4090 24GB | 192GB | 紧 | 成熟 | 高，无 NVLink | 可训练，不适合重分析 |
| 4x H20 96GB | 384GB | 很充足 | Hopper 路径成熟 | 取决于拓扑 | 稳妥首选 |
| 8x RTX 6000D 96GB | 768GB | 极充足 | 需验证 Blackwell 栈 | 取决于 PCIe/P2P | 条件满足时很有吸引力 |

8x 6000D 的优点：

- `fsdp_shard_size=8` 与仓库官方默认一致。
- global batch 8 时无需梯度累积。
- 有足够余量执行 loss-specific backward、选择性完整矩阵 gather 和谱分析。
- 参数、梯度、FP32 master weights 和 Adam states 的分片压力很小。

主要风险：

1. 工作站卡通常依赖 PCIe，8 卡未必有 NVLink。FSDP 每个 block 都有 all-gather/reduce-scatter，差的 PCIe/NUMA 拓扑可能抵消更多 GPU 的算力优势。
2. 当前训练脚本普遍硬编码 `--extra cu128`。仓库虽然提供 `cu130` 依赖组，但 Blackwell 更建议优先验证 `cu130` 路径：PyTorch 2.9、Transformer Engine 2.8、NCCL 2.27。
3. 需要确认 flash-attn、NATTEN、Transformer Engine 和自定义 fused optimizer 的 Blackwell wheel/内核实际可用，不能只验证 `torch.cuda.is_available()`。
4. 8 卡机器可能跨两个 CPU socket。必须检查 GPU-NUMA affinity 和 NCCL P2P。

租用前或计费后的第一小时执行：

```bash
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_capability())"
```

然后运行：

```text
NCCL all-reduce benchmark
Cosmos model forward/backward 10 steps
FSDP full-FT 100 steps
checkpoint save/reload
一次 gradient spectrum 和 loss-gradient cosine
```

选择标准不是型号名称，而是实测：

```text
无不支持的 CUDA kernel
无 NCCL timeout/P2P fallback 异常
100-step 平均 step time 可接受
诊断 step 不 OOM
checkpoint 可恢复
租金 / processed sample 优于替代配置
```

### 设备建议

- 如果 8x RTX 6000D 确认为 96GB Blackwell、cu130 环境可用、八卡 P2P/NCCL 正常，并且价格合理，它比 8x4090 明显更适合本实验，也可能比 4xH20 提供更高总吞吐和更大的分析余量。
- 如果 6000D 的 Blackwell 软件栈或 PCIe 拓扑未经验证，4xH20 是更稳妥的首个 full-FT oracle 选择。
- 不应仅按总显存选择。先用相同 global batch 8 跑 100 step，比较每样本时间、峰值显存和通信占比，再决定长租。

## 14. 最终交付物

实验完成后应得到：

1. 一个收敛、可复现的 `libero_object` full-FT oracle。
2. 一套逐层梯度、实际更新和 checkpoint delta 数据。
3. action/state/wrist 目标冲突的层级热图数据。
4. full-FT delta 的层级有效秩和 LoRA rank 覆盖曲线。
5. layer reset、delta injection、truncated-delta 的闭环因果结果。
6. 梯度/更新指标预测因果层价值的相关性结果。
7. trainable parameters、显存、训练时间与成功率 Pareto 曲线。
8. 可据此实现和验证的 rank-guided hybrid adaptation 方法。

