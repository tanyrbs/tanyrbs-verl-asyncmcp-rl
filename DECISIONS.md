# Decisions（活跃决策总表）

> 更新日期：2026-12-25（完整历史归档见 [docs/archive/DECISIONS_full_20261221.md](docs/archive/DECISIONS_full_20261221.md)；所有生效超参以 `runs/<run_id>/manifest.json` 为准）。

| id | topic | status | summary |
| :--- | :--- | :--- | :--- |
| `DEC-001` | RL 起点 | baseline (`S*`) | 4B 统一起点 `S* = runs/arm0_sft_s2/model/merged`（`S2-Hybrid`）；1.7B 从 `Qwen/Qwen3-1.7B` 起步。 |
| `DEC-004` | 执行框架 | active | 内置 `verl@9cd40aa` v1 + Ray + TransferQueue（9 文件正规插件集成，参考哈希见 `environment.lock`）。 |
| `DEC-013` | 精简与单源 | active | 禁加静态门禁/Stage/永久 `tests/`/env 超参链；根文档保持简洁单源，历史归档至 `docs/archive/`。 |
| `DEC-017` | Base W0 基线 | verified | `AWM-Unseen-250` `Avg@4=17.40% [13.13%, 21.81%]`；`BFCL v4 Path B` 20 类 raw `66.55%`。 |
| `DEC-018` | 长程三分离预算 | active | `max_turns=20`、单轮 `512`、`prompt=8192`、共享容器 `16384`、总窗 `24576`、`loss_scale_factor=512`。 |
| `DEC-020` | 协议错误口径 | verified | `>90%` 协议错为 `too_many_tool_calls > 1` 并行调用，保持 Option A（模型错非 infra 错）。 |
| `DEC-021` | 训练数据池 | verified | OpenEnv 筛选得 `pool_frontier_1200` 与 `pool_mixed_292`，去重合并为 `pool_combined`（零 unseen 重叠）。 |
| `DEC-023` | Scheme A 默认 | active | `filter_groups.enable=false` 保留 `0/8` 零方差组供 M5 作用。 |
| `DEC-024` | `S2-Hybrid` (`S*`) | locked | 727 条 SFT，`Avg@4=20.70%`（Wave 1A 干净重评 `19.90%`）；淘汰 `Thinking-2507`（`DEC-025`）。 |
| `DEC-035` | Wave 1B 与 TACA v3 | verified | `S0`（50×8 `sync`）`24.40%`、`S*-Valid +2.30pp (p=0.0066)`；`S1/S2` 均长 `+38%` 触发守恒型 TACA v3 改造。 |
| `DEC-038` | TACA v3 核心契约 | active | M1–M6 写成功锁 `H(m)` + 层次贝叶斯 + fp64 水填充 + fp32 `±1 ULP` 守恒涂色 + M5 正交 ZV 预算。 |
| `DEC-039/040` | 遥测与边界修复 | verified | Kish ESS 原始和池化、`NonTensorData` 解包、多卡 `dp_size` 归一、D-01 胜轨错误轮 `hi_m=1.0`、三层 fail-closed、相对 `--verl-dir` 解析。 |
| `DEC-041` | Round 7 正规注册 | verified (1.7B/4B 1-GPU) | `@register_policy_loss` 注册 5 个 `async_*`（Turn-GSPO/CISPO + LOO 零漂移 SC + 活跃裁剪守卫）、独立 `taca_v3.py`（D-13 修复）、全臂统一 `actor_metrics.jsonl` 遥测；Modal 4B 实测 `arm2c` 胜 DAPO `+1.20pp (p=0.0496)`、`pass^4 16.00%`、`S*-mixed +10.4pp`。 |
| `DEC-042` | Round 8 手术刀 M5 & 多卡排雷 | verified (3-arm trained) | 手术刀 M5 并发后缀掩码 `proto_fault_start_tok`（兼容 512-token 截断并发轮）+ `zv_fault_budget_ratio<=0.20` / `zv_fault_c_zv<=0.50`（`ratio>0=>c_zv>0` fail-closed）；新增 `grpo_std` 与 `arm_grpo` / `arm_dapo` / `arm2c_opt_only`；`modal_2x_a100_40g_sep.yaml` 用 `vllm_nccl` + 全局 `NCCL_CUMEM_ENABLE=0` + `runner_config` 自动按 `steps×parameter_sync_step` 同步 `optim.total_training_steps`（25 步→50 更新, warmup=10）+ `topology_contracts` 预检 batch 与 `--max-gpus`；透传 `local_trigger_step` 防 2× 虚报；`modal_train.py` 合并池 `pool_combined`（1,200 题）与独立 `bfcl_image`（含 `soundfile`）。 |
| `DEC-043` | 真双卡 `separate_async` 3 臂全 L4 同构主表与 OOD 验证 | verified (AWM-Unseen 3-arm + BFCL v4 OOD locked) | Modal `2×A100-40GB separate_async`（`staleness=3.0`, Rollout 隐藏 `99.86%`, `vllm_nccl` 同步 `3.5–3.7s`, `topk 100%`）完成 3 臂 25 步训练；根治 `verl.model_merger` 剥离 LoRA 陷阱（`_merge_peft_and_verify` 强断言 `max_abs_diff > 1e-6`）；全 Colab `1×L4 (c=16)` 同构 `AWM-Unseen-250` 主表（80-env Bootstrap B=10,000）：**`Arm 3 (Ours-Opt-Only)` `29.20% (+9.30pp vs S*, CI [+6.00, +12.70], 相对 +46.7%)` 全场最高**（`pass@4 36.00%`, `proto_err 2.90%`, `S*-Valid 27.28%`, `S*-Proto 39.16%`, `grad_norm` 峰 `0.0613` 降 **39.2%** vs GSPO），领先 `Arm 2 (Native Seq-GSPO)` `28.30% (+0.90pp [-0.70, +2.57], 4 种子全胜)` 与 `Arm 1 (Ours-Full)` `27.80% (+1.40pp [+0.10, +2.72] 显著, proto_err 2.70% 最低)`；跨卡校验 `Arm 1 L4 27.80% vs A10G 27.30% (+0.50pp [-1.00, +2.10] ns)`；**`BFCL v4` OOD 评测**：Arm 3 17 核心子类（4,441 题）`71.61%` vs Base W0 `71.63%`（`-0.02pp` 零遗忘，`Non-Live 89.57%`, `Halluc 83.90% +1.07pp`, `Multi-Turn 21.88% +0.13pp`, `parallel 93.00%`）；同口径 14 核心子类（3,841 题）Arm 3 `79.74%` > Arm 2 `79.64%`（`Non-Live +0.15pp`, `multiple +1.00pp`, `parallel +0.50pp`, `multi_turn_base 29.00% vs 27.50% +1.50pp`）；详报见 `docs/sep_async_4b_main_table_20261225.md`。 |
