# Decisions（活跃决策总表）

> 更新日期：2026-12-21（Phase 3 Round 5：新增 `DEC-039`，同步 6 项代码/脚本/配置缺陷修复与文档归档重构；**本轮无新 GPU 结果，4×4090 / 4×32GB 均待上机**）。
> 精简前完整原文（`DEC-001`–`DEC-038` 长文）见 [docs/archive/DECISIONS_full_20261221.md](docs/archive/DECISIONS_full_20261221.md)。
> 原则：区分硬底线（[AGENTS.md](AGENTS.md) / [PROTOCOL.md](PROTOCOL.md)）与可按实测 override 的默认起点；所有超参经 config/CLI 记录到 `runs/<run_id>/manifest.json`。

| id | topic | status | summary |
| :--- | :--- | :--- | :--- |
| `DEC-001` | RL 起点 | locked (`S*`) | 唯一 RL 起点 `S* = runs/arm0_sft_s2/model/merged`（`S2-Hybrid`）；`S1` 永久保留；Arm 0-RL 可从 Base W0 起步。 |
| `DEC-004` | 执行框架 | active | 内置 `verl@9cd40aa` v1 + Ray + TransferQueue（6 文件锁于 `environment.lock`）；无 patch 文件。 |
| `DEC-006` | 优势主控与 `b_max` | verified on GPU (legacy) | `base.yaml` 默认 `gvpo_taca, b_max=0.0, c_hard=0.25, b_exec_enabled=true, filter_groups.enable=false`。`b_max=0.20` 投影在 GPU 仍未触发验证。 |
| `DEC-013` | 精简与文档归档 | active | 不加静态门禁/Stage/测试留档/env 超参链/平行 loss；Round 5 建立 `docs/archive/` + `INDEX.md` 保留历史原文，根文档保持单一真源。 |
| `DEC-015` | 单卡硬件实证边界 | verified single-card | `1×L4`: offload=true；`1×A100-40GB`: `fsdp2+bf16+offload=false`, `16384/24576` 峰值 16.73GB；`1×A100-80GB`: eval/screening 已实证。单卡不冒充多卡。 |
| `DEC-017` | Base W0 锁定基线 | verified | `base_awm_unseen_20t_16k` `Avg@4=17.40% [13.13%, 21.81%]`；BFCL v4 Path B Run 1 20 类 raw `66.55%`。 |
| `DEC-018` | 长程多轮预算三分离 | locked | `max_turns=20`（上限）+ 单轮 `512` + 共享容器 `16384` + 总窗口 `24576` + `loss_scale_factor=512`；下游 BFCL/$\tau^2$ 用官方预算。 |
| `DEC-020` | Base 17.9% 协议错分解 | verified | `168/179 (93.85%)` 为 `too_many_tool_calls`（`>1` 并行），非截断误伤；保持 Option A 口径。 |
| `DEC-021` | Screening 双池 | verified | 3,000 候选 12,000 轨迹真实筛选 → 主池 `pool_frontier_1200`（SHA `b4a7bf62...`）与对照池 `pool_mixed_292`（SHA `b6ad357d...`）。 |
| `DEC-022` | `S1` Self-RFT | verified | 655 条，`Avg@4=19.20%`（vs Base `+1.80pp [+0.40,+3.31]`），永久保留。 |
| `DEC-023` | Scheme A 默认 | active | `filter_groups.enable=false` 保留 `0/8` 零方差组；Scheme B (`turn_metric` vs `r_task`) 显式覆盖。 |
| `DEC-024` | `S2-Hybrid` (`S*`) | verified & locked | 727 条，`Avg@4=20.70%`（vs Base `+3.30pp [+1.77,+5.00]`，vs `S1` `+1.50pp`，注记 56 vs 50 步）；Wave 1A 干净重评 `19.90%`。 |
| `DEC-025` | S2 教师淘汰 | resolved | `Thinking-2507`（2048/4096）不优于 `Instruct-2507` 且 7× 耗时，淘汰。 |
| `DEC-029` | 独立评审修复 | implemented | H1–L5 修复（含 `turn_metric` 仅编码 `hard` bits `0..19`、`ppo_clip` 共享校验、resume 归档、`net_group_adv_mass_total` 等）。 |
| `DEC-031` | A100-40GB 单卡收束 | completed single-card | 1.7B Base `11.20%` vs ArmA `11.10%`（无质量增益）；4B Arm A `26.20%` / B `25.40%`（preliminary）。 |
| `DEC-032` | TACA-v2 + P0-1..P0-6 | committed (`5ed4df5`) | A1/A3c + `dispatch_seq`/step-sum/response-masked support/TOCTOU 端口锁/P0-6 安全跳过。 |
| `DEC-033` | Wave 1A 干净重评 | completed | `S* 19.90%`、旧 A `25.10%`、旧 B `26.60%`（B−A `+1.50pp [+0.10,+3.05]`；固定非协议 `n=944` `+1.27pp p=0.096`）。 |
| `DEC-034` | RSC/TIS 因果口径 | clarified | Wave 1B S0/S1/S2 均含 RSC (`score_centering=true`)；`arm2a_sfc (beta=0)` 仅测 TIS+KL 增量；真 No-RSC 须用 `arm_no_rsc`。 |
| `DEC-035` | Wave 1B 终审与 Pivot | completed | S0 `24.40%` / S1 `25.30%` / S2 `24.70%`；`S*-Valid` `S0 vs S* +2.30pp (p=0.0066)`；S1/S2 领先来自协议修复加速且 Eval 均长 `+38%`。 |
| `DEC-036` | Arm-P1-Fixed (TACA-v2.1) | committed (`d2b3bc8`) | 因果故障掩码 + Post-Clip 反向定标精确零和，但仅搬动 mixed 组 `2.6%–2.8%` 梯度质量。 |
| `DEC-038` | Round 4 TACA v3 + D-Minimal | committed (`13bb8b5`) | TACA v3（M1–M6、`H(m)`、独立闭合、3 新键、`zv` 正交预算）与 D-Minimal（`no_rsc` opt-in、分桶诊断、6 文件 `verl/`、`autodl_4x32g`、B3 `autodl_4x4090` 修正）。 |
| **`DEC-039`** | **Phase 3 Round 5 六项缺陷修复与文档归档重构** | **implemented & CPU-verified; GPU pending** | 修复 Round 5 红队核实的 6 项缺陷：① `scripts/summarize_run.py` 按 `global_step` 段去重汇总 `actor_by_version_span`/`actor_by_staleness`，用 Kish ESS `(Σw)^2/(nΣw²)` 池化、禁止平均标量 `ess`、兼容旧行；② `src/gate5b/rsc_tis.py` `_unwrap_non_tensor_scalar` 正确解包 `NonTensorData`、去静默 `try/except` 改 `logger.warning` + `bucket_metrics_error`、非 TIS 模式不再回落 `cap=2.0`（输出 `ess/is_clip_frac=None` + `tis_active=False`）、`rsc_tis` 缺 threshold fail-closed 并输出原始可加和；③ `gvpo_taca.py` + `register.py` 同步 `runner_config` 全部 legacy 开关互斥 fail-closed（实现三层同步）；④ `gvpo_taca.py` `is_readonly_grp` 改为基于 M6 `valid_mutated` 过滤后的 `grp_feats[*]["mutated"]`；⑤ `gvpo_taca.py` TACA v3 分支 `good_tool_tok_count`/`good_tool_raw_sum_all` 改用 `good_tool_m`（去 `bar_A_good_tool` 污染）；⑥ `configs/arms/arm1_dapo.yaml` 显式覆盖为无混杂 `group_centered` + 关闭全部 legacy/v3/zv 惩罚。同时完成 `docs/archive/` + `INDEX.md` 归档与根文档单一真源重构，并在 `round4_ds_stage2_worklog.md` 末尾追加 S2 strict-zero `0→2` 勘误。CPU 验证：`p3_r4_stage2_unit_tests.py` **130/130 PASS**、`ensure-verl-readonly` **6/6 ok**、`train_verl.py --dry-run` 三臂 manifest 核验通过、`p3_r4_stage2_final_verify.py` **ALL_OK**（`is_readonly_grp` 修复使 PRIMARY moved 由 `15.77/16.44/16.00%` 微调为 **`15.77/16.42/15.88%`**、tL1 **`78.55/79.34/80.11%`**、tAmp `94.13/93.43/94.68%`、strict-zero 保留 `1/2/2`、0 翻号、0 Track B 差）。**所有 GPU/4×4090/4×32GB 指标仍 `[待实测]`**。 |
