# Decisions

> 更新日期：2026-12-16（基准提交 `ddb1d12`，已同步 `origin/main`）。
> 原则：本表区分**默认起点（可按实测 override）**与**不可破坏的数据/诚实底线**（见 `AGENTS.md` / `PROTOCOL.md`）；不再设置阻塞实验推进的硬性路线锁，任何由真实 Step 0 / pilot 数据驱动的调整均可执行，只需通过 config/CLI 记录到 `runs/<run_id>/manifest.json` 并在本表补一行结论。

| id | topic | status | choice / note |
| :--- | :--- | :--- | :--- |
| `DEC-004` | 执行框架 | default (overrideable) | 主线走内置 `verl@9cd40aa` v1 + Ray + TransferQueue（custom orchestrator 已停用）。若实测暴露 `verl/` 真实 bug，允许最小化修改并同步更新 `environment.lock` 对应文件 `lines`/`sha256`。 |
| `DEC-001` | 实验起点与顺序 | flexible (default Arm 0 SFT) | 参考主矩阵从 Arm 0（轻度 SFT，`runs/arm0_sft/model/merged`）起步；**不强制顺序或必须跑满全矩阵**。已实证从 Base W0（`arm0_rl` + `--model-path`）可在 `1×L4` 跑通 Sync 1-step 与 Async 2-step，再按 pilot 收益与预算决定是否补 Arm 0 SFT 及完整对比。 |
| `DEC-006` | 优势主控与 `B_exec` / `b_max` | verified on GPU (`gpu_sync_1step_fsdp2` / `gpu_async_2step_fsdp2`) | 当前默认：`gate5b.advantage_mode=gvpo_taca`、`b_exec_enabled=true`、`b_max=0.0`、`include_first_404=false`、`turn_scores/tool_rewards=[]`。已在 `1×L4` 真实 GPU 闭环验证 `alignment_checked=true`、零方差组保留且 `hard` 轮产生信号；CLI 可随时切 `advantage_mode=group_centered` 或 `b_max=0.20` 做消融；`filter_groups.metric` 默认 `r_task`（未筛选小批临时 `enable=false` 防 V1 无限空转，pilot 后可切 `turn_metric`）。 |
| `DEC-013` | 仓库精简与文档版本 | active | 不添加静态门禁、Stage A/B、`tests/` 留档、env 超参链、平行 loss 或假数据。`DESIGN_v1.md` / `SFT_RL_DESIGN_v1.md` 为冻结历史快照；当前统一以 `HANDOFF.md` + `DESIGN_v2.md` 迭代（不强制另建 `DESIGN_v3.md`）。 |
| `DEC-014` | Arm 1 TIS 语义 | resolved (`a22ff4e`) | `configs/arms/arm1_dapo.yaml` 已将 `rollout_is: null`、`rollout_is_threshold: null`，纯走 verl 原生 `bypass_mode + ppo_clip + score_centering`，不再保留 inert 字段。 |
| `DEC-015` | `1×L4` 显存与预算实证配方 | **verified on `1×L4`** (`runs/gpu_sync_1step_fsdp2` / `gpu_async_2step_fsdp2` / `pilot_20step_n8_fsdp2`) | 单卡 `1×L4 (23 GiB)` 下 FSDP1（`NO_SHARD`）无法卸载 GPU 权重，**必须使用 `strategy=fsdp2 + offload_policy=true + model_dtype=bf16 + gpu_memory_utilization=0.65`**（全量 4B + `lora.merge=true` 已在 20-step pilot 零 OOM 验证，峰值 FSDP2 `6.68/7.34 GB`、CPU RAM `36.3/52 GiB`）。20-step pilot（326 轨迹）实测 `budget_truncation=5.52% (18/326 < 10%)`（`response_len` 均 `778.5`/p90 `1786`），**拍板维持 `max_response_length=2048` 与 `max_tool_response_length=1200`**。 |
| `DEC-016` | 数据驱动推进与 Pilot 拍板结论 | **pilot resolved (`runs/pilot_20step_n8_fsdp2`)** | Step 0（P1–P4，SHA `2e59147f...`）、Sync 1-step、Async 2-step 与 **20-step `n=8` Pilot（`pilot_summary.json` SHA `20954d1c...`）** 全部通过并归档至 Drive：① P1 证实 `fastapi-mcp==0.4.0` 匹配现有窄正则，无需 HTTP hook；② 2-step 证实 `colocate_async` 退出遗留孤儿会话，已在 `ddb1d12` 落地 `--session-ttl-sec` + `SIGTERM`；③ Pilot 实测单进程 server 336 次并发 reset 零 5xx、`queue_wait_ms` p95 `0.021ms`，**维持单进程 server，不做多进程分片**；④ Pilot 实测未筛选池 `0/8` 全失败组占 `75.0% (30/40)`，其中 `46.7% (14/30)` 由 GVPO-TACA 从 `hard` 轮恢复出梯度（有效学习组 `18/40` 对比纯 Dr.GRPO `4/40` = `4.5×`），证实正式 80-step 应先做 screening 构建 `pool_prod_2000` 并对比 `filter_groups.metric=turn_metric`；⑤ **GiGPO 状态锚点率实测 `0.0% (0/134 < 15%)`，正式归档负结论，不实现 GiGPO 主线**。 |
| `OPEN` | Arm 2a `beta_t` | default (overrideable) | 默认 `sfc_beta_0=0.08` 常数；不锁定，消融/pilot 可通过 config/CLI 调整。 |
| `OPEN` | BFCL 重复次数 | data-driven | 筛选可 1 次固定种子，finalist 3 次均值确认；raw accuracy 不冒充官方 weighted Overall。 |
