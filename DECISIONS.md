# Decisions

> 更新日期：2026-12-16（基准提交 `c16020d`，已同步 `origin/main`）。
> 原则：本表区分**默认起点（可按实测 override）**与**不可破坏的数据/诚实底线**（见 `AGENTS.md` / `PROTOCOL.md`）；不再设置阻塞实验推进的硬性路线锁，任何由真实 Step 0 / pilot 数据驱动的调整均可执行，只需通过 config/CLI 记录到 `runs/<run_id>/manifest.json` 并在本表补一行结论。

| id | topic | status | choice / note |
| :--- | :--- | :--- | :--- |
| `DEC-004` | 执行框架 | default (overrideable) | 主线走内置 `verl@9cd40aa` v1 + Ray + TransferQueue（custom orchestrator 已停用）。若实测暴露 `verl/` 真实 bug，允许最小化修改并同步更新 `environment.lock` 对应文件 `lines`/`sha256`。 |
| `DEC-001` | 实验起点与顺序 | flexible (default Arm 0 SFT) | 参考主矩阵从 Arm 0（轻度 SFT，`runs/arm0_sft/model/merged`）起步；**不强制顺序或必须跑满全矩阵**。允许先从 Base W0（`arm0_rl` 或 `--model-path`）跑 1-step、pilot 或核心消融，再按实测收益与预算决定是否补 Arm 0 SFT 及完整对比。 |
| `DEC-006` | 优势主控与 `B_exec` / `b_max` | updated (`a22ff4e`) | 已解除旧版 `b_exec_enabled=false` / `group_centered` 暂缓锁。当前默认：`gate5b.advantage_mode=gvpo_taca`、`b_exec_enabled=true`、`b_max=0.0`（`score_centering` 下常数偏移在 `<tool_call>` 内部 token 期望梯度抵消，仅在分支决策 token 起效）、`include_first_404=false`、`turn_scores/tool_rewards=[]`。CLI 可随时切 `advantage_mode=group_centered` 或 `b_max=0.20` 做消融；零方差组在 `gvpo_taca` 内保留（`filter_groups.metric` 默认 `r_task`，pilot 证实后可切 `turn_metric`）。 |
| `DEC-013` | 仓库精简与文档版本 | active | 不添加静态门禁、Stage A/B、`tests/` 留档、env 超参链、平行 loss 或假数据。`DESIGN_v1.md` / `SFT_RL_DESIGN_v1.md` 为冻结历史快照；当前统一以 `HANDOFF.md` + `DESIGN_v2.md` 迭代（不强制另建 `DESIGN_v3.md`）。 |
| `DEC-014` | Arm 1 TIS 语义 | resolved (`a22ff4e`) | `configs/arms/arm1_dapo.yaml` 已将 `rollout_is: null`、`rollout_is_threshold: null`，纯走 verl 原生 `bypass_mode + ppo_clip + score_centering`，不再保留 inert 字段。 |
| `DEC-015` | Day-1 显存 / 预算 / 并发默认 | updated (`a22ff4e`) / data-driven | 当前默认：`param_offload=true`、`optimizer_offload=true`、`save_freq=10`、`max_actor_ckpt_to_keep=2`、`gate5b.max_tokens_per_turn=512`、`max_prompt_length=8192`、`max_response_length=2048`（含 obs）、`watermark_batches=1`（`autodl_4x4090.yaml`）。允许按实测直接调整：`1×L4` 降 `gpu_memory_utilization` 至 `0.40–0.45`、测 `lora.merge=false`/`model_dtype=bf16`；截断率高时升 `max_response_length=4096`；稳态并发可升 `watermark_batches=1.25–1.5`。 |
| `DEC-016` | 数据驱动推进路线 | active (`c16020d`) | 按 **Step 0 实测 → 最小改动打通 GPU 1-step/2-step async → 20–30 step pilot → 正式实验** 推进；取消“先写完所有周边工具再上卡”的限制。`eval_fault_boundary.py`、`eval` 接入 `ToolEnv`、直方图 `GET /metrics`、`/cancel`、`request_id`、TTL reaper、`score_centering.py` 改动、多进程 N 端口 server、M3 改名与 GiGPO 均延后，由实测数据决定是否落地。 |
| `OPEN` | Arm 2a `beta_t` | default (overrideable) | 默认 `sfc_beta_0=0.08` 常数；不锁定，消融/pilot 可通过 config/CLI 调整。 |
| `OPEN` | BFCL 重复次数 | data-driven | 筛选可 1 次固定种子，finalist 3 次均值确认；raw accuracy 不冒充官方 weighted Overall。 |
