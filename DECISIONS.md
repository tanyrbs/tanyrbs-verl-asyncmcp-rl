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
| `DEC-015` | `1×L4` 显存与预算实证配方 | **verified on `1×L4`** (`runs/gpu_sync_1step_fsdp2` / `runs/gpu_async_2step_fsdp2`) | 实测结论：单卡 `1×L4 (23 GiB)` 下 FSDP1（`strategy=fsdp`, `NO_SHARD`）无法卸载 GPU 权重（`fp32` 占 `16.01 GiB` OOM；`bf16` 占 `8.56 GiB` 致 vLLM KV cache 不足 `2.25 GiB`）。**单卡 `1×L4` 必须使用 `strategy=fsdp2 + offload_policy=true + model_dtype=bf16 + gpu_memory_utilization=0.65`**（`lora.merge=true`, `max_model_len=16384`），全量 `Qwen3-4B-Instruct-2507` 峰值 VRAM FSDP2 `6.48/7.18 GB`、vLLM `13.44–15.80 GB`，零 OOM 且无需降级到 1.7B。多卡 `4×4090` 仍沿用 `base.yaml` / `autodl_4x4090.yaml` 默认待实测；`max_response_length=2048` 在 1-step/2-step 截断率 `0/50`，待 20-step pilot 决定是否升 `4096`。 |
| `DEC-016` | 数据驱动推进路线与 Step 0 / 2-step 实证 | **updated (`ddb1d12`)** | **Step 0（P1–P4）与 GPU Sync 1-step / Async 2-step 已全部通过**：① P1 实证 `fastapi-mcp==0.4.0` 输出匹配现有官方窄正则（`runs/step0_probe/summary.json` SHA256 `2e59147f...`），**取消 `awm_env_server.py` 实例级 HTTP hook 需求**；② P4 实证真实 Qwen3 tokenizer 100% 匹配严格 CT 与 Arm0 SFT offset；③ 2-step `colocate_async` 实证 Ray 退出强杀在途 actor 会遗留 14 个孤儿会话，**将轻量 `--session-ttl-sec`（默认 `600s`）回收线程与 `SIGTERM` 清理提前落地于 `ddb1d12`** 并在真实 OpenEnv 验通；④ 其余周边项（`eval_fault_boundary.py`、`eval` 接入 `ToolEnv`、直方图 `GET /metrics`、多进程 N 端口 server、M3 改名、GiGPO）继续由 20-step pilot 数据决定。 |
| `OPEN` | Arm 2a `beta_t` | default (overrideable) | 默认 `sfc_beta_0=0.08` 常数；不锁定，消融/pilot 可通过 config/CLI 调整。 |
| `OPEN` | BFCL 重复次数 | data-driven | 筛选可 1 次固定种子，finalist 3 次均值确认；raw accuracy 不冒充官方 weighted Overall。 |
