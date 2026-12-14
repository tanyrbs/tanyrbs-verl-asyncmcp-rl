> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/PLAN-gate5b.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# PLAN-gate5b（草稿，待 TASK-gate5b 对齐）

> Owner：DS。状态：**草稿**，等 `docs/tasks/TASK-gate5b.md` 落盘后按契约更新。  
> 目标：在 4×RTX 4090 上跑通 **真 `verl v1` + Ray + TransferQueue 2 prompt × 2 rollout 的 1-step 端到端 smoke**，证明 5xx 路由与 `filter_groups` 在真实多进程训练循环里成立。

---

## 1. 任务边界

**做**：

- 写 `tests/ds_audit/gate5b_smoke.py`（拉起/驱动 1-step smoke，采集证据）；
- 写 `configs/gate5b.yaml`（2 prompts × 2 rollouts、1 step、锁死 `vllm==0.35.0` / `lora.merge=true` / `topk_log_probs=64` / `processed_logprobs` / `filter_groups.metric=r_task`）；
- 写 `scripts/gate5b_run.sh`（4×4090 启动命令，anti 执行）；
- 写本地 dry-run/静态检查；
- 写 `CHANGESET-gate5b.md`。

**不做**：

- 不改主线训练代码（除非 smoke 暴露必须修的接口）；
- 不做 SFT、不做 80 步、不做全量数据筛题；
- 不碰 `docs/audit/`、`docs/tasks/`、`docs/reviews/`（anti lane）。

---

## 2. 预期文件

| Path | 作用 |
|---|---|
| `tests/ds_audit/gate5b_smoke.py` | 1-step smoke 驱动 + 证据采集 |
| `configs/gate5b.yaml` | 2×2、1 step、锁定契约 |
| `scripts/gate5b_run.sh` | 4×4090 启动命令（anti 执行） |
| `docs/impl_notes/CHANGESET-gate5b.md` | 完整改动清单 |

---

## 3. 验收标准（草案，待 TASK 对齐）

1. 真 `verl v1` + Ray + TransferQueue 2 prompt × 2 rollout 跑完 1 step，不崩；
2. `agent_loop_tq.py:231` 零报错；
3. 5xx 被 `failure_keys` 接住，**不进入 finished partition**；
4. `filter_groups` 能剔除全错组、保留混合组；
5. 记录 wall-clock、GPU-h、峰值显存、`staleness_age`、日志路径、关键 sha256；
6. 预算 ≤1 GPU-h，review loops ≤2。

---

## 4. 风险与待决

- **Ray/TQ 多进程路由**：单机内存桩与真 Ray 的差异是最大风险；需要 anti 在 4×4090 上实测。
- **5xx 注入方式**：需要一个可控的 5xx 触发点（测试用），不能靠随机故障；实现时用一个显式 fault-injection flag，只在 smoke 开。
- **数据依赖**：Gate 5b 用最小 2 prompt，不依赖完整 2,000 题池；但 `filter_groups` 需要至少一个混合组，2×2 是否足够要在 TASK 里确认。
- **显存**：L4 实测 8K/chunk=1024 为 14.98 GiB；4×4090 同池 vLLM 常驻开销需要 anti 在 Gate 5b 记录峰值。

---

## 5. 下一步

1. 等 anti 的 `docs/tasks/TASK-gate5b.md`；
2. 按契约更新本 PLAN 的验收/文件清单；
3. 写 `tests/ds_audit/gate5b_smoke.py` + `configs/gate5b.yaml` + `scripts/gate5b_run.sh`；
4. 本地 dry-run/静态检查；
5. 写 `CHANGESET-gate5b.md`，交 anti 跑 4×4090。
