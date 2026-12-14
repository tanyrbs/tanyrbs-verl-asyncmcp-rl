# Root Agent Rules (`AGENTS.md`) — AsyncMCP-RL-v2

> 状态：**正式生效**（2026-12-14 文档架构重构同步，对齐 [OWNERS.md](file:///D:/00_project/AsyncMCP-RL-v2/OWNERS.md) 与 [docs/02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md)）  
> 适用范围：`D:\00_project\AsyncMCP-RL-v2` 全部编码、执行与审查 Agent。

---

## 1. 三角色与单写者目录边界（强制）
- **anti（指挥/架构 + GPU owner + 裁判）**仅写：`docs/{00_THESIS,01_CONTRACT,02_GOVERNANCE,DOC_MAP,RUN_REGISTRY,POOL_REGISTRY,CLAIM_LEDGER,DECISIONS,EVIDENCE_MANIFEST}.md`、`docs/experiments/`、`docs/tasks/`、`docs/audit/`、`docs/reviews/`、`docs/archive/`（及用户授权的根控制文件）。**不写生产代码**，**不替 DS 修代码**。
- **DS（执行/builder）**仅写：`src/`、`patches/`、`scripts/`、`configs/`、`tests/ds_audit/`、`docs/impl_notes/`。**不碰 GPU / `docs/audit/` / 总表 / `docs/experiments/`**，**不自宣布完成**，**不写 `docs/reviews/` 最终裁决**。
- **Reviewer（fresh 只读 subagent / 用户）**：独立抽查高风险点，只判“过/不过”，不改代码。
- **只读保护**：`docs/plan/`、`docs/reference/`、`data/frozen/`、`archive/reference/`、`docs/archive/` 默认只读。
- 任何一方若发现越界冲突，立即停止并在己方目录记录冲突，严禁直接覆盖对方文件。

---

## 2. anti 审查与 Context Hygiene 硬约束（严禁违背）
- **新窗口启动只读 5 份**（[docs/02_GOVERNANCE.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md) §4）：
  1. `docs/00_THESIS.md`
  2. `docs/01_CONTRACT.md`
  3. `docs/02_GOVERNANCE.md`
  4. `docs/RUN_REGISTRY.md`
  5. 目标实验目录 `docs/experiments/<ARM>/`（配合 ≤1 页接力棒 `HANDOFF.md` 与 `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`）
- **文档单一真相铁律**：一个事实只写一处；其他文档只引用 `run_id / pool_id / claim_id / evidence_id / DEC-xxx`，严禁在 `HANDOFF` / `README` / `TASK` 中复制实时数字；无 `path + SHA256` 的数字一律标 `UNVERIFIED`；禁止新建 prompt 文档。
- **任务审查默认只读 4 样**：
  1. `docs/tasks/TASK-<id>.md`
  2. `docs/impl_notes/CHANGESET-<id>.md`（≤2 页，关键 diff ≤200 行）
  3. `git diff --stat` + 1–2 个关键 hunk（仅在判断风险时查看）
  4. 测试/运行证据（命令、结果、日志路径、sha256、指标）
- **明确禁止**：
  - 全仓 `grep` 或逐文件扫读 `src/`；
  - 日常重读 `docs/reference/1_DeepResearch_2026-12.md`、归档旧文或整份 `AsyncMCP-RL_Final_Plan.md`（除非用户明确要求）；
  - 让 DS 把整份源码贴进聊天；
  - 用“看起来/应该可以”替代 `path + SHA256` 可复现证据。
- Review 结论统一落盘至 `docs/reviews/REVIEW-<id>.md`（`approve / conditional / reject`），每任务 `Review loops ≤ 2`。

---

## 3. 冻结基线与主线红线（完整契约见 `docs/01_CONTRACT.md`）
- **锁定 commit（严禁追 `verl main`）**：`verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4`、`OpenEnv@be4c71432b20570e2748c1c940ab942850a5ee60`。
- **执行框架锁（`DEC-004`）**：全面停止 custom orchestrator，下一步实验统一走真 **`verl@9cd40aa v1 + Ray + TransferQueue`**。
- **锁定推理/训练契约**：`vllm==0.35.0`、`model.lora.merge=true`（`r=32, lora_alpha=32` 规避 `verl#6380`）、全臂统一 `top_k=63, top_p=1.0, topk_log_probs=64, max_logprobs=64`、`rollout.logprobs_mode=processed_logprobs`、`use_fused_kernels=true`、`loss_agg_mode="seq-mean-token-sum-norm"`、`filter_groups.metric="r_task"`、`rollout_is_batch_normalize=false`、`rollout_rs=null`、`actor.use_kl_loss=false`。
- **锁定算法与预算主线**（详见 [docs/00_THESIS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md)）：确定性双轨奖励 + 三子类边界拒答（零正向过程分）+ `GVPO-TACA`（`B_exec` 准入受 `DEC-006` 约束）+ 旗舰 `Arm 2b (RSC+TIS)` 对照 `Arm 1 (DAPO+TIS)` / `Arm 2a (SFC+KL)` / `Arm 0-RL`；AutoDL 硬预算 `≤ 140 GPU-h`；严禁将 Phase 0 单卡结果与 AutoDL 80 步混表。
- **严禁重跑已过门**：Gate 1–4 与 Gate 5a / 6 / 7 已验收通过（`CLM-001`），不得重复跑。

---

## 4. 开跑 AutoDL 80 步矩阵前的强制 GO 门禁（0/4 满足前绝对 No-Go）
1. **Gate 5b 两阶段真 `verl` 验收（`DEC-002` / `DEC-004`）**：
   - Stage A（1×GPU）：真 `verl v1 + Ray + TQ` 1-step（4 项 P0 工程雷 + 5xx `failure_keys`）→ 3-step movement gate（含 10×/100× 阳性对照，按 `DEC-003` 精度优先于 lr）→ 遥测与 eval 通路就绪；
   - Stage B（AutoDL `4×4090`, 5–10 min）：专验 `fsdp_size=4` 多卡分片/NCCL/权重同步与 4090 真实 KV blocks，落盘 `docs/audit/gate5b.md` 与 `docs/reviews/REVIEW-gate5b.md`。
2. **Gate 7 本地数据落盘核验**：`data/frozen/{awm_unseen_250.csv, awm_train_candidates.csv}` 与冻结生产训练池 `POOL-PROD-2000` 完成 SHA256 核验，80 环境/250 题永久冻结不改。
3. **AutoDL 10 步真实步时门禁**：4×4090 生产批 `16×8` 实测壁钟时间、GPU-h/步、峰值显存、稳态 `staleness_age` 与冷启动 `kl_0`；超 `0.30 GPU-h/步` 按 `TASK-matrix.md` §3 强制降级。
4. **终测与统计协议锁定**：`BFCL v4` Path B（`QwenFCHandler`, `/v1/completions`, 禁 `--tool-call-parser`, `max-model-len ≥ 32K`, finalist 3 次均值）+ `AWM-Unseen Avg@4` 整群 Bootstrap；`1/15` smoke 与 Phase 0 诊断严禁写入简历。

---

## 5. 环境与资源卫生
- 三隔离 Python 3.12 venv：`verl`（`vllm==0.35.0`）、`openenv`（`mcp==1.26.0`, `fastmcp==2.12.2`, `fastapi-mcp==0.4.0`）、`bfcl`（`bfcl-eval==2026.3.23` + `soundfile`）。
- SQLite 会话永远落 `/dev/shm`，每条轨迹必须 `try...finally: env.close()` 防止内存盘泄漏。
- 严禁提交 `data/raw/`、`hf_cache/`、`.venv/`、`*.log`、`__pycache__/`、`*.pyc` 到 Git。
