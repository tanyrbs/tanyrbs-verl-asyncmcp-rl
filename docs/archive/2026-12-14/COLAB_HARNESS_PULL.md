> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/COLAB_HARNESS_PULL.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# COLAB_HARNESS_PULL-2026-12-14 — C5 证据/代码拉取清单

> Owner: 接管会话（DS/operator）
> Binding: `docs/reviews/REVIEW-flagship-direction-2026-12-14.md` C5
> Policy: **只读**；不重启、不覆盖、不训练；先拉证据，再谈新 GPU 时间

---

## 1. 旗舰 `arm2b_rsc_gvpo_v2_cont`（`colab-mcp-3` / `Untitled3`）

| 文件 | 预期路径 | 用途 | SHA256 |
|---|---|---|---|
| `metrics.jsonl` | `/content/work/runs/arm2b_rsc_gvpo_v2_cont/metrics.jsonl` | 21 行，Steps 13–21 | 待记 |
| `meta.json` | 同目录 | global_step、kl_0、policy_version | 待记 |
| `latest_lora/adapter_config.json` | 同目录 | `lora_alpha=32, r=32` | 待记 |
| `latest_lora/adapter_model.safetensors` | 同目录 | C1 adapter | 待记 |
| `optimizer.pt` | 同目录 | C2 optimizer 状态检查 | 待记 |
| `t0_archive/*.pt` | 同目录 | Track A/B 统计 | 待记 |
| `screened_k4_pool_v2.json` | `/content/work/runs/arm2b_rsc_gvpo_v2_cont/` 或 Drive `colab_validation/arm2b_rsc_gvpo_v2_cont/` | 320 池候选；**确认实际 count/SHA256** | 待记 |

---

## 2. Arm 1 r2 `ds_arm1_dapo_tuned_r2_l4`（`colab-mcp-2` / `scratchpad`）

| 文件 | 预期路径 | 用途 | SHA256 |
|---|---|---|---|
| `metrics.jsonl` | `/content/work/runs/ds_arm1_dapo_tuned_r2_l4/metrics.jsonl` | warmup wave 1/2 | 待记 |
| `meta.json` | 同目录 | `pool len=35`、policy_version | 待记 |
| `latest_lora/adapter_config.json` | 同目录 | `lora_alpha=32` | 待记 |
| `pool` 快照 | 同目录 / 日志 | `pool len=35`，SHA256 `37834fd5e0bf56af1289a28232068bae1ce76d...` | 待记全量 |

> **注意**：binding review 已确认 r2 实际 `pool len=35`，不是 320。不要把它写成 zero-confounder head-to-head。

---

## 2b. DS-2 Stage 1/2：baseline + tuned（Orca 报完成，需 pull 验证）

| Run | 文件 | 预期路径 | 用途 | SHA256 |
|---|---|---|---|---|
| `ds_arm1_dapo_tis_l4` | `metrics.jsonl` / `meta.json` | `/content/work/runs/ds_arm1_dapo_tis_l4/` | 20 步 wrap-up（Orca step-138 报完成） | 待记 |
| `ds_arm1_dapo_tis_l4` | `step_010/015/020_lora/adapter_config.json` | 同目录 | `lora_alpha=32` 复核 | 待记 |
| `ds_arm1_dapo_tis_l4` | `t0_audit_arm1.json` | 同目录 / Drive | T0 审计（Orca 报完成） | 待记 |
| `ds_arm1_dapo_tuned_l4` | `metrics.jsonl` / `meta.json` | `/content/work/runs/ds_arm1_dapo_tuned_l4/` | 14–18 步 tuned | 待记 |
| `ds_arm1_dapo_tuned_l4` | `step_*_lora/adapter_config.json` | 同目录 | `lora_alpha=32` | 待记 |
| `ds_arm1_dapo_tuned_l4` | `harness/{rsc_tis_loss.py, awm_env_server.py, train_wave_worker.py, orchestrator_l4.py, t0_telemetry_audit.py, gvpo_taca_adv.py, rollout_wave_worker.py, screen_k4_pool.py, test_dapo_p0.py}` | Drive `.../ds_arm1_dapo_tuned_l4/harness/` | Stage 2 patched harness | 待记 |
| `ds_arm1_dapo_tuned_l4` | `screen_k4_pool` 输出 pool + `test_dapo_p0.py` 日志 | 同目录 / 日志 | 176 candidates × K=4 = 704 traj → 最终 pool | 待记 |

> **注意**：Orca step-138 说 Stage 1（20 步 + T0）与 Stage 2（10/10 autograd、6/6 HTTP parser、harness backup）已完成；本报告 §7 的 “pending” 已过期，必须先 pull/verify 再引用。

---

## 3. Harness 代码（本地入库用）

优先从 `/content/work/colab_exp/` 拉；若已同步到 Drive `shared_harness*/`，以 Drive 版本为准并记 hash。

| 文件 | 用途 |
|---|---|
| `orchestrator_l4.py` | 自定义 wave/Deque 编排；C1/C2 的入口 |
| `rollout_wave_worker.py` | 多轮 rollout / MCP 会话 |
| `train_wave_worker.py` | Patch A assistant-only lm_head + loss |
| `rsc_tis_loss.py` | `rsc_tis`/`dapo_tis`/`sfc_kl` loss + 诊断 |
| `t0_telemetry_audit.py` | T0 失败相关性审计 |
| `awm_env_server.py` | AWM MCP 服务（schema compact） |
| `gvpo_taca_adv.py` | GVPO-TACA advantage（DS-2 harness backup） |
| `screen_k4_pool.py` | 176 candidates × K=4 筛池；输出最终 pool |
| `test_dapo_p0.py` | DAPO full-vocab / single-ratio autograd 10/10 证据 |
| `shared_harness/*.py` | 已验证 8 脚本 |
| `shared_harness_v2/*.py` | Patch A/方案 A 版本 |

---

## 4. 只读拉取命令（在 Colab 里执行）

```bash
# 0. 先记录硬件与 T4-fp16 补丁状态（binding review / doc-consistency P0-7）
nvidia-smi
grep -RIn --exclude-dir=__pycache__ -E 'T4|fp16|patch_c|Patch C' /content/work/colab_exp 2>/dev/null | head -50 || true

RUN=/content/work/runs
OUT=/content/evidence_2026-12-14
mkdir -p "$OUT"
for d in arm2b_rsc_gvpo_v2_cont ds_arm1_dapo_tis_l4 ds_arm1_dapo_tuned_l4 ds_arm1_dapo_tuned_r2_l4; do
  mkdir -p "$OUT/$d"
  cp -a "$RUN/$d/metrics.jsonl" "$OUT/$d/" 2>/dev/null || true
  cp -a "$RUN/$d/meta.json" "$OUT/$d/" 2>/dev/null || true
  cp -a "$RUN/$d/latest_lora/adapter_config.json" "$OUT/$d/" 2>/dev/null || true
  cp -a "$RUN/$d/latest_lora/adapter_model.safetensors" "$OUT/$d/" 2>/dev/null || true
  cp -a "$RUN/$d/optimizer.pt" "$OUT/$d/" 2>/dev/null || true
  cp -a "$RUN/$d/t0_archive" "$OUT/$d/" 2>/dev/null || true
  cp -a "$RUN/$d"/step_*_lora "$OUT/$d/" 2>/dev/null || true
  cp -a "$RUN/$d"/t0_audit_*.json "$OUT/$d/" 2>/dev/null || true
  cp -a "$RUN/$d"/harness "$OUT/$d/" 2>/dev/null || true
done
cp -a /content/work/colab_exp/*.py "$OUT/" 2>/dev/null || true
cd "$OUT" && find . -type f -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256
```

**不要**：`rm`、`mv`、`git` 写、`pip install`、`merge`、`train`、重启 `orchestrator`。

---

## 5. 本地落盘目标

- `docs/audit/COLAB_EVIDENCE_MANIFEST_2026-12-14.md` — 文件表 + count + SHA256；
- `docs/audit/MANIFEST_2026-12-14.sha256` — 原始 hash 清单；
- `docs/impl_notes/COLAB_HARNESS_PULL.md` — 本文件；
- `data/frozen/` — 两个 CSV + `sha256sum -c EXPECTED_SHA256.txt`。

---

## 6. C1/C2 的最小证据包

C1 通过/不通过只需要：

1. `latest_lora/adapter_config.json` + `adapter_model.safetensors`；
2. base model 的 `config.json` 与权重路径；
3. 8–16 个固定 prompt（`configs/c1_prompts.jsonl` 可先用）；
4. `scripts/merge_movement_probe.py` 的 JSON 输出。

C2 3-step gate 还需要：

1. `metrics.jsonl` 的 3 行；
2. `post-merge max|W-W0|`、`changed_frac`、`lora_l2_delta`；
3. `k3_raw - kl_0`（带符号）；
4. optimizer state（若 C1 显示 fp32 也没动）。

---

## 7. 验收

- [ ] 所有文件在本地 `docs/audit/` 有 SHA256；
- [ ] `metrics.jsonl` 行数/step 与 binding review 一致；
- [ ] `adapter_config.json` 的 `lora_alpha=32, r=32` 已核验；
- [ ] `screened_k4_pool_v2.json` 的 count/SHA256 已记录；
- [ ] `data/frozen` 两个 CSV 已本地 `sha256sum -c` 通过；
- [ ] 首个 `wip/colab-harness` commit 已打（不包含 heavy checkpoint）。
