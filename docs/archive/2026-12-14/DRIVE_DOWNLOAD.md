> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`docs/impl_notes/runs/arm2b/DRIVE_DOWNLOAD.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# Drive 实验数据 / 日志镜像（Arm 2b lane）

> Owner: Arm 2b owner
> Date: 2026-12-14 20:05
> Account: `haotaotan5@gmail.com`（owner）；`tanhaotao6@gmail.com` 也可读
> Local root: `docs/impl_notes/runs/arm2b/evidence/drive_mirror/`
> Manifest: `docs/impl_notes/runs/arm2b/evidence/drive_mirror/MANIFEST.sha256`（166 条）
> Log: `docs/impl_notes/runs/arm2b/evidence/drive_download_log.json`

---

## 1. 下载范围

| 根目录 | Drive folder ID | 本地目录 | 下载 |
| :--- | :--- | :--- | :---: |
| `AsyncMCP-RL/colab_validation` | `1Iy_W2aHM7fz4idqR7H592BrhOjPC5MNs` | `drive_mirror/colab_validation/` | 138 files / 872,574 B |
| `AsyncMCP-RL/artifacts` | `15q2Ypx1jyoj7IW3Hwt54eZvN1C8GMpU4` | `drive_mirror/artifacts/` | 5 files / 2,587,833 B |
| `AsyncMCP-RL/audit_logs` | `1yDFw5RuPDnUcbcK-4IfiD1eN6DGodr5S` | `drive_mirror/audit_logs/` | 21 files / 460,141 B |
| `AsyncMCP-RL/scripts` | `1YptebOi_aP6d6qPlwqPp9FOkRS4-3uN3` | `drive_mirror/scripts/` | 2 files / 13,991 B |

**合计：166 files / 3,934,539 bytes（约 3.93 MiB）**，`failed=0`。

包含：

- `colab_validation/arm2b_rsc_gvpo_l4_long`（v1）
- `colab_validation/arm2b_rsc_gvpo_l4_v2`（v2，14 行）
- `colab_validation/arm2b_rsc_gvpo_v2_cont`（v2_cont，27 行）
- `colab_validation/ds_arm1_dapo_tis_l4`、`ds_arm1_dapo_tuned_l4`、`ds_arm1_dapo_tuned_r2_l4`
- `colab_validation/gate5b_colab`、`shared_harness`、`smoke_2step_arm2b`、`smoke_v2*`
- `artifacts/awm_unseen_250.csv`（SHA `546c4634...`）、`awm_train_candidates.csv`（SHA `f590c265...`）、`awm_clean_1000.json`、`awm_unseen_audit.json`
- `audit_logs/` 的 BFCL Path B 分数/CSV、vLLM 日志、`gate2_vllm_samples.json`
- `scripts/` 的 `clean_awm_stage12.py`、`smoke_openenv_awm.py`

---

## 2. 明确未下载（大二进制 / 模型权重）

`drive_download_log.json` 的 `skipped` 共 **38 files / 12,425,781,259 bytes（约 12.43 GiB）**：

| 类型 | 数量 | 大小 | 例子 | 原因 |
| :--- | ---: | ---: | :--- | :--- |
| `.safetensors`（LoRA adapter weights） | 25 | ~6.6 GiB | `arm2b_rsc_gvpo_v2_cont/latest_lora/adapter_model.safetensors` | 模型权重，不是实验数据/日志 |
| `.pt`（optimizer state / t0 archive） | 13 | ~5.8 GiB | `arm2b_rsc_gvpo_v2_cont/latest_lora/optimizer.pt`（528,915,211 B/个） | 优化器状态/轨迹存档，过大 |

> 这里没有下载任何完整模型、HF cache 或合并权重。若需要某个 adapter/optimizer 做复现，单独指定路径再拉，不要批量拉 12.4 GiB。

### 未遍历的顶层目录

| 目录 | 大致大小 | 处理 |
| :--- | ---: | :--- |
| `hf_cache/Qwen3-4B-Instruct-2507` | ~7.6 GiB | **不下载**：模型权重 |
| `awm_data/` | ~429 MiB | **本次未遍历**：原始 AWM JSONL；如果需要原始数据，单独确认后拉 |
| `repos/*.tar.gz` | 大 | **不下载**：verl/OpenEnv 代码归档；仓库已锁 commit |
| `envs/`、`wheelhouse/` | 大 | **不下载**：环境包/轮子 |

---

## 3. 校验

- `drive_mirror/MANIFEST.sha256`：166 条相对路径 + SHA256。
- 冻结 CSV 与 `data/frozen/EXPECTED_SHA256.txt` 一致：
  - `artifacts/awm_unseen_250.csv`：`546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8`
  - `artifacts/awm_train_candidates.csv`：`f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89`
- Arm 2b 指标文件的 SHA 见 `ARM2B_EVIDENCE.md` 与 `drive_mirror/MANIFEST.sha256`。

---

## 4. 复现命令

```powershell
python docs\impl_notes\runs\arm2b\evidence\drive_mirror_download.py
```

脚本只读调用 `orca drive list/read --download`，不会写 Drive；`MAX_BYTES=2_800_000`，超过的 `.safetensors`/`.pt` 自动跳过并记录到 `drive_download_log.json`。

---

## 5. 备注

- 本地镜像在 **Arm 2b lane**（`docs/impl_notes/runs/arm2b/evidence/`），总控可迁移到 `docs/audit/evidence/2026-12-14/`。
- `colab_validation` 里的 `metrics.jsonl` 是逐 step 数据；`meta.json` 是 run 级状态；`screened_k4_pool_v2.json` 是 35 条最终筛后池；`t0_audit_k4_n640.json` 是 1,121 条 T0 审计。
- 没有写 Drive、没有改训练、没有重启 Colab。
