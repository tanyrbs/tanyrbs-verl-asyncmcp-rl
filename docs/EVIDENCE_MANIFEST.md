# EVIDENCE_MANIFEST — 本地原始证据与 Drive 镜像 SHA 总清单

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Rule: 本清单为全仓 `evidence_id` 到本地文件路径与 SHA256 的唯一权威映射；任何未入本清单的数字默认 `UNVERIFIED`。**原始证据绝不删除**。

---

## 1. Google Drive 镜像总览（`EV-DRIVE-MIRROR`）

- **拉取记录（原始，保留）**：[drive_download_log.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/drive_download_log.json) — SHA256 `144d2f995132d04c9eab8e389b2fe662c101ad207d25e9e903030eb8698ffe7f`
- **拉取脚本（只读 `orca drive`）**：[drive_mirror_download.py](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/drive_mirror_download.py) — SHA256 `dd0a94728dc961e78531dfedcf23c48fab1809986db606ec472e53d9f5ca10af`
- **原始拉取规模**：`166 files / 3,934,539 bytes (3.93 MB / 3.75 MiB)`，`failed = 0`，覆盖 `colab_validation/`、`artifacts/`、`audit_logs/`、`scripts/` 四个 Drive 根目录。
- **噪声清理与重算 Manifest（2026-12-14）**：删除 `drive_mirror/colab_validation/arm2b_rsc_gvpo_v2_cont/harness/__pycache__/*.pyc`（7 个字节码缓存）与冗余 `drive_download_stdout.log` 后，重生成本地校验清单：
  - **[drive_mirror/MANIFEST.sha256](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/drive_mirror/MANIFEST.sha256)**：**`159 files / 3,818,150 bytes`**，清单自身 SHA256 = `0d400eb390fb905e247c6d323efa6021f539cd4c7ab883659773334d266aaeda`。
- **明确跳过未下载的大二进制（`38 files / 12,425,781,259 bytes = 12.43 GB / 11.57 GiB`）**：
  - `.safetensors`（LoRA adapter weights）：`25 files (6.61 GB / 6.15 GiB)`
  - `.pt`（全部为 `optimizer.pt`，不含原始 rollout 轨迹 `.pt`，故本地 `t0_audit_*.json` 为 summary-only）：`13 files (5.82 GB / 5.42 GiB)`
  - 另未遍历顶层重资产目录：`hf_cache/Qwen3-4B-Instruct-2507` (~7.6 GiB)、`awm_data/` (~429 MiB)、`repos/*.tar.gz`、`envs/`、`wheelhouse/`。

### 1.1 本地 → Colab 上行通道登记（`DEC-009`，当前状态：首次上传已落盘、待新 M9 bundle 重传与 Colab `sha256sum -c` 转 `verified`）

- **通道锁定**：Stage A 锁定 `orca drive` 单通道（方案 A，单文件 `≤ 570 KB`，不可变目录 `AsyncMCP-RL/local_to_colab/<YYYY-MM-DD_HHMM>_<short_sha>_<tag>/` + `MANIFEST.sha256` + Colab 侧 `sha256sum -c` 硬前置；封装脚本 `scripts/drive_upload_bundle.py` SHA256 `50f21f7a...`）。
- **首次真上传事件（`EV-DRIVE-UPLOAD-001`，2026-12-15 05:21 UTC+8）**：
  - `bundle_id`: `AsyncMCP-RL/local_to_colab/2026-12-14_2119_deeb3e5_stageA_r1`
  - `git_head`: `deeb3e53e12404fe3cdead10938e2dc8caf93f57`（本地洁净，仅排除并行 Base 轨 3 路径）
  - `destination_folder_id`: `1rTGh8rJqUi3eYGsc9lO65MzRvqME8JT4`（实测 6 嵌套目录 + 32 互异 `drive_file_id`，总 `715,665 B`，最大单件 `178,780 B ≤ 583,680 B`）
  - `manifest_sha256`: `f2cf672188323e3b81ac9acb7b477155122ecb9595055a2ae59ab0a10b9133b9`（`manifest_drive_file_id`: `15I0so6e4egsJ_HBgF0KEwTYkREoSY9-3`；`upload_manifest_drive_file_id`: `1qJdOtYT8scuWR12kEWyD4YVoLBI7G-Qp`）
  - **本地归档回执**：[docs/audit/ev_drive_upload_001/upload_manifest.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/ev_drive_upload_001/upload_manifest.json)（SHA256 `d0487d25...`）、[MANIFEST.sha256](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/ev_drive_upload_001/MANIFEST.sha256)（SHA256 `f2cf6721...`）、[upload_receipt.json](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/ev_drive_upload_001/upload_receipt.json)（SHA256 `1817bb79...`）、[colab_apply_snippet.sh](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/ev_drive_upload_001/colab_apply_snippet.sh)（SHA256 `4e6e4fb6...`）
  - **转正尾步**：首次真实上传已通过但对应旧代码（`deeb3e5`）；M9 修复后补丁 SHA 已变为 `d58df98b...`，须由 clean HEAD 重新上传新 bundle，在非 `colab-mcp-2` 的 Stage A 1×GPU 上执行 `sha256sum -c MANIFEST.sha256` 与 `validate_verl_patch.py`，核验通过后由 pending → `verified`。

---

## 2. 核心冻结数据与前置门禁（`EV-FROZEN-CSV` / `EV-GATES-1TO7` / `EV-GATE5B-SMOKE`）

| evidence_id | 本地相对路径 | 字节数 | SHA256 | 说明 |
| :--- | :--- | ---: | :--- | :--- |
| `EV-FROZEN-CSV` | `docs/impl_notes/runs/arm2b/evidence/drive_mirror/artifacts/awm_unseen_250.csv` | 78,215 | `546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8` | 匹配 `data/frozen/EXPECTED_SHA256.txt`；已复制落盘 `data/frozen/` 并验签一致（2026-12-14） |
| `EV-FROZEN-CSV` | `docs/impl_notes/runs/arm2b/evidence/drive_mirror/artifacts/awm_train_candidates.csv` | 1,905,724 | `f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89` | 匹配 `data/frozen/EXPECTED_SHA256.txt`；已复制落盘 `data/frozen/` 并验签一致（2026-12-14） |
| `EV-FROZEN-CSV` | `docs/impl_notes/runs/arm2b/evidence/drive_mirror/artifacts/awm_clean_1000.json` | 548,239 | `933be2920fd06c59d8a3225b43c2ba324583ca8ef27db7700c54ef8575dd3ca3` | 1,000 环境洗库实测 |
| `EV-GATES-1TO7` | `docs/audit/environment.lock` | 1,915 | `b55c8a4a23e191d288cfb3c14b1fc8d4b04a4d621dadc57bc4fbc77705013371` | Step 0 基线锁文件 |
| `EV-GATES-1TO7` | `docs/audit/step1_source_audit.md` | 8,127 | `afb9beb9334cbca72b67c9c6798ee573c93bf908a02526af3026919e1c830544` | `verl@9cd40aa` 源码行号契约 |
| `EV-GATES-1TO7` | `docs/audit/DS_review_results.md` | 7,231 | `e459d70664e19e7ec63f2ec086e4656e82ba76879834c86459924c03190e89fa` | Gate 1–4 / 5a / 6 / 7 实测总表 |
| `EV-GATES-1TO7` | `docs/audit/gate4_reward_adversarial.txt` | 3,480 | `97201af3d4af7e160730fb59f597176812a0cfbc4f66fced4bc1f61f6c1d7dfd` | Gate 4 奖励对抗原始日志 |
| `EV-GATES-1TO7` | `docs/audit/gate5_filter_groups.txt` | 1,212 | `88a967a236ea5f9a9866d8e9b27fe9ef2fc251642a76aaae5744eb7d2e0ff88c` | Gate 5a `filter_groups` 原始日志 |
| `EV-GATES-1TO7` | `docs/audit/gate6_bfcl_smoke.txt` | 1,875 | `981932d5134a41e085bc49416a5cc51610c276cf671b6cfda08453b043f9a861` | Gate 6 BFCL Path B 冒烟原始日志 |
| `EV-GATES-1TO7` | `docs/audit/gate7_awm_unseen_audit.json` | 3,104 | `83cb736993ea100335e0c77ff00e3f39cfe8c9e7bd45ed0089b2bbc197074ce4` | Gate 7 零重叠审计 JSON |
| `EV-GATE5B-SMOKE` | `docs/impl_notes/runs/arm2b/evidence/drive_mirror/colab_validation/gate5b_colab/gate5b_colab_report.json` | 2,677 | `59e733f2cf4fefabef2573c2d48d055a5c816eb50d29c68862687f02bb9e2701` | Gate 5b-Colab 4 项组件 smoke 实测 |
| `EV-LOCAL-PROBES` | `docs/audit/EXP-2026-12-14-async-drift-sweep.md` | 10,754 | `3d0902fca6ae15a2b59e9ca3d3e6b108e09038de48838b06c2250c0f114220e1` | WTC/TIS 精确期望漂移扫描报告 |
| `EV-LOCAL-PROBES` | `docs/audit/exp_async_drift_2026-12-14.json` | 32,418 | `337ac6750a763d4df9d80e576b9997da80b647a74764b1a2978b4f0f7c18b7a6` | 漂移扫描 K=63 原始 JSON |
| `EV-LOCAL-PROBES` | `docs/audit/bf16_merge_ulp_2026-12-14.json` | 23,503 | `d295abc6fbaadca09ee7fa861075426b8c963b4c52dd878f3009e335cba3a79c` | 合成权重级 bf16 merge ULP 探针 JSON |
| `EV-GATE5B-LOCAL-E2E` | `docs/impl_notes/runs/gate5b_local_e2e/evidence/trajectories.jsonl` | 31,225 | `5b0780d342106c01e72fdf4ceccb6d1b10b78dc135ae1ca9359e159ec1da7438` | R1 本地真实 TCP HTTP+SQLite E2E（4 轨：`+1.0/-1.0/+0.5`/HTTP 503，真 `<tools>` 进模板、非空 `tool_records`、`gvpo_taca` 生效、0 shm 泄漏；`local_http_sqlite_harness_not_official_openenv`，官方 `OpenEnv@be4c714` 待 Colab `--mode live_openenv`） |
| `EV-GATE5B-LOCAL-E2E` | `docs/impl_notes/runs/gate5b_local_e2e/evidence/e2e_report.json` | 6,580 | `641e5b6849a2ad43e6382cb309cd6cd04a3fe7560b08f466b3c0d835eb677cf3` | R1 本地 E2E 汇总报告（18/18 checks 通过，含 `official_openenv_local_check.available=false` 如实披露） |
| `EV-GATE5B-LOCAL-E2E` | `docs/impl_notes/runs/gate5b_local_e2e/evidence/MANIFEST.sha256` | 167 | `e6fedda7c79465398688fbbf19afe8936463a6ce3326feb4d454696241d2342e` | R1 本地 E2E 校验清单（`verify_sha256_manifest` 通过） |
| `EV-GATE7-REPRO` | `docs/impl_notes/runs/gate7_audit/evidence/gate7_repro_audit.json` | 48,031 | `0b7e4021914618a2b0d36afe9ec7f304595c783a6c35ced34cebd49bc56c50fb` | M9 可复算 Gate 7 审计（815 洁净环境、`8150` 唯一总题、`6760=6104+656`、显式 `null_action_fp=1387` / `verifier_errors=2` / `malformed_short=1`、`6107→6104` 3 题隔离、`10×4+70×3=250` 前缀与 `406` 未使用 held-out、word-level 13-gram=0；本机无 `awm_data` 如实标 `table_tool_names_available_locally=false`） |
| `EV-GATE7-REPRO` | `docs/impl_notes/runs/gate7_audit/evidence/tool_schema_length_audit.json` | 20,153 | `2a79a6dced80659d10f95e5536151452db8be2faa7f53226e14c6abddc67923d` | R2 tool-schema 长度审计（`num_tools>42`：训 `967/6104`、测 `30/250`，max `72`；Stage A smoke cap 42 vs 生产 `bucket_std+bucket_heavy` 与动态 `<=3840` 策略；本机保守三档估算，Colab 支持 `--tokenizer-path`/`--awm-data-dir`） |
| `EV-GATE7-REPRO` | `docs/impl_notes/runs/gate7_audit/evidence/MANIFEST.sha256` | 185 | `86888037634486e239ef02532d13bb5563f4004bbebf8054639bd32c410650d1` | M9 Gate 7 与长度审计校验清单（`verify_sha256_manifest` 通过） |
| `EV-CLOSURE-AUDIT` | `docs/audit/FIX_AND_PLAN_DELTA_2026-12-15.md` | 49,634 | `52d753c355789eff459319fc5e85ed6b564473aeadf03258d11960a8e22fb926` | M7 工程收口完整修复台账（D-01..D-18）、计划变更汇总与本地证据 SHA 表（`01a13c7..02ea092`） |
| `EV-CLOSURE-AUDIT` | `patches/verl_9cd40aa_gate5b.patch` | 17,821 | `d58df98b0a6b975b9d246f9b63737797275597edc3945bbd60728399bd21eb5a` | M9 更新后 4 文件最小补丁（含 `score_centering_ppo_loss` snapshot-before-pop + 精确 `sc_d_kl_fwd_in` + runtime env arm/loss 配置透传，`PASS_VERL_9CD40AA`） |
| `EV-DRIVE-UPLOAD-001` | `docs/audit/ev_drive_upload_001/MANIFEST.sha256` | 3,005 | `f2cf672188323e3b81ac9acb7b477155122ecb9595055a2ae59ab0a10b9133b9` | `DEC-009` 首次真上传 32 文件清单（Drive ID `15I0so6e...`，绑定 `git_head=deeb3e53...`） |
| `EV-DRIVE-UPLOAD-001` | `docs/audit/ev_drive_upload_001/upload_manifest.json` | 9,725 | `d0487d252ec1b5f336201db5b03fb78316a3ff1aee61b0dda201bb77fd09e1e1` | 首次真上传完整元数据（32 互异 `drive_file_id`、`total_bytes=715,665`、`1qJdOtYT...`） |
| `EV-DRIVE-UPLOAD-001` | `docs/audit/ev_drive_upload_001/upload_receipt.json` | 7,843 | `1817bb7996d0c639bde537fe8661ea8438b38f499c84d22f374c0f84fc3b755a` | 首次真上传不可变目录回执（`destination_folder_id=1rTGh8rJ...`） |
| `EV-DRIVE-UPLOAD-001` | `docs/audit/ev_drive_upload_001/colab_apply_snippet.sh` | 667 | `4e6e4fb69b1b9bb42f11979ff9d5abfd31b8772a8213e0e01fc580cec39bd4a1` | Colab 收货验签与补丁校验脚本片段 |

---

## 3. Arm 2b 原始工件（`docs/impl_notes/runs/arm2b/evidence/`）

> 子目录汇总清单：[arm2b/evidence/MANIFEST.sha256](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/runs/arm2b/evidence/MANIFEST.sha256)（15 条，SHA `255f631c...`）。

| evidence_id | 本地相对路径（前缀 `docs/impl_notes/runs/arm2b/evidence/`） | 字节数 | SHA256 | 说明 |
| :--- | :--- | ---: | :--- | :--- |
| `EV-ARM2B-V1` | `arm2b_rsc_gvpo_l4_long/metrics.jsonl` | 14,307 | `825982edced2e04779ab28f5e5f82a1609b5cc86e5cfd867a26a8545a8981f6a` | v1 9 行指标 |
| `EV-ARM2B-V1` | `arm2b_rsc_gvpo_l4_long/meta.json` | 232 | `83fe021d9d051d65b57c25a17db3c8f7d2db2f1ac61ffb62b1163ad933d1ae09` | `global_step=9, kl_0=0.000822` |
| `EV-ARM2B-V1` | `arm2b_rsc_gvpo_l4_long/t0_audit_wave0.json` | 1,251 | `f09fad989502bfa059a14bcc58a1e25c4aef570a21c95fc6dcbd9b1df4c48258` | 旧 T0 192 条（已被 1,121 条推翻） |
| `EV-ARM2B-V2` | `arm2b_rsc_gvpo_l4_v2/metrics.jsonl` | 18,362 | `bf056edef61fe59392c1734b8e83feef3d2e7fe2bb06a0c95fe6a23312a2b6a7` | v2 14 行指标（与 `prior_metrics_1_14` 同 SHA） |
| `EV-ARM2B-V2` | `arm2b_rsc_gvpo_l4_v2/meta.json` | 228 | `5872be337894630e79808328a5f2620675c2e9717a7acdfff26a6160d0140390` | `global_step=12, kl_0=0.001354` |
| `EV-ARM2B-V2` | `arm2b_rsc_gvpo_l4_v2/LATEST` / `orch_state.json` | 13 / 51 | `4c873779...` / `4c083e2f...` | `step_012_lora`, `policy_version=12` |
| `EV-ARM2B-V2CONT` | `arm2b_rsc_gvpo_v2_cont/metrics.jsonl` | 41,223 | `881895c95fac432f6df8683c0e0b4d7cc17ed02a44026f7e651c33d4df6321cc` | v2_cont 27 行（21 active, 6 skipped） |
| `EV-ARM2B-V2CONT` | `arm2b_rsc_gvpo_v2_cont/meta.json` | 321 | `ae81f882d977b94379ca03c142d283d2d56b6682d6c91128f538da1115f11fab` | `global_step=27, kl_0=0.001354` |
| `EV-ARM2B-V2CONT` | `arm2b_rsc_gvpo_v2_cont/prior_metrics_1_14.jsonl` | 18,362 | `bf056edef61fe59392c1734b8e83feef3d2e7fe2bb06a0c95fe6a23312a2b6a7` | 证明父子血缘（同 v2 SHA） |
| `EV-ARM2B-V2CONT` | `arm2b_rsc_gvpo_v2_cont/LATEST` / `orch_state.json` | 12 / 52 | `dc6d113a...` / `303275ad...` | `latest_lora`, `policy_version=27` |
| `EV-POOL-V2-35` | `arm2b_rsc_gvpo_v2_cont/screened_k4_pool_v2.json` | 7,631 | `37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a` | `POOL-K4-V2-35`（35 mixed） |
| `EV-ARM2B-T0-1121` | `arm2b_rsc_gvpo_v2_cont/t0_audit_k4_n640.json` | 1,364 | `cbee8b83453c18f9fbd09d489a6ec1bfd9fc96e1f4b5287be8719eb8803ad4fe` | T0 1,121 条（B_exec 全 `false`） |

---

## 4. Arm 1 原始工件（`docs/impl_notes/runs/arm1/evidence/`，14 文件全保留）

| evidence_id | 本地相对路径（前缀 `docs/impl_notes/runs/arm1/evidence/`） | 字节数 | SHA256 | 说明 |
| :--- | :--- | ---: | :--- | :--- |
| `EV-ARM1-BASE` | `baseline/metrics.jsonl` | 31,392 | `2f58be3e748a043e8b5a439e4d6ac01d38b1ccb6beb83a044a980dc126fc3bba` | baseline 20 行（16 active, 4 skipped） |
| `EV-ARM1-BASE` | `baseline/meta.json` | 233 | `a1a86f44846daa8e4abec8fa543cc18724ccb81cfbd1b4cf8d4bc37eb9d6bc67` | `global_step=20, kl_0=0.001207` |
| `EV-ARM1-BASE` | `baseline/t0_audit_arm1.json` | 1,315 | `87ad534a8bcfe48fcb92d7996842015117718e5352edaa820f009b17508eb6b9` | baseline T0 576 条 |
| `EV-ARM1-BASE` | `baseline/adapter_config.json` | 1,114 | `50b12aaa17a0afd68faec69488a7cb420de6eef192fff2464f34f579f522d546` | `r=32, lora_alpha=32` |
| `EV-ARM1-TUNED` | `tuned/metrics.jsonl` | 37,653 | `7991dd195372081f88d22bf50075923d1cfd7fcdeb42901331e001ea887cf030` | tuned 18 行（18 active） |
| `EV-ARM1-TUNED` | `tuned/meta.json` | 323 | `a75e5ebec89dc5cdd8cf232260eeb057a0331c88b00e298036696a3f7e85f23b` | `global_step=18, kl_0=0.029244`（all-64 mean 口径效应，见 `CLM-023`） |
| `EV-ARM1-TUNED` | `tuned/t0_audit_k4_704.json` | 1,542 | `38e5e51227b8db6d9b47357b4c22cb5fb11d17be85f6b65c0613016464a707a5` | 176 候选池 T0 704 条（含 `http_500_app` 49/704） |
| `EV-POOL-ARM1-30` | `tuned/screened_k4_pool_arm1.json` | 6,880 | `8dd1e8fd1ddf882f7d12f672faa45faab012970e053270cc5dcd9b922d3bfbd9` | `POOL-K4-ARM1-30`（30 prompts） |
| `EV-ARM1-TUNED` | `tuned/adapter_config.json` | 1,114 | `521bbe7953935179500ead8fb7d4e8c182d3d833a51e03be2d63b067c1b81c75` | `r=32, lora_alpha=32` |
| `EV-ARM1-R2` | `r2/metrics.jsonl` | 37,579 | `999d6921cd6b1cab07160efeedcf07dc0deee9bd77c36cc7dec3616635f6fb5f` | r2 18 行（17 active, 1 skipped） |
| `EV-ARM1-R2` | `r2/meta.json` | 904 | `6acbf7d4b38e0d2b41225b5acd12cd8ee412794731256bfad96ad41f4a310207` | `global_step=18, post_merge_max_w_delta=1.2207e-4` |
| `EV-ARM1-R2` | `r2/adapter_config.json` | 1,114 | `8ae084aea7414a1a19a3e01f077023a97a10e808bc430a959f279a19532bb803` | `r=32, lora_alpha=32` |
| `EV-ARM1-HARNESS` | `harness/rsc_tis_loss_tuned.py` / `rsc_tis_loss_r2.py` | 8,987 / 8,987 | `923e1a9c9594f74e3f1f9932304a42a9dd774e909d089a463835e2a4087895b1` | tuned & r2 同 SHA full-vocab `log_p_y` 分支 |
