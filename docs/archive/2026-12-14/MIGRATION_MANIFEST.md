> **[ARCHIVED 2026-12-14]** — 历史归档文件，已被重构后的文档体系取代；**不可作为现行状态或合同依据**。  
> 原路径：`MIGRATION_MANIFEST.md`  
> 现行权威入口：`docs/DOC_MAP.md` | `docs/00_THESIS.md` | `docs/01_CONTRACT.md` | `docs/02_GOVERNANCE.md` | `docs/RUN_REGISTRY.md` | `docs/experiments/PHASE0_FINDINGS_2026-12-14.md`

---

# MIGRATION_MANIFEST

> 迁移日期：2026-12-14  
> 源归档目录：`D:\00_project\AsyncMCP-RL`（保持只读完整留存，未删除）  
> 新项目目录：`D:\00_project\AsyncMCP-RL-v2`  
> 原则：仅迁移核心权威方案、独立审查、7/7 门禁证据、已验证核心脚本与只读参考快照；不迁移旧 `.handoff.md` 正文、旧废案、PDF、旧聊天记录与重资产（重资产留在 Google Drive `MyDrive/AsyncMCP-RL/`）。

## 1. 已迁移文件清单（全部已做源/目标 SHA256 一致性校验）

| 源相对路径 (`AsyncMCP-RL/`) | 目标相对路径 (`AsyncMCP-RL-v2/`) | 字节数 | SHA256 |
| :--- | :--- | ---: | :--- |
| `AsyncMCP-RL_Final_Plan.md` | `docs/plan/AsyncMCP-RL_Final_Plan.md` | 35935 | `bbf44991cf6b48533f65fabfc210326ea77bcdefb2603c4044655ba9ed766267` |
| `docs/resume_reference_DeepSearchRL.jpg` | `docs/plan/resume_reference_DeepSearchRL.jpg` | 91619 | `2e481b2457a279c2dda3313e8db0d85a9f0c8ba9aa3caa8c0f6c162c91c65b25` |
| `docs/DS审查意见.md` | `docs/reviews/DS审查意见.md` | 24340 | `333f6796237bfd1bd14ed5c7b860b2116648a4935e70cad1d35589181a79ab91` |
| `docs/DS_明日执行与分工建议.md` | `archive/reference/DS_明日执行与分工建议.md` *(旧两角色草案，已被 `OWNERS.md` + `DS_ROLE_PROPOSAL.md` 取代)* | 19989 | `e295f5b1ca07292e22279d0baea43a46a045409afdc50e0de1ea3a03f79b5302` |
| `docs/reviews/DS_gate_review.md` | `docs/reviews/DS_gate_review.md` | 14813 | `3d224bcfec7b04b53a78996014805435f4b7d6deee9a2d52919ac5d1dfb7a2f9` |
| `docs/audit/WRAPUP_2026-12-14.md` | `docs/audit/WRAPUP_2026-12-14.md` | 6188 | `492179f343c267f48818f021032adec048bd89afcc8dc69b4df1f14c79f57a37` |
| `docs/audit/environment.lock` | `docs/audit/environment.lock` | 1915 | `b55c8a4a23e191d288cfb3c14b1fc8d4b04a4d621dadc57bc4fbc77705013371` |
| `docs/audit/DS_review_results.md` | `docs/audit/DS_review_results.md` | 6710 | `12d8f96dd636d83bb3363b0d5d9ee5ed0749e619b23d3c3c27aec93005b99bb7` |
| `docs/audit/step1_source_audit.md` | `docs/audit/step1_source_audit.md` | 8127 | `afb9beb9334cbca72b67c9c6798ee573c93bf908a02526af3026919e1c830544` |
| `docs/audit/gate4_reward_adversarial.txt` | `docs/audit/gate4_reward_adversarial.txt` | 3480 | `97201af3d4af7e160730fb59f597176812a0cfbc4f66fced4bc1f61f6c1d7dfd` |
| `docs/audit/gate5_filter_groups.txt` | `docs/audit/gate5_filter_groups.txt` | 1212 | `88a967a236ea5f9a9866d8e9b27fe9ef2fc251642a76aaae5744eb7d2e0ff88c` |
| `docs/audit/gate6_bfcl_smoke.txt` | `docs/audit/gate6_bfcl_smoke.txt` | 1875 | `981932d5134a41e085bc49416a5cc51610c276cf671b6cfda08453b043f9a861` |
| `docs/audit/gate7_awm_unseen_audit.json` | `docs/audit/gate7_awm_unseen_audit.json` | 3104 | `83cb736993ea100335e0c77ff00e3f39cfe8c9e7bd45ed0089b2bbc197074ce4` |
| `docs/reference/1_DeepResearch_2026-12.md` | `docs/reference/1_DeepResearch_2026-12.md` | 67625 | `920f8adeff32d63cf65520082e717ef2cc18e4bed75eb6d92800114a5cd5929f` |
| `docs/reference/README.md` | `docs/reference/README.md` | 3475 | `0ff2d235493ffe15efec75ec024dd1b9746a378090f8dbb04362303de3b3460d` |
| `scripts/clean_awm_stage12.py` | `scripts/clean_awm_stage12.py` | 11765 | `2712e97c2bbeb5f74eae288f8e43454382a72a1a016cea4f79277530fc2be0a4` |
| `scripts/toy_verify_core.py` | `scripts/toy_verify_core.py` | 21060 | `61a7e9fe05c5523dcfcdbfa1f27a5e8b3afb82c10eb03976a1a4f175e343dd3d` |
| `scripts/reward_v2_and_tests.py` | `archive/reference/reward_v2_and_tests.py` | 14289 | `c9350b76395a3b2c6c64f510b52c376f8dd8015ceb2652a908b7ac68ff5b2553` |

## 2. 待从 Google Drive 拉取的冻结数据（`PENDING_DRIVE_PULL`）

| Drive 路径 (`MyDrive/AsyncMCP-RL/`) | 目标路径 (`AsyncMCP-RL-v2/`) | 预期 SHA256（来自 `docs/audit/gate7_awm_unseen_audit.json`） | 状态 |
| :--- | :--- | :--- | :---: |
| `artifacts/awm_unseen_250.csv` | `data/frozen/awm_unseen_250.csv` | `546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8` | 待拉取并核验 |
| `artifacts/awm_train_candidates.csv` | `data/frozen/awm_train_candidates.csv` | `f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89` | 待拉取并核验 |

## 3. 明确未迁移项（留存原目录或 Google Drive）
- 旧 `.handoff.md`（正文含 00:05 过时状态；由全新 `HANDOFF.md` 替代）
- 历史废案与归档：`docs/Methodology_and_Experimental_Setup.md`、`docs/红队评审2.md`、`archive/dae1813c_qa_export.md`、`DeepResearch_Final_Audit_Prompt.md`、`2611.21791v1.pdf`
- 重资产：`awm_data/` (429 MiB)、`hf_cache/Qwen3-4B-Instruct-2507/` (7.6 GiB)、`.venv/`、`repos/*.tar.gz`（均在 Google Drive `MyDrive/AsyncMCP-RL/`，4×4090 按需同步）
