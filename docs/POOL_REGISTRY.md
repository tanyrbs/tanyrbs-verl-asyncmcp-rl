# POOL_REGISTRY — 全仓数据池血缘与 SHA 清单

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Rule: 所有文档只引用 `pool_id`，不再把候选数（160 / 176 / 320）、终池数（30 / 35）与生产目标数（2,000）混写。

---

## 1. 数据池总表

| pool_id | stage | candidate_count | K | final_count | path | sha256 | used_by |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **`POOL-AWM-UNSEEN-250`** | Frozen Eval（永久冻结） | `6,760` 真实洁净 / `8,150` 总题（815 洁净环境；已排除 1 条 malformed `Ident` 与重复 verifier；80 unseen 环境含 656 洁净，余 406 题安全闲置零泄漏；旧 raw 计 `6,770/8,159`，见 `CLM-024`/M9） | — | `250`（80 环境，全部洁净；按排序 `task_idx` 前缀取前 10 字母序×4 + 余 70×3；word-level 13-gram 重叠=0） | `data/frozen/awm_unseen_250.csv`（同 Drive 镜像，期望值见 `data/frozen/EXPECTED_SHA256.txt`） | `546c4634111a89181b02169341431c0e6d55e67eafd4510d40f3380f1b4f9cf8` | `baseline_eval_base_w0`, AutoDL 终局评测（**严禁训练触碰**） |
| **`POOL-TRAIN-CAND-6107`** | Frozen Train Source（CSV 不可变；运行时隔离 3 题） | `6,760` 真实洁净 / `8,150` 总题（815 洁净环境；735 训环境洁净 `6,104`，含 1 条 malformed 再分类） | — | `6,107` 冻结行 = **`6,104` 有效洁净** + 3 题运行时隔离（`personal_finance_management_1/4`、`q_a_knowledge_base_1/1`、`social_bookmarking_1/9` `"Ident"`，`DEC-010`/`CLM-024`） | `data/frozen/awm_train_candidates.csv`（同 Drive 镜像，期望值见 `data/frozen/EXPECTED_SHA256.txt`） | `f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89` | `arm0_sft_hermes`, 所有 K=4 筛题与三子类边界构造源表（加载必经 `QUARANTINED_TRAIN_TASKS`） |
| **`POOL-K4-V2-35`** | Phase 0 Screened Final | `320`（288 有汇总结果、32 去向未落盘；1,280 raw trajs；缺 `source_csv_sha256` 溯源字段） | `4`（33×K4 + 2×K3） | `35`（23 normal + 12 boundary：`10 tool_missing + 2 state_deficient + 0 param_missing`；`all_pass=76, all_fail=177`） | `docs/impl_notes/runs/arm2b/evidence/arm2b_rsc_gvpo_v2_cont/screened_k4_pool_v2.json` | `37834fd5e0bf56af1289a28232068bae1ce76d37d5bc57b89d57a1218b0b9b9a` | `arm2b_rsc_gvpo_v2_cont`, `ds_arm1_dapo_tuned_r2_l4`（同 SHA）, `arm2b_rsc_gvpo_l4_v2`（`ASSUMED`）, 仅限 `verl_gate5b_1step` / `verl_movement_gate_3step` 工程门禁（不含 `param_missing`；与 `ARM1-30` 有 6 题训练内重叠，见 `CLM-023`） |
| **`POOL-K4-ARM1-30`** | Phase 0 Arm 1 Tuned Final | `176`（140 normal + 36 boundary；704 raw trajs） | `4/8`（20×K4 + 10×K8） | `30`（25 normal + 5 boundary：`2 tool_missing + 2 state_deficient + 1 param_missing[4/4全pass]`；29 empirically mixed；`boundary_share=16.7%`） | `docs/impl_notes/runs/arm1/evidence/tuned/screened_k4_pool_arm1.json` | `8dd1e8fd1ddf882f7d12f672faa45faab012970e053270cc5dcd9b922d3bfbd9` | `ds_arm1_dapo_tuned_l4`（历史旧池，不再复用） |
| **`POOL-UNSCREENED-V1`** | Phase 0 Unscreened | `UNVERIFIED` | `—` | `UNVERIFIED`（前 9 步实测 `16.7%` overall boundary，逐 step `0–25%`，见 `CLM-019`） | `UNVERIFIED`（未落盘文件） | `UNVERIFIED` | `arm2b_rsc_gvpo_l4_long` |
| **`POOL-UNSCREENED-ARM1`** | Phase 0 Unscreened | `UNVERIFIED` | `—` | `UNVERIFIED`（前 9 步实测 `16.7%` overall boundary，逐 step `0–25%`，见 `CLM-019`） | `UNVERIFIED`（未落盘文件） | `UNVERIFIED` | `ds_arm1_dapo_tis_l4` |
| **`POOL-PROD-2000`** | Production Target（未冻结） | `6,104`（源 `POOL-TRAIN-CAND-6107` 经 `DEC-010` 隔离后有效洁净题） | `4` | `2,000`（目标含 15–18% 三子类边界；**尚未生成/冻结**；M4 `f90a81f` 已交付 builder/三子类边界生成器/工具长度审计策略，待 Step 4 真 `verl` outcomes 构建；须过 `DEC-008`/`DEC-010` 严格 `K=4` + `0<pass<K` 真 mixed 含 `param_missing` + 含完整 tool schema 的 tokenizer 长度审计 + `bucket_std+bucket_heavy` 动态 cap `<=3840` + 全候选 outcome + `source_csv_sha256`/零重叠 + SHA 门禁） | `PENDING` | `PENDING` | 计划用于 AutoDL 80 步正式矩阵及真 `verl` 单卡短跑 |

---

## 2. 血缘澄清要点

1. **`35` 不是 `320` 同步失败的 fallback**：`POOL-K4-V2-35`（`screened_k4_pool_v2.json`）明确记录 `total_raw_trajs=1280`（320×K=4）、`total_prompts=288`、`all_pass=76`、`all_fail=177`、`mixed=35`；`arm2b_rsc_gvpo_v2_cont` 与 `ds_arm1_dapo_tuned_r2_l4` 共享同一 SHA（`37834fd5...`）。
2. **`160` / `176` / `320` 全是候选或中间估算数**：`160` 为早期 `gate5b_colab` 方案 A 预估，`176` 为 `POOL-K4-ARM1-30` 的筛前候选数，`320` 为 `POOL-K4-V2-35` 的筛前候选数；`2,000` 为 `TASK-matrix` 的生产目标池，尚未冻结。
3. **`data/frozen/` 本地落盘状态**：两份冻结 CSV 已于 2026-12-14 复制落盘至 `data/frozen/` 并完成 SHA256 校验（与 [EXPECTED_SHA256.txt](file:///D:/00_project/AsyncMCP-RL-v2/data/frozen/EXPECTED_SHA256.txt) 100% 匹配，Gate 7 本地落盘项完结）。
