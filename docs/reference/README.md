# 参考资料目录

> 这里的文件是“来源快照 / 参考”，不是项目规范。  
> 权威方案：`AsyncMCP-RL_Final_Plan.md`  
> 权威审查：`docs/DS审查意见.md`  
> 当前状态：`docs/audit/WRAPUP_2026-12-14.md`、`docs/audit/DS_review_results.md`

---

## 1. `1_DeepResearch_2026-12.md`

| 项 | 值 |
|---|---|
| 来源 | `D:\01_kownledge\Obsidian\00_收件箱\1.md` |
| 快照日期 | 2026-12-14 |
| 源文件 sha256 | `32b7bd5d797b89565c44a26bf01f6de52a516f4e71f7410a49f1bfdaffcd2718` |
| 快照 sha256 | `920f8adeff32d63cf65520082e717ef2cc18e4bed75eb6d92800114a5cd5929f` |
| 正文 sha256 | `32b7bd5d797b89565c44a26bf01f6de52a516f4e71f7410a49f1bfdaffcd2718`（与源文件一致；仅多了来源头注释） |
| 性质 | Deep Research 报告（2026-12）；P0 排雷清单与假设来源，**不是现状规范** |

### 使用规则

1. **只在需要追溯某个 P0 的原始论证时读它。** 日常执行读 `docs/DS审查意见.md` + `docs/audit/`，不要每天重读这份 405 行报告。
2. **所有 PR / issue / 版本号以 `verl@9cd40aa` + `docs/audit/environment.lock` 为准。** 报告里的行号、PR 号、默认值会随主干漂移。
3. **不要把它作为 Deep Research 的输入再次上传。** 下一轮只上传 `AsyncMCP-RL_Final_Plan.md` + `resume_reference_DeepSearchRL.jpg`（见 `DeepResearch_Final_Audit_Prompt.md`）。
4. **报告与本项目实测冲突时，以实测为准。** 特别是下面这些已被本项目数据覆盖的结论。

### 已过时 / 需替换的结论

| 报告结论 | 本项目当前结论 | 证据 |
|---|---|---|
| 22.5% 环境损坏 | **18.5%**（185/1,000） | `awm_clean_1000.json` / `WRAPUP` |
| 16.81% 空动作假阳性 | **17.0%**（1,387/8,159） | `awm_clean_1000.json` / `WRAPUP` |
| vLLM 0.34.0 | **0.35.0** | `environment.lock` |
| 主线 `topk_log_probs=128` | **64**（`top_k=64, top_p=0.95`） | `DS_review_results.md` 门 2 |
| 必须 `use_fused_kernels=true` | 先测原生分块；8K `chunk=1024` **14.98 GiB**，fused **11.98 GiB** | `DS_review_results.md` 门 3 |
| 主实验用 `colocate_async` | **只做 20 步探针** | `DS审查意见.md` §2.2 |
| RSC 升为主线 | **只做 Arm 3B** | `DS审查意见.md` §2.2 |
| 多轮 topk 可直接跑 | **需放行 `agent_loop.py:168` + tool 位 `dummy_rollout_topk`** | `DS_review_results.md` 门 1 |

### 证据映射（报告结论 → 本项目验证位置）

| 报告结论 | 本项目验证位置 |
|---|---|
| 多轮 `topk` 守卫 | `docs/audit/step1_source_audit.md`；`DS_review_results.md` 门 1 |
| LoRA + `logprobs` / `processed_logprobs` | `DS_review_results.md` 门 2；`environment.lock` |
| 8K 显存 / chunk / fused | `DS_review_results.md` 门 3 |
| 奖励 intra-turn / fake-success / 5xx | `docs/audit/gate4_reward_adversarial.txt` |
| `filter_groups` 透传 | 待 Gate 5（`DS_review_results.md`） |
| BFCL path B | 待 Gate 6 |
| AWM-Unseen 冻结 | 待 Gate 7；`awm_clean_1000.json` |

---

## 2. 相关文档

| 文档 | 作用 |
|---|---|
| `AsyncMCP-RL_Final_Plan.md` | 唯一权威终版方案 |
| `docs/DS审查意见.md` | 独立审查意见 + 7 道门协议 |
| `docs/DS_明日执行与分工建议.md` | 明日执行/分工建议，含 anti 审查区 |
| `docs/audit/WRAPUP_2026-12-14.md` | 当前断点与下一条命令 |
| `docs/audit/DS_review_results.md` | Gate 1–7 验证台账 |
| `DeepResearch_Final_Audit_Prompt.md` | 下一轮 Deep Research 的精确上传清单 |
