# 核心目标与约束

> 更新日期：2026-12-23（Phase 3 Round 7：升级为正规 `verl` 一等公民插件架构——`@register_policy_loss` 注册 `async_rsc_{tis,gspo,cispo}/async_sfc_kl/async_ppo_clip`、9 文件 SHA256 锁于 `environment.lock`、`turn_ids` 透传与全臂统一 `actor_metrics.jsonl` 遥测、TACA v3 独立算法子包与 D-13 修复、Carbon High 红队闭环；**本轮无新 GPU 结果，4×4090 / 4×32GB 均 `[待实测]`**）。
> 本文件明确区分**硬底线（不可违反）**与**默认路线（可按实测灵活调整）**。当前进度与下一入口见 [HANDOFF.md](HANDOFF.md)，配置与算法规范见 [DESIGN_v2.md](DESIGN_v2.md)，活跃决策见 [DECISIONS.md](DECISIONS.md)。

## 目标
多轮有状态 MCP 工具智能体 RL：以 `Qwen3-4B-Instruct-2507` + 内置 `verl@9cd40aac10c2412ddb31fcc1728a14d0501e83a4`（v1 + Ray + TransferQueue，9 文件正规插件集成锁于 `environment.lock`）+ `OpenEnv@be4c71432b20570e2748c1c940ab942850a5ee60`（AWM-1K）为基线。参考主实验预算为 `4×RTX 4090 (24GB)`（或 `4×RTX 5090/32GB`，需先实机核验）`≤140 GPU-h`；Colab `1×L4` / `1×A100` 用于探针与机制验证。两条核心技术立意为：**面向有状态 MCP 的因果写历史轮级信用分配（TACA v3，`src/gate5b/algorithms/taca_v3.py`）**与**面向多轮异步高 staleness 的支持集对齐策略优化（`@register_policy_loss`：`async_rsc_tis` / Turn-Level `async_rsc_gspo` / `async_rsc_cispo`，含精确零漂移 LOO Score Centering 与活跃裁剪守卫）**。

## 硬底线（不可违反）
- **数据边界**：`data/frozen/` 只读；评测只用冻结 `POOL-AWM-UNSEEN-250`（80 env / 250 题 / CSV SHA256 `546c4634...` 可复算）；训练池与评测集零重叠，禁止泄露答案或在 Track B 题面注入拒答模板。
- **对比公平**：横向比较的实验臂须共用同一底座、同一数据池、同一评测脚本/协议/精度与种子策略，**仅改变单变量**（尤其基线 DAPO 必须显式关闭旧 TACA 惩罚，严禁双变量混杂）；所有超参经 config/CLI 传入并记录于 `runs/<run_id>/manifest.json`，不靠静态 YAML 断言锁死超参。
- **诚实证据**：对外结论与数字必须可由 `path + SHA256` 复算；**禁止用 CPU mock、静态检查或 config compose 冒充 GPU / 真实 OpenEnv 结果**；未实测的 4×4090/4×32GB 指标一律标注 `[待实测]`。
- **不做的事**：不新增静态门禁/gate/Stage A/B、永久 `tests/` 留档、过期合同与多份总表、env 超参链、平行 loss/PG 实现、合成假工具或伪造 verified/success 训练数据。

## 默认方案（可按 Step 0 / Pilot 实测灵活调整）
- **模型起点与 LoRA**：默认 `Qwen3-4B-Instruct-2507`，All-Linear LoRA `r=32 / alpha=32 / merge=true`（合并导出校验 `lora_alpha==32`）。唯一锁定 RL 起点 **`S* = runs/arm0_sft_s2/model/merged`**（`S2-Hybrid`，`AWM-Unseen-250` `Avg@4=20.70%` / 干净重评 `19.90%`）；`S1` 永久保留。
- **长程多轮预算三分离（`DEC-018`，A100-40GB 实证锁定）**：并在训练与评测 `manifest.json` 写明 `response_budget_includes_obs: true`、`response_budget_scope: shared_assistant_plus_observation`：
  1. **`max_turns = 20` 是上限不是均值**；
  2. **`max_response_length`（训练）与 `max_response_tokens`（评测）统一为共享轨迹容器 `16384`（`assistant + tool observation`）**，搭配单轮 `512`、`max_prompt_length=8192`、总窗口 `24576`、`max_tool_response_length=1200` 字符、`loss_scale_factor=512`；
  3. **下游评测各自沿用官方预算**：`BFCL v4` 使用官方 `MAXIMUM_STEP_LIMIT=20` 与 `>=32K`；$\tau^2$-bench 使用官方多轮预算。
- **奖励与边界**：确定性双轨奖励——Track A 官方 verifier `+1/-1`；Track B 合规拒答 `+0.5` 否则 `-1.0`（走 `/state_check`）；infra/verifier 错误路由 `infra_5xx`/`failure_keys`（无 `r_task`），零正向过程奖励。
- **Loss 臂与优势配置（Round 7 正规无混杂口径）**：
  - `configs/base.yaml` 保持历史默认兼容性；所有对比臂均须显式声明 `advantage_mode` 并归零旧开关；
  - **`arm1_dapo.yaml`**：显式 `loss_mode=ppo_clip, score_centering=true, advantage_mode=group_centered`（零旧 TACA 惩罚），测 Clip-Higher + SC；
  - **`arm_no_rsc.yaml`**：显式 `loss_mode=no_rsc, score_centering=false, advantage_mode=group_centered`（零旧 TACA 惩罚），用于真 No-RSC 或真 Vanilla DAPO（`loss_type=ppo_clip, rollout_is=null`）；现已通过 `verl/workers/utils/losses.py` 接入统一 `actor_metrics.jsonl` 遥测；
  - **`arm_gspo.yaml`**：显式原生 `verl` 序列级 `@register_policy_loss("gspo")` 基线（`score_centering=false, advantage_mode=group_centered`），用于与 Turn-Level GSPO 头对头对照；
  - **`arm2b_rsc.yaml`**：Token-level `RSC+TIS`（`beta=0.01, lambda_leak=0.5, tis_cap=2.0`）；搭配 TACA v3 主配置（`2.5/0.70`，旧开关归零）；
  - **`arm2c_rsc_gspo.yaml` / `arm2d_rsc_cispo.yaml`（Round 7 一等公民注册旗舰臂）**：`@register_policy_loss("async_rsc_gspo")` 与 `@register_policy_loss("async_rsc_cispo")`，采用 `turn_ids` 轮级支持集几何平均比率 + `turn_ratio_mode=loo` 精确零漂移单次前向 Score Centering + 闭式支持集逆 KL/泄漏壁垒 + 显式无混杂 TACA v3（`2.5/0.70`）；
  - **`s=0` 逐 bit 等价 `S0`**：须显式关闭全部旧开关，不可仅设 `taca_v3_strength=0`。

## 评测口径
- **AWM-Unseen-250**：task-weighted `Avg@4 = sum(r_task)/sum(rows)`（eval 为 `0/1` 二值，与训练 `±1/+0.5` 刻度不同，勿混用），80-env cluster ratio bootstrap（`B=10,000`）；配对比较用 paired cluster ratio bootstrap；训练前锁定切片 **`S*-Valid (n=828)` / `S*-Proto (n=166)`**（避免事后共同子集 Collider）；并报告 `protocol_error_rate`、`pass→valid_fail`、可解拒答、长度/工具数、`S* 4/4`、`S* 0/4` 与 Track B 240 `R_B/M_B`。
- **BFCL v4 Path B**：20 类离线 raw accuracy（不冒充官方 weighted Overall）；重点盯防 `multi_turn_800` 与 `parallel`/`parallel_multiple`。
- **$\tau^2$-bench**：finalist 完成后增测下游 OOD 泛化。
