# PLAN-gate5b-verl — 真 `verl@9cd40aa v1 + Ray + TransferQueue` 两阶段 Gate 5b 实现计划

> Owner: DS（Stage 1 计划，anti 批准后开 Stage 2） | Task: [TASK-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-gate5b.md)  
> Governing: `01_CONTRACT.md` §2–§3 | `DEC-002/003/004/006/007` | `step1_source_audit.md` | `environment.lock`  
> 范围：0 GPU 编码与本地单测；不租 AutoDL、不跑 80 步、不续用 `orchestrator_l4.py` / `orchestrator_v2.py`。

---

## 1. Codebase Inventory & Reuse Map

| 路径 | 现状 | Gate 5b 用法 |
| :--- | :--- | :--- |
| `src/` | 空 | 新增 `src/gate5b/**` 插件（§3） |
| `configs/` | 仅 `c1_prompts.jsonl` | 新增 `gate5b_colab.yaml` / `gate5b_autodl.yaml`（§2）；`c1_prompts.jsonl` 复用为 movement gate 固定 prompts |
| `patches/` | 空 | 新增 `verl_9cd40aa_gate5b.patch`（§4） |
| `scripts/` | `merge_movement_probe.py`、`bf16_merge_ulp_probe.py`、`clean_awm_stage12.py`、`toy_verify_core.py` | 前两者只读复用（不重写）；新增 3 个 runner + patch 校验脚本（§5） |
| `tests/ds_audit/` | `test_bf16_merge_ulp.py`（7 passed）、`README.md` | 保留回归；新增 `gate5b_smoke.py`（§6） |
| `data/frozen/` | `awm_unseen_250.csv` / `awm_train_candidates.csv` + `EXPECTED_SHA256.txt` | 只读；本地实测 hash 与 `EXPECTED_SHA256.txt` 完全一致 |
| 证据参考（只读，不 import 为生产代码） | `docs/impl_notes/runs/arm2b/evidence/.../shared_harness/{gvpo_taca_adv.py,rsc_tis_loss.py}`、`runs/arm1/evidence/harness/rsc_tis_loss_r2.py`、`gate5b_colab_smoke.py` | 数值契约与断言参照；迁移为 `src/gate5b/` 清洁实现 |

**本地 `verl@9cd40aa` 可用性**：仓库内无 submodule；本机已查均无该 commit 对象（最接近的本地 clone 为 `8718ca3`、`cd58f55`、`1876b06`，`environment.lock` 记录的 4 个文件 SHA256 均不匹配；当前 Python 无 `verl`/`vllm` 包）。  
**锚定策略**：补丁按 `environment.lock` + `step1_source_audit.md` 的精确路径/行号/符号 + 补丁头 `pre-image SHA256` 编写；Stage 2 附带 `scripts/validate_verl_patch.py`，在有 `verl@9cd40aa` 的环境（Colab 1×GPU 或 anti 指定本地路径）执行 `git apply --check` 与逐文件 pre-image hash 校验，任一不符即 fail-closed（不回退 fuzzy apply）。

---

## 2. Dual Config Plan（唯一差异 = 硬件拓扑）

### 2.1 共享锁定表（两 YAML 逐字相同，`gate5b_smoke.py` 逐键断言）
- 模型/LoRA：`model.path=Qwen/Qwen3-4B-Instruct-2507`（或本地镜像路径，同 SHA），All-Linear `lora.r=32`, `lora.lora_alpha=32`, `lora.merge=true`, `lora.dropout=0.0`。
- 推理/采样：`vllm==0.35.0`（venv 外部锁）；`rollout.top_k=63`, `rollout.top_p=1.0`, `rollout.topk_log_probs=64`, `rollout.max_logprobs=64`, `rollout.logprobs_mode=processed_logprobs`, `rollout.calculate_log_probs=true`, `rollout.temperature=1.0`, `rollout.load_format` 按 verl v1 默认；`model.use_remove_padding=true`, `model.use_fused_kernels=true`, `pad_to_length=false`。
- Loss/优化：`loss_agg_mode=seq-mean-token-sum-norm`, `ppo_epochs=1`, `actor.use_rollout_log_probs=true`, `actor.policy_loss.loss_mode=bypass_mode`, `actor.use_kl_loss=false`, `algorithm.use_kl_in_reward=false`, `lr=1.0e-5`（warmup 5 步 + cosine 至 `5.0e-6`，`DEC-003` 禁先抬 lr）。
- 算法：`algorithm.adv_estimator=gvpo_turn_drgrpo`（`γ=1.0`, `c_hard=0.25`, `b_exec=0.20` 但 `b_exec_enabled=false`，`DEC-006`）, `algorithm.filter_groups.enable=true`, `algorithm.filter_groups.metric=r_task`。
- RSC+TIS：`score_centering=true`, `loss_type=reinforce`, `rollout_is=token`, `rollout_is_threshold=2.0`, `rollout_is_batch_normalize=false`, `rollout_rs=null`, `rollout_token_veto_threshold=null`, `β=0.01`, `λ_leak=0.5`, `fp32 logsumexp`, `tis_cap=2.0`。
- 数据/卫生：`data.train_files=data/frozen/awm_train_candidates.csv`（或按其构造的固定 prompt JSONL，SHA 落盘）；SQLite 会话强制 `/dev/shm`，轨迹 `try...finally: env.close()`；评测协议按 `01_CONTRACT.md` §4。

### 2.2 仅硬件差异表（白名单；其余键禁止不同）

| Key | `configs/gate5b_colab.yaml`（Stage A） | `configs/gate5b_autodl.yaml`（Stage B） |
| :--- | :--- | :--- |
| `trainer.n_gpus_per_node` | `1` | `4` |
| `actor_rollout_ref.actor.fsdp_config.fsdp_size` | `1` | `4` |
| `trainer.device` / `trainer.test_only` 等运行模式 | 1-step smoke / 3-step movement | 1-step + 10-step step-time gate |
| `data.train_batch_size` / `rollout.n` | `2×2`（1-step）/ 8–16 prompts（movement）；生产预演 `G=8` | 10 步 `16×8` 门禁用 `16×8` |
| `trainer.total_training_steps` | 1 或 3（由脚本 CLI 覆盖，不写死在 YAML 共享块） | `1` 或 `10`（脚本 CLI 覆盖） |
| 输出/证据路径 | `runs/gate5b_colab/...` | `runs/gate5b_autodl/...` |

> 说明：YAML 中仅硬件拓扑字段允许双份值；步数/批大小由 runner CLI 显式覆盖并在 `meta.json` 记录。两 YAML 的剩余键集合与值做 AST/dict 级等价测试。

---

## 3. `src/` Module Architecture & Public Signatures

新增包 `src/gate5b/`（`PYTHONPATH=src` 或 `sys.path` 注入；所有模块 CPU 可 import）：

1. `src/gate5b/gvpo_taca.py`
   - `@dataclass ToolCallRecord(turn_idx, tool_name, args_hash, reward_type, http_status, db_hash_before, db_hash_after, is_dup_noop=False, error_msg="")`
   - `@dataclass TurnSpan(turn_idx, start_tok, end_tok, is_tool_turn, tool_records)`
   - `@dataclass TrajectoryRecord(prompt_id, traj_id, boundary_mode, r_task, is_infra_5xx, response_len, response_mask, tool_token_mask, turns, ever_mutated_db=False, final_answer="")`
   - `score_boundary_refusal(final_answer, ever_mutated_db, had_hallucinated_tool, boundary_mode) -> float`
   - `classify_turns(traj, include_first_404_as_exec_bad=False) -> dict[int, str]`
   - `compute_gvpo_taca_advantages(trajs, *, b_exec=0.20, b_exec_enabled=False, c_hard=0.25, b_max=0.20, a_clip=2.5, include_first_404=False) -> tuple[list, list[Tensor], dict]`：`b_exec_enabled=False` 时 exec 轮不施加 `(1+b_exec)` 放大（仍保留分类与遥测），满足 `DEC-006`；坏轮恒 `≤0`，TACA 只加到非坏工具 token，观测 token 严格 `0`，5xx 轨迹先剔除。
   - `gate5b_adv_est(token_level_rewards, eos_mask, response_mask, index=None, config=None, **kwargs) -> tuple[Tensor, Tensor]`：从 batch `extra_fields`/`meta_info` 取 turn 记录并调用上函数，返回 token-level advantage 与 return。
2. `src/gate5b/rsc_tis.py`
   - `closed_form_support_rev_kl(train_head_lp, sampler_head_lp, log_support_mass, beta=0.01, lambda_leak=0.5) -> tuple[Tensor, dict]`（fp32 `logsumexp`，`D_KL(p^S||q) + λ_leak*(-log p_θ(S))`）。
   - `compute_rsc_tis_loss(logits_or_topk, ..., mode="rsc_tis", beta=0.01, tis_cap=2.0, lambda_leak=0.5, l_norm, chunk_size=1024) -> tuple[Tensor, dict]`：Weight-then-Center（`pg=-A*u*log_p_s + A*sc_corr`，`u=clamp(exp(log_p_s_y - log_q_y), max=tis_cap)` detach）、`seq-mean-token-sum-norm` 固定分母；遥测键强制包含 `sc_support_aligned`, `sc_support_unknown`, `sc_train_head_mass`, `k3_kl`, `d_kl_rev_in`, `d_kl_fwd_in`, `tis_clip_rate`, `entropy_s`, `q_mass_mean`。
   - `score_centering_ppo_loss(config, model_output=None, data=None, dp_group=None, student_logits=None, student_topk_log_probs=None, data_format="thd", **kwargs)`：补丁③调用的 verl 兼容入口，分派 `rsc_tis`/`sfc_kl`/`dapo_tis`（`dapo_tis` 用全词表 `train_y_lp` 单比值 Clip-Higher `[0.2,0.28]` + Token-TIS）。
3. `src/gate5b/reward.py`
   - `compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> dict`：确定性双轨奖励（Track A `+1.0/-1.0`；Track B `+0.5/-1.0`），返回 `{"score": float, "r_task": float, "ever_mutated_db": bool, "tool_records": [...]}`；受控 5xx 返回带 `infra_5xx=True` 的失败结果供补丁④路由 `failure_keys`，**绝不写 `r_task=0.0/None` 到 finished partition**。
   - `verify_terminal_state(db_path, expected_state) -> bool`（SQLite 只读校验）。
4. `src/gate5b/env_adapter.py`
   - `class AWMEnvClient`：构造强制 `sqlite_dir="/dev/shm/..."`；`__enter__/__exit__` 与 `close()` 清理目录；`rollout_trajectory(...) -> TrajectoryRecord`（内部 `try...finally: self.close()`）；`assert_shm_clean(before, after) -> dict`。
   - `load_frozen_prompts(path, n)` / `assert_frozen_sha256(paths)`。
5. `src/gate5b/telemetry.py`：`JsonlWriter`、`sha256_file(path)`、`write_manifest(out_dir) -> Path`（`path + SHA256` 证据清单）。
6. `src/gate5b/register.py`：import 时调用 `verl.trainer.ppo.core_algos.register_adv_est("gvpo_turn_drgrpo")` 与奖励/loss hook；`src/gate5b/sitecustomize.py` 在 `GATE5B_ENABLE_PLUGIN=1` 时自动 import `register`，使 driver 与 Ray worker 进程均完成注册（**备选**：补丁②加受 env 保护的 import 钩子；见 §7 待裁决）。

**真实 `verl v1` 加载方式**：`scripts/` runner 以 `python -m verl.trainer.main_ppo --config-path configs --config-name gate5b_colab` 启动（hydra 读 YAML）；`PYTHONPATH` 含仓库根与 `src`；`algorithm.adv_estimator=gvpo_turn_drgrpo` 走 `core_algos.ADV_ESTIMATOR_REGISTRY`；reward 通过 `custom_reward_function.path=src/gate5b/reward.py`、`custom_reward_function.name=compute_score` 接入；loss 经补丁③接入真实 `trainer_base.py` 的 `score_centering` 分支（`use_fused_kernels=true` 路径）。

---

## 4. 4-Patch Minimal Set（`patches/verl_9cd40aa_gate5b.patch`）

补丁仅针对 `verl@9cd40aa`（unified diff，带 `index`/`--- a/`/`+++ b/` 与 pre-image SHA256 注释）：

| # | 目标文件（`9cd40aa`） | 锚点 | 最小改动 |
| :---: | :--- | :--- | :--- |
| ① | `verl/experimental/agent_loop/agent_loop.py` | `AgentLoopOutput.as_dict()` L168–169 `if self.num_turns > 2: raise ValueError(...)`；L170–190 shape 校验 | 移除 `num_turns > 2` 硬拒（或改为仅 `topk_log_probs` 缺省时）；保留长度/`response_support_complete` 断言；在观测段（`response_mask==0`）用 `dummy_rollout_topk`（`ids=arange(k)`, `log_probs=-log(k)`, `support_complete=True`）填充而非全零 |
| ② | `verl/trainer/ppo/v1/trainer_base.py` | `apply_greedy_sampling_params()`（L105 附近）与 rollout 参数装配处 | 仅 REMAX/greedy 分支允许改 `top_k`；增加硬断言 `top_k==63, top_p==1.0, topk_log_probs==64, max_logprobs==64, logprobs_mode=="processed_logprobs"` 防覆写；记录实测值到 `model_output`/日志；可挂插件 import 钩子 |
| ③ | `verl/trainer/ppo/score_centering.py` | `score_centering_ppo_loss(...)` L550–610（及 `sc_correction` 检查 L596–601） | 在 `model_output["sc_correction"]` 存在时调用 `src.gate5b.rsc_tis.score_centering_ppo_loss` 注入闭式支撑外护栏 KL 与遥测；其余路径向后兼容 |
| ④ | `verl/experimental/agent_loop/agent_loop_tq.py` | L231 附近 `output.extra_fields["reward_extra_info"] = result["reward_extra_info"]` | 确保 `r_task` 透传到 `StreamingDataloader._dapo_filtered_keys(metric="r_task")`；受控 5xx 标记为 failed 并写入 `failure_keys`（不经 finished partition 注入 `0.0`/`None`） |

**适用性验证**：`scripts/validate_verl_patch.py` 对每个 hunk 校验目标文件存在、pre-image SHA256、上下文行号；`git apply --check --whitespace=error`；在 `verl@9cd40aa` 干净 worktree 打补丁后 `python -c "import verl..."` 冒烟；失败即报告具体文件/偏移，不自动 3-way/fuzzy。

---

## 5. `scripts/` Execution Runners

- `scripts/verl_gate5b_1step.py`（真 `verl v1 + Ray + TQ` 单卡 1-step）：参数化 YAML/输出目录；拉起 `main_ppo`（2 prompts × 2 rollouts，1 step），运行前打补丁校验；注入 1 条受控 5xx 轨迹验证 `failure_keys` 不污染 finished partition；采集 4 项 P0 断言（topk 参数未覆写、64 槽零重复+rank64 `-inf`、`sc_support_aligned==1.0`/`sc_support_unknown==0.0`、merged HF `lora_alpha==32` 且权重变动检查）；记录 `meta.json`/`metrics.jsonl`/`/dev/shm` 零残留 + SHA256 manifest，退出码 0/非 0。
- `scripts/verl_movement_gate_3step.py`（合同 3 步 `DEC-007`）：以 `lr=1.0e-5` 真 `verl v1` 跑 3 步（固定 8–16 prompts，默认 `configs/c1_prompts.jsonl`），落盘 W0/step3 adapter；调用现有 `scripts/merge_movement_probe.py`（原样复用，不改其接口）分别对 W0 与 step3 权重以及 `--delta-scale 10`/`100` 阳性对照运行 `bf16(W0)` / `fp32(W0+Δ)` / `bf16(W0+Δ)` 比较，汇总 `changed_frac`、`max/p99/mean |ΔW|`、固定 prompt logp/KL；判定以权重 `changed_frac` + 阳性对照为主（`k3_kl_raw` 不单独作证），失败按 `DEC-003` 先修精度/部署路径。
- `scripts/gate5b_autodl_run.py`：Stage B 一键脚本（4×4090，`fsdp_size=4`）：先 1-step 多卡验收（NCCL/权重同步、KV blocks、峰值显存 `<18.5 GiB`），再衔接 10 步 `16×8` 步时门禁（壁钟、GPU-h/步 `≤0.30`、稳态 `staleness_age`、冷启动 `kl_0`），总预算 `≤1.0 GPU-h`，全程写证据 manifest；不触发 80 步。
- `scripts/validate_verl_patch.py`：补丁 pre-image 校验 + `git apply --check`，供三个 runner 与 CI 前置调用。

---

## 6. 0 GPU-h Local Test Matrix（`tests/ds_audit/gate5b_smoke.py`）

运行命令：`python -m pytest tests/ds_audit/gate5b_smoke.py tests/ds_audit/test_bf16_merge_ulp.py -q`（无 GPU、不 import `vllm`；`torch` CPU 可用）。断言清单：

1. **Config 红线**：加载两 YAML；逐项断言 §2.1 全部锁定键值（`lr/top_k/top_p/logprobs/lora/loss/IS/adv_estimator/filter_groups.metric/beta`）；断言两 YAML diff 仅落在 §2.2 白名单键；断言 `b_exec_enabled==false`。
2. **Frozen SHA256**：`data/frozen/{awm_unseen_250.csv,awm_train_candidates.csv}` 与 `EXPECTED_SHA256.txt` 逐字节一致；`assert_frozen_sha256` 遇篡改抛错。
3. **`gvpo_turn_drgrpo` 数值**：3 组轨迹复现：三分类 `hard/exec/good`；`b_exec_enabled=False` 时 exec 轮不放大、`True` 时 `(1+b_exec)`；坏轮 `≤0` 且 TACA 不抬正；good 工具 token 加 `b_x_z≤b_max`；观测 token 恒 0；`|adv|≤A_clip`；5xx 轨迹被剔除且不参与均值/方差；全同分 group 被丢弃；`score_boundary_refusal` 4 种边界用例。
4. **RSC+TIS 数值**：支持集 63+1（rank64 `-inf`）；恒定 advantage 下 Weight-then-Center 期望梯度漂移 `<1e-5`；fp32 `logsumexp` 在 `m=0.999` 误差 `<1e-6`；TIS `cap=2.0` 与 `tis_clip_rate` 正确；闭式项含 `0.5*(-log p_θ(S))`（`λ_leak=0.5`）；遥测键齐全；`mode` 分派 `rsc_tis/sfc_kl/dapo_tis` 后向可微、梯度有限非零。
5. **`r_task` / 5xx 路由单测**：`compute_score` Track A/B 返回值含 `score` 与 `r_task`；5xx 结果带 `infra_5xx` 且路由函数将其送入 `failure_keys`，断言 finished partition 不含该轨迹、更不含 `r_task=0.0/None`；正常轨迹 `r_task` 完整透传模拟。
6. **P0 工程契约单测**：`AgentLoopOutput` 多轮 `num_turns>2` 不抛错；观测段 `dummy_rollout_topk` 行 `ids` 无重复、`sum(exp(lp))==1`、`support_complete=True`；64 槽断言（重复检测、rank64 `-inf`、`sc_support_*`）；merged adapter `lora_alpha==32` 校验函数对坏值抛错。
7. **卫生与补丁**：`/dev/shm` 残留检测函数在模拟目录下报错、清理后通过；`verl_9cd40aa_gate5b.patch` 存在且声明 4 目标文件/hunk；`validate_verl_patch.py` 在缺失 checkout 时给出明确非零退出（不静默通过）。

---

## 7. Approved Rulings, Risks, Assumptions & Rollback

**anti 已批准并锁定的 5 项裁决（Stage 2 执行口径）**：
1. **Ruling 1（补丁锚定）**：只读拉取精确 commit `9cd40aac10c2412ddb31fcc1728a14d0501e83a4` 到仓库外临时目录（`$env:TEMP\verl-9cd40aa-readonly`），核对 4 个目标文件 pre-image SHA256 与 `environment.lock` 一致，并通过 `git apply --check --whitespace=error` 与 `scripts/validate_verl_patch.py`；严禁在仓库内添加 `verl/` 子模块或 vendored 目录。
2. **Ruling 2（插件注册）**：采用受 `GATE5B_ENABLE_PLUGIN=1` 保护的 import hook，分别位于补丁② `v1/trainer_base.py`（driver/adv estimator）与补丁③ `score_centering.py`（actor workers），由 `scripts/` 在 `ray_kwargs.ray_init.runtime_env.env_vars` 显式注入 `PYTHONPATH` 与 `GATE5B_ENABLE_PLUGIN=1`；**不使用 `sitecustomize.py`**。
3. **Ruling 3（5xx 路由）**：已核实 `verl/trainer/ppo/v1/agent_loop_tq.py`（非 `experimental/agent_loop/` 路径）在 `_agent_loop_postprocess` 抛错即可触发 SESSION_FAILURE → PROMPT_FAILURE → `StreamingDataloader.failure_keys`，故 4 文件补丁内闭环，无需第 5 个 `streaming_dataloader.py` hunk。
4. **Ruling 4（`dapo_tis` 语义）**：`dapo_tis` 固定用全词表 `train_y_lp` 的单比值 Clip-Higher `[0.2, 0.28]` + `Token-TIS(cap=2.0)`（对齐 `rsc_tis_loss_r2.py`）；`rsc_tis` 保持 top-k 支撑 $S$（63+1，rank64 `-inf`）+ Weight-then-Center + Token-TIS(2.0) + 不裁剪闭式护栏逆向 KL `D_KL(p^S||q) + 0.5*(-log p_θ(S))`（fp32 logsumexp, `beta=0.01`, `lambda_leak=0.5`）。
5. **Ruling 5（movement gate 阈值）**：严格 3 步 @ `lr=1.0e-5`；10×/100× 阳性对照必须通过（`changed_frac` 单调递增且固定 prompt logp 偏移高于零 delta 噪声底）；真实部署权重须 `changed_frac ≥ 0.05` 且 logp 偏移 `> max(3*noise_floor, 1e-4)`；若 `fp32(W0+Δ)` 达标而 `bf16(W0+Δ) < 0.05`，显式输出 `BF16_MERGE_SUPPRESSED_FOLLOW_DEC003`；`k3_kl_raw` 永不单独作为证据，不抬 `lr`。

**分支纪律**：不执行 `git checkout -b`、创建分支或 `git worktree add`；全部改动留在当前工作区未跟踪/未提交文件。
**残余风险**：
- 真实 `verl@9cd40aa` 中 `tool_agent_loop.py` 多轮 `extra_fields` 仅保留首轮 `response_topk_*`（后续轮未拼接）；本阶段 4 文件补丁在 `agent_loop.py` 放行多轮并完成观测段 dummy 填充，但真实多轮 topk 头累积可能需 Stage 3 前最小追加 hunk（须 anti 批准，不在当前 4 文件范围内）。
- `data/frozen/*.csv` 非 verl 原生数据集格式；runner 在输出目录生成带源 SHA256 的 `gate5b_prompts.jsonl` 并以 `data.train_files` override 注入，冻结 CSV 只读不改。
- Config schema 以 `9cd40aa` 生成 YAML 为准（实际为 `model.lora_rank/lora_alpha` + `model.lora.{rank,alpha,merge}`、`engine_kwargs.vllm.max_logprobs`、`algorithm.rollout_correction` 与 actor 侧双写一致）。
- `bf16` merge 冻结仍按 `DEC-003` 先修精度/部署路径；vLLM `#42259/#72138` 以运行时 assertions 为硬门。

**回滚**：
- 在 `verl` checkout 撤销补丁：`git apply -R patches/verl_9cd40aa_gate5b.patch`；
- 本仓回滚：`git checkout -- <modified tracked paths>` 并删除新增未跟踪 `src/gate5b/`、`configs/gate5b_*.yaml`、`patches/verl_9cd40aa_gate5b.patch`、`scripts/{verl_gate5b_1step,verl_movement_gate_3step,gate5b_autodl_run,validate_verl_patch}.py`、`tests/ds_audit/gate5b_smoke.py`、`docs/impl_notes/{PLAN,CHANGESET}-gate5b*.md` 前先 `git stash -u` 留档；
- 永不删除 `docs/audit/`、`docs/impl_notes/runs/*/evidence/` 与 `data/frozen/`；不修改 `environment.lock` 锁定项。
