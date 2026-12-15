> **[ARCHIVED 2026-12-15]** 历史变更集全量记录，已由现行 [docs/impl_notes/CHANGESET-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/impl_notes/CHANGESET-gate5b.md) 取代；仅作历史追溯。

# CHANGESET-gate5b

> 由 DS 填写；Stage 2 Deliverables 2–7 + PLAN §7 裁决落盘。≤2 页、关键 hunk ≤200 行。

## 0. 一句话

交付真 `verl@9cd40aa v1 + Ray + TQ` Gate 5b 代码骨架：双 YAML 硬件差异锁定、`src/gate5b/` 插件与损失/奖励/P0 契约、4 文件最小补丁（已对精确 commit 通过 `git apply --check`）、3 个 runner + 补丁校验器、0 GPU-h 本地单测，以及 PLAN §7 的 5 项 anti 裁决/回滚。

## 1. 任务契约

- TASK: `docs/tasks/TASK-gate5b.md`（Deliverables 2–7；Stage 1 PLAN 已 approve + 5 rulings）
- 验收标准：
  - [x] 双 YAML 仅硬件/批量/输出路径差异，其余 contract 键逐值相同（单测断言）
  - [x] `src/gate5b/` 提供 `@register_adv_est("gvpo_turn_drgrpo")`、RSC+TIS 闭式护栏 KL、双轨奖励与 P0 契约 helper
  - [x] `patches/verl_9cd40aa_gate5b.patch` 4 文件最小补丁（`PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`）
  - [x] `scripts/` 3 个 runner + `validate_verl_patch.py`；复用既有 movement probes 未改其接口
  - [x] `tests/ds_audit/gate5b_smoke.py` 0 GPU-h 单测全绿；既有 `test_bf16_merge_ulp.py` 保持 7 passed
  - [x] `PLAN-gate5b-verl.md` §7 记录 5 项裁决、残余风险、无分支切换回滚
  - [ ] 真实 GPU Stage A/B 运行（`verl_gate5b_1step` / `verl_movement_gate_3step` / `Gate 5b-AutoDL`）留待 anti 执行

## 2. 改动清单（完整）

| Path | Status | +/- | Purpose | Risk | SHA256 (prefix 16) |
|---|---|---|---:|---|---|
| `docs/impl_notes/PLAN-gate5b-verl.md` | modified | +17/-33 | §7 落盘 5 rulings/残余风险/回滚，去分支切换 | low | `6f2c4d7b200ec362` |
| `configs/gate5b_colab.yaml` | added | +208 | Stage A overlay（1 GPU, fsdp=1, 2×2 runner override） | low | `9c92d54584929f89` |
| `configs/gate5b_autodl.yaml` | added | +208 | Stage B overlay（4 GPU, fsdp=4, 16×8 bench） | low | `f7301bfbc59f8fb7` |
| `src/gate5b/__init__.py` | added | +27 | 包入口与常量导出 | low | `5170580e014b28f9` |
| `src/gate5b/p0_contracts.py` | added | +481 | P0：多轮 dummy topk / sampling guard / flat base64 64-slot / lora_alpha / 5xx 分区 / shm | med | `401f86255cb63ec8` |
| `src/gate5b/gvpo_taca.py` | added | +448 | GVPO-TACA（γ=1、无 std、B_exec 默认 False、TACA 非负投影、5xx 剔除） | med | `679c8adb9b12acc8` |
| `src/gate5b/rsc_tis.py` | added | +383 | Weight-then-Center + TIS + 闭式支撑外 KL（fp32 logsumexp）；dapo_tis 全词表 clip+TIS | med | `4a965a1012d15a74` |
| `src/gate5b/reward.py` | added | +169 | 确定性双轨奖励 + 受控 5xx（无 `r_task`）+ SQLite 终态校验 | low | `48e6e4ee781d6af0` |
| `src/gate5b/env_adapter.py` | added | +167 | AWM `/dev/shm` 会话 `try...finally: close()` + frozen SHA 校验/JSONL prep | low | `be848967a6e4fe3c` |
| `src/gate5b/register.py` | added | +158 | env-guarded 插件注册 + v1 advantage hook（读 `extra_fields`/`reward_extra_info`） | med | `033e4587a83bc9ef` |
| `src/gate5b/runner.py` | added | +228 | config 合成/runtime_env/prompt JSONL/patch 校验 | low | `65c1d686d5049ab1` |
| `src/gate5b/telemetry.py` | added | +80 | JSONL writer + SHA256 manifest | low | `2f89ec3350dfaf96` |
| `patches/verl_9cd40aa_gate5b.patch` | added | +331 | 4 文件最小补丁（agent_loop / score_centering / trainer_base / agent_loop_tq） | high | `e819feb2aebdbb2b` |
| `scripts/validate_verl_patch.py` | added | +180 | pre-image SHA256 + `git apply --check --whitespace=error`；缺 verl-dir fail-closed | low | `f95bc6d437def7fb` |
| `scripts/verl_gate5b_1step.py` | added | +210 | Stage A 单卡 1-step（2×2、受控 5xx、P0 证据评估器） | med | `eb078a55e27a88f5` |
| `scripts/verl_movement_gate_3step.py` | added | +327 | 严格 3 步 @1e-5 + 10×/100× 对照 + DEC-003 verdict；复用 probes | med | `0b86ebe988598a92` |
| `scripts/gate5b_autodl_run.py` | added | +208 | Stage B 4×4090 1-step + 10 步步时门禁（≤10 步，禁 80 步） | med | `9e7a8467284a7eca` |
| `tests/ds_audit/gate5b_smoke.py` | added | +957 | 28 项 0 GPU-h 单测（含 config/SHA/GVPO/RSC/P0/5xx/shm/gates/patch） | low | `5d932237913b29c8` |

> 未改动/越界检查：anti lane（`docs/tasks`、`docs/audit`、`docs/reviews`、`docs/experiments`、四张总表、`AGENTS.md`/`HANDOFF.md`/`OWNERS.md`/`environment.lock`）= **未触碰**；`data/frozen/` = **未触碰（仅只读校验）**；既有 probes/`test_bf16_merge_ulp.py`/`configs/c1_prompts.jsonl` = **未触碰**；仓库内无 `verl/`、无 `sitecustomize.py`、无 `orchestrator_l4.py`/`orchestrator_v2.py` 依赖；`git status --short` 仅见允许路径（含 `src/`、`patches/` 新目录整体）。

## 3. 关键 diff（节选，总计 <200 行）

```diff
# ① agent_loop.py:168 多轮放行 + 观测段 dummy_rollout_topk 填充（经 pad_rollout_topk_with_support）
-            if self.num_turns > 2:
-                raise ValueError("rollout.topk_log_probs supports the single-turn agent loop only.")
+            # GATE5B: multi-turn topk heads are supported; observation spans (response_mask == 0)
+            # are padded with valid uniform dummy_rollout_topk rows and marked support_complete=True.
+            full_ids, full_log_probs, complete = pad_rollout_topk_with_support(
+                response_topk_ids, response_topk_log_probs, prompt_length=output["prompts"].size(0),
+                response_mask=output["response_mask"], response_support_complete=response_complete,
+            )
+            output["rollout_topk_ids"] = full_ids
+            output["rollout_topk_log_probs"] = full_log_probs
             output["rollout_support_complete"] = complete

# ③ score_centering.py: worker 侧 env-guarded 注册 + sc_d_kl_rev_in telemetry + 挂载闭式 KL
+if os.environ.get("GATE5B_ENABLE_PLUGIN") == "1":
+    import gate5b.register  # noqa: F401
...
+    loss, metrics = ppo_loss(config, model_output, data, dp_group)
+    if os.environ.get("GATE5B_ENABLE_PLUGIN") == "1" and "sc_d_kl_rev_in" in model_output:
+        from gate5b.rsc_tis import mount_support_guarded_kl
+        loss, metrics = mount_support_guarded_kl(
+            config, model_output, data, loss, metrics,
+            beta=float(os.environ.get("GATE5B_BETA", "0.01")),
+            lambda_leak=float(os.environ.get("GATE5B_LAMBDA_LEAK", "0.5")),
+        )
+    return loss, metrics

# ④ v1/agent_loop_tq.py:231 r_task 透传 + 5xx/缺 r_task 抛错 -> SESSION_FAILURE -> PROMPT_FAILURE -> failure_keys
+        reward_extra_info = final_output.extra_fields.get("reward_extra_info", None)
+        if os.environ.get("GATE5B_ENABLE_PLUGIN") == "1":
+            if (
+                not isinstance(reward_extra_info, dict)
+                or reward_extra_info.get("infra_5xx", False)
+                or reward_extra_info.get("r_task", None) is None
+            ):
+                raise RuntimeError(
+                    f"gate5b: trajectory uid={uid} session={session_id} failed (infra_5xx/missing r_task); "
+                    "routing to failure_keys"
+                )
+        if final_output.reward_score is not None or reward_extra_info is not None:
+            for output in outputs[:-1]:
+                if final_output.reward_score is not None:
+                    output.reward_score = final_output.reward_score
+                if reward_extra_info is not None:
+                    output.extra_fields["reward_extra_info"] = reward_extra_info

# ② v1/trainer_base.py: driver env-guarded 注册 + sampling 防覆写断言 + v1 advantage hook
+if os.environ.get("GATE5B_ENABLE_PLUGIN") == "1":
+    import gate5b.register  # noqa: F401
+def _gate5b_assert_locked_sampling(config: Any) -> None:
+    expected = {"top_k": 63, "top_p": 1.0, "topk_log_probs": 64,
+                "max_logprobs": 64, "logprobs_mode": "processed_logprobs"}
+    ...  # fail-closed ValueError on any mismatch
+        if os.environ.get("GATE5B_ENABLE_PLUGIN") == "1":
+            from gate5b.register import v1_advantage_hook
+            hook_out = v1_advantage_hook(data=data, batch_keys=batch.keys,
+                                         response_mask=hook_mask, config=self.config)
+            if hook_out is not None:
+                data.batch["advantages"], data.batch["returns"] = hook_out
```

## 4. 测试与证据

- 命令 1：`python -m pytest tests/ds_audit/gate5b_smoke.py tests/ds_audit/test_bf16_merge_ulp.py -q`
- 结果（verbatim）：`35 passed in 7.01s`
- 命令 2（目录收集等价；pytest 默认不收集 `gate5b_smoke.py` 这类非 `test_*.py` 文件名，未额外新增 pytest 配置以守文件边界）：`python -m pytest tests/ds_audit/ -q -o "python_files=test_*.py gate5b_smoke.py"` → `35 passed in 7.14s`
- 命令 3：`python -m pytest tests/ds_audit/ -q` → `....... [100%]` / `7 passed in 6.16s`（现有回归绿；gate5b 需按命令 1/2 显式收集）
- 命令 4：`python -m py_compile <src/gate5b/*.py + 4 新 scripts + tests/ds_audit/gate5b_smoke.py>` → exit 0
- 命令 5（精确 9cd40aa 临时只读 checkout；位于仓库外 `%TEMP%\verl-9cd40aa-readonly`，未入库）：
  - `python scripts/validate_verl_patch.py --verl-dir "$env:TEMP\verl-9cd40aa-readonly"` → `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`（exit 0；4 文件 pre-image SHA256 与 `environment.lock` 一致；`git apply --check --whitespace=error` 通过）
  - 实际 apply 后对 4 个 patched 文件 `py_compile` exit 0；随后 `git checkout -- .` 还原，`git -C <temp> status --short` 空，`rev-parse HEAD=9cd40aac10c2412ddb31fcc1728a14d0501e83a4`
- 命令 6（三脚本 dry-run 基于真实 9cd40aa ppo_trainer.yaml hydra compose + prompt JSONL 生成）：`verl_gate5b_1step.py --dry-run` / `verl_movement_gate_3step.py --dry-run` / `gate5b_autodl_run.py --dry-run` 均 exit 0；合成配置含 `top_k=63, topk_log_probs=64, engine_kwargs.vllm.max_logprobs=64, gate5b.beta=0.01` 与 `runtime_env.env_vars={PYTHONPATH,GATE5B_ENABLE_PLUGIN=1,...}`。
- 覆盖边界：YAML 红线/结构化等价、frozen SHA256 篡改失败、GVPO-TACA 三分类/`B_exec` 开关/硬轮≤0/观测=0/5xx 剔除/去重、RSC+TIS 恒 advantage 漂移 `<1e-5`、fp32 logsumexp 误差 `<1e-6`、闭式 KL 公式、TIS=2.0 clip frac、三 mode 反传、flat base64 64 槽零重复+rank64 `-inf`+JSON 键拒绝、lora_alpha==32 fail-closed、多轮观测段 dummy、5xx 绝不入 finished、`/dev/shm` 零泄漏、movement BF16 suppressed verdict、AutoDL 10 步/0.30 GPU-h/步/18.5 GiB 门禁、patch fail-closed。
- 产物：`patches/verl_9cd40aa_gate5b.patch` SHA256 `e819feb2aebdbb2be32d173ca14cb5524f215e652202b5562ed181c229ab99c3`；其余文件 SHA256 见 §2 表。

## 5. 未改动 / 越界检查

- 未改动目录：`docs/tasks/`、`docs/audit/`、`docs/reviews/`、`docs/experiments/`、`docs/plan/`、`docs/reference/`、`docs/archive/`、`data/frozen/`、`archive/`、既有 `scripts/*`（除新增 4 文件）、`configs/c1_prompts.jsonl`、`tests/ds_audit/test_bf16_merge_ulp.py`。
- 是否触碰 anti lane：no；是否触碰 frozen data：no；是否改动 `environment.lock` 锁定项：no；是否切分支/worktree：no；仓库内是否新增 `verl/`/`sitecustomize.py`：no。

## 6. 风险与回滚

- 已知风险：① 真实 4 文件补丁未在 GPU 拉起（1-step/3-step/AutoDL 待 anti 执行）；② `tool_agent_loop.py` 多轮 `extra_fields` 仅保留首轮 `response_topk_*`（既有上游行为），4 文件补丁不覆盖后续轮 topk 头累积，真实多轮 AWM 若走 tool_agent 且需完整各轮 heads，应经 anti 批准追加最小 hunk；③ `data/frozen/*.csv` 由 runner 在输出目录转换为 `gate5b_prompts.jsonl` 并记录源 SHA256；④ `v1_advantage_hook` 在真实 TQ 中的 `extra_fields["reward_extra_info"]["gate5b_traj"]` 对齐路径需在 1-step GPU 实测确认；⑤ `pytest tests/ds_audit/` 默认不收集 `gate5b_smoke.py`，需显式文件或 `-o python_files`（本阶段严格未越界新增 pytest 配置）。
- 未覆盖：真实 verl 启动后的 topk/support/lora_alpha/5xx/shm 运行时证据（Stage 3 GPU 执行）；movement probe 模型级前向。
- 回滚步骤：`verl` 侧 `git apply -R patches/verl_9cd40aa_gate5b.patch`；本仓 `git checkout -- docs/impl_notes/PLAN-gate5b-verl.md` 并删除 §2 新增文件（先 `git stash -u` 留档）；永不删 `docs/audit/`、`docs/impl_notes/runs/*/evidence/`、`data/frozen/`。

## 7. 待决问题

- 是否批准后续追加 `tool_agent_loop.py` 最小 hunk 累积多轮 `response_topk_ids/log_probs` 并按 `response_mask` 对齐观测行（当前严格遵守 4 文件补丁 + Ruling 3 不新增第 5 hunk）。
- 是否允许在 Stage 3 前按需增加最小 `pytest.ini` 使 `python -m pytest tests/ds_audit/` 默认收集 `gate5b_smoke.py`（当前未越界创建）。

## 8. 复现步骤

1. `python -m pytest tests/ds_audit/gate5b_smoke.py tests/ds_audit/test_bf16_merge_ulp.py -v`
2. `python -m py_compile src/gate5b/*.py scripts/verl_gate5b_1step.py scripts/verl_movement_gate_3step.py scripts/gate5b_autodl_run.py scripts/validate_verl_patch.py tests/ds_audit/gate5b_smoke.py`
3. `python scripts/validate_verl_patch.py --verl-dir "$env:TEMP\verl-9cd40aa-readonly"`（或 `--check-structure`；无 `--verl-dir` 时 exit 2 fail-closed）
4. `python scripts/verl_gate5b_1step.py --verl-dir "$env:TEMP\verl-9cd40aa-readonly" --out-dir "$env:TEMP\gate5b_dryrun\1step" --dry-run`

## 9. Audit Hardening Addendum (2026-12-15, DEC-008)

针对 anti 法证审计（`DEC-008`）的 4 项最小修复（仅触碰允许文件；未碰 anti docs / Base Eval / patches / configs / frozen / probes）：

1. **DEC-006 修复**：`gvpo_taca.py` 中 `exec` 轮仅在 `b_exec_enabled=True` 时进入 `bad_tok_m` 并受 `<=0` clamp；`False` 时与 good 轮完全一致（winning exec 轮保持严格正优势与 TACA 投影零扭曲），`exec_turn_toks` 遥测仍计数；hard 轮不变。
2. **错误分类契约**：`ERROR_CLASSIFIER_VERSION = "gate5b_errcls_v1"`（p0/reward/__init__ 导出，写入 `compute_score` 输出、`TrajectoryRecord` 默认字段/序列化与 T0 JSONL）；`reward.classify_tool_error` 将结构化 `http_status=500` 归为 `http_500_app`（`infra_5xx=False`，保留 finished 轨迹并输出 `http_500_app_count`），仅显式 infra 异常/`infra_5xx|http_5xx_infra|transport_timeout|server_crash`/`502|503|504`（及 legacy `http_5xx` 且 status 为 None 或 502/503/504）判 `infra_5xx`；不对 `tool_result`/`error_msg` 做 400/404/422 子串匹配。
3. **遥测/标定/熔断/池校验**：
   - `gvpo_taca` metrics 增加 `total_groups_normal/kept_groups_normal`、`total_groups_boundary/kept_groups_boundary` 及 `{tool_missing,state_deficient,param_missing}` 的 total/kept 计数，保留原 `total_groups/kept_groups` 并断言守恒。
   - `rsc_tis.compute_rsc_tis_loss` stats 增加 `k3_kl_p95`、`k3_kl_max`、`ratio_max`（valid token mask）。
   - `p0_contracts` 新增（并在 `telemetry` re-export）：`summarize_kl0_calibration`（`kl_0` 严格 median + `kl_0_population`）、`evaluate_training_circuit_breaker`（Tier1 `step>=1`: NaN/Inf、`k3_kl_raw>1.0`、`sc_train_head_mass<0.80`；Tier2 `step>=10`: `k3_kl_adj>0.25`、`d_kl_ps_q>0.20`、`tis_clip_rate>0.35`）、`validate_prod_pool_composition`（3 个 Track B 子类覆盖、unseen 零重叠、`all_pass+all_fail+mixed+dropped_5xx==total_candidates`）、`validate_staleness_distribution`、`write_t0_trajectory_jsonl`（紧凑字段 + SHA256）。
4. **回归测试**：`tests/ds_audit/gate5b_smoke.py` 新增 `test_dec006_disabled_exec_turn_positive_and_enabled_behavior`、`test_error_classifier_separates_http_500_app_from_infra_5xx`、`test_per_mode_kept_groups_exact_and_non_mixing`、`test_tail_k3_ratio_telemetry_kl0_median_and_two_tier_breaker`、`test_prod_pool_staleness_and_t0_jsonl`。

**更新后文件 SHA256（覆盖 §2 旧值）**：

| Path | SHA256 |
|---|---|
| `src/gate5b/gvpo_taca.py` | `fa63c9e40bbf0c0972aeb8fe2a54d84ab3a4e5f98b1818f1c8529a784b169518` |
| `src/gate5b/reward.py` | `f8d2f3467f7ca9d9a7f80b27f2809970efb4a7bb7199a53ed62b61c969389f16` |
| `src/gate5b/rsc_tis.py` | `bff4ba23eda965b7823f4bf878658bd03fc3b97961bdc51d6d81a20edde2aa0b` |
| `src/gate5b/p0_contracts.py` | `566d280c6e439ebc5ffc8965796c2c6d8c851d870c1f028ee7a5d79f76a49a56` |
| `src/gate5b/telemetry.py` | `5492a89dc4f935aa56793f32be3f651d67e24e36b325117ec4d73a30107a00d7` |
| `src/gate5b/__init__.py` | `7ad9639357eff9bf34f1f6cea4aa4844492ca3bb58b7ee1ae9e3140d7ee634f0` |
| `tests/ds_audit/gate5b_smoke.py` | `7797eea624b6a786651e19e30f9cca57b59c3d5ec6ccda3611f24444c8a168b2` |

**验证证据（verbatim）**：

- `python -m pytest tests/ds_audit/gate5b_smoke.py tests/ds_audit/test_bf16_merge_ulp.py -v` → `40 passed in 7.82s`（33 gate5b + 7 existing）
- `python -m py_compile src/gate5b/gvpo_taca.py src/gate5b/reward.py src/gate5b/rsc_tis.py src/gate5b/p0_contracts.py src/gate5b/telemetry.py src/gate5b/__init__.py tests/ds_audit/gate5b_smoke.py` → exit 0
- `git status --short`：本 lane 仅改允许文件；可见 anti 并发修改的 `docs/*`、`docs/tasks/*`、`docs/experiments/BASELINE/*`、`HANDOFF.md` 未由本 worker 触碰；未切分支/未提交。

## 10. DEC-009 & Severe Audit Fixes Addendum (2026-12-15)

针对 `问题2.md` 审计与 `DEC-009`（Plan A: Stage A `orca drive` 双向单通道）的 4 项严重修复 + 上传 wrapper：

1. **movement gate 噪声底修复**（`scripts/verl_movement_gate_3step.py`）：`bf16_noise_floor` 与 `fp32_noise_floor` 分离，仅取同 dtype 零 delta 重复性；`bf16_logp_threshold` / `fp32_logp_threshold` 分别判定；`mean_abs_logp_fp32_vs_bf16` 只记 `cross_dtype_fp32_vs_bf16_diag` 诊断字段，不再进入阈值；保留向后兼容 `thresholds["noise_floor"]`/`["logp_shift_threshold"]`。
2. **1-step FP32 容差与反别名守卫**（`scripts/verl_gate5b_1step.py`）：`sc_support_aligned`/`sc_support_unknown` 容差 `1e-6`；`unaligned_token_count` 存在时强制为 0；`q_mass_mean` 与 `sc_support_aligned` 同时偏离 1 且相等（`<=1e-9`）时以 `sc_support_aligned appears aliased to q_mass_mean` 失败。
3. **生产池组合加固**（`src/gate5b/p0_contracts.py`）：`validate_prod_pool_composition` 新增 `expected_k=4` 与 `pool_meta`；mixed prompt 携带 `pass_count/k_rollouts`（或 `k4_*`/`screen_*`）时强制 `0 < pass < total` 与 `total == expected_k`；`pool_meta` 校验 `source_csv_sha256` 非空 hex、`zero_unseen_overlap_verified is True`、`k_rollouts == expected_k`；保持旧调用兼容。
4. **双分母错误率锁定**：新增 `summarize_error_rates_dual_denominator(trajs, *, n_steps_covered=None)`（`p0_contracts` + `telemetry` + `__init__` 导出），明确分离 `per_call` (`denominator_kind="tool_calls"`) 与 `per_traj` (`denominator_kind="valid_trajs"`，每轨迹至多一次)，输出 `error_classifier_version`、`n_steps_covered`、`denominators` 与扁平兼容别名。
5. **DEC-009 Drive 上传 wrapper**（`scripts/drive_upload_bundle.py`）：`MAX_FILE_BYTES = 570*1024` fail-closed（超限报错引用 `DEC-009 GitHub addendum`）；`--bundle gate5b` 固定 Stage A 20 文件清单；目标不可变目录 `local_to_colab/<YYYY-MM-DD_HHMM>_<short_git_sha>_<tag>`，按相对子目录 `orca drive mkdir` 镜像（禁止同名文件冲突，支持 Colab `sha256sum -c MANIFEST.sha256`）；`upload_manifest.json` 记录 `git_head`/`git_dirty`/`git_status_porcelain`/`bundle_id`/`max_file_bytes`/每文件 `relpath,bytes,sha256,drive_file_id`；拒绝复用已存在目录；`--dry-run` 零 `orca drive` 调用，写本地 `MANIFEST.sha256` + `upload_manifest.json` + `colab_apply_snippet.sh`；`--out-dir` 默认系统 temp 且拒绝写入 repo 内；支持 `--files`/`--tag`/`--account`/`--orca-bin`。
6. **回归测试**：新增 `test_movement_gate_cross_dtype_diag_never_inflates_noise_floor`、`test_1step_fp32_tolerance_and_antialiasing_guard`、`test_prod_pool_hardening_pseudo_mixed_k_drift_and_provenance`、`test_error_rates_dual_denominator_separation`、`test_drive_upload_bundle_dry_run_and_oversize_fail_closed`。

**更新后文件 SHA256（覆盖 §9 旧值）**：

| Path | SHA256 |
|---|---|
| `scripts/verl_movement_gate_3step.py` | `74b29e75415d4333ecbfee0c1f88e88b0ecbd8b2b696776f424a601c0427c326` |
| `scripts/verl_gate5b_1step.py` | `7954140cf9f9a5ea93862371a37590b40b23659e678aa867f9c616f0de3c2f9c` |
| `scripts/drive_upload_bundle.py` | `97cfebdc6d7a9f6112db3e28ab3a5a7c5d2fc6744e4d0a69aef900d8d2103d40` |
| `src/gate5b/p0_contracts.py` | `3da38f5bb4836e6d7aab7b7055bb4816e84dfc6de5ddc5e30b98f7b9fb0916b2` |
| `src/gate5b/telemetry.py` | `cd1649208d747c238be633709c4ab5199a83b7a28f6789186e54f1f3273d4042` |
| `src/gate5b/__init__.py` | `a51b31793706173ba0b3a32aa92a44eadb8179b673b31cae58f1b99ac15c8b06` |
| `tests/ds_audit/gate5b_smoke.py` | `618cdca8b7bb1d9d9258ec57c543fdfa211fda4ddb61d4c4e4cf6c9854711ef1` |

**验证证据（verbatim）**：

- `python -m pytest tests/ds_audit/gate5b_smoke.py tests/ds_audit/test_bf16_merge_ulp.py -v` → `45 passed in 10.15s`（38 gate5b + 7 existing）
- `python -m py_compile scripts/verl_movement_gate_3step.py scripts/verl_gate5b_1step.py scripts/drive_upload_bundle.py src/gate5b/p0_contracts.py src/gate5b/telemetry.py tests/ds_audit/gate5b_smoke.py` → exit 0
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_upload_dryrun"` → exit 0；20 files；`max_file_bytes=583680`；`max_observed_file_bytes=73818`；零 repo 内文件创建；未执行任何 live `orca drive` 写操作。

## 11. Step 1.5 AWM Wiring & Anti-False-Green Addendum (2026-12-15)

Step 1.5 闭包（真 AWM OpenEnv loop + 反假绿 + 安全默认值 + pytest 默认发现 + Colab bootstrap）：

1. **真实 `AWMEnvClient`**（`src/gate5b/env_adapter.py`）：移除 `NotImplementedError`；支持 live AWM HTTP `/reset`、`/call_tool`、`/verify_and_close`（兼容 `/verify`，best-effort `/close`）及可注入 `transport(endpoint, payload)` 0-GPU mock；SQLite 会话严格位于 `shm_root` 下；每次工具调用本地计算 SQLite 全表 SHA256 `db_hash_before/after`；接入 `classify_tool_error`（`gate5b_errcls_v1`）区分 `http_500_app` vs `infra_5xx`；重复 `(tool_name,args_hash)` 且 DB 未变判 `is_dup_noop`；`verify_terminal()` fail-closed（响应缺 `r_task` 即报错，禁止默认 `-1.0`）；`record()` 返回完整 `TrajectoryRecord`。
2. **真实多轮 `AWMMCPAgentLoop`**（`src/gate5b/awm_agent_loop.py` + `configs/gate5b_agent_loop.yaml`）：按 `verl@9cd40aa` `agent_loop_config_path` YAML list schema 注册 `awm_mcp_agent`（`_target_: gate5b.awm_agent_loop.AWMMCPAgentLoop`, `max_assistant_turns: 6`）；支持真实 `AgentLoopBase`/`AgentLoopOutput` 与无 verl 本地测试兼容；`try...finally: env.close()`；解析 Hermes `<tool_call>`，真实调用 AWM 工具，记录 `TurnSpan(turn_idx,start_tok,end_tok,is_tool_turn,tool_records)`、`response_mask`/`tool_token_mask`；跨轮累积 assistant `response_topk_ids/log_probs/support_complete` 并在观测段填 `dummy_rollout_topk`（`support_complete=True`）；输出 `tool_records`、`ever_mutated_db`、`terminal_state_ok`、`verifier_invoked`、`awm_tool_calls_total`、`infra_5xx`、`boundary_mode`、`error_classifier_version`、`gate5b_traj`；支持 `gate5b.inject_fault_5xx` 指定样本/`force_5xx` 注入并路由 `failure_keys`。
3. **Fail-closed `v1_advantage_hook`**（`src/gate5b/register.py`）：`GATE5B_ENABLE_PLUGIN=1` 且 `adv_estimator=="gvpo_turn_drgrpo"`（或 `strict=True`）时缺失 `gate5b_traj`/TQ 读取失败直接抛 `RuntimeError("gate5b fail-closed: gvpo_turn_drgrpo requires gate5b_traj in extra_fields; refusing silent fallback to vanilla verl advantage")`；新增 `get_advantage_hook_stats()` / `reset_advantage_hook_stats()`（`call_count`、`gvpo_taca_invoked`、`last_metrics`、`failure_count` 等）；`allow_fallback=True` 仅对非 gvpo 或显式单元测试生效。
4. **反假绿 reward/evaluator**：`reward.compute_score()` 输出 `verifier_invoked`（仅显式 verifier/Boundary/Track A 证据为 True）、`awm_tool_calls_total`、`gate5b_traj_present`；`verl_gate5b_1step.evaluate_1step_evidence()` 新增 5 项硬检查：`awm_tool_calls_positive`、`gate5b_traj_present_all`、`gvpo_taca_invoked`、`awm_verifier_invoked`、`r_task_not_unverified_all_minus_one`（真实 all-fail 需 `all_minus_one_verified_by_real_tool_calls` + 正工具调用数 + verifier）。
5. **安全默认值与 P1 加固**：双 YAML 默认 `trainer.total_training_steps=1` / `optim.total_training_steps=1`，`default_agent_loop: awm_mcp_agent`，`agent_loop_config_path: configs/gate5b_agent_loop.yaml`（硬件差异仍严格白名单）；`runner.resolve_model_path()` + runner 记录 `model_path_resolved` 并传 `compose_verl_config`；movement verdict 标记 `prompt_kind: synthetic_weight_movement_probe_not_awm_eval`；`prepare_gate5b_prompt_jsonl()` 补全 `scenario/task_idx/boundary_mode/tools/awm_env_spec/verifier_spec/frozen_source/frozen_sha256/schema_sig/agent_name`；新增根 `pytest.ini`（默认收集 `gate5b_smoke.py` + `test_*.py`）与 `scripts/colab_bootstrap_verl.sh`（Python 3.12/vllm 0.35.0/ray/hydra/omegaconf/`/dev/shm` 检查、pinned verl/OpenEnv clone/detach、`sha256sum -c MANIFEST.sha256`、patch validate/apply、模型检查与下一步命令）；`drive_upload_bundle.py --bundle gate5b` 纳入 `awm_agent_loop.py`/`gate5b_agent_loop.yaml`/`colab_bootstrap_verl.sh`/`pytest.ini`。

**更新后文件 SHA256（覆盖 §10 对应项）**：

| Path | SHA256 |
|---|---|
| `src/gate5b/env_adapter.py` | `c69119da2f53939eead322fafab79331d22ba8acf196100e19080268884a5f60` |
| `src/gate5b/awm_agent_loop.py` | `92f0a0c0c069baa145a2cc912059fb82c6e2bdf3a247b43f90e5e6914119f276` |
| `src/gate5b/register.py` | `828123a42a165fadc3c25f3d6bc88bc6dc6b2664b1bef6a9d17523732133545b` |
| `src/gate5b/reward.py` | `e6d035bea2efb38a4ffbba5a949513601d8c59664c60c5a149c8c0473dde5196` |
| `src/gate5b/runner.py` | `0953079b48eb7203c561923392baebd98181ba369d26050479d8e5b6e6ae3514` |
| `configs/gate5b_colab.yaml` | `44c7fba8663c1609a899655f0149f58918d7c87b78ef7f1f6676bbe78cd175d8` |
| `configs/gate5b_autodl.yaml` | `c56bbd691f690a23d0825177ec660f7a8e2aeb3a95b7efd790c16f49f6918708` |
| `configs/gate5b_agent_loop.yaml` | `8f44abb8bd9db5e0b0fb238160186ab3f5ad4f270c30d4c8e6db0461b2fac00f` |
| `scripts/verl_gate5b_1step.py` | `85867537f3718c8c9cfc2847513d735ad232410a4fff412115af0b43d0bd4b31` |
| `scripts/verl_movement_gate_3step.py` | `1ef479ef7b9f2fc0cc436c38b503a7e695d4762fe3fc8894d3d4b74aa935696a` |
| `scripts/gate5b_autodl_run.py` | `a6590a5f9f022f243d2a8ef8d76147b5ad283db184026f54f824e22c33882f48` |
| `scripts/drive_upload_bundle.py` | `ed7be67eb8514e62a3d2867aef3b2f3dd6fbb1201b38469ddaea6c57f074fe2c` |
| `scripts/colab_bootstrap_verl.sh` | `5aa7fdb599f3b9bd9757fb558452fd745a51f09b9c8f39b262a533cbeef7b62f` |
| `pytest.ini` | `6148e88bc12977a1d07bee0da16f4fce6809cbbcb811b6f316750bf3a1faacbf` |
| `tests/ds_audit/README.md` | `1d74adc35782a1ca716219e21c2e5d1f54f3eb4e3ea6df1e4374400fcbb1a91f` |
| `tests/ds_audit/gate5b_smoke.py` | `daf431589696bb93e334f262e1110405b1e5f3c00664a688fa92e92bdd25f70b` |

**验证证据（verbatim）**：

- `python -m pytest tests/ds_audit/ -v` → `50 passed in 17.28s`（43 gate5b + 7 existing；根 `pytest.ini` 默认收集生效）
- `python -m py_compile src/gate5b/*.py scripts/verl_gate5b_1step.py scripts/verl_movement_gate_3step.py scripts/gate5b_autodl_run.py scripts/drive_upload_bundle.py scripts/validate_verl_patch.py tests/ds_audit/gate5b_smoke.py` → exit 0
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_upload_dryrun_s15"` → exit 0；24 files；max file bytes `100455` ≤ `583680`；新增 4 个 Stage A 文件已纳入；零 repo 内文件创建；零 live Drive 上传
- `python scripts/validate_verl_patch.py --verl-dir "$env:TEMP\verl-9cd40aa-readonly"` → `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`（exit 0）
- `python scripts/verl_gate5b_1step.py --verl-dir "$env:TEMP\verl-9cd40aa-readonly" --out-dir "$env:TEMP\gate5b_dryrun_s15\1step" --dry-run` → exit 0；`model_path_resolved` 已记录
- `git status --short`：仅允许的 DS 文件变更 + anti/baseline-worker 并发改动（未触碰）；未提交、未切分支、未 live upload。


### 11.1 DEC-010 + Issue-5 Addendum Final Closure (2026-12-15)

**Scope delivered (on top of §11 Step 1.5)**:

1. **DEC-010 frozen-source hygiene & run defaults**:
   - Dual overlays (`configs/gate5b_colab.yaml`, `configs/gate5b_autodl.yaml`) lock `data.seed: 2026`, `actor_rollout_ref.rollout.seed: 2026`, `data.max_prompt_length: 4096`, `data.return_raw_chat: true` (hardware whitelist diff unchanged).
   - `env_adapter.py` exports immutable `QUARANTINED_TRAIN_TASKS` + `MIN_TASK_TEXT_CHARS=20` + `filter_quarantined_train_rows()`; on frozen CSV `6107 -> 6104 clean + 3 quarantined` without modifying `data/frozen/*`.
   - `runner.compose_verl_config()` resolves `custom_reward_function.path` (top-level + reward.*) and `agent_loop_config_path` to existing absolute paths and injects `GATE5B_EVIDENCE_DIR=<out_dir>/_runtime_evidence` into Ray `runtime_env`.
   - `runner.prepare_gate5b_prompt_jsonl()` applies quarantine filtering, optional `max_num_tools=42` smoke safety (recorded in meta), and round-robin distinct-scenario selection (`limit=16 -> 16 distinct scenarios`, zero quarantined).
   - `scripts/clean_awm_stage12.py` deduplicates/aligns verifiers by `task_idx`, makes clean/fp/verifier_error strictly disjoint, filters short task texts (`<20 chars`), and reports `stage2_malformed_short_task_texts`.

2. **Addendum #2 P0-1/Critical closure (real producers, zero missing-file exits)**:
   - New process/thread-safe `src/gate5b/evidence_collector.py` (env `GATE5B_EVIDENCE_DIR`; advisory file lock + single `os.write`) with per-trajectory `trajectories.jsonl` (from `AWMMCPAgentLoop`), `rewards.jsonl` (from `reward.compute_score`), `adv_hook.jsonl` (from `register.v1_advantage_hook`), and `actor_metrics.jsonl` (from `rsc_tis.mount_support_guarded_kl`).
   - `verl_gate5b_1step.py::assemble_1step_evidence()` writes `out_dir/evidence.json` from runtime streams + composed config + shm check + LoRA metadata; `main()` invokes it right after `main_ppo` exits 0 before `evaluate_1step_evidence()`.
   - `gate5b_autodl_run.py::assemble_autodl_report()` writes `out_dir/autodl_report.json` from composed config + wall time/peak VRAM/KV blocks + actor telemetry; `main()` invokes it right after successful `main_ppo` before `check_autodl_gates()`.
   - `verl_movement_gate_3step.py::ensure_peft_adapter_exported()` validates existing `**/adapter_config.json` (`lora_alpha==32`) or invokes verl@9cd40aa official `python -m verl.model_merger merge --backend fsdp --local_dir ... --target_dir ... --trust-remote-code` and validates exported `lora_alpha==32` fail-closed before `merge_movement_probe.py`.

3. **Addendum #2 P0-2 OpenEnv protocol + reward authority**:
   - `AWMEnvClient` and `AWMMCPAgentLoop` implement official sequence `reset -> list_tools -> call_tool -> verify(verifier_mode, final_answer) -> done(keep_session=False)` inside `try...finally: env.close()`, supporting HTTP endpoints, optional official in-process env adapter, and injectable mock transport.
   - `reward.compute_score()` consumes OpenEnv `verify_result` / `verify_passed` as authoritative Track A outcome, falls back to `verify_terminal_state(db_path, expected_state)` only when explicit expected_state is passed, and fails closed (`infra_5xx=True`, no `r_task`) for missing verifier evidence or verifier execution errors instead of returning `-1.0` with `verifier_invoked=False`.

4. **Addendum #2 P1-1/P1-2 multi-arm KL + CPU pyproject**:
   - `mount_support_guarded_kl()` resolves `loss_mode` arg -> `config.gate5b.loss_mode` -> `GATE5B_LOSS_MODE` -> `rsc_tis`; dispatches `rsc_tis` (Arm 2b reverse KL), `sfc_kl` (Arm 2a forward KL using `sc_d_kl_fwd_in` or explicit `-log_support` fallback tagged `actor/gate5b_loss_mode="sfc_kl"`), and `dapo_tis` (Arm 1 zero extra reverse KL with forced-KL assertion); `compute_rsc_tis_loss()` logs `stats["l_norm"]`.
   - New minimal CPU dev `pyproject.toml` (`src` layout, dev extras `pytest`/`pyyaml`/`omegaconf`, `[tool.pytest.ini_options]` `python_files=["test_*.py","gate5b_smoke.py"]`, `testpaths=["tests/ds_audit"]`, zero CUDA/vllm/verl runtime deps); included in `drive_upload_bundle.py --bundle gate5b`.

**Final file SHA256（覆盖 §11 对应项并新增 Addendum 文件）**：

| Path | SHA256 |
|---|---|
| `src/gate5b/env_adapter.py` | `d0bd804d348574fa098aca31f217d19d670ccd559e5a6c0d120c531e15fa597a` |
| `src/gate5b/awm_agent_loop.py` | `7598f33fe2354821cc0f8ca8522964ad465fc3a965bcdcb47317e27e4ef45143` |
| `src/gate5b/evidence_collector.py` | `825ad641fb64f5ff436b7bf53bbbcf3253ede262d6d99d3cba5df667adea856d` |
| `src/gate5b/register.py` | `ec1847217a565453cbd1ca8012af2ee55d9b885159cb053acc460fbfae50225a` |
| `src/gate5b/reward.py` | `283a1347506fda0bfbd64abe74cb06811ad3e03925502e65b2dc3f2d7a28301c` |
| `src/gate5b/rsc_tis.py` | `7c4fdfd33ce43268186385df67db26efa91b16a63304854968fede8f48228719` |
| `src/gate5b/runner.py` | `61d1180ed71548ed6497349a44c5a00b09363f9d4270b3f5594335f81b417263` |
| `src/gate5b/__init__.py` | `91aced8ce9b2ae3e094035ef22c1c6efdb06b89a0de527b34e86f91387a4e378` |
| `configs/gate5b_colab.yaml` | `0d290f9754e1a3f12b8c81a1589efdc6a17e0f71c70bfa5290ce7629a456b715` |
| `configs/gate5b_autodl.yaml` | `be4aa4a4e1024293f9cfa3241faa0723a12c772c3c57640d362958c2e4000981` |
| `configs/gate5b_agent_loop.yaml` | `8f44abb8bd9db5e0b0fb238160186ab3f5ad4f270c30d4c8e6db0461b2fac00f` |
| `scripts/verl_gate5b_1step.py` | `7782f0a0ade7762431236f41fa8f9f3b8bf9a4698d055af7fca73783aa9fc93a` |
| `scripts/verl_movement_gate_3step.py` | `7284cf09f399c96f40a680a168563a77e0ca554f626f64f087398009d8145bf4` |
| `scripts/gate5b_autodl_run.py` | `16d772228beb9c8e66206f78a2e68c63e953067fe50ecc7e0bac4d72a058f426` |
| `scripts/drive_upload_bundle.py` | `7fb7c5fb8732d5608144defd5a9aa1db77d277c86681d7f9185c99bb9ef32493` |
| `scripts/colab_bootstrap_verl.sh` | `3acde5d7d7ca14436b13e12ef008c936fd87a3bf2c2bf65f5808531a1f153a3f` |
| `scripts/clean_awm_stage12.py` | `8df923b4470720a85d84b43b2eb01075f9724d4ac1053a98cc4575a06fefa988` |
| `pytest.ini` | `6148e88bc12977a1d07bee0da16f4fce6809cbbcb811b6f316750bf3a1faacbf` |
| `pyproject.toml` | `fc9f45ed33bf592408b4b55e19d448b15f1fc534bbc9d6f64ccda845cd942e64` |
| `tests/ds_audit/README.md` | `1d74adc35782a1ca716219e21c2e5d1f54f3eb4e3ea6df1e4374400fcbb1a91f` |
| `tests/ds_audit/gate5b_smoke.py` | `d2d456d4b1234e28ca50f54c453b51067cdb84f727183d145ee2190e9a8d232c` |

**验证证据（verbatim）**：

- `python -m py_compile src/gate5b/*.py scripts/verl_gate5b_1step.py scripts/verl_movement_gate_3step.py scripts/gate5b_autodl_run.py scripts/drive_upload_bundle.py scripts/validate_verl_patch.py scripts/clean_awm_stage12.py tests/ds_audit/gate5b_smoke.py` -> exit 0
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_upload_dryrun_s15"` -> exit 0；`26` files；max observed bytes `134152 <= 583680`；`src/gate5b/evidence_collector.py` / `pyproject.toml` 等已纳入；零 repo 内文件创建；零 live Drive 上传
- `python scripts/validate_verl_patch.py --verl-dir "$env:TEMP\verl-9cd40aa-readonly"` -> `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`（exit 0）
- `python scripts/verl_gate5b_1step.py --verl-dir "$env:TEMP\verl-9cd40aa-readonly" --out-dir "$env:TEMP\gate5b_dryrun_s15_final\1step" --dry-run` -> exit 0；`status=dry_run`；`model_path_resolved=Qwen/Qwen3-4B-Instruct-2507`；composed config `seed=2026 / rollout.seed=2026 / max_prompt_length=4096 / return_raw_chat=True`；`custom_reward_function.path` 与 `agent_loop_config_path` 均为绝对路径
- `python scripts/verl_movement_gate_3step.py --verl-dir "$env:TEMP\verl-9cd40aa-readonly" --out-dir "$env:TEMP\gate5b_dryrun_s15_addenda\movement" --dry-run` -> exit 0；`python scripts/gate5b_autodl_run.py --verl-dir "$env:TEMP\verl-9cd40aa-readonly" --out-dir "$env:TEMP\gate5b_dryrun_s15_addenda\autodl" --dry-run` -> exit 0
- `python -m pytest tests/ds_audit/ -v` -> `58 passed in 21.38s`（51 gate5b smoke + 7 existing ULP）：

```text
============================= test session starts =============================
platform win32 -- Python 3.13.5, pytest-8.3.4, pluggy-1.5.0 -- E:\05_wordcode_tool\anaconda\python.exe
cachedir: .pytest_cache
rootdir: D:\00_project\AsyncMCP-RL-v2
configfile: pytest.ini
plugins: anyio-4.14.1, hydra-core-1.3.2, typeguard-4.5.1
collecting ... collected 58 items

tests/ds_audit/gate5b_smoke.py::test_dual_config_structural_equivalence_and_hardware_only_diff PASSED [  1%]
tests/ds_audit/gate5b_smoke.py::test_locked_contract_values[cfg_path0] PASSED [  3%]
tests/ds_audit/gate5b_smoke.py::test_locked_contract_values[cfg_path1] PASSED [  5%]
tests/ds_audit/gate5b_smoke.py::test_config_redline_validator_catches_bad_values PASSED [  6%]
tests/ds_audit/gate5b_smoke.py::test_frozen_sha256_matches_expected_and_tamper_fails PASSED [  8%]
tests/ds_audit/gate5b_smoke.py::test_gvpo_taca_disabled_exec_default_and_5xx_filter PASSED [ 10%]
tests/ds_audit/gate5b_smoke.py::test_gvpo_taca_b_exec_enabled_and_dedup PASSED [ 12%]
tests/ds_audit/gate5b_smoke.py::test_gvpo_taca_classification_and_boundary_refusal PASSED [ 13%]
tests/ds_audit/gate5b_smoke.py::test_gate5b_adv_est_fallback_and_roundtrip PASSED [ 15%]
tests/ds_audit/gate5b_smoke.py::test_rsc_tis_weight_then_center_zero_drift_constant_adv PASSED [ 17%]
tests/ds_audit/gate5b_smoke.py::test_rsc_tis_fp32_logsumexp_and_closed_form_rev_kl PASSED [ 18%]
tests/ds_audit/gate5b_smoke.py::test_rsc_tis_telemetry_and_tis_cap PASSED [ 20%]
tests/ds_audit/gate5b_smoke.py::test_dapo_tis_uses_full_vocab_train_y_lp_single_ratio_clip_and_tis PASSED [ 22%]
tests/ds_audit/gate5b_smoke.py::test_compute_score_tracks_boundary_and_5xx_never_emits_r_task PASSED [ 24%]
tests/ds_audit/gate5b_smoke.py::test_route_failure_keys_excludes_5xx_and_none_from_finished PASSED [ 25%]
tests/ds_audit/gate5b_smoke.py::test_verify_terminal_state_sqlite PASSED [ 27%]
tests/ds_audit/gate5b_smoke.py::test_multiturn_topk_observation_span_dummy_padding PASSED [ 29%]
tests/ds_audit/gate5b_smoke.py::test_topk_validator_64slot_uniqueness_rank64_and_support_metrics PASSED [ 31%]
tests/ds_audit/gate5b_smoke.py::test_flat_base64_codec_and_validator PASSED [ 32%]
tests/ds_audit/gate5b_smoke.py::test_lora_alpha_validator_fail_closed PASSED [ 34%]
tests/ds_audit/gate5b_smoke.py::test_shm_hygiene_and_env_close_zero_leak PASSED [ 36%]
tests/ds_audit/gate5b_smoke.py::test_movement_gate_verdicts PASSED       [ 37%]
tests/ds_audit/gate5b_smoke.py::test_1step_evaluator_good_and_bad PASSED [ 39%]
tests/ds_audit/gate5b_smoke.py::test_autodl_gate_evaluator PASSED        [ 41%]
tests/ds_audit/gate5b_smoke.py::test_patch_structure_and_fail_closed_validation PASSED [ 43%]
tests/ds_audit/gate5b_smoke.py::test_no_forbidden_orchestrator_dependencies_and_no_vendored_verl PASSED [ 44%]
tests/ds_audit/gate5b_smoke.py::test_telemetry_manifest_and_jsonl PASSED [ 46%]
tests/ds_audit/gate5b_smoke.py::test_locked_static_assets_and_repo_hygiene PASSED [ 48%]
tests/ds_audit/gate5b_smoke.py::test_dec006_disabled_exec_turn_positive_and_enabled_behavior PASSED [ 50%]
tests/ds_audit/gate5b_smoke.py::test_error_classifier_separates_http_500_app_from_infra_5xx PASSED [ 51%]
tests/ds_audit/gate5b_smoke.py::test_per_mode_kept_groups_exact_and_non_mixing PASSED [ 53%]
tests/ds_audit/gate5b_smoke.py::test_tail_k3_ratio_telemetry_kl0_median_and_two_tier_breaker PASSED [ 55%]
tests/ds_audit/gate5b_smoke.py::test_prod_pool_staleness_and_t0_jsonl PASSED [ 56%]
tests/ds_audit/gate5b_smoke.py::test_movement_gate_cross_dtype_diag_never_inflates_noise_floor PASSED [ 58%]
tests/ds_audit/gate5b_smoke.py::test_1step_fp32_tolerance_and_antialiasing_guard PASSED [ 60%]
tests/ds_audit/gate5b_smoke.py::test_prod_pool_hardening_pseudo_mixed_k_drift_and_provenance PASSED [ 62%]
tests/ds_audit/gate5b_smoke.py::test_error_rates_dual_denominator_separation PASSED [ 63%]
tests/ds_audit/gate5b_smoke.py::test_drive_upload_bundle_dry_run_and_oversize_fail_closed PASSED [ 65%]
tests/ds_audit/gate5b_smoke.py::test_awm_agent_loop_full_mock_roundtrip_to_1step_pass PASSED [ 67%]
tests/ds_audit/gate5b_smoke.py::test_1step_anti_false_green_rejections PASSED [ 68%]
tests/ds_audit/gate5b_smoke.py::test_v1_advantage_hook_fails_closed_without_gate5b_traj PASSED [ 70%]
tests/ds_audit/gate5b_smoke.py::test_step15_configs_model_path_bootstrap_and_pytest_discovery PASSED [ 72%]
tests/ds_audit/gate5b_smoke.py::test_awm_env_client_hash_dup_error_classes_and_verify_fail_closed PASSED [ 74%]
tests/ds_audit/gate5b_smoke.py::test_dec010_quarantine_round_robin_and_ray_abs_paths PASSED [ 75%]
tests/ds_audit/gate5b_smoke.py::test_dec010_clean_awm_stage12_dedup_verifiers_and_short_task_filter PASSED [ 77%]
tests/ds_audit/gate5b_smoke.py::test_p0_1_runtime_evidence_producers_and_assemble_1step_evidence PASSED [ 79%]
tests/ds_audit/gate5b_smoke.py::test_p0_1_assemble_autodl_report_writes_file_and_passes_gate PASSED [ 81%]
tests/ds_audit/gate5b_smoke.py::test_p1_1_mount_support_guarded_kl_multi_arm_dispatch_and_telemetry PASSED [ 82%]
tests/ds_audit/gate5b_smoke.py::test_p0_2_openenv_protocol_list_tools_verify_done_and_reward_outcomes PASSED [ 84%]
tests/ds_audit/gate5b_smoke.py::test_p0_1_movement_ensure_peft_adapter_exported PASSED [ 86%]
tests/ds_audit/gate5b_smoke.py::test_p1_2_pyproject_and_bundle_include_new_files PASSED [ 87%]
tests/ds_audit/test_bf16_merge_ulp.py::test_ulp_is_positive PASSED       [ 89%]
tests/ds_audit/test_bf16_merge_ulp.py::test_small_delta_is_mostly_lost_in_bf16 PASSED [ 91%]
tests/ds_audit/test_bf16_merge_ulp.py::test_fp32_merge_is_not_sufficient_at_2_4e_5 PASSED [ 93%]
tests/ds_audit/test_bf16_merge_ulp.py::test_large_delta_is_visible PASSED [ 94%]
tests/ds_audit/test_bf16_merge_ulp.py::test_positive_control_100x PASSED [ 96%]
tests/ds_audit/test_bf16_merge_ulp.py::test_max_is_not_enough PASSED     [ 98%]
tests/ds_audit/test_bf16_merge_ulp.py::test_all_metrics_finite PASSED    [100%]

============================= 58 passed in 21.38s =============================
```

- `git status --short`：仅允许的 DS 文件（含新增 `pyproject.toml` / `src/gate5b/evidence_collector.py`）及并发 anti/baseline-worker 改动；`git status --short -- data/frozen` 为空；未提交、未切分支、未 live upload。

## 12. Gate 5b Engineering Closure R1 — M1 Fail-Closed Hardening & `git_head`/Manifest (2026-12-15)

**M0b baseline commit**: `f3e9cd0fbcb59fe93d2c6e6407965d0cd4d26ae4`（28 个 DS 文件原子基线；0 anti/Base/frozen 文件）。

**M1 changes**:
1. `scripts/verl_gate5b_1step.py`: `_extract_lora_alpha_meta()` fail-closed — 删除 `composed_cfg_fallback` 分支，仅接受运行时 `adapter_config.json` / `lora_train_meta.json` / `gate5b_merge_meta.json`（或显式运行时 dict）；缺失或缺 `lora_alpha` 时输出 `lora_alpha=None`, `lora_alpha_source="missing_runtime_lora_meta"`, `lora_alpha_runtime_verified=False`。`evaluate_1step_evidence()` 不再从 `composed_cfg.lora_alpha` 回退，并把上述状态/`git_head` 写入 `evidence.json`。新增 `--evaluate-only`（缺 `evidence.json` 或评估失败返回非零）。`assemble_1step_evidence()` 以显式 `tool_records` 列表为权威（空列表 fail-closed）。
2. `src/gate5b/telemetry.py` + `__init__.py`: 新增导出 `collect_git_provenance(repo_root)`（`git_head` 40-hex 或 `"UNKNOWN"`+`git_error`、`git_head_short`、`git_dirty`）、`write_sha256_manifest(out_dir)`（`<sha256>  <relpath>` 覆盖 `*.json/*.jsonl/adapter_config.json`）与 `verify_sha256_manifest()`。
3. `src/gate5b/runner.py`: `write_meta_and_manifest()` 注入 git provenance 并写 sha256sum 格式 `MANIFEST.sha256`。
4. `scripts/gate5b_autodl_run.py`: `assemble_autodl_report()` 写入 `git_head/git_head_short/git_dirty/git_error` 并更新 `MANIFEST.sha256`；新增 `--evaluate-only`（缺 `autodl_report.json` 返回非零）。
5. `scripts/verl_movement_gate_3step.py`: movement verdict JSON 写入 git provenance；`ensure_peft_adapter_exported()` 写 `adapter_export_meta.json`（含 `adapter_config_path`、`adapter_config_sha256`、git provenance）与 adapter 目录 `MANIFEST.sha256`；`main()` meta 记录 `adapter_config_sha256`/`adapter_export_meta_path`。
6. `tests/ds_audit/gate5b_smoke.py`: 新增 `test_m1_fail_closed_runtime_lora_meta_and_cli_evaluate_only`、`test_m1_missing_tool_records_missing_reports_and_provenance`。

**Updated file SHA256（M1）**:

| Path | SHA256 |
|---|---|
| `scripts/verl_gate5b_1step.py` | `28c2bf9eaacce9d176da6f3b30d0e82d8982567047d8df9be196fcf8c24ccc44` |
| `scripts/gate5b_autodl_run.py` | `23d91a3699b1e8f67d03aaaadf3fbaab6f0d10c3b8c8a4b55673f007c8aed6e8` |
| `scripts/verl_movement_gate_3step.py` | `0ea70a456c0e00a9a52b68a4606e94ccc01ad8eaf60c5d5d5244473a011ae928` |
| `src/gate5b/telemetry.py` | `1792b0c47bf07057e74a084bc958c2c6daa2dd1967b92360e8784d555bfda2cb` |
| `src/gate5b/runner.py` | `77e904bed6f66ab1771f2cf79722868b130e15eb51c7b37e6857e9620ee788d5` |
| `src/gate5b/__init__.py` | `acc201bb82a5c316871e7e9c3feded7d0eb7e1120d9cc6d9345282f9e06ea5fc` |
| `tests/ds_audit/gate5b_smoke.py` | `6cdfbd7fcd905ca944c627e8bcbf057a73e310cda279f124df1486f0a83d56ca` |

**Verification (verbatim)**:
- `python -m py_compile src/gate5b/*.py scripts/verl_gate5b_1step.py scripts/verl_movement_gate_3step.py scripts/gate5b_autodl_run.py tests/ds_audit/gate5b_smoke.py` -> exit 0
- `python -m pytest tests/ds_audit/ -v` -> `60 passed in 62.52s (0:01:02)`（53 gate5b smoke + 7 existing ULP）
- `python scripts/validate_verl_patch.py --verl-dir "C:\Users\23899.THT\AppData\Local\Temp\verl-9cd40aa-readonly"` -> `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`（exit 0）

### 12.1 Gate 5b Engineering Closure R1 — M2 Real HTTP+SQLite OpenEnv E2E 1-Task Harness (2026-12-15)

**M2 changes**:
1. `src/gate5b/awm_agent_loop.py`: real `list_tools` JSON schemas normalized (`normalize_tool_schemas`, `tool_schema_fingerprint`) and rendered into chat template — HF `tokenizer.apply_chat_template(..., tools=...)` when available, exact deterministic Hermes `<tools>...</tools>` system-block formatter fallback when tokenizer-free; fail-closed if real tools exist but are not injected. Records `tools_schema_count`, `tools_schema_sha256`, `tools_injected_into_chat_template` in trajectory `extra_fields`, `gate5b_traj`, and runtime trajectory evidence (now also includes full `tool_records` + `rendered_prompt_preview`).
2. `src/gate5b/gvpo_taca.py`: `TrajectoryRecord` adds `tools_schema_count` / `tools_schema_sha256` / `tools_injected_into_chat_template` (round-trips through `trajectory_to_dict`/`trajectory_from_dict`).
3. `src/gate5b/reward.py`: `compute_score()` syncs authoritative `r_task` / `ever_mutated_db` / `boundary_mode` into returned `gate5b_traj` so Track B `+0.5` boundary refusal reaches `gvpo_taca`.
4. `src/gate5b/env_adapter.py`: localhost HTTP requests bypass system proxy (`ProxyHandler({})` for `127.0.0.1`/`localhost`/`::1`).
5. New `scripts/verify_openenv_e2e_1task.py` (strictly labeled modes, never conflated):
   - `--mode local_http_sqlite`: real `ThreadingHTTPServer` on `127.0.0.1:0` implementing `/reset`, `/list_tools`, `/call_tool`, `/verify`, `/done` (+ `/verify_and_close`, `/close` aliases) backed by real per-session SQLite DBs under isolated shm root seeded from a clean frozen task in `data/frozen/awm_train_candidates.csv` (quarantine respected; frozen read-only); ZERO `transport=` mock; 4-trajectory batch: Track A pass `+1.0` (write mutates DB hash), Track A fail `-1.0` (same prompt group), Track B boundary refusal `+0.5` (zero DB mutation, no fake refusal), controlled real HTTP 503 infra trajectory (`failure_keys` only); `v1_advantage_hook` → `gvpo_taca` non-zero finite advantages with observation-span advantages strictly `0.0`; `shm_leak_count == 0`.
   - `--mode live_openenv`: official `OpenEnv@be4c714` HTTP server (`--server-url`) or official in-process `AWMEnvironment` (`--openenv-dir` + `--awm-data-dir`) Stage A pre-flight using schema-driven Hermes policy.
   - Reads local/WSL official OpenEnv+awm_data availability read-only and records `official_openenv_local_check` truthfully (`available=false`, nothing downloaded on this machine).
6. `scripts/drive_upload_bundle.py`: `verify_openenv_e2e_1task.py` added to `--bundle gate5b`.
7. `tests/ds_audit/gate5b_smoke.py`: new `test_m2_real_http_sqlite_openenv_e2e_zero_mock` + bundle assertion for `verify_openenv_e2e_1task.py`.

**Updated file SHA256（M2）**:

| Path | SHA256 |
|---|---|
| `scripts/verify_openenv_e2e_1task.py` | `cc130400f40af8fb3257cf9d9977c504f4d219dea61de8b60c33e104bb25a1d8` |
| `scripts/drive_upload_bundle.py` | `333f9106874b4e7248477c1e29f4c25c9987c47fea95c7a056159a98b4700a9c` |
| `src/gate5b/awm_agent_loop.py` | `7d666d407f0149faf3b36cba3c67da69862d3fa63d14458968e4f57ddb5d4c28` |
| `src/gate5b/env_adapter.py` | `5aa348bf28b0e2f463e4ea867c3f27daecb161d4164c253f08dc320b78503730` |
| `src/gate5b/gvpo_taca.py` | `1b6d7b2dd23d134d534588aa151fa9e2abce5ac838e4b30b0ae3537573a1458f` |
| `src/gate5b/reward.py` | `535830883f7f81e62326796c1e5aca1d849b37cbf912885a65c865a98ce91b05` |
| `tests/ds_audit/gate5b_smoke.py` | `9a3a7fc2528b9e4d6e946f183112aeaa799a35e2aa6d6951495fadcdca395c94` |

**Evidence artifacts (`docs/impl_notes/runs/gate5b_local_e2e/evidence/`)**:

| Path | SHA256 |
|---|---|
| `docs/impl_notes/runs/gate5b_local_e2e/evidence/trajectories.jsonl` | `5b0780d342106c01e72fdf4ceccb6d1b10b78dc135ae1ca9359e159ec1da7438` |
| `docs/impl_notes/runs/gate5b_local_e2e/evidence/e2e_report.json` | `641e5b6849a2ad43e6382cb309cd6cd04a3fe7560b08f466b3c0d835eb677cf3` |
| `docs/impl_notes/runs/gate5b_local_e2e/evidence/MANIFEST.sha256` | `e6fedda7c79465398688fbbf19afe8936463a6ce3326feb4d454696241d2342e` |

**Commit SHAs**:
- `M0b_sha`: `f3e9cd0fbcb59fe93d2c6e6407965d0cd4d26ae4`
- `M1_sha`: `639c0f8f0f69d6444ac542a769a5d87614403bf9`
- `M2_sha`: `5122b432b06510c4060150a7cc917d4c7e55ec48`

**Verification (verbatim)**:
- `python -m pytest tests/ds_audit/ -v` -> `61 passed in 76.35s (0:01:16)`
- `python scripts/validate_verl_patch.py --verl-dir "C:\Users\23899.THT\AppData\Local\Temp\verl-9cd40aa-readonly"` -> `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`（exit 0）
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_bundle_check_r1"` -> exit 0；`num_files=27`；`max_file_bytes=583680`；`max_observed_file_bytes=154704`；`scripts/verify_openenv_e2e_1task.py` 已纳入
- `python scripts/verify_openenv_e2e_1task.py --mode local_http_sqlite --out-dir docs/impl_notes/runs/gate5b_local_e2e/evidence` -> exit 0；`passed=true`；`r_task_values=[1.0, -1.0, 0.5]`；`shm_leak_count=0`；`official_openenv_local_check.available=false`；`manifest_verified.ok=true`
- `git status --short -- data/frozen` -> 空（exit 0）

## 13. Gate 5b Engineering Closure R2 — M3 Reproducible Gate 7 Audit (2026-12-15)

**M3 changes**:
1. New `scripts/audit_gate7_reproducible.py` (0 GPU-h, read-only on frozen/archive): verifies frozen CSV SHA256 + `awm_clean_1000.json` SHA256 (`933be292...`), recomputes `DEC-010`/`CLM-024` counts (815 clean envs; raw verifier-duplicate records 8,159 -> deduplicated unique total 8,150; exact 8 duplicate-verifier envs; unique clean 6,761 = 6,105 train (735 envs) + 656 unseen (80 envs); runtime quarantine 6,107 -> 6,104 with exact 3 tasks), reconstructs `awm_unseen_250.csv` prefix rule (10x4 + 70x3 = 250 row-for-row) and 406 unused held-out clean tasks, and audits scenario/schema_sig/exact-normalized-task/word-level 13-gram overlap (both regex `[a-z0-9]+` and whitespace token rules) for train raw 6,107 and quarantined-clean 6,104 vs unseen 250 and all 656 clean unseen. `--awm-data-dir` enables exact table/tool name set/Jaccard audit on Colab `awm_data`; locally reports truthful provenance (`table_tool_names_available_locally: false`, `awm_data_dir_checked: false`, exact table/tool fields `null` — never fabricated zero).
2. New `tests/ds_audit/test_r2_data_arm0.py` M3 tests: real frozen-data pass, synthetic 13-gram injection detection, mock `awm_data_dir` table/tool signature-overlap detection.
3. Evidence emitted under `docs/impl_notes/runs/gate7_audit/evidence/`.

**Updated file SHA256 (M3)**:

| Path | SHA256 |
|---|---|
| `scripts/audit_gate7_reproducible.py` | `a023f3496d0450f311ba3091d2c628a33de243bb603521460a6cc82274203edc` |
| `tests/ds_audit/test_r2_data_arm0.py` | `d6588580ede37e460ad45c66d73cf670cfa57dba4daaf2d315759772fc7a4d69` |

**Evidence artifacts (`docs/impl_notes/runs/gate7_audit/evidence/`)**:

| Path | SHA256 |
|---|---|
| `docs/impl_notes/runs/gate7_audit/evidence/gate7_repro_audit.json` | `30c5adff2f8a0962ad89cbdbda1d9d81f64ec4377cc8fd2b6ce71d8577274ad9` |
| `docs/impl_notes/runs/gate7_audit/evidence/MANIFEST.sha256` | `c5bc86e100883b341bc1d8e46a1742e1e01bf7f9e86905f27dea60804b406863` |

**Key audited metrics**: clean_envs=815; raw_records=8159; unique_total=8150; unique_clean=6761=6105+656; quarantine=6107->6104 (3 tasks); prefix=10x4+70x3=250; unused_heldout=406; all zero checks pass; all word-level 13-gram overlaps=0; table/tool exact-set audit checked=false locally with truthful provenance.

**Verification (verbatim)**:
- `python scripts/audit_gate7_reproducible.py --out-dir docs/impl_notes/runs/gate7_audit/evidence` -> exit 0; `ok=true`; `manifest_verify.ok=true` (count=1)
- `python -m pytest tests/ds_audit/test_r2_data_arm0.py -q` -> `3 passed in 27.73s`
- `git status --short -- data/frozen` -> empty

**Commit SHA**:
- `M3_sha`: recorded after commit in §13.1.

### 13.1 Gate 5b Engineering Closure R2 — M4 Tool-Schema Length Audit + POOL-PROD-2000 + Arm 0 SFT Pipeline (2026-12-15)

**M4 changes**:
1. `scripts/audit_tool_schema_lengths.py`: audits train raw 6,107 / quarantined-clean 6,104 / unseen 250 distributions (`num_tools`, `num_tables`, nearest-rank percentiles, buckets, `num_tools>42`, max=72); computes Hermes `<tools>` prompt length conservative sensitivity bands (80/100/120 tokens/tool) with overflow at 4096/6144/8192; supports `--tokenizer-path` + `--awm-data-dir`; emits concrete Cap/Bucketing Policy: Stage A smoke `max_num_tools=42` (retains 5,140/6,107 = 84.17%), production `POOL-PROD-2000` deterministic `bucket_std (<=42)` + `bucket_heavy (>42)` with dynamic prompt-token cap `<=3840` at `max_prompt_length=4096`, `never_silently_drop_heavy=true` (unseen has 30/250 heavy tasks, max 60).
2. `src/gate5b/boundary_gen.py`: deterministic seed=2026 generator consuming ONLY 6,104 quarantined-clean 735-env rows, zero unseen overlap fail-closed, balanced 3 subclasses (`tool_missing` / `state_deficient` / `param_missing`), default 330 = 110+110+110 (16.5% of 2,000).
3. `src/gate5b/pool_builder.py` + `scripts/build_prod_pool_2000.py`: `--emit-screening-candidates` (3,000 stratified K=4 candidates = 2,505 normal + 495 boundary = 165 each; bucket_heavy included; zero unseen overlap) and `--build-from-outcomes` (retains 100% outcomes in `all_candidate_outcomes.jsonl`, strict accounting/K=4/0<pass<4, boundary share 15%-18%, balanced subclasses [25%,42%], zero unseen overlap, `validate_prod_pool_composition` pass, emits `pool_prod_2000.json/jsonl`, `pool_meta.json`, `MANIFEST.sha256`).
4. `src/gate5b/arm0_sft.py` + `configs/arm0_sft.yaml` + `scripts/build_arm0_sft_dataset.py` + `scripts/eval_arm0_gates.py`: DEC-001 locked Arm 0 native Hermes SFT builder (verified 735-env clean trajectories + 3-subclass compliant boundary refusal exemplars, fail-closed unseen/quarantine/13-gram rejects) and fail-closed 3-gate evaluator (`lora_alpha==32` runtime metadata only, `entropy_nats>=0.12`, BFCL Path B overall/Multi-Turn drop `<=1.5 pp` & solvable false refusal `<2%`), verdict + input SHA256s + manifest.
5. `scripts/drive_upload_bundle.py`: added `--bundle step4_data` preset (16 files) while `--bundle gate5b` remains lean (27 files, new Step 4 only src modules excluded from Stage A bundle).
6. `tests/ds_audit/test_r2_data_arm0.py`: extended M4 tests for length audit/policy, boundary balance & overlap, screening + full pool build + 5 fail-closed negatives, Arm 0 config/SFT builder + passing gates + 5 fail-closed gate negatives, and bundle presets.

**Updated file SHA256 (M4, post-final-verification)**:

| Path | SHA256 |
|---|---|
| `scripts/audit_gate7_reproducible.py` | `a023f3496d0450f311ba3091d2c628a33de243bb603521460a6cc82274203edc` |
| `scripts/audit_tool_schema_lengths.py` | `b3be75a15dfc6adbadf23524979097b9e1968dedaa486451e2fe126c302d4a43` |
| `scripts/build_prod_pool_2000.py` | `0bca9c6228ccd81012bb7fc58643b0c11fca67f951f48de038b56f717e3a69bc` |
| `scripts/build_arm0_sft_dataset.py` | `38bc9c3c32e5a8b5a08ebb4c1a470eda671c097f93bf36f06e942eda574de06d` |
| `scripts/eval_arm0_gates.py` | `4e8d716dc60137df16f15b957c94b3aa232b36c7701e366572a50b37a94620c7` |
| `scripts/drive_upload_bundle.py` | `54341e3494320afaa6dd4552d84548a4a497a5d01ece60fe1047b2db68b3242d` |
| `src/gate5b/boundary_gen.py` | `846808fb04c312c95a25b99a81b30c6a4b17329a41d73f20d9656a6e93ed21de` |
| `src/gate5b/pool_builder.py` | `4568d21969d1744f9b72e0d443f2b8470dd9f3bce7dbdef322582418e5983a1e` |
| `src/gate5b/arm0_sft.py` | `91ae824c6645e170f8546b381b092ba2096bb3b4f943572586221459e1f9253f` |
| `configs/arm0_sft.yaml` | `00920a44d002c5c8eb05633d01ed560f0c5e616008584dcec125d383a70f0f69` |
| `tests/ds_audit/test_r2_data_arm0.py` | `07a11fc569c9a7c225f44e4bb4ec7ebaf0930def5817955c61b1834ea6a57c7f` |

**Evidence artifacts (`docs/impl_notes/runs/gate7_audit/evidence/`, M4 final)**:

| Path | SHA256 |
|---|---|
| `docs/impl_notes/runs/gate7_audit/evidence/gate7_repro_audit.json` | `fe2f0045aaeeb924107ec12ba52cc6ac5fa47be7c7e80e7f2ba401acde0a5e6f` |
| `docs/impl_notes/runs/gate7_audit/evidence/tool_schema_length_audit.json` | `2a79a6dced80659d10f95e5536151452db8be2faa7f53226e14c6abddc67923d` |
| `docs/impl_notes/runs/gate7_audit/evidence/MANIFEST.sha256` | `f42f9fcaccca432ff2317b646a173204f35b4081212ca85a00c7e525fcda6bfc` |

**Key audited metrics**: Gate 7 counts unchanged (`815` envs, `8150` unique total, `8159` raw records, `6761 = 6105 + 656`, `6107 -> 6104`, `10x4+70x3=250`, `406` unused held-out, word 13-gram=0, table/tool local provenance false); tool schema `num_tools>42`: raw `967/6107`, clean `967/6104`, unseen `30/250`; max `num_tools=72`; buckets clean: `<=30:1884, 31-42:3253, 43-50:815, 51-60:135, 61-72:17`; policy Stage A cap 42 retention `5140/6107=0.841657`, production `bucket_std=5137` + `bucket_heavy=967`, dynamic cap 3840, silent drop 0.

**Verification (verbatim)**:
- `python scripts/audit_gate7_reproducible.py --out-dir docs/impl_notes/runs/gate7_audit/evidence` -> exit 0; `ok=true`; report sha `fe2f0045...`; manifest verify ok
- `python scripts/audit_tool_schema_lengths.py --out-dir docs/impl_notes/runs/gate7_audit/evidence` -> exit 0; `ok=true`; report sha `2a79a6dc...`; manifest verify ok (count=2)
- `python -m pytest tests/ds_audit/ -v` -> `70 passed in 110.29s (0:01:50)`
- `python scripts/validate_verl_patch.py --verl-dir "C:\Users\23899.THT\AppData\Local\Temp\verl-9cd40aa-readonly"` -> `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA` (exit 0; 4 files)
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_bundle_check_r2"` -> exit 0; `ok=true`, `num_files=27`, `max_observed_file_bytes=154704 <= 583680`
- `python scripts/drive_upload_bundle.py --bundle step4_data --dry-run --out-dir "$env:TEMP\step4_data_bundle_check_r2"` -> exit 0; `ok=true`, `num_files=16`, `max_observed_file_bytes=44597 <= 583680`
- `git status --short -- data/frozen` -> empty (exit 0)

**Commit SHAs**:
- `M3_sha`: `116664217697aff8cbcb898beafeb3e3f5030091`
- `M4_sha`: `f90a81fa01ece2b3a2a8ad398ab0471ca459d0b7`

## 14. Gate 5b Engineering Closure R3 — M5 Config & Environment Reproducibility (2026-12-15)

**M5 changes**:
1. **Fail-closed JSONL conversion + local model path provenance**:
   - `src/gate5b/runner.py`: added `validate_data_file_paths()`; `compose_verl_config()` now rejects raw `.csv` (str or list) in `data.train_files` / `data.val_files` with explicit fail-closed `RunnerError` and only allows converted `.jsonl` / `.parquet`. Added `MODEL_HF_ID`, `local_model_candidates()`, `resolve_model_path_info()` (priority: explicit `--model-path` -> `GATE5B_MODEL_PATH` -> `hf_cache/Qwen3-4B-Instruct-2507` / `/content/drive/MyDrive/AsyncMCP-RL/hf_cache/Qwen3-4B-Instruct-2507` + legacy `/content/hf_models/...` -> HF id), recording `model_path_source` and `model_path_is_local`; `resolve_model_path()` kept as string wrapper.
   - `scripts/verl_gate5b_1step.py`, `scripts/verl_movement_gate_3step.py`, `scripts/gate5b_autodl_run.py`: switch to `resolve_model_path_info()` and record `model_path_source`, `model_path_is_local`, `data_train_files`, `data_val_files`, `data_files_prepared_jsonl=True`, `data_source_frozen_csv_sha256`, `data_source_frozen_csv_expected_sha256` in meta.
   - `configs/gate5b_colab.yaml` / `configs/gate5b_autodl.yaml`: `data.train_files` / `data.val_files` switched to prepared-JSONL placeholders (runner overrides with generated `gate5b_prompts.jsonl`), `gate5b.l_norm: 512` added identically to both; 6-key hardware-only diff preserved.
2. **Production high-lag async & colocate_async overlays**:
   - New `configs/gate5b_async_prod.yaml` (4x4090, 80 steps, `16×8`, seed=2026, max_prompt_length=4096, max_model_len=8192, locked sampling/LoRA/loss-aggregation/lr=1.0e-5, `l_norm=512`, `b_exec_enabled=false`, `trainer.v1.trainer_mode=separate_async`, explicit staleness/queue/rollout-vs-learner separation keys, `gate5b.target_staleness_min=8`, `gate5b.target_staleness_max=14`, and explicit `gate5b.arm_presets` for `arm2b (rsc_tis)`, `arm1 (dapo_tis)`, `arm2a (sfc_kl)`).
   - New `configs/gate5b_colocate_async.yaml` (20-step `colocate_async` system probe overlay sharing every locked contract invariant; differs only in colocate sleep/wake mode keys + `total_training_steps=20` + output labels).
   - `src/gate5b/p0_contracts.py`: added `validate_gate5b_locked_config()` fail-closed structural validator covering 01_CONTRACT §2 redlines (LoRA r/alpha/merge, 64-slot sampling, processed_logprobs, fused kernels, loss agg mode, KL switches, rollout correction, GVPO-TACA/plugin params, seed/prompt/model length, optimizer lr, `l_norm=512`, JSONL-only data paths).
3. **Self-contained verl bootstrap/validation**:
   - New `scripts/bootstrap_repro_env.py` (0 GPU-h portable; reads `docs/audit/environment.lock` via `tomllib` as single source of truth): `--check-env` (JSON audit of `verl`/`openenv`/`bfcl` profiles + exit code), `--print-install-commands` (exact pinned git clone/checkout + pip install commands, no machine paths), `--ensure-verl-readonly DEST` / `--ensure-openenv-readonly DEST` (shallow clone/fetch pinned commits; fail-closed exit 2 if DEST inside repo root or dirty).
   - `scripts/validate_verl_patch.py`: supports `--verl-dir`, `VERL_DIR` env, OR `--auto-checkout-dir DEST` (outside repo; delegates to bootstrap fail-closed), cross-checks pre-image hashes/commit against `environment.lock`, preserves exit 2 when no target env/check-structure, exact 4-file pre-image SHA256 + `git apply --check --whitespace=error`.
   - `scripts/colab_bootstrap_verl.sh`: explicit pinned HEAD checks for verl/OpenEnv, Python 3.12/vllm==0.35.0/ray/hydra/omegaconf/dev-shm checks, `bootstrap_repro_env.py --check-env --profile verl`, `sha256sum -c MANIFEST.sha256`, `validate_verl_patch.py`, patch apply, and `verify_openenv_e2e_1task.py --mode live_openenv` pre-flight option (`--openenv-preflight` / `GATE5B_RUN_OPENENV_PREFLIGHT=1`), zero Windows machine paths.
   - `scripts/drive_upload_bundle.py`: `--bundle gate5b` now includes new overlays, `bootstrap_repro_env.py`, `test_r3_config_algo.py`, and `docs/audit/environment.lock`; `--bundle step4_data` includes `bootstrap_repro_env.py` + `environment.lock`; Colab snippet path uses `/content/verl-9cd40aa` (no temp checkout literal).
4. **Tests**: new `tests/ds_audit/test_r3_config_algo.py` (raw CSV fail-closed, model path priority/local detection, async/colocate overlays contract invariants + negative validator cases, bootstrap lock single-source/refusal/no hardcoded temp paths, patch validator fail-closed).

**Updated file SHA256 (M5)**:

| Path | SHA256 |
|---|---|
| `configs/gate5b_colab.yaml` | `e605e283b6199ecc96b326764bd1de9fa9f16dc1f06f335d918c89d303bfed5e` |
| `configs/gate5b_autodl.yaml` | `39fd39b27bfb3e19500529c9048bdd13054acce679fd62646812a7cf85bec459` |
| `configs/gate5b_async_prod.yaml` | `612f53126a3ceb8ddf292ddc6283a106e1ca5bb527cd108c8c9e42adfd190111` |
| `configs/gate5b_colocate_async.yaml` | `a18ad3c8a91e2d0b0217a793f8f82ded2a8dc65a51751e3a5ab122343ece7ae6` |
| `src/gate5b/runner.py` | `128e80fce7efdfab0adfa098ee2ecdfe148b6f529e99e067369d7c883d4a7a12` |
| `src/gate5b/p0_contracts.py` | `85037739fcdf6fe18dd3b6b724edda32bda3403fdbde87e701885bed3fcdad98` |
| `scripts/validate_verl_patch.py` | `043a574fa538ba6b926357b341771bcf911bbe0c8fa8fd444cfea2f452773b4c` |
| `scripts/bootstrap_repro_env.py` | `3e8b935d742cbbb739351f24690b1021146b5fc1b16de48f4dc1a474416a0a5f` |
| `scripts/colab_bootstrap_verl.sh` | `52fb10be7c5eb26e32fb2b1518e15ab9d9960f5c54b6aeabbaded8cb4759488b` |
| `scripts/drive_upload_bundle.py` | `212644834758be7bc12f5d4600c78fcb27327d8e7ff26b4a1c8568c9c1822315` |
| `scripts/verl_gate5b_1step.py` | `a808eb912b733f3ce851267f27538fe544d9d60c015b4090df0aada9768a5999` |
| `scripts/verl_movement_gate_3step.py` | `09352bb977718720fda2e8d8dfd95bc0528e0d2f59f543d41ffbb92172b12d3b` |
| `scripts/gate5b_autodl_run.py` | `fd3d4f3b376e2bb08421f302e593a8255578535d48a078332460ad6db4d05753` |
| `tests/ds_audit/test_r3_config_algo.py` | `49cbd4621e3da07386c755e6f292cb9fb6727927a6279d5dd02b5a9fdc3351ff` |

**Verification (M5, verbatim)**:
- `python -m pytest tests/ds_audit/ -q` -> `74 passed in 120.11s (0:02:00)`
- `python scripts/validate_verl_patch.py --verl-dir "C:\Users\23899.THT\AppData\Local\Temp\verl-9cd40aa-readonly"` -> `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA` (exit 0)
- `python scripts/bootstrap_repro_env.py --print-install-commands` -> exit 0 (pinned commits/versions from `docs/audit/environment.lock`)
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_bundle_check_m5"` -> exit 0; `num_files=32`; `max_observed_file_bytes=154704 <= 583680`
- `python scripts/drive_upload_bundle.py --bundle step4_data --dry-run --out-dir "$env:TEMP\step4_bundle_check_m5"` -> exit 0; `num_files=18`; `max_observed_file_bytes=54510 <= 583680`
- `git status --short -- data/frozen` -> empty; temp `verl@9cd40aa` checkout status empty.

**Commit SHA**:
- `M5_sha`: `4118f057d5d834f70e490154128c2b27864b2979`

### 14.1 Gate 5b Engineering Closure R3 — M6 Exact Forward KL (`sc_d_kl_fwd_in`) for `sfc_kl` & Unify `l_norm=512` (2026-12-15)

**M6 changes**:
1. **Patch `verl/trainer/ppo/score_centering.py` (4-file patch still)**:
   - `score_centering_logits_processor` computes both exact in-support fp32 KL components: `p^S = torch.log_softmax(masked train_head_log_probs, dim=-1)` (masked fill outside support), `q = torch.log_softmax(rollout_topk_log_probs over support, dim=-1)` (exact normalized support distribution), `sc_d_kl_rev_in = D_KL(p^S || q)` (existing clamped log-ratio) and new differentiable `sc_d_kl_fwd_in = D_KL(q || p^S) = sum q * (log q - log p^S)`; both attached to `model_output` (same shape, `(1, N)`).
   - `score_centering_ppo_loss` snapshots `gate5b_model_output = dict(model_output)` BEFORE `ppo_loss` pops `sc_log_support_mass` from its shifted copy, then passes the snapshot containing BOTH `sc_d_kl_rev_in` and `sc_d_kl_fwd_in` (plus `sc_train_head_mass` and `sc_log_support_mass`) to `mount_support_guarded_kl(...)` whenever plugin env is enabled and either KL key exists.
   - New patch SHA256: `63b98293c60841fce0496e8a8809601b7f63c9c94e54a0f5a9c6ac169df26cb5` (17419 bytes, LF; applies cleanly to pinned `verl@9cd40aa`; all 4 patched files `py_compile` clean in isolated temp apply).
2. **`src/gate5b/rsc_tis.py`**:
   - Added `LOCKED_L_NORM: float = 512.0` (re-exported in `src/gate5b/__init__.py`); `compute_rsc_tis_loss(..., l_norm: float = LOCKED_L_NORM)` and `mount_support_guarded_kl(..., l_norm: float = LOCKED_L_NORM)` with fail-closed `_validate_l_norm()` (positive finite; bool/NaN/Inf/<=0 raise `ValueError`); removed dangerous `2048.0` default (zero `2048` literals left in `rsc_tis.py`).
   - Added `support_kl_in()` exact fp32 in-support KL helper (normalized q over support + renormalized p^S via `torch.log_softmax`): returns `d_kl_fwd_in = D_KL(q || p^S)` and `d_kl_rev_in = D_KL(p^S || q)`. `compute_rsc_tis_loss` `sfc_kl` branch now uses exact `D_KL(q || p^S) + (-log p_theta(S))` (no cross-entropy fallback) and logs `d_kl_fwd_in`/`d_kl_fwd_total`/`l_norm`.
   - Added Arm 2a schedule helpers `resolve_sfc_beta_0()` (`beta_0=0.08`; config `gate5b.sfc_beta_0` -> `GATE5B_SFC_BETA_0`), `resolve_effective_lag()` (arg -> config `gate5b.effective_lag` -> `GATE5B_EFFECTIVE_LAG` -> default 1.0), `sfc_effective_beta()` exact `beta_t = 1[e_t >= 1] * beta_0 / sqrt(e_t)`.
   - `mount_support_guarded_kl()` fail-closed requirements: `sfc_kl` requires exact `sc_d_kl_fwd_in` (raises `ValueError("gate5b fail-closed: sfc_kl requires exact sc_d_kl_fwd_in in model_output; refusing silent fallback to -log_support")`; `-log_support` fallback branch/metric completely removed); `rsc_tis` requires `sc_d_kl_rev_in` fail-closed; both require `sc_log_support_mass`. `sfc_kl` computes `kl_tok = sc_d_kl_fwd_in + (-log_support)` and `loss = pg_loss + beta_t * kl_loss`, logging `actor/gate5b_d_kl_fwd_in`, `actor/gate5b_d_kl_fwd_total`, `actor/gate5b_sfc_beta_0`, `actor/gate5b_sfc_effective_lag`, `actor/gate5b_sfc_beta_t`, `actor/gate5b_l_norm`, `actor/gate5b_loss_mode="sfc_kl"`, and evidence row with `fallback=False`; `rsc_tis` logs `actor/gate5b_d_kl_rev_in`, `actor/gate5b_loss_mode="rsc_tis"`; `dapo_tis` unchanged zero extra KL + forced-KL assertion.
   - `src/gate5b/p0_contracts.py`: locked config validator now imports `LOCKED_L_NORM` from `rsc_tis` (single source).
3. **Tests**:
   - `tests/ds_audit/test_r3_config_algo.py` added 4 M6 tests: exact math for `sc_d_kl_fwd_in` (`>=0`, zero iff `q==p^S`, exact direct fp32 sum, non-zero gradient w.r.t. train logits, exact Arm 2a total and `compute_rsc_tis_loss` sfc component), effective-lag schedule resolution/overrides, mount fail-closed negatives (sfc missing fwd, rsc missing rev, missing support mass, invalid l_norm), metrics/evidence assertions, `l_norm=512` signatures/AST/config invariants, patch hunk content + always-on compile check + optional full isolated temp apply/py_compile when `VERL_DIR`/`GATE5B_VERL_DIR` is set.
   - `tests/ds_audit/gate5b_smoke.py`: updated old multi-arm dispatch test (removed old `-log_support` fallback expectation; now expects fail-closed `ValueError`; sfc_kl beta_t = 0.08 at e=1; evidence row count 3 with all `fallback=False`).
   - All 4 overlays already lock `gate5b.l_norm: 512` (added in M5) and M6 test asserts this; `colab` vs `autodl` 6-key hardware-only diff stays green.

**Updated file SHA256 (M6)**:

| Path | SHA256 |
|---|---|
| `patches/verl_9cd40aa_gate5b.patch` | `63b98293c60841fce0496e8a8809601b7f63c9c94e54a0f5a9c6ac169df26cb5` |
| `src/gate5b/rsc_tis.py` | `881a4b4b959ea2797d1d8a6d72ae90e4122e12bf639f92e741277c5e7700c2ab` |
| `src/gate5b/p0_contracts.py` | `f2601bc40aaa657029828596207f27373417be24924162edaf885a1657d208e2` |
| `src/gate5b/__init__.py` | `5b0f9eae0db07f9c9a7a171fe18c1bf0e7ad1bdbb0456d4b855c4f94db44a9ac` |
| `tests/ds_audit/gate5b_smoke.py` | `13e9dbebe5da321b9e9713ab7953da12c0cb902496e23b8efe5709063c25f873` |
| `tests/ds_audit/test_r3_config_algo.py` | `847d84f5666031c31e1b294960c79b21e6ca3576dcdb5438bc62757896df2eca` |

**Verification (M6, verbatim)**:
- `python -m pytest tests/ds_audit/ -v` -> `78 passed in 120.81s (0:02:00)`
- `$env:VERL_DIR=<locked verl checkout>; python -m pytest tests/ds_audit/test_r3_config_algo.py::test_patch_score_centering_forward_kl_hunk_and_py_compile -v` -> `1 passed in 5.44s` (full isolated temp apply + `py_compile` branch)
- Isolated temp apply (`git apply --whitespace=error`) of `patches/verl_9cd40aa_gate5b.patch` + `python -m py_compile` on all 4 patched files -> exit 0; patched `score_centering.py` contains `sc_d_kl_fwd_in`, `gate5b_model_output`, `torch.log_softmax`
- `python scripts/validate_verl_patch.py --verl-dir "C:\Users\23899.THT\AppData\Local\Temp\verl-9cd40aa-readonly"` -> `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA` (exit 0; score_centering hunks=6 +108/-1)
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_bundle_check_r3"` -> exit 0; `num_files=32`; `max_observed_file_bytes=154923 <= 583680`
- `python scripts/drive_upload_bundle.py --bundle step4_data --dry-run --out-dir "$env:TEMP\step4_bundle_check_r3"` -> exit 0; `num_files=18`; `max_observed_file_bytes=54540 <= 583680`
- `python scripts/bootstrap_repro_env.py --print-install-commands` -> exit 0 (`bootstrap_print_exit=0`; 5638 bytes)
- `git status --short -- data/frozen` -> empty; temp `verl@9cd40aa` checkout `git status --short` empty, HEAD `9cd40aac10c2412ddb31fcc1728a14d0501e83a4`

**Commit SHAs**:
- `M5_sha`: `4118f057d5d834f70e490154128c2b27864b2979`
- `M6_sha`: `36afd84969ec93a12c240d78bb9474ad783f28a4`

## 15. Tiny Pre-Upload Hotfix — Nested Ancestor Folders & Optional Parent Folder (2026-12-15, TASK-G5B-M8a)

**M8a changes**:
1. `scripts/drive_upload_bundle.py::build_plan()`: expand every ancestor prefix for each nested relpath (`docs`, `docs/audit`, `src`, `src/gate5b`, `tests`, `tests/ds_audit`, ...), sorted top-down by `(s.count("/"), s)` so every parent directory precedes all children; fixes live `DriveUploadError: missing parent docs for docs/audit` after the immutable folder was created.
2. `scripts/drive_upload_bundle.py`: added optional `--parent-folder <name_or_id>` (default `None` = Drive `root`, backward compatible). Existing root name resolves to its existing ID (or creates the named root folder if absent); ID-like token is used directly without duplicate creation; `local_to_colab` is ensured inside that parent folder. Records `"drive_parent_folder"` in `upload_manifest.json` and `upload_receipt.json` (receipt includes `files` with all per-file `drive_file_id`s) and reflects the parent in `bundle_id` / `colab_apply_snippet.sh`.
3. `scripts/drive_upload_bundle.py`: `_ensure_drive_root` and parent resolution now use paginated `_list_folder` (instead of single-page `--limit 50`), so Drive root entries beyond 50 items (e.g. `AsyncMCP-RL` or existing `local_to_colab`) are never missed or duplicated.
4. `tests/ds_audit/gate5b_smoke.py`: new `test_drive_upload_bundle_nested_ancestor_folders_and_mocked_live_upload` covering ancestor order, paginated root >50 items, full 32-file `gate5b` mocked `execute_live_upload()` for default root and `--parent-folder AsyncMCP-RL`, every `mkdir` parent-before-child, all 32 files + `MANIFEST.sha256` + `upload_manifest.json` uploaded to exact subfolder IDs, 32 non-null `drive_file_id`s in `upload_manifest.json` + `upload_receipt.json`, and CLI dry-run snippet reflection.

**Updated file SHA256（M8a）**:

| Path | SHA256 |
|---|---|
| `scripts/drive_upload_bundle.py` | `9b122725ffcc42b3e13f76801a1d78a9d2e95244b4f64fcf61915c54fe41a295` |
| `tests/ds_audit/gate5b_smoke.py` | `7227e29d41526a54e79f28c1131dd6f27b952fee0fcfc0a627816d6b1f2c82cd` |

**Verification (verbatim)**:
- `python -m py_compile scripts/drive_upload_bundle.py tests/ds_audit/gate5b_smoke.py` -> exit 0
- `python -m pytest tests/ds_audit/ -v` -> `79 passed in 120.35s (0:02:00)`
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_bundle_check_m8a"` -> exit 0; `num_files=32`; `max_observed_file_bytes=169163 <= 583680`; `drive_parent_folder=null`
- `python scripts/drive_upload_bundle.py --bundle step4_data --dry-run --out-dir "$env:TEMP\step4_bundle_check_m8a"` -> exit 0; `num_files=18`; `max_observed_file_bytes=54540 <= 583680`; `drive_parent_folder=null`
- `git status --short -- data/frozen` -> 空 (exit 0); zero live `orca drive` upload / zero GPU-h.

### 15.1 Tiny Hotfix — `_extract_id` Real `orca drive` Schema & Distinct-ID Fail-Closed Guard (2026-12-15, TASK-G5B-M8b)

**M8b changes**:
1. `scripts/drive_upload_bundle.py::_extract_id(result, *, forbidden_ids=None)`: real `orca drive` returns `result["file"]["id"]` as the NEW object ID while `result["folder"]["id"]` is the PARENT folder ID. Extraction order is now `file.id` -> top-level `id` -> legacy `folder.id` fallback only; any extracted ID in `forbidden_ids` fails closed with `DriveUploadError("orca drive returned parent/forbidden id ... instead of newly created object id")`.
2. `scripts/drive_upload_bundle.py`: `_mkdir_drive_folder()` passes `forbidden_ids={parent}` whenever `parent != "root"`; leaf/subfolder `mkdir` and every `upload` (bundle files + `MANIFEST.sha256` + `upload_manifest.json`) pass parent/ancestor/folder IDs as forbidden. Added `_assert_distinct_drive_ids()` called before writing `upload_manifest.json` and before writing `upload_receipt.json`: created folder IDs must be non-empty/pairwise distinct/distinct from `root_id` and resolved parent ID, all N+2 uploaded file IDs (`N` files + `manifest_drive_file_id` + `upload_manifest_drive_file_id`) must be non-empty, pairwise distinct (`len(set) == len(entries) + 2`), and disjoint from every folder ID; any violation raises `DriveUploadError`.
3. `tests/ds_audit/gate5b_smoke.py`: `test_drive_upload_bundle_nested_ancestor_folders_and_mocked_live_upload` mocked `_drive_json` now returns real `orca drive` shape (`file.id` = new object, `folder.id` = parent) for both `mkdir` and `upload`; asserts `_extract_id` priority/fallback, all 32 files land in exact nested folders + root target for `pyproject.toml`/`pytest.ini`/`MANIFEST.sha256`/`upload_manifest.json`, all 34 uploaded IDs pairwise distinct and disjoint from all folder IDs; adds fail-closed negatives for parent-ID alias in `mkdir` and duplicate upload IDs (no `upload_receipt.json` written).

**Updated file SHA256（M8b）**:

| Path | SHA256 |
|---|---|
| `scripts/drive_upload_bundle.py` | `50f21f7aaf4d819cadd8fca4e2fbbb5f9713d38d958c46c3f4afb91d55b91e2c` |
| `tests/ds_audit/gate5b_smoke.py` | `c8bf2478064b968a6b4f379064394f509bf4c72843ea94febc0fb75b65625f3d` |

**Verification (verbatim)**:
- `python -m py_compile scripts/drive_upload_bundle.py tests/ds_audit/gate5b_smoke.py` -> exit 0
- `python -m pytest tests/ds_audit/gate5b_smoke.py -k "drive_upload_bundle" -v` -> `2 passed, 53 deselected in 7.95s`
- `python -m pytest tests/ds_audit/ -v` -> `79 passed in 120.58s (0:02:00)`
- `python scripts/drive_upload_bundle.py --bundle gate5b --parent-folder "AsyncMCP-RL" --tag stageA_r1 --dry-run --out-dir "$env:TEMP\gate5b_bundle_check_m8b"` -> exit 0; `ok=true`; `num_files=32`; `max_observed_file_bytes=178780 <= 583680`; `bundle_id=AsyncMCP-RL/local_to_colab/2026-12-14_2114_4de75a5_stageA_r1`; `manifest_sha256=f2cf672188323e3b81ac9acb7b477155122ecb9595055a2ae59ab0a10b9133b9`
- `git status --short -- data/frozen` -> empty (exit 0); zero live `orca drive` mutation / zero GPU-h.

## 16. M9 Code Repair — Fail-Closed Evidence, Runtime Classification, Config/Pool/Env Hardening (2026-12-15)

**Commit SHA**: `M9_sha: 88ffb46234a42e10d4629f7099eba9e4160e2a84` (`fix(gate5b): M9 fail-closed evidence, runtime classification, and env/config hardening`)

**M9 changes (code-only maintenance; Base eval track untouched)**:
1. **Fail-closed evidence (`P0-2`)**: `gate5b_adv_est` now rejects missing turn records unless explicit `allow_generic_fallback=True` (unit diagnostic only); `verl_gate5b_1step` removes reward-counter fallback, requires `tool_records_total > 0` == `awm_tool_calls_total`, validates trajectory/gate5b_traj consistency + adv-hook num_records/finite/kept-or-degenerate, records `seed`/all seed fields and arm preset/loss mode in `config`; `reward.compute_score` fails closed on missing/invalid `gate5b_traj`; stale `_runtime_evidence` streams are reset before launch and pre-existing adapter candidates are excluded by mtime; adapter config requires real weight files.
2. **Stage B / movement (`P0-3`)**: `gate5b_autodl_run` removes hardcoded `stage_b_1step.ok`/`nccl_ok`/`weight_sync_ok` and 0.0 telemetry defaults; requires real metrics (`nccl_ok`, `weight_sync_ok`, `kv_blocks > 0`, `8 <= staleness_age <= 14`, `kl_0 > 0`, 4 GPUs/FSDP=4) and uses separate 1-step/10-step evidence dirs; `verl_movement_gate_3step` requires adapter weight files and records weight SHA256; `telemetry.write_sha256_manifest` covers `.safetensors/.bin/.pt/.pth/.ckpt/.npy/.npz` weights.
3. **Gate 7 / cleaning / contracts (`P0-4`/`P1-6`/`P1-7`)**: `audit_gate7_reproducible` explicitly outputs `null_action_fp_count=1387`, `verifier_error_count=2`, `malformed_short_task_count=1`, reclassifies malformed `Ident` out of old clean list -> unique clean `6,760 = 6,104 + 656` (partition sum `8,150`), and `clean_awm_stage12` summary includes malformed in `stage2_tasks_checked` accounting; `assert_topk_contract` uses the same `1e-6` tolerance as evaluator; `compose_verl_config` preserves Hydra interpolations until after overlay/overrides (fixes `prompt_length=512` freeze), propagates seed `2026` to all actor/ref/critic/reward seed paths, requires data files to exist, and wires `gate5b.arm_presets` into composed config + runtime env (`GATE5B_LOSS_MODE`/`GATE5B_SFC_BETA_0`/`GATE5B_EFFECTIVE_LAG`/`GATE5B_L_NORM`).
4. **Runtime patch / env / boundary**: patch `score_centering_ppo_loss` passes runtime loss_mode/l_norm/effective_lag/sfc_beta_0 env values to `mount_support_guarded_kl` (works even when verl passes `ActorConfig`); `mount_support_guarded_kl` no longer silently skips KL on import failure (explicit `GATE5B_ALLOW_TEST_FALLBACK=1` only); `reward.py` standalone file-path import fallback; `classify_tool_error`/`AWMEnvClient` preserve real HTTP 400/404/422 -> `http_4xx` and HTTP 500 -> `http_500_app` (only 502/503/504/transport -> `infra_5xx`); official in-process env discovers DB path or propagates DB hashes/`ever_mutated_db`; boundary `tool_missing` removes+blocks a real mutating tool from runtime schema; list_tools failure/empty fails closed; prompt cap `3840` deterministic Hermes schema compaction + overflow fail-closed; `max_assistant_turns=8` aligned config/class; `awm_agent_loop` emits `arm0_messages` (tool observations wrapped `<tool_response>`) for SFT; new `scripts/awm_env_server.py` (DEC-008 HTTP server wrapping official OpenEnv, `/reset/list_tools/call_tool/verify/verify_and_close/done/close/health`, tmp under shm, correct status classes), started by `colab_bootstrap_verl.sh` when no external URL; new `scripts/export_arm0_messages.py` and `scripts/merge_pool_outcomes.py`; `pool_builder` prevents cross-track `(scenario,task_idx)` / identical-text duplicates and puts `boundary_spec` into `extra_info`; `bootstrap_repro_env.py` accepts compatible local build tags such as `flash-attn 2.8.3+cu130torch2.14`.
5. **Tests**: new `tests/ds_audit/test_m9_repair.py` (12 regressions: HTTP 400/500 classification, official DB hash/boundary removal, prompt cap/compaction/overflow, list_tools fail-closed, Hydra interpolation+seed+arm preset, AutoDL telemetry gates+manifest weights, flash-attn local tag, outcome merge/Arm0 export, cross-track duplicates, server help/compile, topk tolerance); updated M1/M2/M4/M6 tests for strict evidence and weight files.

**Updated file SHA256 (M9)**:
| Path | SHA256 |
|---|---|
| `patches/verl_9cd40aa_gate5b.patch` | `d58df98b0a6b975b9d246f9b63737797275597edc3945bbd60728399bd21eb5a` |
| `configs/gate5b_agent_loop.yaml` | `72deaca523bf516d769193f054933662d7fd6ef8edad191d6231d925a0bccd57` |
| `src/gate5b/awm_agent_loop.py` | `1f91d0f02aff70de984b14f515f030e3e422150d55bbba593bcc04b885c86537` |
| `src/gate5b/env_adapter.py` | `6100379727d53d8fe7f1d1a5243db67bb60ad396c3801711067063d52309d35e` |
| `src/gate5b/reward.py` | `d2fa16408ad0db7d953232739aa1e5409bdbd5a23d74cc52b1dfb2c6a342b615` |
| `src/gate5b/gvpo_taca.py` | `98d91bd3469ec9cca47c9d2c505a491c4a30bff372d0d8ff3afad4fb745eb453` |
| `src/gate5b/runner.py` | `c20acf8e630f015c474f90aea898fb7925e8fd1dba523a5cc1a3e44a7d20f184` |
| `src/gate5b/p0_contracts.py` | `9e7789b42f64cab9892e60c3a06fe6b39c7c5486c43c68637b84ce091e34840c` |
| `src/gate5b/rsc_tis.py` | `520cb3b045ed04e450019232ed5d0feedd45329b728746152ebfe0fdbca366b3` |
| `src/gate5b/pool_builder.py` | `8a1b82cd707bef57747bd4b242423673ce082fd22f63c399b8128d7a3bfd06ae` |
| `scripts/verl_gate5b_1step.py` | `8f5c48a16029037bd6be53de48ede2caba29bdab3f5406bd18f218e0d24c0556` |
| `scripts/gate5b_autodl_run.py` | `8618c327963c32ebaf1277d747400eead2cf2fcfc7df5429c0123362fae20948` |
| `scripts/verl_movement_gate_3step.py` | `3d46d4ff18de8c36bc669b32db9867564ee9ca44c7f9445c5716f1587f911968` |
| `scripts/audit_gate7_reproducible.py` | `a512cb2a7b7d6885976e5dbb03a82e4d403b4ddc233829e60353c0a1a48f8a5d` |
| `scripts/clean_awm_stage12.py` | `875057da28889db4a4c6c2400a4cd952ab4a61c7f033dd3572eaad3a1d03b8b8` |
| `scripts/bootstrap_repro_env.py` | `b7a1ba6b11c36da1640e926ea743e57357c69baae95a336361c5d796c125017a` |
| `scripts/awm_env_server.py` | `5b78f417610ff882f4b60ffdbb0cbb0cfd8afffcad5e9af1d9126009086b024f` |
| `scripts/colab_bootstrap_verl.sh` | `db18e71c7ee8deb72c50679a6d2c2d5def8cfe6ffd96f2fbaae0e95492d4dfe7` |
| `scripts/eval_arm0_gates.py` | `fd8366ddefd3ae5856faed97a00bb2003c357fb45a4ee76d58f6680c963a8d2f` |
| `tests/ds_audit/test_m9_repair.py` | `bb302d84adc44a18a39eb9e752e5991e20a6c17977dc3b10be48adbcda9a415d` |
| `docs/impl_notes/runs/gate7_audit/evidence/gate7_repro_audit.json` | `0b7e4021914618a2b0d36afe9ec7f304595c783a6c35ced34cebd49bc56c50fb` |
| `docs/impl_notes/runs/gate7_audit/evidence/MANIFEST.sha256` | `86888037634486e239ef02532d13bb5563f4004bbebf8054639bd32c410650d1` |

**Verification (M9, verbatim)**:
- `python -m pytest tests/ds_audit/ -q -p no:cacheprovider` -> `91 passed in 148.48s`
- `python scripts/validate_verl_patch.py --verl-dir <locked verl@9cd40aa>` -> `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA` (`score_centering.py` hunks=6 +112/-1)
- `python scripts/audit_gate7_reproducible.py --out-dir docs/impl_notes/runs/gate7_audit/evidence` -> `ok=true`, `unique_clean_tasks=6760`, `null_action_fp=1387`, `verifier_errors=2`, `malformed_short_tasks=1`, manifest verify ok count=2
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_bundle_check_m9"` -> exit 0; `num_files=33`; `max_observed_file_bytes=185143 <= 583680`
- `python scripts/drive_upload_bundle.py --bundle step4_data --dry-run --out-dir "$env:TEMP\step4_bundle_check_m9"` -> exit 0; `num_files=20`; `max_observed_file_bytes=57111 <= 583680`
- `python scripts/bootstrap_repro_env.py --print-install-commands` -> exit 0; `git status --short -- data/frozen` -> empty; zero GPU / zero live Drive mutation / Base eval track untouched.

## 17. 问题7＋ 修复 — N1–N8 证据/边界/短周期 LR/运行时闭环（2026-12-15）

**Commit SHA**: `M10_sha: b02beec35a577d8fc3d9586f30b64da0c5f3937a`（`fix(gate5b): close 问题7+ N1-N8 evidence, boundary, LR and runtime gaps`）

**修复对照（问题7＋ N1–N8）**：
1. **N1（优势 Hook 旧轨迹优先）**：`register._extract_records_from_extra_items` 改为优先读取 `reward_extra_info["gate5b_traj"]`（reward 同步后的 Track B `+0.5/-1.0` 与 `had_hallucinated_tool` 覆盖），仅在缺失时回退 top-level `gate5b_traj`；新增双键值不同 + 边界组优势 `±0.75/kept_groups=1` 回归。
2. **N2（Track B 全 transcript 关键词匹配）**：`reward.compute_score` 边界分支只评分权威 `gate5b_traj["final_answer"]`（无 traj 的显式 legacy 单元测试才回退 `solution_str`），并记录 `boundary_answer_source`；新增“工具观测/参数含关键词但最终答案 `Done.` → `-1.0`”与真实最终拒答 → `+0.5` 回归。
3. **N3（短周期 warmup=5 导致 LR=0/不足）**：`verl_gate5b_1step` / `verl_movement_gate_3step` 的 overrides 显式设置 `optim.lr=1e-5, lr_warmup_steps=0, lr_scheduler_type="constant"`；两个 runner 持久化 `verl_run.log`，从实际输出解析 `lr` metrics 写入 evidence/meta：1-step 校验 `actual_lr_values` 全为 `1e-5`，3-step 校验至少 3 个 optimizer LR 且全为 `1e-5`，否则 `CONTRACT_VIOLATION_ACTUAL_LR`；Stage B 1-step 也设零 warmup/constant。
4. **N4（边界数据未接 verl 输入链路）**：
   - `runner.export_pool_to_verl_jsonl()` / `prepare_pool_prompt_jsonl()`（别名 `export_verl_prompt_jsonl`）将 `pool_prod_2000.jsonl` / `candidates.jsonl` 转为 verl JSONL，保留 `boundary_mode/boundary_spec/task_variant/awm_env_spec/verifier_spec`、不默认丢弃 `num_tools>42` heavy bucket，并记录 `source_jsonl_sha256` / `source_csv_sha256`；`prepare_gate5b_prompt_jsonl(..., source_jsonl= / pool_jsonl=)` 委托该转换器；CSV smoke 路径支持 `include_boundary=True` 生成三子类边界提示；`scripts/build_prod_pool_2000.py` 新增 `--export-verl` CLI；三个 runner 新增 `--pool-jsonl` / `--max-num-tools` / `--no-boundary` 与来源 SHA  provenance；`pool_builder` 输出补齐 `awm_env_spec/verifier_spec/task_variant`。
   - `AWMEnvClient.reset` payload 传入 `boundary_spec`、`task_variant`/`task`、可选 `tools`；`awm_env_server.py` `/reset` 应用 `task_variant`（不被 base task 覆盖）、`tool_missing` 真实工具移除/阻断、可选工具过滤，并在 reset 返回过滤后的真实 tools；`AWMMCPAgentLoop` 传递 task variant 且边界模式不被环境 base task 覆盖。
5. **N5（`filter_groups.metric=r_task` 小数据无界重采样）**：三个 runner 增加硬墙钟 watchdog `--timeout-seconds`（超时杀进程树/记录 `watchdog_timeout`/返回 `124`，避免无限烧 GPU）；`run_logged_command` 持久化完整日志；`extract_filter_group_metrics_from_log` 解析 `training/filter_groups/evicted_samples` / `discarded_surplus_samples` / rollout failure evicted，写入 1-step `evidence.json`、3-step `movement_verdict.json` 与 `meta.json`（无 evicted key 的 trainer step 推断实际 `0`）。
6. **N6（证据流按 prompt uid 覆盖）**：`AWMMCPAgentLoop` 增加 rollout 级 `evidence_uid=f"{prompt_id}::{traj_id}"`；`reward._extract_uid` 优先 `evidence_uid` 并派生 `prompt_id::traj_id`（不以 prompt 级 `uid` 作唯一键）；reward evidence 同步写 `evidence_uid/trajectory_key`；`p0_contracts.route_trajectory_partitions` 与 `assemble_1step_evidence` 对重复 uid 以 `prompt_id::traj_id`/序号消歧，不覆盖 finished 记录。
7. **N7（真实 verl 构造错误被静默降级）**：`AWMMCPAgentLoop` 在 `_VerlAgentLoopOutput` 存在时不再 `except Exception` 回退 `SimpleNamespace`，`AgentLoopMetrics`/`AgentLoopOutput` 构造异常直接抛出；新增 fake-real output 注入回归（失败传播 + 成功返回输出对象）。
8. **N8（多臂 loss mode 配置未达 ActorConfig）**：`gate5b_colab.yaml` / `gate5b_autodl.yaml` 补齐与生产 overlay 一致的 `loss_mode: rsc_tis, sfc_beta_0: 0.08, effective_lag: 1.0, arm_presets{arm2b,arm1,arm2a}`；四份 overlay 均显式 `effective_lag`；`apply_arm_preset` + `gate5b_runtime_env` 已闭环 `GATE5B_LOSS_MODE/BETA/LAMBDA_LEAK/TIS_CAP/L_NORM/SFC_BETA_0/EFFECTIVE_LAG` 注入 Ray runtime_env；新增三臂 preset + Colab arm1 compose/env 回归。

**Updated file SHA256（M10）**:
| Path | SHA256 |
|---|---|
| `configs/gate5b_colab.yaml` | `7ce9384ed0c5b837066c6ef68ff50473da90624b3a6d3197b7ea89643935eca1` |
| `configs/gate5b_autodl.yaml` | `3d4b6d149962b5f019ad01c6b4be18c428c54e94ac3fe014cebb433caf0e1fd9` |
| `configs/gate5b_async_prod.yaml` | `8907da871dc492801c0281ad255b3c4ecad9065450a230a94508051dc1b2abf7` |
| `configs/gate5b_colocate_async.yaml` | `783536d5e4cf78531f4c4eb092435a1c5b856afdb3fbd2f616c505488bb46663` |
| `src/gate5b/register.py` | `3db038a5567e8c9832a59d846f2cfbf8381ba27188f5fa7f1dea5def7761e94c` |
| `src/gate5b/reward.py` | `1a7d4682a67072012e76ff5128821f429f68988c26a8e34b6001dc8d633c348a` |
| `src/gate5b/runner.py` | `183e583f7f088645744d25770f7b9ccb004abfd7614846a30eb05d3a1162ff0f` |
| `src/gate5b/awm_agent_loop.py` | `bd0c264e38584c2a51baf007b3aa5839206860059c16fbe082f2cae50b3d05d7` |
| `src/gate5b/env_adapter.py` | `ad47592f53e43bf1006990af6cb20908142d19f3b3c2bd927244d282eac17850` |
| `src/gate5b/p0_contracts.py` | `f5fc309dfcb38d54ec7bfa676fab52655ff5fb1a50a23052bef439c037376c05` |
| `src/gate5b/pool_builder.py` | `a732e63779cc3c3de9a923f59576dcb279a59ac41901973fd2b602f392d7223d` |
| `scripts/verl_gate5b_1step.py` | `d8e7a359b8d431c66b79f654218e44f0b12795f6a45f46983b09931446e9df2f` |
| `scripts/verl_movement_gate_3step.py` | `babf4be3f0e3632434cd573926bb22c4b016fb91cef5e8957a9b2e1a2afb9371` |
| `scripts/gate5b_autodl_run.py` | `dbfb3b7d12a0d716c4da1f7ff0feaa7f253bd541d7c4f9db75685da7673121e2` |
| `scripts/awm_env_server.py` | `c62f27b1319bc0ba277cb7d19fb13a51eb2ad1580b824343c3da6c548526b1fc` |
| `scripts/build_prod_pool_2000.py` | `24376672ed8b7db0de67eab3b8cf5c1b80d7143aec2130cd8e4b062dbe27e715` |
| `scripts/drive_upload_bundle.py` | `803e6b64a1ad9ef494cf6fcc8916cc106c77e9da4fa0ec55f29235488a960d24` |
| `tests/ds_audit/gate5b_smoke.py` | `bc058c4f27c731cea3513941f3abcb7fb8056dcafd0b9e21b3addc76418b170a` |
| `tests/ds_audit/test_question7_repair.py` | `bf295e4df01c50aa40eb08cda02c4d337bc258e1fd5af6707793eacfeb851dfa` |

**Verification (M10, verbatim)**:
- `python -m pytest tests/ds_audit/ -q -p no:cacheprovider` -> `100 passed in 198.28s`
- `python scripts/validate_verl_patch.py --verl-dir <locked verl@9cd40aa>` -> `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`（patch 未改动，SHA `d58df98b...`）
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_bundle_check_q7"` -> exit 0; `num_files=33`; `max_observed_file_bytes=185635 <= 583680`
- `python scripts/drive_upload_bundle.py --bundle step4_data --dry-run --out-dir "$env:TEMP\step4_bundle_check_q7"` -> exit 0; `num_files=21`; `max_observed_file_bytes=59177 <= 583680`
- `git status --short -- data/frozen` -> empty; 本地零 GPU 训练（训练留待 Colab/AutoDL GPU 环境执行）；Base eval 轨文件保持未提交。**说明**：N5/N7 已通过离线 watchdog/真实 `AgentLoopOutput` 构造路径回归，真实 GPU Stage A 的 dropped groups 与 lr metrics 证据待 Colab/AutoDL 运行落盘。文档收口：`docs/impl_notes/PLAN-gate5b-verl.md` 已归档至 `docs/archive/2026-12-15/PLAN-gate5b-verl.md`（旧计划由 `CHANGESET-gate5b.md` §17 与当前代码取代）。

## 18. 追问 R1/R3 修复 — Stage-B 真实 NCCL/weight-sync 探测 + CSV boundary 摘要（2026-12-15）

**Commit SHA**: `R1R3_sha: dd7f3c4276e59b0576d981840e35b923795d496b`（`fix(gate5b): add real Stage-B NCCL/weight-sync probe and CSV boundary summary`）

**修复对照**：
1. **R1（Stage-B `nccl_ok` / `weight_sync_ok` 无真实生产者）**：
   - `scripts/gate5b_autodl_run.py` 新增 `--probe-worker` 模式（由 `torch.distributed.run --nproc_per_node 4` 启动）及 `build_stageb_probe_cmd()` / `run_probe_worker()` / `run_stageb_probe()`：4 卡 NCCL `all_reduce(SUM)` 校验跨卡 collective（`nccl_ok`），rank0 -> 全 rank 权重张量 `broadcast` + 校验和/全 rank 一致性校验（`weight_sync_ok`），rank0 落盘 `stage_b_probe.json`（`schema_version=gate5b_stageb_probe_v1`, `backend=nccl`, `world_size=4`, `rank_count=4`, per-rank 明细、GPU 名、SHA 元数据）。
   - `Gate 5b-AutoDL` 1-step 成功后先执行该真实探测（或通过 `--stage-b-probe-json <independent_artifact.json>` 注入独立测量 artifact；校验 schema/backend/world_size/rank_count/per-rank 一致性并复制到 `<out_dir>/stage_b_probe.json`）；探测失败 fail-closed 返回 7，不进入 10-step。`assemble_autodl_report(..., stage_b_probe_path=...)` 优先从真实 artifact 读取 `nccl_ok`/`weight_sync_ok` 并写入 `stage_b_1step.probe{artifact_path,artifact_sha256,...}` 与 `probe_verified`，不再依赖测试手工注入 `stage_b_metrics`。
2. **R3（frozen CSV boundary smoke 摘要字段缺失）**：`prepare_gate5b_prompt_jsonl()` 返回摘要补齐 `include_boundary` / `num_normal` / `num_boundary` / `boundary_subclass_counts`（三子类计数）；Stage A/B runner 的 `meta.json` `data_boundary_subclass_counts` 不再为 `None`。
3. **Tests**：新增 `tests/ds_audit/test_r1_r3_repair.py`（artifact 校验/负例、out_dir 自动发现与显式 `stage_b_probe_path` 注入、真实探测 producer 编排与缺失 artifact fail-closed、CLI 参数/worker 守护、CSV 5 normal + 3 boundary 摘要字段）。

**Updated file SHA256（R1/R3）**:
| Path | SHA256 |
|---|---|
| `scripts/gate5b_autodl_run.py` | `2bcbf593fec8cb5177ce9168c57f4256795fafc94413a0c9a5e47bd074a0bcd1` |
| `src/gate5b/runner.py` | `87f1daa239cea15e49e53a68dc463d8b36acccf3849cd344065e07694520559e` |
| `tests/ds_audit/test_r1_r3_repair.py` | `b78b4c5dc60e0c6e1f6e22c8c760075b1a6ae3cf1279002fbe416fc30530b583` |

**Verification (R1/R3, verbatim)**:
- `python -m pytest tests/ds_audit/ -q -p no:cacheprovider` -> `103 passed in 178.10s`
- `python scripts/validate_verl_patch.py --verl-dir <locked verl@9cd40aa>` -> `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`
- `python scripts/drive_upload_bundle.py --bundle gate5b --dry-run --out-dir "$env:TEMP\gate5b_bundle_check_r1r3"` -> exit 0; `num_files=33`; `max_observed_file_bytes=185635 <= 583680`
- 本地无 GPU：producer 的真实 4×4090 NCCL/weight-broadcast 执行待 AutoDL 运行；离线测试覆盖 artifact 校验/注入/编排与 fail-closed 路径。Base eval 轨文件保持未提交。

