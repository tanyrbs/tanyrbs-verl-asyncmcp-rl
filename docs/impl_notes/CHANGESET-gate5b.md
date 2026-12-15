# CHANGESET-gate5b — P0 修复（2026-12-15）

> Owner: DS / anti 验收 | Code Commit: `9b7fed68b2c50f965b18c4547a89c347be154e48`  
> 历史全量变更记录已归档：[docs/archive/2026-12-15/CHANGESET-gate5b_history_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/archive/2026-12-15/CHANGESET-gate5b_history_2026-12-15.md)  
> 现行审计：[docs/audit/gate5b_p0_2026-12-15.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/audit/gate5b_p0_2026-12-15.md)

---

## 1. 变更摘要

| Item | Files | 修复 |
| :--- | :--- | :--- |
| P0-1 官方 infra/verifier 分类 | `src/gate5b/reward.py`, `scripts/awm_env_server.py`, `src/gate5b/env_adapter.py`, `src/gate5b/awm_agent_loop.py` | 官方 `no_verifier` / `judge_error`（含仅 `{"error": ...}`）/ `server_error` / `timeout` / `verifier_error` 及工具 `server_error` 统一归 `infra_5xx` → `failure_keys`，绝不产生 `-1.0` finished 样本 |
| P0-2 boundary 双重过滤 | `src/gate5b/env_adapter.py` | 服务端已应用 `tool_missing` 后，client 采用服务端 `blocked_tools`/`missing_tools` 权威集合，不再从剩余 mutating 工具二次删选 |
| P0-3 SQLite `/dev/shm` 与清理 | `scripts/awm_env_server.py`, `scripts/colab_bootstrap_verl.sh`, `src/gate5b/env_adapter.py`, `src/gate5b/p0_contracts.py` | 官方 tempdir 绑定 shm root；返回真实 `sqlite_dir`；清理/检查覆盖 `openenv_awm_*`；`/verify_and_close` 真关闭并清理 session |
| P0-4 Stage B 遥测 producer | `scripts/gate5b_autodl_run.py`, `src/gate5b/runner.py`, `src/gate5b/rsc_tis.py` | 4 卡 torchrun NCCL/权重广播探测；真实 verl/vLLM 日志解析 `staleness_age`/`kv_blocks`/`peak_vram_gib`；10 步门禁用 `gate5b_async_prod.yaml` 高滞后 async overlay；删除手工 `GATE5B_*` 遥测环境变量路径 |

## 2. 关键不变量

- `P0-1`：`classify_tool_error` / `parse_verify_outcome` / `classify_verify_dump` 单一口径；`compute_score` 对 infra 返回 `infra_5xx=True` 且无 `r_task`；`route_trajectory_partitions` 只入 `failure_keys`。
- `P0-2`：服务端 `blocked_tools == boundary_spec.missing_tools`；client `tools` 与 server 过滤后一致，无二次删选。
- `P0-3`：`sqlite_dir` 位于 shm root 且为真实 `openenv_awm_*` 目录；`/verify_and_close` 后 session 从 server 移除且目录已清理。
- `P0-4`：`assemble_autodl_report` 不读取 `GATE5B_STALENESS_AGE`/`GATE5B_KL_0`/`GATE5B_KV_BLOCKS`/`GATE5B_PEAK_VRAM_GIB`；缺失证据保持缺失并 fail-closed；`stage_b_probe.json` + `stage_b_telemetry.json` 落盘 SHA。

## 3. 修改文件 SHA256

| Path | SHA256 |
|---|---|
| `scripts/awm_env_server.py` | `f71d282a422a03422ef6609c48d4f99ea494e6429fc4162eaa061520f0a6917a` |
| `scripts/colab_bootstrap_verl.sh` | `0237d51e14eee9340c655b73bfde2a64a96d4b4834f8a0114b4dadf2902f2147` |
| `scripts/gate5b_autodl_run.py` | `591b08907af81137daa189d2c8fc87a4ea09bf3353e04f05a1941773b0351907` |
| `src/gate5b/awm_agent_loop.py` | `bf41b7cf2eec53b1392e626556ee338f627173283154cb20821700ca2e5cf68d` |
| `src/gate5b/env_adapter.py` | `d20d834d9e39f9d1e97ad4568eb5ad82117643d207dd4c2a96107322752e79ab` |
| `src/gate5b/p0_contracts.py` | `30873171bc46ede4edd67fb03d08339d8ca6891f6df3ecf91b36f0b3021c1335` |
| `src/gate5b/reward.py` | `a7344322f9c97ae85650ed125778cd80673703405f2660f7d3d4cf25be30c5ac` |
| `src/gate5b/rsc_tis.py` | `45a05d979de75b2c4a82f8487306bb7ff5adb66c37e9416e1aac29d28e00a5e7` |
| `src/gate5b/runner.py` | `4cea44450881617888dfed7aa57d20f774bf4c65cbe6d8b89b8b8861663c663d` |
| `tests/ds_audit/test_p0_blockers.py` | `8190dfa1844066e66a3358d968f001c772897d5cbd8f9af5893f27ceeed38cc8` |

## 4. 验证与回滚

- 本地测试：`python -m pytest tests/ds_audit/ -q -p no:cacheprovider` → **113 passed in 206.25s**
- 补丁检查：`python scripts/validate_verl_patch.py --verl-dir <locked verl@9cd40aa>` → `PATCH_APPLY_CHECK: PASS_VERL_9CD40AA`
- Bundle dry-run：`gate5b` 33 files，max 185,635 B ≤ 583,680 B；`data/frozen/` 零改动。
- 风险：真实 GPU 4×4090 的 NCCL/weight-sync 探测、vLLM KV blocks 日志与 async staleness 实际数值仅在 AutoDL/Colab 产出；本地已做 producer 编排/解析/fail-closed 回归，不冒充 GPU 证据。
- 回滚：`git revert 9b7fed6` 恢复 P0 修复前代码；归档文档见 `docs/archive/2026-12-15/`。
