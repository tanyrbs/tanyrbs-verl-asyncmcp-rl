# Kaggle 2×T4（`sm_75` / `fp16` / SDPA）外置补丁与运行手册

> 状态：**补丁与配置已离线核验（CPU）；真实 Kaggle 2×T4 GPU 跑通与结果均 `[待实测]`。**
> **定位**：仅用于在 Kaggle 免费双 T4（12h 会话、~30 GiB RAM、~20 GiB `/kaggle/working`）上以 `Qwen3-1.7B` 做机制验证与内部同精度配对对比（`S0` vs `TACA v3`）。**严禁将结果混入 `4×4090 / bf16 / Qwen3-4B` 主表。**

---

## 1. 零污染边界

本目录完全独立，**不修改主仓任何已跟踪文件**：
- `verl/` 原目录与 [environment.lock](../environment.lock) 锁定的 6 个文件：**零改动**（`apply_t4_patch.py` 强制将 `verl/` 复制到仓外路径再打补丁，拒绝 `--dest` / `--verl-dir` 指向仓内）。
- `src/gate5b/`、`configs/`、`scripts/`、`data/frozen/`：**零改动**（`TACA v3` 与 `RSC/TIS` 核心仍为 fp32 + fail-closed 校验；所有 `fp16`/`sdpa`/`2×T4` 参数经 CLI `--override` 显式传入并落盘 `manifest.json`）。

### 补丁内容（[verl_t4_fp16_sdpa.patch](verl_t4_fp16_sdpa.patch)，仅 3 个非锁文件）
1. `verl/workers/engine/fsdp/transformer_impl.py`
   - 新增 `_sync_weight_dtype()`：权重同步跟随 `self._autocast_dtype`（T4 为 `torch.float16`，A100/4090 仍为 `torch.bfloat16`），替换 `get_per_tensor_param_shard` 与 `_merged_lora_per_tensor_param` 中写死的 `.to(torch.bfloat16)`。
   - `FSDPEngineWithLMHead.forward_step`：当 `attn_implementation == "sdpa"` 时按 `micro_batch["input_ids"].offsets()` 切分单序列前向（`attention_mask=None` → 原生 `is_causal=True` O(L) SDPA），杜绝 packed `attention_mask=None` 在 SDPA 下的跨序列注意力泄露；单序列微批（默认 `ppo_micro_batch_size_per_gpu=1`）直接单次前向，零额外开销；多序列 packed 下拒绝 `ulysses_sp>1` 与 `use_fused_kernels=true`。
2. `verl/workers/engine/fsdp/models/monkey_patch.py`
   - 仅在 `ulysses_sp_size > 1` 或 `_attn_implementation == "flash_attention_2"` 时调用 `patch_flash_attention_for_ulysses()`。
3. `verl/workers/engine/fsdp/models/ulysses.py`
   - 延迟/容错导入 `transformers.modeling_flash_attention_utils._flash_attention_forward`，无 FA 依赖时跳过 monkey patch。

---

## 2. 环境准备（Kaggle Notebook）

- **不要**使用 `scripts/bootstrap_repro_env.py`（其硬锁 `cu130 + torch 2.14.0 + vllm 0.35.0 + flash_attn 2.8.3`）。
- 在 Kaggle 上安装与当前镜像 CUDA 兼容的 `torch`、`vllm`（支持 `sm_75` fp16）、`ray`、`transformers`、`peft`、`omegaconf`、`hydra-core`、`pyyaml`（**不要装 `flash-attn`**）。
- 准备输入 Dataset：
  - `Qwen3-1.7B` 模型权重（本地路径或 HF ID）；
  - **`pool_1p7b_mixed.jsonl`**（从 Drive `/content/drive/MyDrive/AsyncMCP-RL/runs/pool_1p7b_mixed` 上传，300 题 / 146 mixed 组 = `48.7%`，SHA `4c6a080b...`）。**禁用 `pool_frontier_1200`**（1.7B 零方差高达 `93.75%`）。
  - OpenEnv 与 AWM data 目录（启动 `scripts/awm_env_server.py` 时显式传 `--openenv-dir` / `--awm-data-dir` / `--shm-root`，避开 `/content/...` 默认路径）。

### 生成仓外 patched `verl_t4`

```bash
python kaggle_t4/apply_t4_patch.py \
  --dest /kaggle/working/verl_t4 \
  --verify-repo-lock
```

> 若提示 `/kaggle/working` 剩余空间不足（约 20 GiB），可放到 `/tmp/verl_t4`。

---

## 3. 12 小时执行流程与硬止损线

| 时间段 | 步骤 | 硬止损 / 注意事项 |
| :--- | :--- | :--- |
| **0:00–1:30** | 环境 + 打补丁 + **2-step probe** | 1.5h 内跑不通、或主机 RAM > 26 GiB、或稳态单步 > 300s，**立即停手**（省时间转 Colab `1×L4` 或 `4×4090`） |
| **1:30–5:45** | **Baseline `S0`**（35–50 steps，按 probe 步时 × 1.4 反算） | `max_actor_ckpt_to_keep=1`；跑完 merge 导出并删多余中间 ckpt 再开第二臂 |
| **5:45–10:00** | **Ours `TACA v3 (2.5/0.70)`**（与 `S0` 严格同 steps） | 仅变更 `advantage_mode=gvpo_taca, taca_v3_strength=2.5, taca_v3_text_weight=0.70` |
| **10:00–12:00** | 配对 `AWM-Unseen-250` 评测 + `summarize_run.py` 汇总 | 同 `fp16`、同 `enable_thinking=false`、同 seeds；勿与 `bf16` 分数混比 |

### 关键启动命令

```bash
# 避免 Kaggle 默认小 /dev/shm 爆满；按需改为 /tmp/gate5b_shm
export GATE5B_SHM_DIR=/tmp/gate5b_shm
mkdir -p "$GATE5B_SHM_DIR"

# 启动 AWM 环境服务（显式路径，避免 /content 默认值）
python scripts/awm_env_server.py \
  --openenv-dir /kaggle/working/OpenEnv \
  --awm-data-dir /kaggle/input/awm-data \
  --shm-root "$GATE5B_SHM_DIR" \
  --session-ttl-sec 600 &

# 1) 2-step probe（默认 max_response_length=8192；probe 显存/RAM 宽裕可加 --max-response-length 16384）
python kaggle_t4/run_kaggle_t4.py \
  --mode probe \
  --verl-dir /kaggle/working/verl_t4 \
  --model-path /kaggle/input/qwen3-1p7b \
  --train-files /kaggle/input/pool-1p7b-mixed/pool_1p7b_mixed.jsonl \
  --val-files /kaggle/input/pool-1p7b-mixed/pool_1p7b_mixed.jsonl \
  --out-dir /kaggle/working/runs/t4_probe

# 2) Baseline S0（无混杂 group_centered，旧开关全清零）
python kaggle_t4/run_kaggle_t4.py \
  --mode s0 --steps 40 \
  --verl-dir /kaggle/working/verl_t4 \
  --model-path /kaggle/input/qwen3-1p7b \
  --train-files /kaggle/input/pool-1p7b-mixed/pool_1p7b_mixed.jsonl \
  --val-files /kaggle/input/pool-1p7b-mixed/pool_1p7b_mixed.jsonl \
  --out-dir /kaggle/working/runs/t4_s0

# 3) Ours TACA v3（严格单变量：strength=2.5, text_weight=0.70）
python kaggle_t4/run_kaggle_t4.py \
  --mode taca_v3 --steps 40 \
  --verl-dir /kaggle/working/verl_t4 \
  --model-path /kaggle/input/qwen3-1p7b \
  --train-files /kaggle/input/pool-1p7b-mixed/pool_1p7b_mixed.jsonl \
  --val-files /kaggle/input/pool-1p7b-mixed/pool_1p7b_mixed.jsonl \
  --out-dir /kaggle/working/runs/t4_taca_v3

# 4) 生成 1.7B 评测配置（与训练窗口对齐，显式 enable_thinking=false）
python kaggle_t4/run_kaggle_t4.py \
  --write-eval-yaml /kaggle/working/eval_t4_s0.yaml \
  --model-path /kaggle/working/runs/t4_s0_merged \
  --max-response-length 8192

# 5) 汇总证据
python scripts/summarize_run.py --run-dir /kaggle/working/runs/t4_s0
python scripts/summarize_run.py --run-dir /kaggle/working/runs/t4_taca_v3
```

> **评测注意**：`scripts/eval_base_awm_unseen.py` 内部会设置 `TMPDIR=/dev/shm`（第 1223 行）；若 Kaggle `/dev/shm` 空间紧张，请降低 `--concurrency`（如 `8–16`）并在每次评测前清理残留会话目录。启动独立 vLLM 评测服务时务必加 `--dtype float16`。

---

## 4. `run_kaggle_t4.py` 显式覆盖清单（防静默回落）

- **防 `bf16` 静默回落**：同时覆盖 `fsdp_config.model_dtype=fp16`、`fsdp_config.dtype=float16`、`fsdp_config.mixed_precision={param_dtype: fp16, reduce_dtype: fp32, buffer_dtype: fp32}`、`rollout.dtype=float16`（漏掉 `mixed_precision` 会触发 `transformer_impl.py:410` 回落 `bf16`）。
- **防 FA2 / 跨序列污染**：`override_config.attn_implementation=sdpa`、`use_fused_kernels=false`（actor 与 model）、`use_dynamic_bsz=false`、`ppo_micro_batch_size_per_gpu=1`、`rollout/ref.log_prob_micro_batch_size_per_gpu=1`。
- **双 T4 内存/显存**：`n_gpus_per_node=2`、`fsdp_size=2`、`offload_policy=true`、`param_offload=true`、`optimizer_offload=true`、`enforce_eager=true`、`gpu_memory_utilization=0.55`、`max_actor_ckpt_to_keep=1`。
- **无混杂双臂**：两臂均显式清零 `c_hard=0.0, b_exec_enabled=false, b_max=0.0, match_protect_alpha=0.0, match_protect_redistrib_cap=0.0, boundary_adv_weight=1.0, zv_fault_budget_ratio=0.0`。

---

## 5. 数值健康与结果判读

- **先查数值健康（不健康先排查 `fp16` 漂移，而非怀疑算法）**：
  - `ShardedGradScaler` 是否频繁 skip step；
  - `actor_metrics.jsonl` 是否零 `NaN/Inf`、零 `fallback`、`sc_support_aligned_min ≈ 1.0`；
  - `ESS` / `is_clip_frac` / `ppo_kl` 是否平稳；
  - `TACA v3` 日志确认胜轨错轮 `pass_recovered_err` 零放大（`w>1.0` 为 0）、守恒误差 `<=1e-4`。
- **结果判读口径**：
  - `TACA v3` 在同 `fp16` 配对下显著优于 `S0`（`Avg@4` / `protocol_error` 改善）且数值健康 → 强正向放行信号，上 `4×4090 / 4×32GB` 跑 `4B S*`；
  - 差值落在 `±1pp`（CI 跨 0）→ **不可判死算法**（`1.7B` 在 `AWM-Unseen-250` 上 Base `11.20%`、`protocol_error=43.6%`，单 seed `SE ≈ 0.74–1.0pp` 功效不足）；
  - 严格禁止把 Kaggle `fp16` / 缩窗 `8192` 的绝对分数与 `bf16` / `16384` 主表直接混比。
