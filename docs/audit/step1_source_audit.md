# Step 1: Source-Level 7-Point Audit (Pinned Commit `9cd40aac10c2412ddb31fcc1728a14d0501e83a4`)

> Executed: 2026-12-14 | Mode: Independent Verifier | Cost: 0 GPU-h  
> Pinned `verl` HEAD: `9cd40aac10c2412ddb31fcc1728a14d0501e83a4`  
> Pinned `bfcl-eval`: `2026.3.23`

## Summary Answers (Yes/No + Exact File & Line Numbers)

### 1. `agent_loop.py` `num_turns > 2` guard & `pad_rollout_topk` observation-slot contract
- **Guard still present? YES.**
  - File/Line: `verl/experimental/agent_loop/agent_loop.py:168-169` inside `AgentLoopOutput.as_dict()`:
    ```python
    if self.num_turns > 2:
        raise ValueError("rollout.topk_log_probs supports the single-turn agent loop only.")
    ```
  - Also `tool_agent_loop.py:210` sets `num_turns = agent_data.user_turns + agent_data.assistant_turns + 1`, so 3 tool calls + 1 final text turn yields `num_turns = 8 > 2` and **hard-raises `ValueError`**.
- **`pad_rollout_topk` & observation-slot padding requirement**:
  - `agent_loop.py:170-190` enforces `len(response_topk_ids) == output["responses"].size(0)` and `response_support_complete.shape == (len(response_topk_ids),)` (`dtype=torch.bool`).
  - `pad_rollout_topk` (`score_centering.py:60-85`) initializes the full `(prompt_len + response_len, k)` buffer with `dummy_rollout_topk` (`ids = 0..k-1`, `log_probs = -math.log(k)`, valid uniform distribution summing to 1) and fills `complete = torch.ones(..., dtype=torch.bool)` for prompt/padding rows, then overlays `[prompt_len - 1 : prompt_len - 1 + R]`.
  - **Important numerical contract for tool observation slots (`response_mask == 0`)**: Must fill observation rows with valid `dummy_rollout_topk` rows (`ids = arange(k)`, `log_probs = -log(k)`, `support_complete = True`) rather than all-zero `ids=0, logprobs=0.0` (which would give `sum(q) = k` and risk NaN/Inf in backward before masking).

### 2. `score_centering.py` entrypoints & tensor shape contracts
- **Actual functions in `9cd40aa`** (note: there is no `apply_score_centering()` function; the real entrypoints are):
  - `score_centering_logits_processor(student_logits, data, config, data_format="thd", student_topk_log_probs=None, ...)` (`score_centering.py:416-547`)
  - `score_centering_ppo_loss(config, model_output=None, data=None, dp_group=None, student_logits=None, student_topk_log_probs=None, data_format="thd", ...)` (`score_centering.py:550-610`)
- **Shape & format contracts**:
  - `data_format` MUST be `"thd"` (`use_remove_padding=True`); `"bshd"` raises `NotImplementedError` (`score_centering.py:451-452`).
  - `data["rollout_topk_ids"]`: nested jagged tensor `[B, j, k]`, `int32`; flattened values `(1, nnz/sp, k)`.
  - `data["rollout_topk_log_probs"]`: nested jagged tensor `[B, j, k]`, `float32`; flattened values `(1, nnz/sp, k)`.
  - `data["rollout_support_complete"]` (optional): nested jagged tensor `[B, j]`, `bool`; defaults to all `False` if omitted (`score_centering.py:513-514`).
  - `student_logits`: `(1, nnz/sp, V)` (unfused path) **OR** `student_topk_log_probs`: `(1, nnz/sp, k)` (fused path, mutually exclusive, `score_centering.py:522-533`).
  - **Critical discovery**: `score_centering.py:596-601` raises `RuntimeError` if `"sc_correction" not in model_output`, explicitly requiring the **v1 trainer** (`verl/trainer/ppo/v1/trainer_base.py:1879-1886`) which sets micro-batch flag `"score_centering": True`.

### 3. `filter_groups` V1 custom key reading & `r_task` passthrough
- **Where V1 reads custom keys**: `verl/trainer/ppo/v1/streaming_dataloader.py:616-638` (`_dapo_filtered_keys`):
  - If `filter_groups.metric == "reward"` (`FILTER_GROUPS_REWARD_METRIC`), reads `rm_scores.sum()`.
  - For ANY custom key (e.g., `"r_task"`), reads `extra_fields["reward_extra_info"][metric]` from TransferQueue (`streaming_dataloader.py:628-633`); if absent on ANY finished trajectory, raises `RuntimeError("Finished groups are missing DAPO metric ...")` (`635-638`).
- **Does `r_task` enter `reward_extra_info` automatically? YES — IF our custom reward function returns a dict containing `"score"` and `"r_task"`**:
  - `verl/experimental/reward_loop/reward_manager/{naive,dapo,gdpo,limited,remote}.py` copies all keys of a dict returned by `compute_score` into `reward_extra_info` (`dapo.py:101`, `naive.py:92`), then `agent_loop.py:1149` and `v1/agent_loop_tq.py:231` write `output.extra_fields["reward_extra_info"] = result["reward_extra_info"]`.
  - **Edge case (P0-6)**: Every trajectory in a finished group MUST either carry `"r_task"` or be excluded/marked failed before `_dapo_filtered_keys` runs; 5xx trajectories must NOT inject `r_task=0.0` into group variance computation.

### 4. `model.lora.merge` exact config path & unmerged LoRA sync
- **Exact config path**: `actor_rollout_ref.model.lora.merge` (boolean, default `False`), read via `self.model_config.lora.get("merge", False)` in:
  - `verl/workers/engine/fsdp/transformer_impl.py:963, 988, 997, 1010-1015, 1042-1055` (`_merged_lora_per_tensor_param()` using `merged_lora_context(self.module, backup_adapters=True)`)
  - `verl/workers/engine_workers.py:738, 820`
  - `verl/workers/rollout/vllm/vllm_async_server.py:308-311, 537-545`: when `lora.merge=True`, sets `lora_rank = 0` on the vLLM side so `--enable-lora` is **completely disabled** and merged full weights are synced directly.
- **When unmerged (`merge=False`)**: `lora_as_adapter=True` (`vllm_async_server.py:308-311`), passes `enable_lora=True` + `LoRARequest` (`802-826`), and uses CUDA IPC handles (`vllm_async_server.py:202, 1584-1585, 1783-1784`) when `wt_backend == "ipc"`.

### 5. `rollout.logprobs_mode` default & vLLM mapping
- **Default in `verl` `9cd40aa`**: `logprobs_mode: Optional[str] = "processed_logprobs"` (`verl/workers/config/rollout.py:322`).
- **Hard guard**: `verl/workers/config/rollout.py:501-503` explicitly asserts `calculate_log_probs=True` and `logprobs_mode == "processed_logprobs"` whenever `topk_log_probs` is enabled.
- **vLLM mapping**: `verl/workers/rollout/vllm/vllm_async_server.py:440` forwards `"logprobs_mode": self.config.logprobs_mode` directly to vLLM's `ModelConfig.logprobs_mode` (`--logprobs-mode processed_logprobs`, whose own vLLM V1 default is `"raw_logprobs"` in `vllm/config/model.py:305`).

### 6. `use_fused_kernels` + `score_centering` compatibility & chunk parameter
- **Compatible in `9cd40aa`? YES!**
  - `verl/workers/engine/fsdp/transformer_impl.py:1146, 1299, 1328-1335`: sets `use_fused_topk = use_fused_kernels and (distillation_use_topk or score_centering)` and passes `student_topk_log_probs=output.topk_log_probs` straight into `score_centering_logits_processor` without materializing `(total_nnz, V)` logits!
  - Note `transformer_impl.py:1304-1308`: `calculate_sum_pi_squared=True` is NOT supported with `use_fused_kernels=True`.
- **Unfused chunk parameter & default**:
  - Constant `TOPK_LOG_PROB_CHUNK_SIZE = 4096` (`score_centering.py:37`), parameter `chunk_size: int = TOPK_LOG_PROB_CHUNK_SIZE` in `topk_log_probs_from_logits` (`score_centering.py:164`).
  - Note: `score_centering_logits_processor` (`score_centering.py:525-527`) currently calls `topk_log_probs_from_logits(student_logits.squeeze(0), topk_ids.squeeze(0), process_group=process_group)` **without overriding `chunk_size`** (so default is `4096` rows, NOT `1024`, unless passed or `use_fused_kernels=True` is enabled!).

### 7. BFCL `QwenFCHandler` (Path B) contract
- **Confirmed YES on `bfcl-eval==2026.3.23`**:
  - Registry key: `"Qwen/Qwen3-4B-Instruct-2507-FC"` (`QwenFCHandler`, `is_fc_model=True`, `underscore_to_dot=False`).
  - Uses OpenAI **`/v1/completions`** (`OSSHandler:325, 334`), NOT `/v1/chat/completions`.
  - Sets `self.model_path_or_id = local_model_path` when `--local-model-path` is given (`OSSHandler:86`) and sends `model=self.model_path_or_id` (`326, 335`), so vLLM `--served-model-name` (or positional model path) MUST equal `--local-model-path`.
  - Official `OSSHandler` vLLM launch (`OSSHandler:142-156`) does **NOT** pass `--enable-auto-tool-choice` or `--tool-call-parser` (Path B formats Hermes XML prompt itself and parses `<tool_call>` via `QwenFCHandler._extract_tool_calls`).
