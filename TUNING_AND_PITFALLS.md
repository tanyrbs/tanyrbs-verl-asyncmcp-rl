# 工程提速、调优经验与踩坑实录（TUNING & PITFALLS）

> 更新日期：2026-12-19（同步 Phase 3 Round 2 本地代码修复与 8 项 L1 状态；历史调优记录保留）｜独立沉淀文档（不合并至 `HANDOFF.md` / `DESIGN_v2.md`）
> 原则：**只记录真实 GPU / 真实 `OpenEnv@be4c714` / 真实 Colab 运行时上测出的数据、根因与修复**；Phase 3 Round 2 的本地 CPU/静态/单元校验在第七节单独标注，不冒充 GPU 证据；明确区分已验证证据与尚未完成项，绝不以 CPU mock 或单卡推算冒充多卡/训练结论。

---

## 一、环境初始化与依赖踩坑（Colab 反复重置后总结的“零翻车”底线）

### 1. `--no-deps` 安装隐式漏拉运行时依赖（4 类高频雷）
- **真实症状**：为锁死 `torch==2.14.0+cu130`、`vllm==0.35.0`、`transformers==5.18.0` 与内置 `verl` / `OpenEnv@be4c714`，最初使用 `--no-deps -e` 安装，结果一上真实 GPU 就接连缺包：
  1. `gate5b-openenv` 缺 `openai` / `websockets`（`OpenEnv@be4c714` 的 `llm_client` 依赖）；
  2. `gate5b-openenv` 缺 `transformers==5.18.0` + `jinja2`：导致 `eval_base_awm_unseen.py` 调用 `apply_chat_template` 时直接抛 `requires jinja2`，曾造成整批评测全变成 infra error；
  3. `gate5b-verl` 缺 `torchdata` / `einops` / `pyzmq` / `codetiming` / `wandb` / `tensorboard` / `tilelang`（`verl` v1 `TaskRunnerV1` + `TransferQueue` + FSDP2 运行时必用）；
  4. `flash_attn` 预编译 wheel release tag 过期：旧脚本指向 `v0.7.12` 返回 HTTP 404，且缺少 `set -e` 导致静默跳过，直到训练启动才炸。
- **固化修复（`11d7147`）**：全部写入 `scripts/bootstrap_repro_env.py --print-install-commands`，锁定实测可用的 `v0.10.0` wheel（`flash_attn-2.8.3+cu130torch2.14-cp312-cp312-linux_x86_64.whl`），并在脚本末尾加 **live import 强校验**（`import flash_attn, torchdata, transfer_queue, verl, gate5b` 与 `AWMEnvironment`）。

### 2. 用 `uv` 加速环境冷启（~12 分钟 → **2 分 23 秒**）+ `cu130` 防降级坑
- **提速实测**：在 Colab `A100-SXM4-80GB` 全新重置运行时中，将 `bootstrap_repro_env.py --print-install-commands` 的 `pip install` 替换为 `uv venv --python /usr/bin/python3.12 --seed` + `uv pip install`，同时**并行**从 Google Drive 拷贝 `Qwen3-4B-Instruct-2507`（7.6 GiB）与 `awm_data`（430 MiB），三隔离 venv（`gate5b-verl` 11G、`gate5b-openenv` 170M、`gate5b-bfcl` 5.9G）+ 全量校验 + 权重拷贝总耗时仅 **2 分 23 秒**。
- **必须注意的坑**：`uv pip install` 分步装 `vllm==0.35.0` 与 `TransferQueue` 时，若不显式携带 `--extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match` 且锁定 `"torch==2.14.0+cu130"`，`uv` 会从默认 PyPI 重新解析并把 `cu130` 版 `torch` 替换成普通版。必须在 `VERL_VENV` 的每条非 `--no-deps` `uv pip install` 上都保留该参数。

### 3. Linux/Colab 冻结 CSV 换行符（CRLF vs LF）坑
- **真实症状**：Git 在 Linux 检出 `data/frozen/*.csv` 为 LF，而 `EXPECTED_SHA256.txt` 记录的是原始 CRLF 字节（`awm_unseen_250.csv` `546c4634...`、`awm_train_candidates.csv` `f590c265...`），直接读仓库内 CSV 会触发 fail-closed SHA256 不匹配。
- **正确做法**：严格保持 `data/frozen/` 只读不改；在 Linux/Colab 从 Drive `artifacts/awm_*.csv` 拷贝原始字节至 `/content/frozen_csv/`，先做 SHA256 核验，再通过 `--csv` / `--train-csv` / `--unseen-csv` 显式传入。

### 4. 根 `.gitignore` 误伤内置 `verl/` 子目录（`95c8be0`）
- **真实症状**：最初根 `.gitignore` 写了无前导斜杠的 `models/`、`envs/`，导致内置 `verl/verl/workers/engine/{fsdp,megatron}/models/` 与 `verl/tests/special_e2e/envs/` 未被 git 跟踪，在 Colab `git clone` 后 1-step 启动直接 `ModuleNotFoundError`。
- **修复**：根 `.gitignore` 锚定为 `/models/`、`/envs/`、`/outputs/`、`/checkpoints/`，补全全部上游 `verl/` 文件并校验 `environment.lock`。

### 5. `gvpo_taca.py` 顶层 `import torch` 污染 `gate5b-openenv` venv（`539f23d`）
- **真实症状**：`gate5b-openenv` 刻意不装 `torch`（避免与 `mcp/fastmcp/sqlalchemy` 冲突），但 `awm_env_server.py` 导入 `gate5b.reward` 时链式导入了 `gvpo_taca.py`，触发 `No module named 'torch'`。
- **修复**：`gvpo_taca.py` 改为惰性导入 `torch`，`awm_env_server.py` 显式将 `openenv_dir/envs` 加入 `sys.path`。

### 6. `transformers==5.18.0` 移除 `TrainingArguments(warmup_ratio=...)` + Qwen3 大词表长序列 SFT `bs=4` 触发 80GB OOM（Arm 0 SFT 启动实测）
- **坑 6a（API 变更）**：在 A100-80GB 启动 `scripts/train_arm0_sft.py` 时，全部样本通过严格 `assistant_only_loss=True` offset 校验后，在构建 `TrainingArguments` 抛 `TypeError: unexpected keyword argument 'warmup_ratio'`。实测 `transformers==5.18.0` 的 `TrainingArguments(warmup_steps=0.03)` 原生接受 `<1.0` 浮点比例（`get_warmup_steps(50)==2`），与 4.x `warmup_ratio=0.03` **完全参数等价**；已通过 `inspect.signature` 自适应并在 `gate5b_merge_meta.json` 显式记录。
- **坑 6b（Qwen3 大词表 `vocab_size=151,936` 长序列 OOM）**：在 `seq_len ≈ 5,300–10,024` 上用 `per_device_train_batch_size=4, grad_accum=4` 启动时，Step 0 立即 OOM（`trying to allocate 21.07 GiB`）。根因：HF `Trainer` 计算 fp32 cross-entropy logits 单张量即 `4 × 9,000 × 151,936 × 4B ≈ 21.8 GiB`（叠加梯度即超 80 GiB），且同批 padding 浪费算力。改用 **`per_device_train_batch_size=1, gradient_accumulation_steps=16`**（完全等价有效批大小 `16`、**零 padding 浪费**、单张 logits ≤ `6 GiB`）+ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 即可稳定高速训练；该配方与 `bf16=True` 已固化为 `scripts/train_arm0_sft.py` 默认（`--bf16` 用 `BooleanOptionalAction`，同时支持 `--no-bf16`）。
- **坑 6c（SFT 标签缺少 `<|im_end|>`）**：`scripts/train_arm0_sft.py::_assistant_char_spans` 旧实现只把 assistant 正文纳入 loss span，`<|im_end|>` 被 mask 成 `-100`，模型没有学习在答案后停止。现已修复：找到 `end_marker` 时把 `<|im_end|>` 一并纳入 span（`span_end = end + len(end_marker)`），`<|im_start|>assistant\n` 仍保持 `-100`；若 fast tokenizer 对 `<|im_end|>` 返回 `(0,0)` 特殊 token 偏移，则按 assistant 正文后的下一个 `<|im_end|>` token id 兜底标注（缺失则按 `assistant_span_truncated` fail-closed）。**仅对后续新 SFT 训练生效；已完结并锁定的 `S1`/`S2-Hybrid` 权重不受影响。**

---

## 二、硬件阶梯演进与显存/吞吐调优实测（`1×L4` → `A100-40GB` → `A100-80GB`）

> **证据边界声明**：下表严格区分每张卡的真实实测项，**绝不拿 40GB 探测数字冒充 80GB RL 吞吐，也不拿单卡冒充 `4×RTX 4090` 多卡扩展性**。

| 硬件环境 | 实测任务与配置 | 实测吞吐 / 显存 / 资源 | 拍板结论 |
| :--- | :--- | :--- | :--- |
| **`1×L4 (23 GiB)`**<br>12 CPU / 52 GiB RAM | Stage 2 20-step Pilot (`runs/pilot_20step_n8_fsdp2`, `max_turns=8 / 2048`, `fsdp2 + bf16 + offload_policy=true + util=0.65`, `bs=2, n=8`) | 均 `156.9s/step`（`gen=31.5s`, `update_actor=111.8s`, `update_weights=12.1s`）；峰值 VRAM FSDP2 `~7.2 GB` / vLLM `~15.8 GB`；326 轨迹零 OOM、零 5xx | 证明 FSDP2 + `colocate_async` + RSC/TIS + GVPO-TACA 全链路机制跑通；但 `offload_policy=true` 让 `update_actor` 高达 111.8s/step，不适合做 80-step 长程 16k 主实验 |
| **`1×A100-SXM4-40GB`**<br>12 CPU / 83 GiB RAM | 2-step `16384/24576` 机制与显存探针 (`runs/a100_probe_16k_nooffload`, `fsdp2 + bf16 + offload_policy=false + util=0.55`, `bs=4, n=4`) | Step 1（含 TileLang JIT）`139.23s`；**Step 2 稳态 `51.22s/step`**（`gen=10.45s`, `update_actor=27.61s` 提速 **4.1×**, `update_weights=12.96s`）；峰值 VRAM 仅 **`15.87 / 16.73 GB`**（`<42%`）；`sc_support_aligned=1.0`, `ess=0.99847` | 永久锁定 `16384/24576` 长程容器，并在 A100 上永久关闭 `offload_policy`；发现 `update_weights (~13s)` 为每步固定开销，应增大有效批大小摊薄 |
| **`1×A100-SXM4-80GB`**<br>12 CPU / 167 GiB RAM / 83G shm | 锁定口径 Base `AWM-Unseen-250` (`runs/base_awm_unseen_20t_16k`, 独立 vLLM `max_model_len=24576, util=0.90, bf16, prefix_caching`, `concurrency=48`, `T=0.6`) | **`406.8s`（6.78 min）完成 1,000 轨迹**（`2.46 traj/s`）；GPU `100%`；vLLM `Running: ~40`, **`KV cache 峰值仅 16.4%`**，`Prefix cache hit: 94.9%`；`n_infra_errors=0`, `dev_shm_leak=0` | `80GB` 显存下 `concurrency=48` 远未触及 KV cache 上限，KV 富余超 80%，给高并发 screening 提供了直接依据 |
| **`1×A100-SXM4-80GB`**<br>12 CPU / 167 GiB RAM / 83G shm | 真实 `OpenEnv@be4c714` `K=4` Screening（`T=1.0`, `16384/24576`, `concurrency=96, in_flight=48`, 复用独立 vLLM `util=0.90`） | **`5351.5s` 全量完成 `12,000/12,000`**（`2.24–2.4 traj/s`），GPU 钉死 **`100%`**；vLLM `Running: 80–90, Waiting: 0`, `KV cache: 40–54%`, `Prefix cache hit: 91–93%`；`explicit_concurrent=11,716 / serialized_fallback=0 / reaped=0` | 已达 A100-80GB 物理计算上限（GPU 100%、Waiting=0）；继续拉高并发无收益 |
| **`1×A100-SXM4-80GB`**<br>12 CPU / 167 GiB RAM / 83G shm | `S1` Arm 0 SFT（655 条精选，`LoRA r=32/alpha=32`, `bs=1×grad_accum=16`, `bf16`, `max_seq_len=24576`）+ 配对 `AWM-Unseen-250` | SFT `50/50` 步耗时 **`1,251s`（24.8s/step）**，峰值 VRAM **`32.0 / 81.9 GiB`**，`loss 0.1824→0.1523`，`lora_alpha==32`；配对评测 `452.4s`，**`Avg@4=19.20%`（`+1.80 pp [+0.40, +3.31]`）**，`protocol_error 17.9%→15.2%` | `bs=1×accum=16` 彻底避免 Qwen3 `151k` 词表 fp32 logits OOM 与 padding 浪费，实测统计显著正增益 |
| **`1×A100-SXM4-80GB`**<br>12 CPU / 167 GiB RAM / 83G shm | `S2` 强教师选型（`Instruct-2507` vs `Thinking-2507`）+ `S2-Hybrid` SFT 与配对评测 | `Instruct-2507`（BF16 `56.87 GiB`, `util=0.92`, `24576`, `T=0.7`）：40 题 pilot `4/40=10.0%`（`6/80=7.5%`）、扩量 `122/986=12.4%`；`Thinking-2507` 同 40 题：`2048` 仅 `2/40`（`63.75%` 截断），`4096` 仅 `4/40=10.0%`（`4/80=5.0%`）且耗时 `802.3s`（7×）。`S2-Hybrid` 727 条（655 S1 + 72 纯 Instruct 前沿）同超参 `56` 步 `1,477.9s`、`727/727` 零跳过、`train_loss=0.1921`、`lora_alpha==32`；锁定配对 `AWM-Unseen-250` **`Avg@4=20.70%` `[16.10%, 25.50%]`（相对 Base `+3.30 pp [+1.77, +5.00]`，相对 S1 `+1.50 pp`）**，`463.0s`，`n_infra=2`，`dev_shm_leak=0` | 按 `DEC-025` 淘汰 `Thinking-2507` 两档（不优于 Instruct 且 7× 耗时），不再切换新教师；正式锁定唯一起点 **`S* = runs/arm0_sft_s2/model/merged`**；已新增 `configs/hardware/colab_1x_a100_80g.yaml`（`fsdp2 + bf16 + offload_policy=false + util=0.55 + n_gpus_per_node=1`）供节点 C 80GB RL 探针。**80GB RL 吞吐仍待专门 2-step 探针实测，不套用 40GB 数字** |

---

## 三、本轮 A100-80GB 高并发 Screening 调优与实时避坑细节

### 1. 为什么 `concurrency=64` 只跑到 `1.81 traj/s`，切到 `96 + in_flight=48` 直接拉满 `100%` GPU？
- **瓶颈定位**：最初 `concurrency=64` 且按 `wave_cands = concurrency // 4 = 16`（`in_flight <= 20` 候选）用 `asyncio.gather` 整组等待同一候选的 `K=4` 条轨迹全部结束才放行下一个候选。当同组 4 条轨迹中 3 条 3 轮就结束、1 条跑满 15 轮（慢长尾）时，**3 个并发槽位干等长尾**，vLLM `Running` 掉到 15–54 reqs、`KV cache` 仅 12–26%。
- **调优手法**：
  1. 保持每候选 `K=4` 同时提交（维持 **`91–93%` prefix cache 命中率**，同一题超长 tool schema prompt 只算一次 prefill）；
  2. 将 `in_flight` 候选上限从 `20` 放宽至 **`48`**（在途 192 个协程竞争 `Semaphore(96)`），彻底消除长尾空槽；
  3. 结果：vLLM `Running` 稳定 **`80–90 reqs`**、`Waiting=0`、`KV cache 40–54%`、GPU 利用率稳定 **`100%`**，吞吐从 `1.81` 升至 **`2.3–2.4 traj/s`**（在 `T=1.0` 平均轮次更长的前提下几乎追平 `T=0.6` eval 的 `2.46 traj/s`），单卡 A100-80GB 算力已完全吃满。

### 2. 实时盯盘拦下的 3 个致命脚本/运维坑（印证“严禁提前长休眠”纪律）
1. **坑 1：`parse_hermes_tool_calls` 返回值结构 & `compact_tool_schemas` 签名误用**
   - 现象：初版 screening 跑出 248 条轨迹时实时监控发现 `normal={'infra': 33}`、`arm0_ok=0`，立即 kill 并检查日志：`compact_tool_schemas() got an unexpected keyword argument 'level'` 与 `TypeError: tuple indices must be integers or slices, not str`。
   - 根因：`parse_hermes_tool_calls(text)` 返回的是 `list[tuple[str, dict]]`（`(name, args)` 元组），而非 `list[dict]`；且工具 schema 必须先过 `make_openai_tool_schema(tools)`（96/48 字符对齐裁剪），仅超 7936 token 时才调 `compact_tool_schemas(tools, description_limit=48, strip_parameter_descriptions=True)`。
   - 止损：损失不到 60 秒即修复重跑，重跑后立即验证 `infra=0`、`36/36` 100% 通过 `export_arm0_messages.py`。
2. **坑 2：`awm_env_server.py` 冷启加载 `AWMDataLoader` 需 ~25–27s，未等 `/health==200` 就开跑会瞬间刷爆假 `infra` 行**
   - 现象：热重启 `awm_env_server.py` 时，轮询脚本只等了 25s 就超时跳过，`run_screening_k4.py` 在端口未就绪时 10 秒内向 `rollouts.jsonl` 刷入了 11,700+ 条 `ConnectionRefused` 假 `infra` 行。
   - 修复：在 `scripts/run_screening_k4.py` 启动前**强制校验 `GET /health == 200` 与 `GET /v1/models == 200`**，任一失败立即抛异常退出，绝不写坏数据；同时清洗掉连接拒绝行，保留已完成的 284 条干净非 infra 轨迹无缝续跑。
3. **坑 3：Colab `run_code_cell` 单格超 ~60s 阻塞会导致 MCP 读到旧输出**
   - 现象：在 notebook cell 里写 `while time.time() - t0 < 180: time.sleep(3)` 时，MCP 工具约 60s 返回截断输出而后台 cell 仍在跑。
   - 工程规范：所有耗时进程（bootstrap、vLLM、awm_env_server、eval、screening、train）一律用 `subprocess.Popen(..., start_new_session=True)` 写独立日志与 PID 文件，notebook cell 只做 `<30s` 的启动或瞬时状态抓取；其余交由统一看门狗 `scripts/watch_run.py` 监管（封装 AWM `/health` + `nvidia-smi` + `/dev/shm` + 每 N 步自动 Drive `rsync` + 异常即退，默认 `--gpu-idle-timeout 600s`，已用于 `S2-Hybrid` SFT 与配对评测）。

### 3. Resume 与观测截断统一修复
- **Screening/Teacher 续跑 infra 重试**：`scripts/run_screening_k4.py` 与 `scripts/run_teacher_thinking_rollouts.py` 续跑时跳过 `is_infra_5xx=true` 行并重试；启动时把旧 infra/重复行归档到 `rollouts_superseded.jsonl` 并从 live `rollouts.jsonl` 重写移除，确保 `merge_pool_outcomes.py` 仍看到每个 `(prompt_id, run_idx)` 恰好一行；`run_screening_k4.py` 同时在 turn loop 耗尽无终局停止时记录 `max_turns_reached`，`terminal_state_ok` 由 verifier/完成状态推导而非硬编码 `True`。
- **统一观测截断**：`src/gate5b/tool_env.py::truncate_obs_text(text, max_chars=1200)` 返回严格 `<= max_chars` 的前缀（无 `... [truncated]` 后缀），`scripts/awm_env_server.py`、`scripts/eval_base_awm_unseen.py`、`src/gate5b/env_adapter.py`、`src/gate5b/awm_agent_loop.py`、`scripts/run_screening_k4.py`、`scripts/run_teacher_thinking_rollouts.py` 全部统一调用该函数使用 1200 字符预算（不再追加 `... [truncated]` 后缀）。

---

## 四、环境服务端、异步训练与评测口径的深水坑

### 1. `colocate_async` 退出时 Ray 强杀在途 worker 遗留 `/dev/shm` 孤儿会话（`ddb1d12`）
- **现象**：`1×L4` `colocate_async` 2-step 结束时，Ray 直接杀掉了正在预取下一批轨迹的 `AgentLoopWorkerTQ`，导致 `awm_env_server.py` 里遗留 14 个未调用 `/close` 的活跃会话和 `/dev/shm` 目录。
- **修复**：在 `scripts/awm_env_server.py` 新增 `--session-ttl-sec`（默认 `600s`）后台非阻塞空闲回收线程（`GET /health` 暴露 `reaped_sessions`）+ `SIGTERM` 优雅清理（退出时关停全部活跃会话并删空 `owned_shm_root`）。实测 Pilot（336 次并发 reset）与当前 A100-80GB Screening（2,636+ 次并发 reset）全程 `serialized_fallback=0`、`reaped_sessions=0`、零目录泄漏。
- **单进程足够，勿盲目分片**：实测 `awm_env_server.py` 在 16–96 并发下 `queue_wait_ms` p95 仅 `0.021ms`，RAM 规律极其线性（基座 `~810 MiB + 93 MiB × active_sessions`，90 并发仅 `~9 GiB`），远未饱和，不做多进程 N 端口分片。

### 1b. watchdog 把可恢复 per-prompt 错误误判致命 + 只杀 wrapper 留下孤儿训练（`c7b6968`，80-step 实测）
- **真实症状（2026-12-16 17:32:40Z，step ~38）**：`AgentLoopWorkerTQ` 某条 prompt 的某个 session 在 AWM `/reset` 抛 `http.client.RemoteDisconnected`，verl `agent_loop_tq._run_prompt` 按设计记录 `ERROR ... Error in _run_prompt for uid=...` + traceback 并标记 `PROMPT_FAILURE`（该样本被 evict，`training/rollout_failure/evicted_samples=1.0`，训练应继续）。`scripts/watch_run.py` 的通用 `\bERROR\b` / `Traceback` fail 模式匹配到该行，判定 `log_error` 并终止。更糟的是 `Popen(..., start_new_session=True)` 后只 `self.child.terminate()` 杀了外层 `scripts/train_verl.py`（PID 28913），内层 `main_ppo`（PID 28928）成为孤儿继续训练；watchdog 退出导致 manifest 留在 `running`，但主训练实际继续并完成 80/80。
- **根因**：① 未区分可按样本恢复的 per-prompt 错误与致命训练错误；② 未按进程组终止，wrapper 与其子进程不在同一 kill 范围；③ AWM server 的 `asyncio.CancelledError` 是 `BaseException`，`except Exception` 接不住，`do_POST` / `_reset_impl` 清理与 503 JSON 返回被绕过，socket 被直接关闭；④ `env_adapter.reset` 对瞬时连接关闭/502–504 无重试。
- **固化修复（`c7b6968`）**：① `watch_run.py` 新增 `DEFAULT_RECOVERABLE_PATTERNS`（`Error in _run_prompt for uid=` / `Error in _run_prompt:` / `AgentLoopWorkerTQ...Traceback`），匹配时发 `recoverable_log_error_ignored` 警告而不终止；真实 `ERROR`/OOM/CUDA 等仍致命；② `_terminate_child` 在 POSIX 改用 `os.killpg(os.getpgid(child.pid), SIGTERM/SIGKILL)` 杀掉整个进程组（含 `main_ppo`）；③ `awm_env_server.py` 的 `_reset_impl` 与 `do_POST` 捕获 `(Exception, asyncio.CancelledError)`，清理 session 目录并返回 503 JSON；④ `env_adapter.reset` 对 `AWMHTTPError(502/503/504)`、`ConnectionError`/`TimeoutError`/`URLError`/`HTTPException` 自动重试一次（0.5s）。当前 80-step 运行期间未热改代码；后续 uplift 消融使用修复版。
- **运维经验**：运行中如 watchdog 误杀但 `main_ppo` 存活，不要重启（会破坏状态）；先用新进程建立独立 checkpoint→Drive 同步守护并继续监控，待运行结束后再归档并加载修复版代码。本次独立同步守护将 `global_step_50..80` 与最终日志/证据同步到 Drive，`latest_checkpointed_iteration.txt` 需手动修正为 80。

### 1c. batch=4 探针实测（`qwen17_uplift_probe_b4`，Base Qwen3-1.7B × L4 async）
- **实测数字**：2-step `rc=0`，wall `475.5s`；Step1 `131.8s`（gen `31.2s`, update_actor `92.2s`, weights `5.46s`）、Step2 `136.4s`（gen `44.8s`, update_actor `74.3s`, weights `5.27s`, save `11.78s`）；`actor_metrics` peak VRAM max `5.72 GiB`（生成阶段 nvidia-smi 总占用峰值 ~`14.9GB/22GB`），0 OOM/0 ERROR；`topk 76/76` 通过、`infra=0`、`version_span 0:67/1:9`、`trajectory_spans 1:67/2:9`；`adv_hook` 2 行 `gvpo_taca` 对齐、`zero_var_groups=4`（每组 8 条），`with_signal=3/2`、`hard_turn_count=24/16`、`adv_nonzero_frac=0.691/0.478`；AWM `explicit_concurrent=104, fallback=0`，退出后 `active_sessions=28`（TTL=600s 回收）。
- **拍板**：batch=4 相比 batch=2 使每步组数 `2→4`（20 步 80 组 vs 40 组），代价约 `+34s/step`（`101→134s`），L4 显存/时间预算可承受；跳过 batch=8（预计 ~2× 时间/显存，且 A–D+F+E 已占约 5–6h，约 12h runtime 无足够余量）。20-step 单臂预计 ~47–50min（含启动/保存）。
- **Tier 1 Arm A 实测（20 step，`qwen17_ablation_A_default`）**：实际 wall `3876.5s`（含 4 次启动/保存，`timing_s/step` mean `183.4s`，后段部分步骤 gen 长尾至 `111.7s` 导致单步最高 `259s`）；0 ERROR/0 OOM，`sync_ok(10,20,final)`；AWM 退出后 `active_sessions=25`（TTL 600s 自动回收探针遗留 30 个会话，`reaped_sessions=30`）。后续臂按实测约 60min/20-step 臂估算（非 47min），需动态评估 Tier 2 时间窗。

- **Tier 1 Arm B 对照（`group_centered`, 20 step；口径已更正）**：`kept_groups=8/80`、`kept_records=64`、`rows_adv_nonzero=8/20`（8 步各 1 个 mixed 组，`advantages_abs_sum_total=19176.375`）、严格零优势 `12/20`；`zero_var_groups_with_signal=0`（按构造，零方差组在计算前丢弃）；旧 summary 因缺失字段默认补 0 误报 20/20 严格零优势，已重算（最终 SHA `01315418...`，含派生 dropped zero-var 72/80 与 0-based 非零步索引 `[3,5,6,9,10,12,14,19]`）。turn 标签（`turn_diag`）：hard 844 轮 nonzero 仅 `0.71%`（mean `-0.003`），exec 2551 轮 `positive_frac=0.0286`，good mean `-0.0095`；`grad_norm` median `0.0008`。Arm A 则 `kept=80/80`、`zero_var_groups=75`（54 含 hard 信号）、`adv_nonzero>0=20/20`、`grad_norm` median `0.0135`。两臂同 batch=4/20-step/同池/同 seed，稳定性指标（topk 666/666 vs 653/653、0 infra、fallback=false、ESS≈0.9987）一致。源码 `compute_group_centered_advantages`/`register.py` 已修复（指标真实计算、缺失不再默认 0）；C/D/F 的 TACA 指标齐全，检查无同类缺失；E/G 未在 L4 跑，A100 用修复版。

- **Tier 1 Arm C 对照（`c_hard=0.0`, 20 step）**：`kept_groups=80/80` 但 `zero_var_groups_with_signal=0/74`，`rows_with_zero_var_signal=0/20`，仅 mixed 组 `rows_adv_nonzero=5/20`、严格零优势 `15/20`（75%），`adv_nonzero_frac=0.0905`、grad_norm median `0.0006`。与 A（with_signal 54/75、adv_nonzero 20/20、non_frac 0.4018、grad median 0.0135）和 B（严格零优势 12/20、grad median 0.0008）一致：C 在零方差组上塌缩至 B 水平。另记录 C 的 1 次 per-prompt 错误（`evicted_samples=1`, 证据 1 条 `infra_5xx`）被修复版 watchdog 豁免并继续完成 20 步（验证 `c7b6968` 生效）。

- **Tier 1 Arm D 对照（`b_exec_enabled=false`, 20 step）与 turn-label 统计**：`zero_var_groups=76`、`with_signal=52`、`adv_nonzero>0=20/20`、`adv_nonzero_frac=0.3332`、grad median `0.0136`；`turn_diag` 显示 exec 轮 `positive_frac=0.0067`、max `+1.0`、min `-1.0`（A：`positive_frac=0`、max `0`、min `-1.2`），hard 轮仍 100% 非零 mean `-0.25`（A `-0.2568`），直接验证 exec 重加权消融。D 的 2 条 `infra_5xx` 来自 tool call 30s 超时（fail-closed 过滤，非 reset 异常、`evicted=0`）；C 的 1 条为 per-prompt reset 错误（`evicted=1`）。

- **Tier 2 Arm F sync 对照（`qwen17_ablation_F_sync`, 20 step）**：`rc=0`，wall `4235.8s`（`timing_s/step` mean `201.91s`），0 ERROR/0 OOM；`640` 轨迹（sync 无异步预取额外轨迹）、0 infra、`topk 640/640`、`version_span` 全 0、`spans` 全 1、`staleness=0`；`adv_hook` 20 行 aligned、`kept=80/80`、`zero_var_groups=76`、`with_signal=55`、`rows_adv_nonzero=20/20`、`adv_nonzero_frac=0.3058`、net mass mean `-248.65`、hard/exec tok ratio `0.259/0.495`；ESS `0.9989`、ppo_kl `0.0008`、kl_loss `0.0007`、grad_norm mean `0.0175`；summary SHA `14af851f...`。与 Arm A async（wall `3876.5s`，均 `183.4s/step`，spans mean `1.5625`，staleness `0.5687`，version_span max 6）比较：async 本轮约快 9%（单样本、长尾生成波动，不宣称显著），机制/稳定性一致。L4 阶段总结 `qwen17_l4_stage_summary.json` SHA `ddcbf82b...`；E/G 移至 A100。

### 1e. 独立评审修复落地（commit b8c66c1）
- **H2**：`turn_metric` 移除 exec 位（仅 `r_code<<40 | hard_mask`，bits `20..39`=0）；`streaming_dataloader` 对 `turn_metric` 仅过滤 `r_task` 零方差且全组 `hard_mask==0` 的纯死/饱和组，保留含 hard 信号的全同 hard 组与 mixed 组；本地单测 hard bit=1、exec 位=0。
- **H3**：`pool_builder.py` 参数化 `expected_k/k_rollouts` 支持 K=8（默认 K=4 保持历史契约）；`build_prod_pool_2000.py --k-rollouts` 已暴露；单测 K=8 解析通过、K=4 正确拒绝 K=8。
- **M1/M2/M4/M5/L1/L2**：`rsc_tis` 三臂共享 support/topk/global_batch/loss_agg 校验（ppo_clip 不再跳过）且 `kl_loss_zero` 用 `Metric(MEAN)`；`train_verl.py` 非 resume 清空旧证据流、resume 归档到 `_runtime_evidence_superseded/<ts>/` 并记录 summary；新增 `net_group_adv_mass_total`（区分 per-group mean）；`rollout_is_threshold` 标 Optional 并更新 `environment.lock`；`awm_agent_loop` 透传 `include_first_404`；修正 `b_max=0` 常数偏移措辞。Colab 修复版 `py_compile` 与 `train_verl --dry-run`（real pools）通过。

### 1d. 缺失指标默认补 0 导致 Arm B 假“零优势”（2026-12-16，已修）
- **真实症状**：`qwen17_ablation_B_group_centered` 的 `adv_hook.metrics` 只有 `advantage_mode/total_groups/kept_groups/dropped_5xx/deduped_trajs/gvpo_taca_invoked` 6 个字段；旧 `summarize_ablation.py`/`register.py` 把缺失的 `adv_nonzero_frac/net_group_adv_mass/zero_var_groups/...` 默认当 0，导致 summary 误报严格零优势 20/20（实际 12/20；8 步有 1 个 mixed 组 `advantages_abs_sum>0`，并误把 `hard_turn_tok_ratio/exec_turn_tok_ratio` 报成 0）。A/C/D 的 TACA 字段齐全，C/D/F 检查无同类缺失。
- **修复**：① `compute_group_centered_advantages` 按 TACA 同口径计算并上报 `total/kept/small/zero_var_groups`、`dropped_zero_var_groups`、subclass group 数、`adv_nonzero_frac`、`net_group_adv_mass`、`adv_final/terminal_sq_mean`、`adv_var_ratio`、`mean_group_A_token`、turn 计数/比例（独立 turn 响应 token 分母）；② `register.py` 的 `metrics_out` 只上报实际计算出的字段，缺失即省略（N/A），不再预填 0.0；③ Colab `summarize_ablation.py` 缺失字段记 `None`/不统计，非零步判断改用 `advantages_abs_sum`/`kept_records`，并记录 `missing_metric_counts`；B summary 重算 SHA `01315418...`（并补充派生 dropped zero-var 72/80、0-based 非零步索引 `[3,5,6,9,10,12,14,19]`）。**教训**：对任何消融 summary，零值必须对照 raw evidence 的 `advantages_abs_sum`/`kept_records` 交叉核验，禁止用 `dict.get(key, 0)` 判定算法退化。

### 2. 训练/评测共享轨迹容器对齐与诚实 `+1 token/turn` 偏差（`d93cd33`, `DEC-018`）
- **根因**：早期 `eval_base_awm_unseen.py` 仅累计 assistant completion tokens，而训练 `awm_agent_loop.py` 的 `max_response_length` 是 `assistant + tool observation` 共享容器。
- **修复与实测诚实边界**：评测改为共享容器（越界按 `observation_over_budget` 回滚并拆出 `assistant_budget_exhausted` / `observation_over_budget` / `max_turns_reached` / `protocol_error` 四类统计）。用真实 `Qwen3-4B-Instruct-2507` tokenizer 逐轮对比训练 `ContinuousTokenBuilder` 与评测重渲染计数：初始 prompt 精确相等（`261 == 261`），此后每工具轮评测因 `<tool_call>` JSON `sort_keys=True` 重渲染边界分词比训练**偏严 `+1 token/turn`**（2–20 轮累计偏严 +2～+20 tokens）。属工程同口径但非 bit-exact，文档诚实保留该边界。

### 3. `17.90% protocol_error` 真实根因分解（锁定 Base `runs/base_awm_unseen_20t_16k`，SHA `19f34316...`）
- **排查动机**：锁定 Base 评测报 `protocol_error = 179/1000 (17.90%)`，且代码未单独判断该轮 `finish_reason == "length"`，需确认是否被单轮 512 token 截断误伤。
- **全量实测分解结果（`interim_audit_report.json` SHA `1e10cc69...`）**：
  - **`too_many_tool_calls`（`> max_parallel_calls=1`）**：**`168 / 179（93.85%）`**（`166` 纯并行 + `2` 组合；调用数分布 `2次=67, 3次=59, 4次=27, 5次=7, 10次=4, 6次=2`），其中 **`160/179（89.4%）` 发生在第 0 轮**，且 `finish_reason == "stop"` 高达 **`171/179（95.5%）`**；
  - **`finish_reason == "length"`（512 token 截断导致未闭合 `<tool_call>`）**：仅 **`8 / 1000（0.80%）`**（`7` 纯未闭合标签 + `1` 组合，均为 `create_meal_plan_days` / `bulk_create_telemetry_points` 等超大 JSON 数组参数）；
  - **纯 JSON 语法错误 `parse_error`**：仅 **`5 / 1000（0.50%）`**；
  - **被 Option A 覆盖掉的 verifier `complete`**：`0`。
- **结论与下游警示**：
  1. `protocol_error` 并非 512 截断所致，而是 Base 模型首轮倾向并行发多个 tool call 与锁定 `max_parallel_calls=1` 契约冲突（也直接解释了为何旧 6-turn 宽松脚本得 `21.60%` 而严格 Option A 得 `17.40%`）；截断对 `Avg@4` 的理论敏感度上界 `< 0.8%`，保持锁定口径不抖动。
  2. Screening 与 eval/train 三处完全一致：**均将 `protocol_error` 记为正常非 infra 失败**（已核查 screening 前 4,000 条中 735 条 protocol error 全部按正常失败计入，零误丢 `dropped_5xx`）。
  3. 因为训练端强制 `max_parallel_calls=1`，**后续 BFCL v4 评测必须重点监控 `parallel` / `parallel_multiple` 两类是否退化**。

---

## 五、实验设计层面的关键发现与数据驱动决策

### 1. 否决 GiGPO 主线（Pilot 真实数据负结论）
- 在 `runs/pilot_20step_n8_fsdp2` 的 326 条真实轨迹（162 条改库轨迹、134 个独立 `(prompt_id, db_hash_before)` 非初始状态锚点）上，被 `>=2` 条轨迹重访的状态锚点数为 **`0/134（0.0% << 15%）`** → 正式归档为负结论，不投入 GiGPO 实现。

### 2. 为什么旧 default `pool_prod_2000`（`mixed-only`）在数学上不可行，以及正式主池 `pool_frontier_1200`
> **当前配置默认**：`configs/base.yaml` 的 `data.train_files` 已设为正式主池 `runs/pool_frontier_1200/pool_frontier_1200.jsonl`（旧 `pool_prod_2000` 仅保留为历史目标命名，不再作为默认路径）。

- **真实数据事实（Screening 已完成 `1,000/3,000` 候选 = `4,000/12,000` 轨迹，SHA `1e10cc69...`）**：
  - Track A `normal`（`n=832`）：`0/4=643 (77.3%)`、**`1..3/4 mixed=75 (9.01%)`**、`4/4=108 (13.0%)`、`dropped_5xx=6 (0.72%)`；线性投影 2,505 候选仅产出 **`~226` 条 mixed**，即使筛完冻结集全部 6,104 行也仅 `~458` 条，与默认 `target_pool_size=2000` 要求的 `1,670` 条存在 **3.6×–7.4× 数学硬缺口**。
  - Track B 三子类（`n=168`）：`param_missing` `mixed=15/57 (26.3%) → ~43`、`state_deficient` `mixed=17/56 (30.4%) → ~50`、`tool_missing` `mixed=24/55 (43.6%) → ~72`，三子类可均衡支撑 `15–18%` 配额。
  - Track A verified 成功轨迹已采集 **`567` 条**（投影 3,000 候选约 **`~1,700` 条**供 Arm 0 SFT，含 `mixed` 与 `all_pass` 全部官方 verifier 通过轨迹）。
- **科学性权衡（参考 STaR/RFT、DAPO Dynamic Sampling、Dr.GRPO/GVPO）**：
  - 若永久只保留 `mixed (1..3/4)`、彻底扔掉全部 `0/4` 组，会产生两个结构性缺陷：① **STaR/Arm 0 SFT 之后能力提升**，大量 Base `0/4` 题会变成 RL 可解前沿（DAPO Dynamic Sampling 正是在线过滤而非离线永久丢弃前沿难题）；② **GVPO-TACA 的核心机制证据**（Pilot 中在 `0/8` 零方差组恢复 `14/30 = 46.7%` 含 `hard` 轮梯度，使有效学习组从 `4/40` 增至 `18/40`，注意这是**机制梯度恢复信号，不是最终指标提升 4.5×**）恰恰作用于 `0/8` 失败组；全扔 `0/4` 会削弱 `Arm 2b (gvpo_taca)` vs `Arm 2b (group_centered)` 与 `filter_groups.metric=turn_metric` 的对照检验力。
- **最终拍板（诚实命名、零静默放宽、对齐外部成熟研究、同一批 3,000 outcomes 零额外 GPU 成本）**：
  1. **对齐 AWM 多样性与重工具覆盖（`DEC-021`）**：AWM 原论文（arXiv:2602.10090v2）在 526 env / 3,315 tasks 上训练，环境多样性 10→100→526 单调提升泛化且约 27% 任务始终未解出；静态 270 题小池在 80-step 下会高频重复且易丢弃 `bucket_heavy`（`>42 tools`）难题。因此在 `pool_builder.py` 修正 `MAX_MODEL_LEN=24576`、保留默认 `selection_policy="mixed_only"` fail-closed 契约不变的同时，将 `mixed_plus_frontier` 补齐逻辑升级为 **`bucket_heavy` 保比例 + 跨 scenario 轮询最大化环境多样性**：
     - 产出诚实命名的严格 `mixed-only` 对照/辅助池 **`runs/pool_mixed_pure/pool_mixed_292.jsonl`**（SHA256 `b6ad357d...`，`292` 题 = `244` normal + `48` boundary `16/16/16`，`16.44%`，`bucket_heavy=55`，不替代主池）；
     - 产出预登记正式 80-step RL 主池 **`runs/pool_frontier_1200/pool_frontier_1200.jsonl`**（SHA256 `b4a7bf62...`，`1,200` 题 = `1,002` normal + `198` boundary 精确 `66/66/66` (`16.5%`)，`0% all_pass`、`0% dropped_5xx`、`402` mixed (`33.5%`) + `798` frontier (`66.5%`)，覆盖 **`721` 个独立环境**、`bucket_heavy=202 (16.83%)`），并完整留存 3,000 候选全量 `all_candidate_outcomes.jsonl` 与 `MANIFEST.sha256`（`screening_run_manifest.json` SHA256 `89c744ad...`）。
  2. **解开 GVPO-TACA 与 `filter_groups` 冲突（`DEC-023`）**：参考 DAPO Dynamic Sampling（arXiv:2503.14476）与 Online Difficulty Filtering（EACL 2026），若主对比同时开启 `filter_groups.enable=true, metric=r_task`，`0/8` 全失败组会在进 `compute_advantage` 前被整组丢弃，导致 GVPO-TACA 在零方差组的 `hard` 轮恢复机制完全没有触发机会。因此明确分层：
     - **第一优先级主对比（方案 A，旗舰立意）**：在 **`pool_frontier_1200`** 上设 **`algorithm.filter_groups.enable=false`**（现为 `configs/base.yaml` 默认）对比 `Arm 2b (gvpo_taca, b_max=0.0)` vs `Arm 2b (group_centered)`，同时保留完整 `0/8` 零方差组恢复与 mixed 组内轮级重加权，且两臂无补采开销、wall-clock 公平；**诚实口径**：默认 `gvpo_taca + b_max=0.0` 检验的是确定性 `hard`/`exec` 轮级重加权 + 零方差组恢复，`b_max=0.20` 才是 TACA `b_x_z` 投影消融，`c_hard=0` / `b_exec_enabled=false` 分别消融 `hard`/`exec` 重加权；
     - **第二优先级消融（方案 B，DAPO 对齐）**：显式覆盖 `filter_groups.enable=true`，对照 `metric=turn_metric`（仅编码 `r_task` 类别 + `hard` 轮 bits `0..19`；`exec` 位已移除、bits `20..39` 保留为 0；过滤规则为仅丢弃 `r_task` 零方差且全组 `hard_mask==0` 的纯死组/饱和 `8/8` 组，保留含 `hard` 信号的全同 hard 组与 mixed 组）与 `metric=r_task`（纯 DAPO 终局过滤，TACA 仅作用于 mixed 组内重加权；manifest 记录 `zero_var_groups_filtered_by_r_task=true` 并输出 WARNING，但不 raise）；每步记录 `all_pass` / `0-pass` 组占比监控静态池老化（若 `all_pass` 迅速飙升则参考 SWE 长程 RL arXiv:2508.03501 在阶段间用新模型刷新难度分层）。
  3. **Arm 0 SFT 过程质量与每题去主导精选（`DEC-022`）**：参考 WebSailor RFT（arXiv:2507.02592）、TopoCurate（arXiv:2603.01714）、TQS（EMNLP 2026 Findings）与 WebSTAR（ACL 2026），实测原始 verified 成功轨迹约 70–75% 被简单 `4/4` 全对任务主导。在不引入 LLM judge 且不放松严格 verifier/schema/声明工具/零 unseen 检查的前提下，已在 `src/gate5b/arm0_sft.py` 与 `scripts/build_arm0_sft_dataset.py` 落地：
     - 关联 screening `outcomes.jsonl` 限制 **`all_pass (4/4)` 每题最多 `1` 条、`mixed (1..3/4)` 每题最多 `2` 条**；
     - 确定性结构质量排序：同题内优先保留 `mixed` 中的错误恢复轨迹（`had_error_recovery`）、更少重复完全相同工具调用、高效轮次，并按 `--max-dup-tool-calls 2` 剔除明显重复循环；
     - 传入 `--tokenizer-path` 显式按 `<=24576` tokens 预过滤，在 `arm0_sft_meta.json` 全量记录每题重数、env/task/bucket 覆盖率、mixed/all_pass 比例、错误恢复条数与拒绝原因分类；SFT 完成后同步监控 Track B 合规拒答是否退化。

### 7. `S2` 强教师部署与 Thinking-2507 解析防坑（`DEC-025` 实测要点）
- **A100-80GB 原生 BF16 优于 FP8**：A100 为 Ampere (`sm_80`)，无原生 FP8 Tensor Core；`Qwen3-30B-A3B-{Instruct,Thinking}-2507` BF16 权重 `56.87 GiB`，在 `--gpu-memory-utilization 0.92` 下仍留出 **`15.21 GiB`（`156,672 tokens`）KV cache**，且配合 `prefix_caching`（命中 90–92%）可在 `concurrency=20–28` 下吃满 100% GPU 且零量化损失。
- **`vllm==0.35.0` CLI flag 变更**：`vllm 0.35.0` 已移除 `--enable-reasoning`，仅需传 `--reasoning-parser deepseek_r1`（提前跑 `--help` 核验避免启动报错）。
- **`Qwen3-30B-A3B-Thinking-2507` 模板与防污染设计**：官方 `chat_template` 在 `add_generation_prompt=True` 时于 prompt 末尾自动注入 `<|im_start|>assistant\n<think>\n`，因此模型输出直接从思考内容起笔并以 `</think>\n` 结束。为防止 thinking 污染 SFT 或误触发 `parse_hermes_tool_calls`，独立脚本 `scripts/run_teacher_thinking_rollouts.py` 实现 fail-closed 剥离：① `finish_reason=="length"` 或缺失/重复 `</think>` 直接拒绝整条轨迹（零硬截断）；② 仅剥离后的纯 `visible_text` 进入工具解析与 `messages`，thinking 永不写回历史；③ 用真实 `Qwen3-4B-Instruct-2507` tokenizer 逐轮校验 visible assistant `≤512` 与总容器 `≤16384/24576`。
- **切教师前务必先 `SIGTERM` 清理 `awm_env_server.py`**：中途暂停旧采集会残留活跃会话，发 `SIGTERM` 后服务端自动关停全部会话并删空 `owned_shm_root`（已实测 `ZERO_GATE5B_SHM`）。

### 8. Qwen3-1.7B × `1×L4` 验证排错：`apply_chat_template_kwargs` 的 OmegaConf `DictConfig`

- **阶段 sync 2-step 实测（`141f415`，`runs/qwen17_rl_sync_2step_v2`，2026-12-16）**：L4 22GB + Qwen3-1.7B Base，`fsdp2 + bf16 + offload_policy/param/optimizer_offload=true, util=0.65`，`data.apply_chat_template_kwargs={"enable_thinking": false}`，`bs=2, mini=2, n=8, steps=2`，`rc=0`，wall `399.9s`；Step1 `149.04s`（首次 TileLang JIT），Step2 `63.60s`（gen `12.32s`, update_actor `37.78s`, update_weights `4.41s`），actor peak `6.10 GiB` / 总 GPU 峰值约 `8.3 GiB`；32 条轨迹（24 normal + 8 boundary）、`infra=0`、AWM `explicit_concurrent=32 / fallback=0`；`adv_hook` 两步均 `gvpo_taca` invoked、`total/kept/zero_var_groups=2/2/2`、`zero_var_groups_with_signal=1→2`、`hard_turn_count=8→16`、`adv_nonzero_frac=0.3757→1.0`；`actor_metrics` 全部 `sc_support_aligned=1.0, q_mass_mean=1.0, fallback=false`；32/32 轨迹 `topk_check` 通过（`rank64_neginf_frac=1.0, dup_slot_rows=0, unaligned=0`）。
- **本阶段踩坑 1（已修 `141f415`）**：命令行 `--override data.apply_chat_template_kwargs={"enable_thinking": false}` 进入 worker 后为 OmegaConf `DictConfig`；`awm_agent_loop._render_once` 原先用 `isinstance(template_kwargs, dict)` 校验并 fail-closed，导致首次 sync 2-step 全部 rollout worker 抛 `RuntimeError: ... must be a mapping, got DictConfig`（失败现场归档 Drive `runs/qwen17_rl_sync_2step_failed_template/`）。修复为 dict / `.items()` mapping 均转为普通 dict 后传入 `apply_chat_template`；并同步 `eval_base_awm_unseen.py` 支持 `apply_chat_template_kwargs`（默认 `{}`，CLI 可用 yaml inline map 覆盖）。
- **本阶段踩坑 2（已知口径）**：`trajectories.jsonl` 对 Track B 的 `r_task` 是 agent loop 落盘时的 `None`/初始 `0.0`（因为 Track B 不调用 Track A verifier，reward 后在 `reward_extra_info.gate5b_traj` 才更新）；训练侧 `adv_hook` 中 Track B 合规拒答为 `r_task=+0.5`（已观测到），违规为 `-1.0`，hard adv=-0.25；评估证据时不要直接读 trajectories 顶层 `r_task` 当最终 Track B reward。
- **阶段 A-1 `colocate_async` 2-step 实测（`runs/qwen17_rl_async_2step_v1`，Drive 同步）**：`git_head=b2bba96`，`rc=0`，wall `318.4s`；Step1 `78.58s`（gen `18.44s`/actor `54.84s`/weights `4.16s`），Step2 `63.48s`（gen `8.36s`/actor `38.10s`/weights `5.09s`/save `11.76s`），actor peak `6.10 GiB`；32 条轨迹（24 normal + 8 boundary），0 infra，AWM `explicit_concurrent=80, fallback=0`；`adv_hook` 2 次均 `gvpo_taca` invoked、`zero_var_groups=2`、`zero_var_groups_with_signal=1→2`、`hard_turn_count=8→16`、`hard_turn_tok_ratio=0.3705→1.0`；actor 全部 `sc_support_aligned≈1.0, fallback=false, q_mass=1.0`；32/32 topk 通过。诚实边界：2-step 内 `version_span=0 / trajectory_spans=1 / staleness=0`（未跨越权重版本，跨版本 stale span 需 80-step 观察）；退出后 AWM `active_sessions=16`（async 预取在途会话，800s 内 TTL 回收或 SIGTERM 清理）。
- **排错/下一步**：80-step 用 `watch_run.py --sync-every-steps 10` 监控并每 10 步 rsync；`--override trainer.default_local_dir=<out-dir>/checkpoints` 隔离 checkpoint；AWM 用 SIGTERM 优雅重启以清空上一阶段会话。操作记录持续追加到本文件与 `HANDOFF.md`。

---

## 六、当前真实状态与尚未验证边界（截至 2026-12-17 16:21 UTC；2026-12-18 目录对账同步）

- **已完成并落盘 Drive + SHA256 核验**：
  - `1×L4` Step 0（P1–P4）、Sync 1-step、Async 2-step、20-step Pilot；
  - `A100-40GB` `16384/24576 + offload_policy=false` 2-step 探针（`runs/a100_probe_16k_nooffload`）；
  - `A100-80GB` 锁定口径 Base `AWM-Unseen-250`（`runs/base_awm_unseen_20t_16k`，`Avg@4=17.40% [13.13%, 21.81%]`，`infra=0`，`dev_shm_leak=0`）及其 `protocol_error` 全量分解；
  - `A100-80GB` 3,000 候选 `12,000` 条真实 OpenEnv Screening 全部完结（`screening_run_manifest.json` SHA `89c744ad...`），已产出并备份 Drive：**主池 `runs/pool_frontier_1200/pool_frontier_1200.jsonl`**（SHA `b4a7bf62...`，现为 `configs/base.yaml` 默认 `data.train_files`）与**严格 mixed 对照池 `runs/pool_mixed_pure/pool_mixed_292.jsonl`**（SHA `b6ad357d...`）；
  - **`A100-80GB` `S1` Arm 0 SFT 全闭环与配对评测**：精选 `655` 条（`354 mixed + 301 all_pass == 655`，SHA `aff8df6e...`）→ `50/50` 步训练合并核验 `lora_alpha==32`（`gate5b_merge_meta.json` SHA `59df3a6a...`）→ 锁定 `16384/24576` 配对 `AWM-Unseen-250`（`runs/s1_sft_awm_unseen_20t_16k`, `summary.json` SHA `33b350a9...`）实测 **`Avg@4=19.20%`（相对 Base `17.40%` 净增 `+1.80 pp`, 95% paired CI `[+0.40 pp, +3.31 pp]` 统计显著，`protocol_error 17.9%→15.2%`）**；
  - **`A100-80GB` `S2-Hybrid` SFT 全闭环与配对评测（锁定 `S*`）**：`DEC-025` 教师选型定案——`Instruct-2507` 40 题 pilot `4/40=10.0%`（`6/80=7.5%`，扩量 `122/986=12.4%`），`Thinking-2507` `2048` 仅 `2/40`（`63.75%` 截断）、`4096` 仅 `4/40=10.0%`（`4/80=5.0%`, `802.3s` 7× 耗时）**淘汰且不再切换新教师**；`S2-Hybrid` 数据集 `727` 条（SHA `a5fce011...`）→ `56` 步 `1,477.9s`、`727/727` 零跳过、`train_loss=0.1921`、`lora_alpha==32`（meta SHA `c042eaea...`）→ 锁定配对 `AWM-Unseen-250`（`runs/s2_sft_awm_unseen_20t_16k`, `summary.json` SHA `e003e590...`）实测 **`Avg@4=20.70%` `[16.10%, 25.50%]`（相对 Base `+3.30 pp [+1.77, +5.00]` 强统计显著，相对 S1 `+1.50 pp`；诚实注记 56 vs 50 步）**，`463.0s`，`n_infra=2`，`dev_shm_leak=0`。**正式锁定唯一 RL 起点 `S* = runs/arm0_sft_s2/model/merged`**（Arm1/2a/2b config 默认指向它；Arm0-RL 保持 `null` 从 Base 起步）。
  - **单卡 A100-40GB 1.7B/4B 阶段（2026-12-17 完成，`DEC-031`）**：1.7B 9 次 2-step probe、A/B/C/E1/E2/G/D 10 步消融、Arm1/Arm2a 3 步冒烟、resume 2+2、PEFT merge 与 AWM-Unseen-250 sanity 全部完成（Base `11.20%` vs ArmA `11.10%`，paired `-0.10pp` CI `[-0.71,+0.49]`，仅机制/工程证据，无质量增益；**G `b_max=0.20` 仅参数生效，`b_x_applied_groups=0`、`b_x_z` 投影未触发**）；4B `S*` Arm A（`gvpo_taca`）/Arm B（`group_centered`）80/80 步、merge 与配对 AWM-Unseen-250 完成：A `Avg@4=26.20%`（vs Base `+8.80pp [5.60,12.04]`、vs `S*` `+5.50pp [2.51,8.50]`），B `25.40%`（vs Base `+8.00pp [4.71,11.39]`、vs `S*` `+4.70pp [1.52,7.86]`），A vs B `+0.80pp` CI `[-0.70,+2.40]`（不显著）；最终汇总 `runs/qwen4b_stage3_4_automation_summary.json`（16:18:55 UTC）；A100-40GB 结果仅作 preliminary，不写入 4×4090 论文主表。
  - **审计修复已落地**：`scripts/watch_run.py` 统一看门狗（默认 `--gpu-idle-timeout 600s`）；`configs/base.yaml` 默认 `filter_groups.enable=false`（Scheme A）+ `data.train_files=runs/pool_frontier_1200/pool_frontier_1200.jsonl` + `loss_scale_factor=512` 固定说明；新硬件 overlay `configs/hardware/colab_1x_a100_80g.yaml`；`turn_metric` 仅编码 `hard` 轮（bits `0..19`；exec 位已移除），`filter_groups` 的 turn_metric 过滤规则；统一 `truncate_obs_text` 1200 字符截断；`eval_base_awm_unseen.py` 新增 `n_non_protocol_error_rows` / `non_protocol_error_pass_rate` 诊断；SFT `<|im_end|>` 标签修复与 `bs=1×accum=16, bf16` 默认固化（仅对后续新 SFT 训练生效）。
- **尚未验证/未完成（4×4090 正式主矩阵前仍需处理）**：
  - **`4×RTX 4090` 多卡扩展性与 P0-0 实测**：B3（`configs/hardware/autodl_4x4090.yaml` 显式 `fsdp2+bf16` + 实机 2-step probe）与 B5（`environment.lock` 补 `streaming_dataloader.py`、干净 commit `git_dirty=false`）未清零；当前无 4×4090 实机 → NO-GO；
  - **训练臂下游评测**：`BFCL v4 Path B` 与 $\tau^2$-bench finalist 增测尚未跑（仅保留 Base W0 BFCL 66.55% 归档；1.7B/4B A100 单卡结果不混入论文主表）；
  - **`b_max=0.20`/`b_x_z` 机制**：1.7B G 实测 `b_x_applied_groups=0`、`taca_b_x_z_mean/max=0`，投影未触发；需在具备触发组的数据/配置上补验后才能评价其效果（4B 主臂默认 `b_max=0.0`）；
  - **其他单卡未扩展项**：4B C/D/E/G 消融、80GB 单独 RL 吞吐探针、Arm 0-RL / 1.7B 长步数/多 seed 扩展均未在本轮单卡阶段执行（当前单卡使命收束；4×4090 到机后按 `PLAN_4X4090_MATRIX_AND_BUDGET.md` 执行）。

---

## 七、Phase 3 Round 2 工程修复与本地闭环（2026-12-19）

> 当前仅在本地工作区完成代码改造与 8 项 CPU 静态/单元 L1 校验（`=== ALL L1 CHECKS GREEN ===`），未 commit/push，未产生新 GPU/OpenEnv 结果（禁止当作 GPU 证据）。

- **P0-1 异步确定性**：`streaming_dataloader.py` 在 `_register_prompts` 为每个 partition 维护单调 `dispatch_seq` 并写入 TransferQueue `prompt_tag["dispatch_seq"]`；`_sync_metadata_from_transfer_queue` 清空后从 tag 恢复并维持 `_next_dispatch_seq = max(seq+1)`（防 resume 归零撞号）；`_select_prompt_uids` 按 `(prompt_steps, dispatch_seq, str(key))` 排序；`_materialize_batch` 不再依赖 `partition_snapshot.items()` 插入顺序，而是按 `selected_prompt_uids` 主序展开、组内按 `parse_trajectory_key` 排序；`_clear_groups`/物化同步清理 `prompt_dispatch_seq`。`environment.lock` 已补录 `streaming_dataloader.py` 并更新 `trainer_base.py`（6 文件 SHA256 与当前磁盘一致）。
- **P0-2 指标低报修复**：`summarize_run._summarize_actor(rows, *, num_steps=None)` 对 `d_kl_rev_in/d_kl_ps_q/kl_loss/leak_barrier`：保留旧行均值 `*_microbatch_raw_mean`；新行携带非空 `global_step` 时按 step 求和后再跨实际写入步平均（被 P0-6 跳过的步不进入分母）；legacy 无 `global_step` 按 `sum/max(num_steps,1)` 回退并记 `actor_agg_mode`（`global_step_sum|legacy_total_div_steps|raw_row_mean`）。`rsc_tis.py` 额外写入 `resp_tokens` 与可用 `global_step`。Layer 0 复核旧 4B `actor_metrics` 低报 `16.84×/16.89×`。
- **P0-3 支持集标量掩码**：`rsc_tis.mount_support_guarded_kl` 在三分支前安全解包 `m_out.get("sc_train_head_mass")`，形状不匹配 fail-closed；`response_mask.any()` 为真时对 `sc_support_aligned/sc_support_unknown/sc_sampler_head_mass/sc_train_head_mass` 求 response-masked 均值，空掩码走有限安全回退（绝不对空张量 `.mean()` 产生 NaN），并通过 `masked_support_scalars` 传给全部 `ppo_clip/rsc_tis/sfc_kl` 的 `_emit_actor_metrics`；旧伪均值 `0.1397/0.1401` 的真值为 `0.999885/0.999860`。
- **P0-4 Eval 与双模式非零率**：`eval_base_awm_unseen._apply_verify_outcome` 保留 `verifier_reward_type`，按协议错误优先/预算截断次之计算 `override_reason`，非 infra 的 override 行改写 `reward_type=override:*` 且 `r_task=0`，并统一写 `scored_pass = (not infra and r_task>0)`；summary 统计 `max_turns_empty_final_pass_count` 与 `port_toctou_retries_total`；`gvpo_taca.py` 与 `compute_group_centered_advantages` 均上报 `adv_nonzero_frac_all_tokens`（分母为传入函数全部非 5xx 轨迹的 valid response tokens，包含 group_centered 丢弃的零方差组），保留旧 `adv_nonzero_frac`。
- **P0-5 OpenEnv 端口 TOCTOU 与归属校验**：`tool_env.py` 保持 Stdlib-only，新增幂等惰性 `install_openenv_port_guard()`（OpenEnv 缺失时返回 `False`）；`_PORT_LOCK` 仅保护 `_IN_USE_PORTS` 微秒级登记/释放，绝不在 `Popen/start/_wait_for_ready` 期间持锁；`ScenarioProcess._get_random_port` 64 次尝试获取唯一空闲端口，`start` 异常/进程退出与 `stop` 释放端口，`_wait_for_ready` 轮询期间检测 `self.process.poll() is not None` 并立即抛错。`eval_base_awm_unseen.py` 启动挂载并加载 CSV `task/schema_sig`，每次 `reset + ListToolsAction` 后校验 `num_tools`、`obs.task` 与同 scenario 工具名集合，不匹配关闭重试最多 2 次并记 `port_toctou_retries`、仍失配 fail-closed infra；`awm_env_server.py` 同样启动挂载并在 reset 后校验 task/工具集一致性，失配清理会话目录后重试最多 2 次。
- **P0-6 严格零优势步安全跳过**：`register.py` 在 `adv = adv * mask.float()` 后立即计算 `advantages_abs_sum`，公共出口对两种 advantage_mode 统一输出 `adv/is_strict_zero_batch` 与 `adv/advantages_abs_sum`；`trainer_base.py` 在 `_step_once` 仅跳过 `self._update_actor`，写 `actor/skipped_strict_zero_step=1.0`、`actor/pg_loss=0.0`、`actor/grad_norm=0.0`、`timing_raw.setdefault("update_actor", 0.0)`，并**完整保留 `self.on_step_end()`**（`on_sample_end()` 已 sleep vLLM 副本，必须由 `on_step_end()` 唤醒，否则死锁）。

---

## 八、Phase 3 Round 4 TACA v3 / D-Minimal 落地与 CPU 验证（2026-12-21）

> 口径声明：本节全部为 **CPU 确定性实现与真实 4B Wave 1B 归档数据离线复算/单测**，**尚无本轮 TACA v3 或 D-Minimal 的 GPU / OpenEnv 在线训练结果**；GPU 指标一律标 `[待实测]`，不得把本机离线/静态结果当 GPU 证据。

- **TACA v3（`src/gate5b/gvpo_taca.py` + `register.py` / `runner_config.py` / `runner_manifest.py` / `configs/base.yaml`）**：
  - 状态键 `H(m)` 为同轨因果有效写历史 `(tool_name, args_hash)` 有序元组，`valid_mutated` 绑定 M6 写成功锁（AWM 真实成功写 `reward_type=="tool_call_ok"` 且 HTTP 2xx；`http_500_app/500`、非 2xx、`tool_not_found` 等脏写不得入 `H(m)`）；不再使用墙钟 `db_hash_before` 作状态键。
  - K=8 组内状态-动作图（状态/边按轨迹唯一计数，循环/重复/dup_noop 掩码），层次经验贝叶斯 $\tilde p(u)=(k(u)+\kappa p_0)/(n(u)+\kappa)$（$\kappa=2.0$）与 $\Delta_{loc}/\Delta_{glob}$；M1 非工具轮可达性锁 `k(u)>0 and k(e)n(u)<k(u)n(e)`（`k(u)==0` 的死胡同错写后末文保留 `fail_postfault_prose`）；M2 胜轨非空 `H` 且非真实写库轮只保留局部 $\phi=s_i\Delta_{loc}$ 剥离 $\Delta_{glob}$，真实写库轮保留局部+全局。
  - M3 箱式水填充精确求解 + `paint_fp32_conserved_exact`：删除 `use_global_box=True` 越界回退、采用 `adv[s:e]` 切片赋值、残差统一吸收仅落在单轮箱式界内，`|residual|>5e-5` 时在同轮/可用解锁轮前 $r$ 个有效 token 做 `±1 ULP` 微调（目标 `<=1e-6`，绝不越界/改锁定只读轮）；`strength>0` 的 normal mixed 组在 `compute_gvpo_taca_advantages` 内独立闭合返回，绕过 legacy `bad_tok_m/b_x_z/二次 clamp`；运行时断言轨内 `|sum-target|<=1e-4`、L1 误差 `<=1e-4`、无翻号、无 `a_clip` 穿透。
  - ELCA 跨段防淹没：写库组非故障末文权箱 `[text_weight,1.0]`（主档 `0.70`）；纯只读任务自动锁 `w_text=1.0`。
  - 零方差正交开关 `gate5b.zv_fault_budget_ratio`（默认 `0.0`，范围 `[0,0.05]`）：两遍扫描严格以 `step_normal_mixed_abs`（仅 normal 且非零方差组，排除 Track B）定标，预算与新增负质量 `<=ratio*step_normal_mixed_abs`；全零步 `step_normal_mixed_abs<=1e-9` 时预算/惩罚强制 `0.0` 保护 P0-6 `strict_zero`；仅作用于 `boundary_mode=="normal" & is_zero_var & mean_r<0` 的 `protocol_error / tool_not_found / is_dup_noop` 轮，绝不碰 Track B / all-pass / exec。`runner_config.compose` 对非法值、`advantage_mode!=gvpo_taca`、`match_protect_redistrib_cap>0`、strength 与 legacy 开关（`match_protect_alpha/c_hard/b_exec_enabled/b_max`）冲突、zv 与 `filter_groups.enable=true & metric=r_task` 冲突 fail-closed；并新增 `no_rsc` typed loss mode。
  - 新增恰好 3 个配置键（`gate5b.taca_v3_strength` 默认 `0.0` 范围 `[0,3]`；`taca_v3_text_weight` 默认 `1.0` 范围 `[0.1,1]`；`zv_fault_budget_ratio` 默认 `0.0` 范围 `[0,0.05]`），全部写入 config/manifest `key_params.gate5b`.yaml 与 `advantage`、`adv_hook.params`，并同步透传 `gate5b_adv_est` 与 `register.py`。预注册主配置 `(2.5, 0.70)`、稳健对照 `(2.0, 0.75)`，禁止评测集二次调参。
  - 新增 normal-mixed 同分母指标 `taca_v3_nm_groups/applied_groups/moved_ratio/tool_l1_share/good_tool_bias/l2_var_ratio` 等，`turn_diag` 每轮写 `role/w`，`compute_group_centered_advantages` 同步输出 nm 指标以便 S0 同分母对比（不使用保留零方差组的 `kept_groups` 口径跨配置比较）。
  - **`s=0` 等价前提**：`base.yaml` 默认 `c_hard=0.25, b_exec_enabled=true` 仍是旧 TACA-v1；只有同时显式 `c_hard=0.0, b_exec_enabled=false, b_max=0.0, match_protect_alpha=0.0, match_protect_redistrib_cap=0.0, zv_fault_budget_ratio=0.0` 才与 `S0` 逐 bit 等价（`group_centered` 或 legacy 开关开启时不要宣称 v3 `s=0` 等价）。
- **D-Minimal（`rsc_tis.py` + 锁内 2 个 `verl` 文件 + `environment.lock` + `configs/arms/arm_no_rsc.yaml`）**：
  - 显式 opt-in `no_rsc`：`rollout_correction.py` 允许 `gate5b_loss_mode="no_rsc"` 且 fail-closed 要求 `score_centering=False`、`bypass_mode=True`、`loss_type in ("reinforce","ppo_clip")`、`rollout_is in (None,"token")`、`rollout_is_batch_normalize=False`、`rollout_rs=None`；其余模式仍锁 `score_centering=True`。`rsc_tis.py` 在 `SUPPORTED_LOSS_MODES` 加 `no_rsc`、`_assert_arm_matches_rollout_correction` 校验 no_rsc、`resolve_loss_mode` 支持、`mount_support_guarded_kl` 对 no_rsc fail-closed（真正 No-RSC 走 verl 原生 `ppo_loss` 路径，无平行 loss）。
  - `trainer_base.py`：`_balance_batch` 对 `is_padding=True` 合成行 tag 的 `min/max_global_steps=-1`；`_compute_advantage` 为每轨迹写 `version_span=max_global_steps-min_global_steps` 与 `traj_staleness=(global_steps-1)-max_global_steps`（padding 行 -1）随 `advantages/returns` 入 TQ；`_update_actor` `extra_info` 补 `global_step`。
  - `rsc_tis.py` 新增 `_version_span_bucket_metrics`：以支持集归一化 **`(log_probs - log_support) - old_log_probs`**（不是全词表 `log_probs-old_log_probs`）计算 `by_version_span` 与 `by_staleness` 三桶（`0/1/2+`）的 `seqs/resp_tokens/ess/is_clip_frac/d_kl/sc_train_head_mass`，所有统计按 `response_mask` 掩蔽、tag `-1`/padding 行排除，落盘 `actor_metrics.jsonl`。`environment.lock` 已同步两文件行数/SHA256（`rollout_correction.py` 708 行、`trainer_base.py` 2174 行，6/6 校验通过）。
  - `configs/arms/arm_no_rsc.yaml`（`loss_mode=no_rsc, score_centering=false, reinforce, token TIS cap 2.0`，CLI 可 `rollout_is=null` 做纯 vanilla REINFORCE 消融）；新增 `configs/hardware/autodl_4x32g.yaml` 并修正 `autodl_4x4090.yaml`：显式 `strategy=fsdp2 + fsdp_config{strategy:fsdp2, fsdp_size=4, model_dtype:bf16, offload_policy:false, param_offload:false, optimizer_offload:false}`（4090 overlay `util=0.55`，4×32GB overlay `util=0.60`、`watermark_batches=2.5` 起测）。配置注释明确**拒绝 V100-32GB（sm_70，无原生 bf16/flash-attn2）**，RTX 5090-32GB（sm_120）须实机核验 `torch 2.14.0+cu130 / vllm 0.35.0 / flash_attn 2.8.3`；记录 L4 17 CU 探针预算（12+12+5+2≈31 步 + 4 冷启动 ≈2.1h ≈10–11 CU）与 `W=2.5 -> 3.0` 阶梯及 `vllm:num_preemptions` 监控（**均未实跑 GPU**）。
- **CPU 验证落盘**：
  - Stage 2 单测 `phase3_research/checks/p3_r4_stage2_unit_tests.py`：**106/106 PASS**（`p3_r4_stage2_unit_results.json`），覆盖 M1 死胡同早停/可达性、M2 写后读剥离 Δglob 与真实写库保留、M3 只读锁轮/长轮 ULP 残差/旧开关下独立闭合、M5 参数与配置 fail-closed/零方差预算与全零步 guard/`s=0` 逐 bit 等价、M6 脏写锁、register/adv_hook turn_diag role·w 与 manifest、D-Minimal no_rsc 与分桶公式/lock/hardware YAML。
  - Stage 3 最终离线复算 `phase3_research/checks/p3_r4_stage2_final_verify.py`（真实 4B Wave 1B S0 50 步 91 normal-mixed / S1 50 步 105 / S2 去重 50 步 96 + prompt 级 bootstrap B=2000 + P1 同总体 + 硬门槛）：**结果见 `p3_r4_stage2_final_verify_results.json` 与 `round4_ds_stage2_worklog.md`；以下仅记录该 JSON 实测，非 GPU 结论**。

  | 配置 | 臂 | normal-mixed 组 | moved%（95% CI，B=2000） | 双口径工具轮占比（tL1 / tAmp） | 覆盖 | Fct（pair/med） | Pct（pair/med） | Post-Clip sum/L1 误差 | 净漂移差（pp） | flips / Track B 差 |
  | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | **PRIMARY (2.5, 0.70)** | S0 | 91 | **15.77% [14.23, 17.18]** | 78.55% / 94.13% | 85/91 (93.41%) | 3.05× / 2.61× | 2.18× / 1.78× | 9.06e-6 / 9.06e-6 | 3.83e-9 | 0 / 0.0 |
  | **PRIMARY (2.5, 0.70)** | S1 | 105 | **16.44% [15.13, 17.66]** | 79.21% / 93.44% | 98/105 (93.33%) | 3.00× / 2.38× | 2.37× / 1.91× | 1.62e-5 / 1.62e-5 | 4.84e-9 | 0 / 0.0 |
  | **PRIMARY (2.5, 0.70)** | S2 去重 50 步 | 96 | **16.00% [14.58, 17.24]** | 79.76% / 94.72% | 88/96 (91.67%) | 3.27× / 2.44× | 2.42× / 1.90× | 1.62e-5 / 1.62e-5 | 2.82e-8 | 0 / 0.0 |
  | Robust (2.0, 0.75) | S0 / S1 / S2 | 91/105/96 | 13.46% / 14.10% / 13.71% | 78.95–80.23% / 93.41–94.62% | 85/91, 98/105, 88/96 | 2.43–2.60× / 2.01–2.22× | 1.86–2.00× / 1.62–1.71× | ≤1.65e-5 | ≤6.36e-9 | 0 / 0.0 |
  | `s=0`（显式旧零开关） | S0 / S1 / S2 | 91/105/96 | 0.00%（与 S0 逐 bit max diff=0.0） | 0% / 0% | 0/91, 0/105, 0/96 | — | — | 0.0 | 0.0 | 0 / 0.0 |
  | `zv=0.03` / `0.05`（叠加 PRIMARY） | S0 / S1 / S2 | 同 PRIMARY | 不改变 normal-mixed moved | 不改变 | 不改变 | 不改变 | 不改变 | 同 PRIMARY | 同 PRIMARY | 0 / 0.0；步级 penalty share 峰值严格 3.0% / 5.0% |
  | P1-Fixed 同总体基线（旧 TACA-v2.1） | S0 / S1 / S2 | 91/105/96 | 2.72% / 2.57% / 2.27% | 87.99/89.05/89.99% / 75.97/78.11/79.99% | 51/91, 59/105, 47/96 | — | — | ≤7.92e-5 | ≤5.04e-8 | 0 / 0.0 |

  - **与 Carbon Finding-8 对照解释**：S0 全部指标与 Finding-8 逐项一致；S1 仅 moved 16.44% vs 16.42%、tL1 79.21% vs 79.20%（差 0.02/0.01pp，其余逐项一致）；S2 最终 16.00% 与 mustfix §0 所引 15.31% 的差异系 **M1/M2/M3 修补前后版本差异**：S0/S1 合入修复后 moved 同步 +0.56/+0.74pp、tL1 -1.35/-1.60pp、tAmp +3.61/+2.27pp，S2 实跑 +0.69pp / tL1 -1.35pp / tAmp +2.48pp 呈一致同向位移，且 S2 96 组、88/96 覆盖与 Finding-8 一致；以最终代码实测为准，未降低门槛。
  - **P0-6/zv 保护**：主配置基线 strict-zero 步 S0/S1/S2 = 1/2/2，全部保留为 strict zero；zv 开关 `step_normal_mixed_abs<=1e-9` guard 步 S0/S1/S2=8/6/6 预算=0、全零步无惩罚；`zv_fault_penalty_mass` 全局 S0 5360.44 / S1 5589.94 / S2 5482.12，share 峰值严格 <=3.0%（0.05 档 <=5.0%）。
  - **未验证边界**：尚无本轮 TACA v3 / D-Minimal 的 GPU 训练、真实 OpenEnv rollout、AWM-Unseen 评测或 `vllm:num_preemptions` 实机观测；L4 17CU 探针预算与 AutoDL 4×32GB 硬件准入均为待执行计划，禁止把上表 CPU 离线重放当作 GPU 精度证据。

- **当前未提交边界**：13 个 Allowed 代码/配置文件已修改（`configs/base.yaml`、`environment.lock`、`src/gate5b/{gvpo_taca,register,runner_config,runner_manifest,rsc_tis,tool_env}.py`、`scripts/{summarize_run,eval_base_awm_unseen,awm_env_server}.py`、`verl/verl/trainer/ppo/v1/{streaming_dataloader,trainer_base}.py`）；`HANDOFF.md`/`DECISIONS.md`/`DESIGN_v2.md`/`PROTOCOL.md`/`README.md`/本文档/`PLAN_4X4090_MATRIX_AND_BUDGET.md` 为本地文档同步；9 个既有 `.md` 改动均保留；无 `data/frozen/` 修改；下一轮按 `HANDOFF.md` Phase 3 Round 2 状态节与 `phase3_research/round2_xhigh_blueprint.md` 执行干净的 Layer 1 验证。

---

## 八、Phase 3 Round 3 轮级信用塑形踩坑（2026-12-20）

> 背景：Wave 1B 50 步 `S0/S1/S2` 实盘 + Carbon 红队 + `Arm-P1-Fixed`（`match_protect_redistrib_cap=1.5`）实现 / L1 9/9 / 真实 4B 批次 CPU 离线重放。本轮无新 GPU 结果；以下均为已核实的代码/数据教训。

- **Pre-clip 统计不是守恒（`a_clip=2.5` 会静默削顶）**：训练期 Track A `r_task∈{-1,+1}`，`G=8,k=7` 时失败轨 `A_term=-1.75`；`alpha=0.5, r_max=1.5` 下单 token 理论下压 `1.5×(-1.75)=-2.625` 会被 `.clamp(-a_clip,0)` 截断（旧改动单误按评测 `0/1` 刻度算 `≤2.5`）。必须按 `headroom=clamp(raw_adv+a_clip,min=0)` 做**容量反向定标**（`d_t=min(headroom, alpha*r_max*|A_term|)`、`M_xfer=min(desired_save, C_fault)`），并只按实际转移质量计 `match_protect_mass_saved/redistributed`，使 `redistributed/saved==1.000`、`min=-2.5` 严格成立；`match_protect_mass_cap_limited` 记录容量受限的缺口。
- **重分配靶集不能是全部未保护 token**：`unprot_m=resp_m & ~protected_m` 会把短工具 JSON 轮（~50 tok）与长自然语言收尾轮（150–250 tok）混算，真实败案中 65%–80% 负质量砸到无辜末轮、首个分歧工具轮仅 `1.09~1.11×A_term`。改为因果故障掩码 `fault_m`（首个分歧轮 + 后续所有工具/异常轮；空则回退 `unprot_m`）。真实 4B replay 中 `76%–78%` 转移质量落在工具轮，其余 `22%–24%` 是末轮本身即首分歧轮或回退路径（可接受，需监控拒答/早停）。
- **`c_hard=0.0` 时的 `hard` 分支与漏传入口**：`cls=="hard"` 即使 `c_hard=0` 仍执行 `bad_tok_m |= span_m; raw_adv[span_m]=min(0,a_term)-c_hard`，会把 `a_term>0` 恢复轨中 `budget_truncated/protocol_error` 轮的正优势抹成 0，破坏与 `group_centered (S0)` 逐 bit 等价；必须 `if float(c_hard) > 0.0:` 保护。同时 `gate5b_adv_est` 入口与 `register.py` 一样要透传 `match_protect_redistrib_cap`，漏一处即静默退化为单侧减负。
- **事后共同子集是 Collider**：Wave 1B 表的“固定非协议共同子集” `n=827/891/932/944` 随两臂协议率变化，不能作为主判分母；应使用训练前由 `S*` 唯一划定的正交切片 `S*-Valid (n=828 非 infra)` 与 `S*-Proto (n=166)`，并在论文中同时报全量 Headline。`S1>旧 ArmA(80)` 的 `+0.97pp` 也混入 50 步 sync vs 80 步 async 体制红利（DiD 净 `+0.18pp`，`S* 4/4` 为 `-1.32pp`）。
- **效应量先量后判，不先写预期**：真实 4B 重放显示 `Arm-P1-Fixed` 只搬动 mixed 组约 `2.6%–2.8%` 梯度质量（单侧 A1 引发的 `+3.2~3.7pp` 净正漂移被精确归零），因此 L4+1.7B 十几步只能验证机制（`redistributed/saved=1.000`、`min=-2.5`、同序、长度/工具数方向），**不可能测出显著精度差异**；4×32GB 80 步主判也需注意 `n=828` 单 seed SE≈0.74pp、`+0.5pp` 门控是方向性而非统计显著门槛。`match_protect` 指标记账建议统一用 `mass_redistributed/cap_limited`，不要跨 `cap=0`/`cap>0` 直接比 `mass_saved` 语义。
