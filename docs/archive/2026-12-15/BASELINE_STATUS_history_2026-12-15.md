> **[ARCHIVED 2026-12-15]** 平行评测过程流水；现行状态见 [docs/experiments/BASELINE/STATUS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/BASELINE/STATUS.md)。

# BASELINE — Current Status

> Owner: **anti**  
> Last Updated: 2026-12-15  
> Overall State: **`PREREQ_GATES_PASSED / BASE_EVAL_RUNNING_PARALLEL`**

---

## 1. 已通过（严禁重跑）

- Gate 1–4 / 5a / 6 / 7 全部通过（`CLM-001`）；
- Gate 5b-Colab 4 项组件级冒烟通过（`CLM-002`，但不代表 Gate 5b 通过，见 `CLM-003`）；
- 冻结 CSV 已复制落盘 `data/frozen/` 并 SHA 验签通过（`CLM-018`，2026-12-14；Gate 7 本地落盘项完结）。

---

## 2. 进行中与待完成

1. **进行中（用户授权并行轨）**：`baseline_eval_base_w0`（`BFCL v4` Path B `≥32K` 离线全集 + `AWM-Unseen 250 Avg@4`），由独立 DS 执行 Worker（`opencode` / `opencode-go/deepseek-v4.1-flash`, `effort=max`, `dispatch: ctx_7d408f13e371`, `task: task_138ed74bd07d`, `keptOpen=true`）在 Colab 1×GPU（0 AutoDL 租金）并行执行，为后续 `Arm 0 (SFT)` 门禁（`DEC-001`）与真 `verl` RL 臂提供真实基线分母。
2. **结果验收门禁**：所有分数须回拉本地 `docs/impl_notes/runs/baseline/evidence/` 并附 `path + SHA256`、`MANIFEST.sha256` 及 `/dev/shm` 零残留检查，经 anti 验签后再登记 `RUN_REGISTRY.md` / `CLAIM_LEDGER.md` / `EVIDENCE_MANIFEST.md`。

---

## 3. 并行执行与交互更新日志（每次交互同步）

> 全仓所有子代理 / Worker 对话与命令指派总账见 [docs/tasks/DISPATCH_LOG.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/DISPATCH_LOG.md)；本表保留 `BASELINE` 轨交互摘要并同步更新。

| 时间 (UTC+8) | 交互/事件 | Worker / 模型 | 范围与载体 | 状态 | 备注与下一步 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| 2026-12-15 00:18 | 用户指示另开并行执行 Worker 跑 `baseline_eval_base_w0` 并要求每次交互更新记录 | `dispatch: ctx_7d408f13e371` (`task_138ed74bd07d`, `opencode-go/deepseek-v4.1-flash`, `effort=max`, `keptOpen=true`) | `Base Qwen3-4B`：`BFCL v4` Path B (`≥32K`, 禁 `--tool-call-parser`) + `AWM-Unseen 250 Avg@4`；Colab 1×GPU（0 AutoDL），本地写入隔离至 `docs/impl_notes/runs/baseline/**` | `running` | Worker 已就绪启动；同步回填 `RUN_REGISTRY.md`、`BASELINE/RUN_CARD.md`、`HANDOFF.md`。待 Worker 首次回报 Colab 槽位/鉴权或里程碑后立即续更本表 |
| 2026-12-15 00:52 | 用户提醒通知运行中项目将持久化数据增量落盘至 Google Drive（对齐 `DEC-009`） | `dispatch: ctx_7d408f13e371`（`msg_c0d5b9e4999d`） | 要求 BFCL `--result-dir/--score-dir`、AWM-Unseen 逐题/逐环境 JSONL、摘要、`meta.json` 与 `MANIFEST.sha256` 增量落盘至 Drive 独立目录（防 Colab 断连丢失），同时保持 live SQLite 在 `/dev/shm` + `try...finally: env.close()` | `running` | 已成功送达运行中 Worker（`msg_c0d5b9e4999d`），要求下次里程碑汇报附确切 Drive 落盘路径与 SHA256 |
| 2026-12-15 01:02 | Worker 回执 `DEC-009` 已接线，报告 BFCL Path B Run 1 进度约 75%，**请求用户点击 Drive 授权弹窗** | `dispatch: ctx_7d408f13e371`（`msg_977e39e35bbf`） | 载体确认 `colab-mcp-2`；目标 Drive 目录 `/content/drive/MyDrive/AsyncMCP-RL/baseline_eval_base_w0/2026-12-15_0050/`（60s 后台同步循环已就绪；活态 SQLite 保留在 `/dev/shm`）；当前 `/content/drive` 尚未挂载 | `running (待用户点 Drive 授权)` | **需用户立即在 `colab-mcp-2` 对应的浏览器标签页点击 Google Drive 授权弹窗「允许/Allow」**，挂载后 60 秒内自动同步 `/content/bfcl_runs` 等产物上 Drive |
| 2026-12-15 01:04 | 用户反馈已点过旧弹窗（可能过期），授权重新拉起 Drive 挂载 | `dispatch: ctx_7d408f13e371`（`msg_b8cd8b24fe4c`） | 指示 Worker 先检 `/content/drive/MyDrive`；若未挂则在不打断 75% 在跑 BFCL Run 1 的前提下重新触发 `drive.mount(..., force_remount=True)` | `running` | 指令已送达（`msg_b8cd8b24fe4c`）；用户留意 `colab-mcp-2` 新弹窗，待 Worker 回报首次同步落盘清单 |
| 2026-12-15 01:21 | Worker 汇报进度、**重新触发 Drive 授权弹窗**并请示是否跑满 BFCL 3 次均值；anti 批准方案 (A) | `dispatch: ctx_7d408f13e371`（`msg_a0f221e08b24` → `reply`） | `colab-mcp-2`：`--max-num-seqs 12` 消零 KV 抢占，BFCL Run 1 剩 ~1,286 题（ETA ~45m），AWM-Unseen harness 1-task smoke 通过（`/dev/shm` 零泄漏）；旧挂载失败，**刚重弹 Drive 授权窗**；批准顺序 `BFCL Run 1 → AWM-Unseen Avg@4 → BFCL Runs 2–3`（每里程碑后即验 Drive + 回拉本地双保险） | `running (急需用户前台点 Allow)` | **请用户立即把 `colab-mcp-2` 标签页切到前台点击「允许 / Allow」**；Worker 已放行按方案 (A) 连续执行 |
| 2026-12-15 01:21 | **Google Drive 挂载成功并首次落盘 70 文件（7.1 MB）** | `dispatch: ctx_7d408f13e371`（`msg_0cedd00e1856`） | 目标目录 `/content/drive/MyDrive/AsyncMCP-RL/baseline_eval_base_w0/2026-12-15_0050/`（70 files / 7.1 MB，含全部 non_live/live、`multi_turn_base` 114/200、partial scores、logs、`awm_unseen_250.csv` SHA `546c4634...`、`eval_base_awm_unseen.py` SHA `a7479361...`、AWM smoke）；60s 循环持续同步；活态 SQLite 留 `/dev/shm` | **`running (Drive 已落盘同步)`** | 断连丢数风险解除；待 BFCL Run 1 收尾后自动切入 AWM-Unseen Avg@4，再补 BFCL Runs 2–3（方案 A） |
| 2026-12-15 01:33 | 按 `问题5.md` P1-3 下发 `eval_base_awm_unseen.py` 统计口径修正指令（AWM 开跑前生效） | `dispatch: ctx_7d408f13e371`（`msg_e12d9c00f77e`） | 修正 10×4+70×3 不等簇下点估计（task-weighted）与 Bootstrap（原 env-weighted）估计量错位，改为 task-weighted 比率整群 Bootstrap + 附等权/配对 Bootstrap；分离 `is_infra_error` 双报 strict/valid_only；路径参数化 | `running` | 指令已送达（`msg_e12d9c00f77e`），要求不打断在跑 BFCL Run 1，于 AWM-Unseen Avg@4 开跑前热更生效并附新 SHA256 |
| 2026-12-15 01:47 | Worker 回传自适应方案 A 排期（BFCL multi-turn 均长 ~34K token） | `dispatch: ctx_7d408f13e371`（`msg_f5761be2a7ff`） | BFCL Run 1 预计 `03:30 UTC+8`（`19:30 UTC`）完结 → 紧接跑 AWM-Unseen Avg@4（~1.5–2h，每 60s 同步 Drive）→ 之后按距 12h 上限剩余时长决定是否补 Runs 2–3（`≥5.5h` 补跑，否则明确披露） | `running (BFCL Run 1 收尾中)` | 保底先拿到完整 BFCL Run 1 + AWM-Unseen Avg@4 双基线，不因 3 次重复冒险丢 AWM |
| 2026-12-15 02:02 | **`eval_base_awm_unseen.py` 统计口径热更两端验签通过**，BFCL Run 1 推进至 `multi_turn_long_context 66/200` | `dispatch: ctx_7d408f13e371`（`msg_693e9889dfda`） | 本地与 Colab `/content/eval_base_awm_unseen.py` 同为 SHA256 `a6d69a4db3ded1b8bb75a8bb0158a7a8ee6b5993757955bceeaf6122ce5d52f7`（`25,346 B`，anti 本地复验一致）：实装 task-weighted 比率整群 Bootstrap（`B=10000, seed=2026`）、等权次要诊断、`paired_cluster_bootstrap`、`is_infra_error` 双报（`strict`/`valid_only`）、`per_seed.jsonl` 与路径参数化；Colab 1-task×1-seed smoke 通过（`r_task=1.0`, `dev_shm_leak=0`） | **`running (mt_base 200/200 完成; mt_long 66/200)`** | BFCL Run 1 持续运行未中断；Worker 将先核验 Run 1 Drive 同步并回拉本地分数，再启动 AWM-Unseen Avg@4 |
| 2026-12-15 08:30 | **Drive 实时拉取（仅 Base，71 文件 / 0 失败）+ 全量数据健康审计** | `dispatch: ctx_7d408f13e371`（`state=working`，`colab-mcp-2` 60s 同步活态至 `08:25`） | ① **AWM-Unseen Avg@4 已全量完工并本地验签**（`1000/1000` 唯一轨迹、`/dev/shm` 零泄漏、`wall=1728.9s`、Headline task-weighted **`Avg@4 = 21.60%`** `95% CI [16.21%, 27.35%]`、`Pass@4 = 26.00%`；发现 1 题 `practice_management_4/task_idx=5` 全 4 seeds 报 `judge_error` 未标 `is_infra_error`，剔除后 `21.69%` 仅差 `+0.09pp`；并测得真实 OpenEnv Turn-0 `prompt_tokens` `p50=4497, max=7093, >4096 占 60.4%`，对训练长度配置具关键警示）；② **BFCL v4 Path B Run 1 接近尾声**：non_live 7/7 (`87.73%`)、live 6/6 (`76.31%`)、multi_turn 4/4 生成全完（`mt_base` 已评 `26.50% = 53/200`，零解析/模板故障；`mt_long_context` 仅 4/200 触 `49152` 上限；`mt_miss` 仅 1/400 格式异常）、memory 正在 `321/527 (61%)` 跑（`0` 错，ETA ~10m），Drive 上 `scores/*.csv` 仍为早期 partial eval，待 memory 完工跑终评 | **`AWM DONE (21.60%) / BFCL Run 1 尾声 (mem 61%, 正常)`** | 无需催 push（Drive 60s 同步实时在线）；等 BFCL Run 1 memory 完工并完成 20 类终评、同步 Drive 与回拉本地后正式入账总表；同步按剩余会话时长决定是否补 Runs 2–3 |
