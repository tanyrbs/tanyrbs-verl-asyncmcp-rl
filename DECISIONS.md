# Decisions

| id | topic | status | choice / note |
| :--- | :--- | :--- | :--- |
| `DEC-004` | 执行框架 | locked | 统一走真 `verl@9cd40aa` v1 + Ray + TransferQueue；custom orchestrator 已停用。 |
| `DEC-001` | 主矩阵起点 | locked | 主矩阵从 Arm 0（轻度 SFT）起步；Arm 0-RL（Zero-SFT）作为可选余量消融。 |
| `DEC-006` | `B_exec` 轮惩罚 | provisional hold | `b_exec_enabled=false`；GVPO-TACA 为可选开关，默认使用简单终局组中心化优势。 |
| `DEC-013` | 文档/门禁清理 | user-directed | 删除所有门禁、Stage A/B、测试文件与过期文档；只保留 verl 主线、核心算法与工程实现；版本化设计文档：`DESIGN_v1.md` / `SFT_RL_DESIGN_v1.md` 为冻结历史快照，当前口径从 `DESIGN_v2.md` 起迭代。 |
| OPEN | Arm 1 TIS 语义 | need confirm | 当前走 verl 原生 `bypass_mode + ppo_clip`，TIS 语义由 clip ratio 实施（不额外乘 IS）；`arm1_dapo.yaml` 同时保留 `rollout_is=token/threshold=2.0` 但 pinned `score_centering` 的 `ppo_clip` 分支不读取它。若要显式独立 TIS 2.0，需注册真正 verl policy loss；字段语义见 `DESIGN_v2.md` §1.2。 |
| OPEN | Arm 2a `beta_t` | frozen constant | `sfc_beta_0=0.08` 常数，无伪动态 lag。 |
| OPEN | prompt/token 预算 | config default | `max_prompt_length=8192` / `max_model_len=16384` / 8 turns / `max_response_length=2048`；实际生效字段与训练/评测预算差异见 `DESIGN_v2.md` §1.3/§1.6，pilot 后可按阶段调整。 |
| OPEN | BFCL 重复次数 | staged eval | 筛选可 1 次固定种子，finalist 3 次均值；raw accuracy 不冒充官方 weighted Overall；脚本当前未强制执行 staging，生效字段范围见 `DESIGN_v2.md` §1.6。 |
