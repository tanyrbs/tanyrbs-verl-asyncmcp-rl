# HANDOFF — AsyncMCP-RL-v2（跨窗口接力棒）

> Owner: **anti** | Updated: 2026-12-14 | **新窗口只读 5 份**：[00_THESIS](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md) + [01_CONTRACT](file:///D:/00_project/AsyncMCP-RL-v2/docs/01_CONTRACT.md) + [02_GOVERNANCE](file:///D:/00_project/AsyncMCP-RL-v2/docs/02_GOVERNANCE.md) + [RUN_REGISTRY](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) + 目标实验目录。

---

## 今天必须知道（5 条）

1. **文档已收口为单一真相源**：全仓运行状态只在 [RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md)，数据池血缘在 [POOL_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/POOL_REGISTRY.md)，结论效力在 [CLAIM_LEDGER.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/CLAIM_LEDGER.md)，裁决在 [DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)，SHA 清单在 [EVIDENCE_MANIFEST.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/EVIDENCE_MANIFEST.md)。
2. **Phase 0 原始证据与冻结数据已入库（`01a13c7`）**：Drive 镜像、Arm 1 / Arm 2b 原始日志与 `data/frozen/` 两份 CSV 均已本地验签落盘（`CLM-018`、`CLM-021`、`CLM-022`），完整复盘见 [PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)。
3. **Phase 0 不能支撑任何算法胜负**：所有 custom orchestrator run 均为低滞后且起点/配方失配（`CLM-012`、`CLM-014`），`Gate 5b` 尚未通过（`CLM-003`），**AutoDL 80 步仍为 No-Go**（`CLM-020`）。
4. **执行框架已锁定为真 `verl`（`DEC-004`）**：用户拍板停止 custom orchestrator，下一步实验全面切换真 `verl@9cd40aa v1 + Ray + TransferQueue`。
5. **顶层计划与起点已锁定（`DEC-001` / `DEC-007`）**：主矩阵统一起点锁定为 `Arm 0` 轻度 SFT（须过熵与 `BFCL` 门禁，余量补 `Arm 0-RL` Zero-SFT 对照），movement gate 统一 3 步，`docs/reviews/` 降为只读历史；六步总路线图见 [00_THESIS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/00_THESIS.md) §5。

---

## 下一步（3 条，严格顺序）

1. **合入真 `verl` 代码骨架并过单卡 1-step（`verl_gate5b_1step`）**：由 DS 按 [TASK-gate5b.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/tasks/TASK-gate5b.md) 交付 `src/patches/configs/tests/CHANGESET` 并经 anti 审查通过后，跑通真 `verl v1 + Ray + TQ` 单卡 1-step（4 项 P0 工程雷 + 5xx `failure_keys` 全绿）。
2. **过真 `verl` 3-step movement gate（`verl_movement_gate_3step`）**：带 10×/100× 阳性对照实测部署权重与 logp 移动；若 bf16 merge 压制更新，按 `DEC-003` 先修精度路径、不先加 `lr`。
3. **过关后再启基线评测、`Arm 0` 制备与真 `verl` 高滞后短跑**：完成 `Base` 评测、轻度 `Arm 0 (SFT)` 制备/门禁验收、冻结生产池与真 `verl` 高滞后短跑（`DEC-001` 不阻塞前两步）。

---

## 不要做

- **不要**续跑或新建任何 custom orchestrator 实验（`arm2b_v2_tuned` 已取消）；
- **不要**租用 AutoDL 或启动 80 步矩阵（4 项 GO 门未绿前绝对 No-Go）；
- **不要**拿 Phase 0 数据做 `Arm 2b` vs `Arm 1` 头对头、宣称 `RSC+TIS` 稳定或把 `1/15` smoke 写进简历；
- **不要**在 `HANDOFF` / `README` / `TASK` 中复制实时实验数字，也不要新建 prompt 文档。

---

## 权威入口

- 阶段复盘：[PHASE0_FINDINGS_2026-12-14.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/PHASE0_FINDINGS_2026-12-14.md)
- 实验总表：[RUN_REGISTRY.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/RUN_REGISTRY.md) | 裁决表：[DECISIONS.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DECISIONS.md)
- 旗舰目录：[ARM2B_RSC_TIS/](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2B_RSC_TIS/STATUS.md)（[RUN_CARD](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2B_RSC_TIS/RUN_CARD.md) / [EVIDENCE](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2B_RSC_TIS/EVIDENCE.md) / [STATUS](file:///D:/00_project/AsyncMCP-RL-v2/docs/experiments/ARM2B_RSC_TIS/STATUS.md)）
- 全仓导航与旧→新映射：[DOC_MAP.md](file:///D:/00_project/AsyncMCP-RL-v2/docs/DOC_MAP.md)
