# Frozen AWM-1K Splits (`data/frozen/`)

此目录存放永久冻结的 `AWM-Unseen`（80 环境 / 250 题）与训练候选池（735 环境 / 6,107 题）。

## 拉取与校验
源文件已持久化在 Google Drive：`MyDrive/AsyncMCP-RL/artifacts/`：
- `awm_unseen_250.csv`
- `awm_train_candidates.csv`

复制到本目录后必须执行 SHA256 校验（结果须 100% 匹配 `docs/audit/gate7_awm_unseen_audit.json`）：
```bash
cd data/frozen && sha256sum -c EXPECTED_SHA256.txt
```
（Windows PowerShell：`Get-FileHash awm_unseen_250.csv, awm_train_candidates.csv -Algorithm SHA256`）

两份 CSV 已于 2026-12-14 复制落盘本目录并验签一致（Gate 7 本地落盘项完结，`CLM-018`）。

**红线**：`awm_unseen_250.csv` 永久冻结，严禁以任何理由增删改题。
