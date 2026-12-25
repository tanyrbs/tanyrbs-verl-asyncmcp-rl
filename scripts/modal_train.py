#!/usr/bin/env python3
"""Modal 1xGPU runner for AsyncMCP-RL-v2 (prepare assets, train verl, eval AWM-Unseen).

Uses the exact pinned dependency stack from ``environment.lock`` /
``scripts/bootstrap_repro_env.py`` inside two isolated venvs (``/opt/venvs/verl``
and ``/opt/venvs/openenv``) so Modal's own system Python stays clean.

Usage (clear proxy env vars on Windows before running Modal CLI):
  modal run scripts/modal_train.py --action prepare
  modal run scripts/modal_train.py --action train --arm arm2c_rsc_gspo --run-id probe_2step --steps 2
  modal run scripts/modal_train.py --action eval --model-dir /vol/models/Qwen3-1.7B --eval-name base_1p7b
  modal run scripts/modal_train.py --action inspect --run-id probe_2step
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_REPO = "/workspace/AsyncMCP-RL-v2"
VOL_MOUNT = "/vol"
VOL_NAME = "asyncmcp-rl-vol"
WANDB_SECRET_NAME = "wandb-secret"

VERL_PYTHON = "/opt/venvs/verl/bin/python"
OPENENV_PYTHON = "/opt/venvs/openenv/bin/python"
BFCL_PYTHON = "/opt/venvs/bfcl/bin/python"
BFCL_BIN = "/opt/venvs/bfcl/bin/bfcl"
OPENENV_DIR = "/opt/OpenEnv"
OPENENV_COMMIT = "be4c71432b20570e2748c1c940ab942850a5ee60"
FLASH_ATTN_WHEEL = (
    "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/"
    "v0.10.0/flash_attn-2.8.3%2Bcu130torch2.14-cp312-cp312-linux_x86_64.whl"
)

LOCAL_IGNORE = [
    ".git",
    ".git/**",
    "runs",
    "runs/**",
    "archive",
    "archive/**",
    "docs/archive",
    "docs/archive/**",
    "kaggle_t4",
    "kaggle_t4/**",
    "**/__pycache__",
    "**/*.pyc",
    ".venv",
    ".venv/**",
    ".pytest_cache",
    "*.egg-info",
    "**/*.egg-info",
]

app = modal.App("asyncmcp-rl-v2")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git",
        "curl",
        "build-essential",
        "libnuma1",
        "sqlite3",
        "ca-certificates",
        "procps",
    )
    .run_commands("pip install --no-cache-dir uv pyyaml")
    # Layer 1: pinned OpenEnv checkout + isolated openenv venv
    .run_commands(
        f"git clone --filter=blob:none --no-checkout https://github.com/meta-pytorch/OpenEnv.git {OPENENV_DIR}",
        f"git -C {OPENENV_DIR} fetch --depth 1 origin {OPENENV_COMMIT}",
        f"git -C {OPENENV_DIR} checkout --detach --force {OPENENV_COMMIT}",
        f'test "$(git -C {OPENENV_DIR} rev-parse HEAD)" = "{OPENENV_COMMIT}"',
        "uv venv /opt/venvs/openenv --python 3.12",
        (
            f"uv pip install --python {OPENENV_PYTHON} "
            "mcp==1.26.0 fastmcp==2.12.2 fastapi-mcp==0.4.0 sqlalchemy==2.1.10 "
            "transformers==5.18.0 jinja2 openai websockets requests aiohttp "
            "fastapi uvicorn pydantic httpx pyyaml"
        ),
        f"uv pip install --python {OPENENV_PYTHON} --no-deps -e {OPENENV_DIR}",
        (
            f"printf '{REMOTE_REPO}/src\\n{OPENENV_DIR}/src\\n{OPENENV_DIR}/envs\\n' "
            "> /opt/venvs/openenv/lib/python3.12/site-packages/asyncmcp_paths.pth"
        ),
    )
    # Layer 2: pinned verl + vLLM + FlashAttention-2 venv (CUDA 13.0)
    .run_commands(
        "uv venv /opt/venvs/verl --python 3.12",
        (
            f"uv pip install --python {VERL_PYTHON} "
            "--index-url https://download.pytorch.org/whl/cu130 "
            "torch==2.14.0+cu130"
        ),
        (
            f"uv pip install --python {VERL_PYTHON} "
            "--extra-index-url https://download.pytorch.org/whl/cu130 "
            "--index-strategy unsafe-best-match "
            "torch==2.14.0+cu130 vllm==0.35.0 peft==0.19.1 transformers==5.18.0 ray==2.55.1 "
            "TransferQueue==0.2.0 tensordict==0.14.3 httpx==0.29.0 aiohttp==3.14.5 "
            "torchdata einops pyzmq codetiming hydra-core omegaconf pyyaml pandas pyarrow "
            "datasets accelerate sentencepiece protobuf scipy dill pybind11 pylatexenc "
            "wandb tensorboard tilelang huggingface-hub hf-transfer"
        ),
        f'uv pip install --python {VERL_PYTHON} --no-deps "{FLASH_ATTN_WHEEL}"',
        (
            f"printf '{REMOTE_REPO}/src\\n{REMOTE_REPO}/verl\\n' "
            "> /opt/venvs/verl/lib/python3.12/site-packages/asyncmcp_paths.pth"
        ),
        (
            f'{VERL_PYTHON} -c "import torch, vllm, flash_attn, ray, transformers, peft, '
            "transfer_queue, wandb; print('VERL_VENV_OK:', torch.__version__, vllm.__version__, "
            'flash_attn.__version__, transformers.__version__)"'
        ),
    )
)

# Layer 3: mount local repository (copy=False -> instant rebuild on code/config edits)
image = base_image.add_local_dir(REPO_ROOT, remote_path=REMOTE_REPO, copy=False, ignore=LOCAL_IGNORE)

# Isolated BFCL v4 image layered cleanly on top of cached base_image (zero Layer 1/2 rebuild)
bfcl_image = (
    base_image.run_commands(
        "uv venv /opt/venvs/bfcl --python 3.12",
        (
            f"uv pip install --python {BFCL_PYTHON} "
            "bfcl-eval==2026.3.23 transformers==5.27.1 soundfile pyyaml requests"
        ),
        f'{BFCL_PYTHON} -c "import bfcl_eval, transformers; print(\'BFCL_VENV_OK:\', transformers.__version__)"',
    )
    .add_local_dir(REPO_ROOT, remote_path=REMOTE_REPO, copy=False, ignore=LOCAL_IGNORE)
)


def _gpu_info() -> dict[str, Any]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    gpu_line = (proc.stdout or "").strip()
    shm = subprocess.run(["df", "-h", "/dev/shm"], capture_output=True, text=True).stdout.strip()
    return {
        "nvidia_smi": gpu_line,
        "cpu_count": os.cpu_count(),
        "dev_shm": shm,
    }


def _wait_http_health(url: str, *, timeout_sec: float = 120.0, proc: subprocess.Popen | None = None) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"sidecar process exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200:
                    try:
                        return json.loads(body)
                    except Exception:
                        return {"status": 200, "raw": body[:200]}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(1.5)
    raise TimeoutError(f"health check timed out for {url} after {timeout_sec}s (last_err={last_err})")


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _export_unseen_csv_to_jsonl(csv_path: Path, out_jsonl: Path) -> dict[str, Any]:
    code = f"""
import csv, json
from pathlib import Path
from gate5b.env_adapter import sha256_file
from gate5b.runner_pool_export import normalize_pool_row_to_verl

csv_path = Path({str(csv_path)!r})
out_jsonl = Path({str(out_jsonl)!r})
csv_sha = sha256_file(csv_path)
out_jsonl.parent.mkdir(parents=True, exist_ok=True)
count = 0
with csv_path.open("r", encoding="utf-8", newline="") as f_in, out_jsonl.open("w", encoding="utf-8", newline="\\n") as f_out:
    for row in csv.DictReader(f_in):
        norm = normalize_pool_row_to_verl(
            {{
                "scenario": row["scenario"],
                "task_idx": int(row["task_idx"]),
                "task": row["task"],
                "schema_sig": row.get("schema_sig", ""),
                "num_tables": int(row.get("num_tables") or 0),
                "num_tools": int(row.get("num_tools") or 0),
                "boundary_mode": "normal",
            }},
            source_name=csv_path.name,
            source_sha256=csv_sha,
            source_csv_sha256=csv_sha,
        )
        f_out.write(json.dumps(norm, ensure_ascii=False, sort_keys=True) + "\\n")
        count += 1
print(json.dumps({{"path": str(out_jsonl), "count": count, "csv_sha256": csv_sha}}))
"""
    proc = subprocess.run(
        [VERL_PYTHON, "-c", code],
        cwd=REMOTE_REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={VOL_MOUNT: vol},
)
def prepare_assets(
    model_repo: str = "Qwen/Qwen3-1.7B",
    awm_dataset_repo: str = "Snowflake/AgentWorldModel-1K",
    force_rebuild_datasets: bool = False,
) -> dict[str, Any]:
    """Download Qwen3-1.7B + AWM-1K dataset to /vol and build train/val JSONLs."""
    vol.reload()
    env = dict(os.environ)
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    env["HF_HOME"] = f"{VOL_MOUNT}/hf_cache"

    model_dir = Path(VOL_MOUNT) / "models" / model_repo.split("/")[-1]
    awm_dir = Path(VOL_MOUNT) / "awm_data"
    datasets_dir = Path(VOL_MOUNT) / "datasets"
    model_dir.mkdir(parents=True, exist_ok=True)
    awm_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download model if not already present
    if not (model_dir / "config.json").is_file():
        print(f"[prepare] Downloading model {model_repo} -> {model_dir}", flush=True)
        subprocess.run(
            [
                VERL_PYTHON,
                "-c",
                (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download({model_repo!r}, local_dir={str(model_dir)!r})"
                ),
            ],
            env=env,
            check=True,
        )
    else:
        print(f"[prepare] Model already cached at {model_dir}", flush=True)

    # 2. Download Snowflake/AgentWorldModel-1K dataset if not already present
    if not any(awm_dir.glob("*.jsonl")):
        print(f"[prepare] Downloading AWM dataset {awm_dataset_repo} -> {awm_dir}", flush=True)
        subprocess.run(
            [
                VERL_PYTHON,
                "-c",
                (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download({awm_dataset_repo!r}, repo_type='dataset', "
                    f"local_dir={str(awm_dir)!r})"
                ),
            ],
            env=env,
            check=True,
        )
    else:
        print(f"[prepare] AWM data already cached at {awm_dir}", flush=True)

    # 3. Verify OpenEnv AWMDataLoader loads /vol/awm_data cleanly
    loader_check = subprocess.run(
        [
            OPENENV_PYTHON,
            "-c",
            (
                "from agent_world_model_env.server.data_loader import AWMDataLoader; "
                f"l = AWMDataLoader({str(awm_dir)!r}); "
                "scs = l.list_scenarios() if hasattr(l, 'list_scenarios') else list(getattr(l, 'scenarios', [])); "
                "print('AWM_LOADER_OK scenarios=', len(scs))"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(f"[prepare] {loader_check.stdout.strip()}", flush=True)

    # 4. Build train/val verl prompt JSONLs from frozen CSVs (zero Drive dependency)
    cand_dir = datasets_dir / "candidates"
    train_dir = datasets_dir / "verl_train"
    train_jsonl = train_dir / "gate5b_prompts.jsonl"
    train_le32_dir = datasets_dir / "verl_train_le32"
    train_le32_jsonl = train_le32_dir / "gate5b_prompts.jsonl"
    val_jsonl = datasets_dir / "verl_val" / "awm_unseen_250.jsonl"

    if force_rebuild_datasets or not train_jsonl.is_file():
        print("[prepare] Generating screening candidates + verl train JSONL...", flush=True)
        subprocess.run(
            [
                VERL_PYTHON,
                f"{REMOTE_REPO}/scripts/build_prod_pool_2000.py",
                "--emit-screening-candidates",
                "--out-dir",
                str(cand_dir),
            ],
            cwd=REMOTE_REPO,
            check=True,
        )
        subprocess.run(
            [
                VERL_PYTHON,
                f"{REMOTE_REPO}/scripts/build_prod_pool_2000.py",
                "--export-verl",
                str(cand_dir / "candidates.jsonl"),
                "--out-dir",
                str(train_dir),
                "--limit",
                "2000",
            ],
            cwd=REMOTE_REPO,
            check=True,
        )
    if force_rebuild_datasets or not train_le32_jsonl.is_file():
        subprocess.run(
            [
                VERL_PYTHON,
                f"{REMOTE_REPO}/scripts/build_prod_pool_2000.py",
                "--export-verl",
                str(cand_dir / "candidates.jsonl"),
                "--out-dir",
                str(train_le32_dir),
                "--max-num-tools",
                "32",
                "--no-boundary",
                "--limit",
                "512",
            ],
            cwd=REMOTE_REPO,
            check=True,
        )
    if force_rebuild_datasets or not val_jsonl.is_file():
        val_info = _export_unseen_csv_to_jsonl(
            Path(REMOTE_REPO) / "data" / "frozen" / "awm_unseen_250.csv",
            val_jsonl,
        )
    else:
        val_info = {"path": str(val_jsonl), "count": sum(1 for _ in val_jsonl.open(encoding="utf-8"))}

    # 5. Export Drive-synced pools (1.7B + 4B frontier/mixed) if present
    drive_pools_exported: dict[str, Any] = {}
    for pool_name, rel_src in (
        ("pool_1p7b_mixed", "runs/pool_1p7b_mixed/pool_1p7b_mixed.jsonl"),
        ("pool_frontier_1200", "runs/pool_frontier_1200/pool_frontier_1200.jsonl"),
        ("pool_mixed_292", "runs/pool_mixed_pure/pool_mixed_292.jsonl"),
    ):
        src_p = Path(VOL_MOUNT) / "drive_assets" / rel_src
        out_d = Path(VOL_MOUNT) / "drive_assets" / "verl_ready" / pool_name
        out_j = out_d / "gate5b_prompts.jsonl"
        if not src_p.is_file():
            continue
        if force_rebuild_datasets or not out_j.is_file():
            print(f"[prepare] Exporting Drive pool {src_p} -> {out_j}", flush=True)
            subprocess.run(
                [
                    VERL_PYTHON,
                    "-c",
                    (
                        "import json; from pathlib import Path; "
                        "from gate5b.runner_pool_export import export_pool_to_verl_jsonl; "
                        f"export_pool_to_verl_jsonl({str(src_p)!r}, {str(out_d)!r}); "
                        f"p = Path({str(out_j)!r}); "
                        "rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]; "
                        "b_rows = [r for r in rows if (r.get('extra_info') or {}).get('boundary_mode', 'normal') != 'normal']; "
                        "n_rows = [r for r in rows if (r.get('extra_info') or {}).get('boundary_mode', 'normal') == 'normal']; "
                        "ordered = b_rows + n_rows; "
                        "p.write_text('\\n'.join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in ordered) + '\\n', encoding='utf-8'); "
                        "import datasets; d = datasets.load_dataset('json', data_files=str(p))['train']; "
                        f"print('DRIVE_POOL_OK', {pool_name!r}, len(d), 'boundary=', len(b_rows), 'normal=', len(n_rows))"
                    ),
                ],
                cwd=REMOTE_REPO,
                check=True,
            )
        drive_pools_exported[pool_name] = {
            "path": str(out_j),
            "rows": sum(1 for l in out_j.open(encoding="utf-8") if l.strip()),
        }

    # 5b. Build deduplicated pool_combined = pool_frontier_1200 + pool_mixed_292 (zero unseen overlap)
    if "pool_frontier_1200" in drive_pools_exported and "pool_mixed_292" in drive_pools_exported:
        comb_d = Path(VOL_MOUNT) / "drive_assets" / "verl_ready" / "pool_combined"
        comb_j = comb_d / "gate5b_prompts.jsonl"
        meta_j = comb_d / "source_meta.json"
        f_path = drive_pools_exported["pool_frontier_1200"]["path"]
        m_path = drive_pools_exported["pool_mixed_292"]["path"]
        import hashlib as _hashlib

        def _sha(p_str: str) -> str:
            h = _hashlib.sha256()
            with open(p_str, "rb") as _fh:
                for _chunk in iter(lambda: _fh.read(1 << 20), b""):
                    h.update(_chunk)
            return h.hexdigest()

        cur_meta = {
            "pool_frontier_1200_sha256": _sha(f_path),
            "pool_mixed_292_sha256": _sha(m_path),
        }
        prev_meta = json.loads(meta_j.read_text(encoding="utf-8")) if meta_j.is_file() else {}
        if force_rebuild_datasets or not comb_j.is_file() or prev_meta != cur_meta:
            comb_d.mkdir(parents=True, exist_ok=True)
            print(f"[prepare] Building deduplicated pool_combined -> {comb_j}", flush=True)
            pool_combined_script = (
                "import csv, json, random\n"
                "from pathlib import Path\n"
                "import datasets\n"
                f"unseen = {{(r['scenario'], int(r['task_idx'])) for r in csv.DictReader(open({str(Path(REMOTE_REPO) / 'data' / 'frozen' / 'awm_unseen_250.csv')!r}, encoding='utf-8'))}}\n"
                "seen = set()\n"
                "seen_pids = {}\n"
                "b_rows = []\n"
                "n_rows = []\n"
                f"for src in ({f_path!r}, {m_path!r}):\n"
                "    for line in Path(src).read_text(encoding='utf-8').splitlines():\n"
                "        if not line.strip():\n"
                "            continue\n"
                "        row = json.loads(line)\n"
                "        ei = row.get('extra_info') or {}\n"
                "        sc = str(ei.get('scenario') or '').strip()\n"
                "        raw_ti = ei.get('task_idx')\n"
                "        if not sc or raw_ti is None or isinstance(raw_ti, bool) or int(raw_ti) < 0:\n"
                "            raise RuntimeError(f'pool_combined fail-closed: invalid scenario/task_idx in {src}: {ei!r}')\n"
                "        ti = int(raw_ti)\n"
                "        bm = str(ei.get('boundary_mode') or 'normal').strip()\n"
                "        if (sc, ti) in unseen:\n"
                "            raise RuntimeError(f'unseen overlap: {(sc, ti)}')\n"
                "        key = (sc, ti, bm)\n"
                "        if key in seen:\n"
                "            continue\n"
                "        pid = str(ei.get('prompt_id') or row.get('prompt_id') or f'{sc}::{ti}::{bm}')\n"
                "        if pid in seen_pids and seen_pids[pid] != bm:\n"
                "            raise RuntimeError(f'pool_combined fail-closed: prompt_id {pid!r} collides across boundary_mode {seen_pids[pid]!r} vs {bm!r}')\n"
                "        seen.add(key)\n"
                "        seen_pids[pid] = bm\n"
                "        (b_rows if bm != 'normal' else n_rows).append(row)\n"
                "ordered = b_rows + n_rows\n"
                "random.Random(2026).shuffle(ordered)\n"
                f"out_p = Path({str(comb_j)!r})\n"
                "out_p.write_text('\\n'.join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in ordered) + '\\n', encoding='utf-8')\n"
                "d = datasets.load_dataset('json', data_files=str(out_p))['train']\n"
                "print('POOL_COMBINED_OK', len(d), 'boundary=', len(b_rows), 'normal=', len(n_rows))\n"
            )
            subprocess.run(
                [VERL_PYTHON, "-c", pool_combined_script],
                cwd=REMOTE_REPO,
                check=True,
            )
            meta_j.write_text(json.dumps(cur_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        drive_pools_exported["pool_combined"] = {
            "path": str(comb_j),
            "rows": sum(1 for l in comb_j.open(encoding="utf-8") if l.strip()),
        }

    # 6. Verify verl + gate5b imports and HuggingFace datasets JSON loading
    verl_check = subprocess.run(
        [
            VERL_PYTHON,
            "-c",
            (
                "import datasets, torch, vllm, flash_attn, verl, gate5b; "
                f"d1 = datasets.load_dataset('json', data_files={str(train_jsonl)!r})['train']; "
                f"d2 = datasets.load_dataset('json', data_files={str(train_le32_jsonl)!r})['train']; "
                f"d3 = datasets.load_dataset('json', data_files={str(val_jsonl)!r})['train']; "
                "print('VERL_AND_GATE5B_OK', len(d1), len(d2), len(d3))"
            ),
        ],
        cwd=REMOTE_REPO,
        capture_output=True,
        text=True,
        check=True,
    )

    vol.commit()
    return {
        "model_dir": str(model_dir),
        "awm_dir": str(awm_dir),
        "awm_files": sorted(p.name for p in awm_dir.iterdir())[:20],
        "loader_check": loader_check.stdout.strip(),
        "verl_check": verl_check.stdout.strip(),
        "train_jsonl": str(train_jsonl),
        "train_rows": sum(1 for _ in train_jsonl.open(encoding="utf-8")),
        "train_le32_jsonl": str(train_le32_jsonl),
        "train_le32_rows": sum(1 for _ in train_le32_jsonl.open(encoding="utf-8")),
        "drive_pools": drive_pools_exported,
        "drive_awm_data_exists": (Path(VOL_MOUNT) / "drive_assets" / "awm_data").is_dir(),
        "drive_s_star_exists": (Path(VOL_MOUNT) / "drive_assets" / "runs" / "arm0_sft_s2" / "model" / "merged" / "config.json").is_file(),
        "val_info": val_info,
    }


@app.function(
    image=image,
    gpu=["L4", "A10G"],
    cpu=12,
    memory=65536,
    timeout=10800,
    secrets=[modal.Secret.from_name(WANDB_SECRET_NAME)],
    volumes={VOL_MOUNT: vol},
)
def train_arm(
    *,
    arm: str,
    run_id: str,
    steps: int,
    hardware: str = "colab_1x_l4",
    model_dir: str = f"{VOL_MOUNT}/models/Qwen3-1.7B",
    awm_data_dir: str = "",
    train_files: str = f"{VOL_MOUNT}/datasets/verl_train/gate5b_prompts.jsonl",
    val_files: str = f"{VOL_MOUNT}/datasets/verl_val/awm_unseen_250.jsonl",
    seed: int = 2026,
    trainer_mode: str = "",
    save_freq: int = 10,
    chat_template_mode: str = "default",
    wandb_project: str = "AsyncMCP-RL-v2",
    wandb_name: str | None = None,
    use_wandb: bool = True,
    extra_overrides: list[str] | None = None,
    train_timeout_sec: float = 6600.0,
) -> dict[str, Any]:
    """Launch awm_env_server sidecar + train_verl.py + summarize_run.py on Modal GPU."""
    vol.reload()
    hw_info = _gpu_info()
    print(f"[train_arm] GPU info: {hw_info}", flush=True)

    run_dir = Path(VOL_MOUNT) / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    server_log = run_dir / "awm_env_server.log"

    resolved_awm_data = awm_data_dir.strip()
    if not resolved_awm_data:
        drive_awm = Path(VOL_MOUNT) / "drive_assets" / "awm_data"
        resolved_awm_data = str(drive_awm) if drive_awm.is_dir() else f"{VOL_MOUNT}/awm_data"

    # Start AWM OpenEnv HTTP sidecar in /opt/venvs/openenv
    server_cmd = [
        OPENENV_PYTHON,
        f"{REMOTE_REPO}/scripts/awm_env_server.py",
        "--openenv-dir",
        OPENENV_DIR,
        "--awm-data-dir",
        resolved_awm_data,
        "--host",
        "127.0.0.1",
        "--port",
        "18900",
        "--shm-root",
        "/dev/shm",
        "--session-ttl-sec",
        "600",
    ]
    print(f"[train_arm] Starting AWM sidecar: {' '.join(server_cmd)}", flush=True)
    server_f = server_log.open("wb")
    server_proc = subprocess.Popen(
        server_cmd,
        cwd=REMOTE_REPO,
        stdout=server_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    try:
        health = _wait_http_health("http://127.0.0.1:18900/health", timeout_sec=90.0, proc=server_proc)
        print(f"[train_arm] AWM sidecar healthy: {health}", flush=True)

        env = dict(os.environ)
        env["GATE5B_AWM_SERVER_URL"] = "http://127.0.0.1:18900"
        env["GATE5B_SHM_DIR"] = "/dev/shm"
        env["HF_HOME"] = f"{VOL_MOUNT}/hf_cache"
        env["WANDB_DIR"] = str(run_dir / "wandb")
        Path(env["WANDB_DIR"]).mkdir(parents=True, exist_ok=True)
        # Ensure Ray does not fight over dashboard/metrics ports inside single container
        env.setdefault("RAY_DEDUP_LOGS", "0")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        # Align NCCL cuMem state across actor & standalone vLLM rollout workers (separate_async)
        env.setdefault("NCCL_CUMEM_ENABLE", "0")
        env.setdefault("NCCL_CUMEM_HOST_ENABLE", "0")

        exp_name = wandb_name or run_id
        logger_val = "[console,wandb]" if use_wandb else "[console]"
        overrides: list[str] = [
            f"seed={seed}",
            f"trainer.logger={logger_val}",
            f"trainer.project_name={wandb_project}",
            f"trainer.experiment_name={exp_name}",
            f"trainer.default_local_dir={run_dir / 'checkpoints'}",
            f"trainer.save_freq={save_freq}",
        ]
        if trainer_mode and trainer_mode.strip():
            overrides.append(f"trainer.v1.trainer_mode={trainer_mode.strip()}")
        if chat_template_mode == "no_thinking":
            overrides.append("data.apply_chat_template_kwargs.enable_thinking=false")
        elif chat_template_mode == "thinking":
            overrides.append("data.apply_chat_template_kwargs.enable_thinking=true")
        if extra_overrides:
            overrides.extend(extra_overrides)

        gpu_lines = [l for l in (hw_info.get("nvidia_smi") or "").splitlines() if l.strip()]
        detected_gpus = len(gpu_lines)
        train_cmd = [
            VERL_PYTHON,
            f"{REMOTE_REPO}/scripts/train_verl.py",
            "--verl-dir",
            f"{REMOTE_REPO}/verl",
            "--hardware",
            hardware,
            "--arm",
            arm,
            "--model-path",
            model_dir,
            "--train-files",
            train_files,
            "--val-files",
            val_files,
            "--steps",
            str(steps),
            "--out-dir",
            str(run_dir),
            "--timeout-seconds",
            str(int(train_timeout_sec)),
        ]
        if detected_gpus > 0:
            train_cmd.extend(["--max-gpus", str(detected_gpus)])
        for ov in overrides:
            train_cmd.extend(["--override", ov])

        print(f"[train_arm] Launching train_verl.py ({arm}, steps={steps}, run_id={run_id})", flush=True)
        t0 = time.time()
        proc = subprocess.run(
            train_cmd,
            cwd=REMOTE_REPO,
            env=env,
            capture_output=True,
            text=True,
        )
        wall = time.time() - t0
        print(f"[train_arm] train_verl.py finished rc={proc.returncode} in {wall:.1f}s", flush=True)
        if proc.stdout:
            print(proc.stdout[-2000:], flush=True)
        if proc.stderr:
            print(proc.stderr[-2000:], flush=True)

        # Always run summarize_run.py
        summary_data: dict[str, Any] | None = None
        sum_proc = subprocess.run(
            [
                VERL_PYTHON,
                f"{REMOTE_REPO}/scripts/summarize_run.py",
                "--run-dir",
                str(run_dir),
                "--hardware",
                hardware,
            ],
            cwd=REMOTE_REPO,
            capture_output=True,
            text=True,
        )
        summary_path = run_dir / "validation_summary.json"
        if summary_path.is_file():
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))

        # Extract WandB URL and log tail from verl_run.log
        log_path = run_dir / "verl_run.log"
        wandb_urls: list[str] = []
        log_tail = ""
        if log_path.is_file():
            raw_log = log_path.read_text(encoding="utf-8", errors="replace")
            wandb_urls = sorted(set(re.findall(r"https://[^\s\x1b]*wandb[^\s\x1b]*", raw_log)))
            lines = raw_log.splitlines()
            tail_n = 100 if proc.returncode != 0 else 25
            log_tail = "\n".join(lines[-tail_n:])

        # Record GPU hardware metadata alongside manifest
        (run_dir / "modal_hw_info.json").write_text(
            json.dumps(
                {
                    "gpu_info": hw_info,
                    "arm": arm,
                    "run_id": run_id,
                    "steps_requested": steps,
                    "wandb_urls": wandb_urls,
                    "returncode": proc.returncode,
                    "wall_seconds": round(wall, 2),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Check saved checkpoints
        ckpt_dir = run_dir / "checkpoints"
        ckpts = sorted(str(p.relative_to(run_dir)) for p in ckpt_dir.glob("global_step_*")) if ckpt_dir.is_dir() else []

        return {
            "run_id": run_id,
            "arm": arm,
            "gpu_info": hw_info,
            "returncode": proc.returncode,
            "wall_seconds": round(wall, 2),
            "wandb_urls": wandb_urls,
            "checkpoints": ckpts,
            "summarize_rc": sum_proc.returncode,
            "steps_completed": summary_data.get("steps_completed") if summary_data else None,
            "timing": summary_data.get("timing") if summary_data else None,
            "actor_stats": summary_data.get("actor_stats") if summary_data else None,
            "adv_hook": summary_data.get("adv_hook") if summary_data else None,
            "trajectory": summary_data.get("trajectory") if summary_data else None,
            "timeseries": summary_data.get("timeseries") if summary_data else None,
            "log_error_line_count": summary_data.get("log_error_line_count") if summary_data else None,
            "log_tail": log_tail,
        }
    finally:
        _stop_proc(server_proc)
        server_f.close()
        vol.commit()


def _merge_peft_and_verify(
    base_dir: Path,
    lora_dir: Path,
    target_dir: Path,
    *,
    source_ckpt: str,
) -> Path:
    """Merge a PEFT LoRA adapter into base weights and fail-closed verify non-zero weight delta."""
    import shutil

    stage_dir = target_dir.parent / f"{target_dir.name}._merge_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    sentinel_path = stage_dir / ".lora_merged_verified.json"

    merge_code = (
        "import json, shutil\n"
        "from pathlib import Path\n"
        "import torch\n"
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
        "from peft import PeftModel\n"
        f"base_dir = Path({str(base_dir)!r})\n"
        f"lora_dir = Path({str(lora_dir)!r})\n"
        f"stage_dir = Path({str(stage_dir)!r})\n"
        f"sentinel_path = Path({str(sentinel_path)!r})\n"
        f"source_ckpt = {source_ckpt!r}\n"
        "adapter_cfg = json.loads((lora_dir / 'adapter_config.json').read_text(encoding='utf-8'))\n"
        "lora_r = int(adapter_cfg.get('r') or 0)\n"
        "lora_alpha = float(adapter_cfg.get('lora_alpha') or 0.0)\n"
        "if lora_r <= 0 or lora_alpha <= 0:\n"
        "    raise RuntimeError(f'Invalid LoRA metadata in {lora_dir}: r={lora_r}, lora_alpha={lora_alpha}')\n"
        "base = AutoModelForCausalLM.from_pretrained(str(base_dir), torch_dtype=torch.bfloat16, trust_remote_code=True)\n"
        "target_mods = tuple(adapter_cfg.get('target_modules') or ['q_proj'])\n"
        "probe_key = None\n"
        "for k in base.state_dict().keys():\n"
        "    if any(k.endswith(f'.{m}.weight') for m in target_mods):\n"
        "        probe_key = k\n"
        "        break\n"
        "if probe_key is None:\n"
        "    raise RuntimeError(f'Could not find any LoRA target module weight matching {target_mods} in {base_dir}')\n"
        "pre_w = base.state_dict()[probe_key].detach().float().cpu().clone()\n"
        "model = PeftModel.from_pretrained(base, str(lora_dir))\n"
        "merged = model.merge_and_unload()\n"
        "post_w = merged.state_dict()[probe_key].detach().float().cpu()\n"
        "diff = post_w - pre_w\n"
        "max_abs_diff = float(diff.abs().max().item())\n"
        "l2_diff = float(diff.norm().item())\n"
        "print(f'LORA_MERGE_VERIFY probe={probe_key} r={lora_r} alpha={lora_alpha} max_abs_diff={max_abs_diff:.6e} l2_diff={l2_diff:.6e}', flush=True)\n"
        "if not (max_abs_diff > 1e-6):\n"
        "    raise RuntimeError(f'LoRA merge fail-closed: {probe_key} did not change after merge_and_unload (max_abs_diff={max_abs_diff})')\n"
        "merged.save_pretrained(str(stage_dir), safe_serialization=True)\n"
        "tok = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=True)\n"
        "tok.save_pretrained(str(stage_dir))\n"
        "gen_cfg = base_dir / 'generation_config.json'\n"
        "if gen_cfg.is_file() and not (stage_dir / 'generation_config.json').is_file():\n"
        "    shutil.copy2(gen_cfg, stage_dir / 'generation_config.json')\n"
        "sentinel_path.write_text(json.dumps({\n"
        "    'source_ckpt': source_ckpt,\n"
        "    'lora_merged': True,\n"
        "    'lora_r': lora_r,\n"
        "    'lora_alpha': lora_alpha,\n"
        "    'probe_key': probe_key,\n"
        "    'max_abs_diff': max_abs_diff,\n"
        "    'l2_diff': l2_diff,\n"
        "}, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n"
        "print('LORA_MERGE_OK', flush=True)\n"
    )
    subprocess.run([VERL_PYTHON, "-c", merge_code], check=True)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    stage_dir.rename(target_dir)
    return target_dir


def _prepare_eval_model_dir(model_or_ckpt: str, base_model_dir: str, out_merged_dir: Path) -> Path:
    """Resolve HF model directory; extract & truly merge verl FSDP2/LoRA checkpoint with verification."""
    import shutil

    p = Path(model_or_ckpt)
    if (
        (p / "config.json").is_file()
        and (any(p.glob("*.safetensors")) or any(p.glob("*.bin")))
        and not (p / "lora_adapter").exists()
    ):
        return p

    # Check for verl checkpoint structure (global_step_N/actor or actor directly)
    actor_dir = p / "actor" if (p / "actor").is_dir() else p
    lora_dir = actor_dir / "lora_adapter"

    sentinel = out_merged_dir / ".lora_merged_verified.json"
    if (
        out_merged_dir.is_dir()
        and (out_merged_dir / "config.json").is_file()
        and sentinel.is_file()
        and not (out_merged_dir / "lora_adapter").exists()
    ):
        meta = json.loads(sentinel.read_text(encoding="utf-8"))
        if meta.get("source_ckpt") == model_or_ckpt:
            print(f"[eval] Reusing verified merged checkpoint at {out_merged_dir} ({meta})", flush=True)
            return out_merged_dir

    # Direct LoRA adapter directory (non-FSDP layout)
    if lora_dir.is_dir() and (lora_dir / "adapter_config.json").is_file():
        print(f"[eval] Merging LoRA adapter {lora_dir} into base {base_model_dir} -> {out_merged_dir}", flush=True)
        return _merge_peft_and_verify(Path(base_model_dir), lora_dir, out_merged_dir, source_ckpt=model_or_ckpt)

    # FSDP/FSDP2 checkpoint: verl.model_merger extracts base weights into raw_dir
    # AND strips LoRA parameters into raw_dir/lora_adapter/ WITHOUT merging them!
    # We must merge raw_dir/lora_adapter back into raw_dir before serving with vLLM.
    raw_dir = out_merged_dir.parent / f"{out_merged_dir.name}._verl_raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        print(f"[eval] Running verl.model_merger on {actor_dir} -> {raw_dir}", flush=True)
        subprocess.run(
            [
                VERL_PYTHON,
                "-m",
                "verl.model_merger",
                "merge",
                "--backend",
                "fsdp",
                "--local_dir",
                str(actor_dir),
                "--target_dir",
                str(raw_dir),
            ],
            cwd=REMOTE_REPO,
            check=True,
        )
        extracted_lora = raw_dir / "lora_adapter"
        if extracted_lora.is_dir() and (extracted_lora / "adapter_config.json").is_file():
            print(
                f"[eval] verl.model_merger extracted LoRA adapter at {extracted_lora}; "
                f"running PeftModel.merge_and_unload() -> {out_merged_dir}",
                flush=True,
            )
            return _merge_peft_and_verify(raw_dir, extracted_lora, out_merged_dir, source_ckpt=model_or_ckpt)

        # Full-parameter checkpoint (no LoRA adapter extracted)
        if out_merged_dir.exists():
            shutil.rmtree(out_merged_dir)
        raw_dir.rename(out_merged_dir)
        (out_merged_dir / ".lora_merged_verified.json").write_text(
            json.dumps({"source_ckpt": model_or_ckpt, "lora_merged": False}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return out_merged_dir
    finally:
        if raw_dir.exists():
            shutil.rmtree(raw_dir)


def _compute_extended_eval_metrics(eval_dir: Path, paired_baseline_dir: str | None = None) -> dict[str, Any]:
    """Compute tau2-Bench style pass^1 / pass^4 + S*-Valid/Proto stratification from eval outputs."""
    per_seed_p = eval_dir / "per_seed.jsonl"
    traj_p = eval_dir / "trajectories.jsonl"
    if not per_seed_p.is_file():
        return {}
    rows = [json.loads(line) for line in per_seed_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_task: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in rows:
        key = (str(r["scenario"]), int(r["task_idx"]))
        by_task.setdefault(key, []).append(r)

    n_tasks = len(by_task)
    pass_hat_1_vals: list[float] = []
    pass_hat_k_vals: list[float] = []
    pass_at_k_vals: list[float] = []
    k_set: set[int] = set()
    for grp in by_task.values():
        k = len(grp)
        k_set.add(k)
        c = sum(1 for r in grp if float(r.get("r_task") or 0.0) > 0.5)
        pass_hat_1_vals.append(c / max(k, 1))
        pass_hat_k_vals.append(1.0 if c == k else 0.0)
        pass_at_k_vals.append(1.0 if c >= 1 else 0.0)

    # Pre-registered baseline stratification (S*-Valid / S*-Proto) without collider bias
    baseline_strat: dict[str, Any] | None = None
    if paired_baseline_dir:
        base_ps = Path(paired_baseline_dir) / "per_seed.jsonl"
        if base_ps.is_file():
            base_rows = [json.loads(l) for l in base_ps.read_text(encoding="utf-8").splitlines() if l.strip()]
            base_map: dict[tuple[str, int, int], dict[str, Any]] = {
                (str(r["scenario"]), int(r["task_idx"]), int(r["seed"])): r for r in base_rows
            }
            valid_a, valid_b, proto_a, proto_b = [], [], [], []
            for r in rows:
                k3 = (str(r["scenario"]), int(r["task_idx"]), int(r["seed"]))
                br = base_map.get(k3)
                if br is None or bool(br.get("is_infra_error")):
                    continue
                is_proto = bool(br.get("protocol_errors") or br.get("n_parse_errors"))
                ra = float(r.get("r_task") or 0.0)
                rb = float(br.get("r_task") or 0.0)
                if is_proto:
                    proto_a.append(ra)
                    proto_b.append(rb)
                else:
                    valid_a.append(ra)
                    valid_b.append(rb)
            baseline_strat = {
                "baseline_valid_n": len(valid_a),
                "baseline_valid_arm_pass": round(sum(valid_a) / max(len(valid_a), 1), 6),
                "baseline_valid_base_pass": round(sum(valid_b) / max(len(valid_b), 1), 6),
                "baseline_valid_delta": round((sum(valid_a) - sum(valid_b)) / max(len(valid_a), 1), 6),
                "baseline_proto_n": len(proto_a),
                "baseline_proto_arm_pass": round(sum(proto_a) / max(len(proto_a), 1), 6),
                "baseline_proto_base_pass": round(sum(proto_b) / max(len(proto_b), 1), 6),
                "baseline_proto_delta": round((sum(proto_a) - sum(proto_b)) / max(len(proto_a), 1), 6),
            }

    ext = {
        "n_tasks": n_tasks,
        "n_rows": len(rows),
        "k_per_task": sorted(k_set),
        "pass_pow_1": round(sum(pass_hat_1_vals) / max(n_tasks, 1), 6),
        "pass_pow_k": round(sum(pass_hat_k_vals) / max(n_tasks, 1), 6),
        "pass_at_k_any": round(sum(pass_at_k_vals) / max(n_tasks, 1), 6),
        "protocol_error_rate": round(
            sum(1 for r in rows if (r.get("protocol_errors") or r.get("n_parse_errors"))) / max(len(rows), 1), 6
        ),
        "mean_turns": round(sum(float(r.get("num_turns") or 0) for r in rows) / max(len(rows), 1), 4),
        "mean_tool_calls": round(sum(float(r.get("tool_calls") or 0) for r in rows) / max(len(rows), 1), 4),
        "baseline_stratification": baseline_strat,
    }
    (eval_dir / "extended_metrics.json").write_text(json.dumps(ext, indent=2), encoding="utf-8")
    return ext


@app.function(
    image=image,
    gpu=["L4", "A10G"],
    cpu=12,
    memory=49152,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
)
def eval_awm_unseen(
    *,
    model_or_ckpt: str,
    eval_name: str,
    base_model_dir: str = f"{VOL_MOUNT}/models/Qwen3-1.7B",
    awm_data_dir: str = "",
    chat_template_mode: str = "default",
    limit_tasks: int = 0,
    limit_seeds: int = 0,
    concurrency: int = 24,
    paired_baseline_dir: str | None = None,
) -> dict[str, Any]:
    """Run AWM-Unseen evaluation via standalone vLLM server + eval_base_awm_unseen.py."""
    vol.reload()
    hw_info = _gpu_info()
    print(f"[eval] GPU info: {hw_info}", flush=True)

    eval_out = Path(VOL_MOUNT) / "evals" / eval_name
    eval_out.mkdir(parents=True, exist_ok=True)
    merged_dir = Path(VOL_MOUNT) / "evals" / f"_merged_{eval_name}"
    resolved_model = _prepare_eval_model_dir(model_or_ckpt, base_model_dir, merged_dir)

    # Write temporary eval YAML with Qwen3-1.7B non-thinking setting
    import yaml

    base_eval_cfg = yaml.safe_load((Path(REMOTE_REPO) / "configs" / "eval" / "awm_unseen.yaml").read_text(encoding="utf-8"))
    base_eval_cfg["model"] = str(resolved_model)
    if chat_template_mode == "no_thinking":
        base_eval_cfg["apply_chat_template_kwargs"] = {"enable_thinking": False}
    elif chat_template_mode == "thinking":
        base_eval_cfg["apply_chat_template_kwargs"] = {"enable_thinking": True}
    else:
        base_eval_cfg["apply_chat_template_kwargs"] = {}
    tmp_cfg = Path("/tmp") / f"eval_cfg_{eval_name}.yaml"
    tmp_cfg.write_text(yaml.safe_dump(base_eval_cfg, sort_keys=False), encoding="utf-8")

    # Launch standalone vLLM server
    vllm_log = eval_out / "vllm_server.log"
    vllm_cmd = [
        VERL_PYTHON,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(resolved_model),
        "--served-model-name",
        str(resolved_model),
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "24576",
        "--gpu-memory-utilization",
        "0.85",
        "--trust-remote-code",
    ]
    print(f"[eval] Starting vLLM server for {resolved_model}", flush=True)
    vllm_f = vllm_log.open("wb")
    vllm_proc = subprocess.Popen(
        vllm_cmd,
        cwd=REMOTE_REPO,
        stdout=vllm_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        _wait_http_health("http://127.0.0.1:8000/health", timeout_sec=180.0, proc=vllm_proc)
        print("[eval] vLLM server healthy; running eval_base_awm_unseen.py...", flush=True)

        resolved_awm_data = awm_data_dir.strip()
        if not resolved_awm_data:
            drive_awm = Path(VOL_MOUNT) / "drive_assets" / "awm_data"
            resolved_awm_data = str(drive_awm) if drive_awm.is_dir() else f"{VOL_MOUNT}/awm_data"

        eval_cmd = [
            OPENENV_PYTHON,
            f"{REMOTE_REPO}/scripts/eval_base_awm_unseen.py",
            "--config",
            str(tmp_cfg),
            "--model",
            str(resolved_model),
            "--local-model-path",
            str(resolved_model),
            "--server",
            "http://127.0.0.1:8000",
            "--openenv-dir",
            OPENENV_DIR,
            "--awm-data-dir",
            resolved_awm_data,
            "--out-dir",
            str(eval_out),
            "--concurrency",
            str(concurrency),
            "--overwrite",
        ]
        if limit_tasks > 0:
            eval_cmd.extend(["--limit-tasks", str(limit_tasks)])
        if limit_seeds > 0:
            eval_cmd.extend(["--limit-seeds", str(limit_seeds)])
        if paired_baseline_dir:
            eval_cmd.extend(["--paired-baseline-dir", paired_baseline_dir])

        t0 = time.time()
        proc = subprocess.run(eval_cmd, cwd=REMOTE_REPO, capture_output=True, text=True)
        wall = time.time() - t0
        print(f"[eval] eval finished rc={proc.returncode} in {wall:.1f}s", flush=True)
        if proc.stdout:
            print(proc.stdout[-2000:], flush=True)
        if proc.stderr:
            print(proc.stderr[-2000:], flush=True)

        summary_p = eval_out / "summary.json"
        summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else None
        ext = _compute_extended_eval_metrics(eval_out, paired_baseline_dir=paired_baseline_dir) if summary_p.is_file() else {}
        return {
            "eval_name": eval_name,
            "model_dir": str(resolved_model),
            "gpu_info": hw_info,
            "returncode": proc.returncode,
            "wall_seconds": round(wall, 2),
            "summary": summary,
            "extended_metrics": ext,
        }
    finally:
        _stop_proc(vllm_proc)
        vllm_f.close()
        vol.commit()


@app.function(
    image=bfcl_image,
    gpu="A10G",
    cpu=12,
    memory=49152,
    timeout=5400,
    volumes={VOL_MOUNT: vol},
)
def eval_bfcl_v4(
    *,
    model_or_ckpt: str,
    eval_name: str,
    base_model_dir: str = f"{VOL_MOUNT}/drive_assets/runs/arm0_sft_s2/model/merged",
    num_threads: int = 8,
    run_idx: int = 1,
    categories: str = "",
) -> dict[str, Any]:
    """Run BFCL v4 Path B (20 offline categories) via standalone vLLM (32K) + eval_base_bfcl.py."""
    vol.reload()
    hw_info = _gpu_info()
    print(f"[eval_bfcl] GPU info: {hw_info}", flush=True)

    eval_out = Path(VOL_MOUNT) / "evals" / eval_name
    eval_out.mkdir(parents=True, exist_ok=True)
    merged_dir = Path(VOL_MOUNT) / "evals" / f"_merged_{eval_name}"
    resolved_model = _prepare_eval_model_dir(model_or_ckpt, base_model_dir, merged_dir)

    bfcl_cfg_path = Path(REMOTE_REPO) / "configs" / "eval" / "bfcl_v4.yaml"
    import yaml

    bfcl_cfg = yaml.safe_load(bfcl_cfg_path.read_text(encoding="utf-8"))
    served_model_name = str(bfcl_cfg.get("model") or "Qwen/Qwen3-4B-Instruct-2507-FC")
    max_model_len = int(bfcl_cfg.get("max_model_len") or 32768)

    vllm_log = eval_out / "vllm_bfcl_server.log"
    served_aliases: list[str] = []
    for alias in (served_model_name, served_model_name.removesuffix("-FC"), str(resolved_model)):
        if alias and alias not in served_aliases:
            served_aliases.append(alias)
    vllm_cmd = [
        VERL_PYTHON,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(resolved_model),
        "--served-model-name",
        *served_aliases,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        "32",
        "--gpu-memory-utilization",
        "0.88",
        "--trust-remote-code",
    ]
    print(f"[eval_bfcl] Starting vLLM server for {resolved_model} as {served_aliases} (max_len={max_model_len})", flush=True)
    vllm_f = vllm_log.open("wb")
    vllm_proc = subprocess.Popen(
        vllm_cmd,
        cwd=REMOTE_REPO,
        stdout=vllm_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        _wait_http_health("http://127.0.0.1:8000/health", timeout_sec=180.0, proc=vllm_proc)
        print("[eval_bfcl] vLLM server healthy; running eval_base_bfcl.py...", flush=True)

        log_dir = eval_out / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        bfcl_cmd = [
            BFCL_PYTHON,
            f"{REMOTE_REPO}/scripts/eval_base_bfcl.py",
            "--config",
            str(bfcl_cfg_path),
            "--model",
            served_model_name,
            "--local-model-path",
            str(resolved_model),
            "--server-host",
            "127.0.0.1",
            "--server-port",
            "8000",
            "--run-root",
            str(eval_out),
            "--log-dir",
            str(log_dir),
            "--run-idx",
            str(run_idx),
            "--num-threads",
            str(num_threads),
            "--bfcl-bin",
            BFCL_BIN,
        ]
        if categories.strip():
            bfcl_cmd.extend(["--categories", categories.strip()])

        t0 = time.time()
        proc = subprocess.run(bfcl_cmd, cwd=REMOTE_REPO, capture_output=True, text=True)
        wall = time.time() - t0
        print(f"[eval_bfcl] eval_base_bfcl.py finished rc={proc.returncode} in {wall:.1f}s", flush=True)
        if proc.stdout:
            print(proc.stdout[-2000:], flush=True)
        if proc.stderr:
            print(proc.stderr[-2000:], flush=True)

        summary_p = eval_out / f"run{run_idx}" / "summary_scores.json"
        summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else None
        return {
            "eval_name": eval_name,
            "model_dir": str(resolved_model),
            "served_model_name": served_model_name,
            "gpu_info": hw_info,
            "returncode": proc.returncode,
            "wall_seconds": round(wall, 2),
            "summary_scores": summary,
        }
    finally:
        _stop_proc(vllm_proc)
        vllm_f.close()
        vol.commit()


@app.function(image=image, cpu=2, memory=4096, timeout=120, volumes={VOL_MOUNT: vol})
def inspect_run(run_id: str) -> dict[str, Any]:
    vol.reload()
    run_dir = Path(VOL_MOUNT) / "runs" / run_id
    if not run_dir.is_dir():
        runs_root = Path(VOL_MOUNT) / "runs"
        avail = sorted(p.name for p in runs_root.iterdir()) if runs_root.is_dir() else []
        return {"exists": False, "available_runs": avail}
    out: dict[str, Any] = {
        "exists": True,
        "files": sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file())[:80],
    }
    for name in ("validation_summary.json", "modal_hw_info.json"):
        p = run_dir / name
        if p.is_file():
            out[name] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _apply_options(
    fn,
    *,
    gpu: str,
    timeout_sec: int,
    cpu: int | None = None,
    memory_mb: int | None = None,
):
    opts: dict[str, Any] = {"timeout": int(timeout_sec)}
    g = (gpu or "").strip()
    if g and g.lower() != "auto":
        if "," in g:
            cands = [x.strip() for x in g.split(",") if x.strip()]
            if cands:
                opts["gpu"] = cands
        else:
            opts["gpu"] = g
    if cpu is not None and int(cpu) > 0:
        opts["cpu"] = int(cpu)
    if memory_mb is not None and int(memory_mb) > 0:
        opts["memory"] = int(memory_mb)
    return fn.with_options(**opts)


@app.local_entrypoint()
def main(
    action: str = "prepare",
    force_rebuild_datasets: bool = False,
    arm: str = "arm2c_rsc_gspo",
    run_id: str = "probe_2step_1p7b",
    steps: int = 2,
    hardware: str = "colab_1x_l4",
    gpu: str = "auto",
    cpu: int = 0,
    memory_gb: int = 0,
    seed: int = 2026,
    trainer_mode: str = "",
    save_freq: int = 0,
    chat_template_mode: str = "default",
    train_files: str = f"{VOL_MOUNT}/datasets/verl_train/gate5b_prompts.jsonl",
    awm_data_dir: str = "",
    extra_override: str = "",
    use_wandb: bool = True,
    timeout_sec: int = 0,
    model_dir: str = f"{VOL_MOUNT}/models/Qwen3-1.7B",
    base_model_dir: str = f"{VOL_MOUNT}/drive_assets/runs/arm0_sft_s2/model/merged",
    eval_name: str = "base_1p7b",
    limit_tasks: int = 0,
    limit_seeds: int = 0,
    concurrency: int = 24,
    paired_baseline_dir: str = "",
    bfcl_categories: str = "",
    bfcl_run_idx: int = 1,
):
    if action == "prepare":
        res = prepare_assets.remote(force_rebuild_datasets=bool(force_rebuild_datasets))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if action == "train":
        extras = [x.strip() for x in extra_override.split(";;") if x.strip()] if extra_override else []
        eff_gpu = gpu.strip() if gpu else "auto"
        if eff_gpu.lower() == "auto" and hardware == "modal_2x_a100_40g_sep":
            eff_gpu = "A100-40GB:2"
        is_multi_gpu = ":" in eff_gpu
        eff_cpu = int(cpu) if int(cpu) > 0 else (10 if is_multi_gpu else None)
        eff_mem_mb = int(memory_gb) * 1024 if int(memory_gb) > 0 else (57344 if is_multi_gpu else None)
        eff_timeout = int(timeout_sec) if int(timeout_sec) > 0 else (9000 if is_multi_gpu else 7200)
        eff_save_freq = int(save_freq) if int(save_freq) > 0 else max(1, (int(steps) + 2) // 2)
        fn = _apply_options(
            train_arm,
            gpu=eff_gpu,
            timeout_sec=eff_timeout,
            cpu=eff_cpu,
            memory_mb=eff_mem_mb,
        )
        res = fn.remote(
            arm=arm,
            run_id=run_id,
            steps=int(steps),
            hardware=hardware,
            model_dir=model_dir,
            awm_data_dir=awm_data_dir,
            train_files=train_files,
            seed=int(seed),
            trainer_mode=trainer_mode,
            save_freq=eff_save_freq,
            chat_template_mode=chat_template_mode,
            use_wandb=bool(use_wandb),
            extra_overrides=extras,
            train_timeout_sec=float(max(300, eff_timeout - 300)),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if res.get("returncode", 1) != 0:
            raise SystemExit(int(res["returncode"]))
        return

    if action == "eval":
        eff_timeout = int(timeout_sec) if int(timeout_sec) > 0 else 3600
        eff_cpu = int(cpu) if int(cpu) > 0 else 8
        eff_mem_mb = int(memory_gb) * 1024 if int(memory_gb) > 0 else 32768
        fn = _apply_options(eval_awm_unseen, gpu=gpu, timeout_sec=eff_timeout, cpu=eff_cpu, memory_mb=eff_mem_mb)
        res = fn.remote(
            model_or_ckpt=model_dir,
            eval_name=eval_name,
            base_model_dir=base_model_dir,
            awm_data_dir=awm_data_dir,
            chat_template_mode=chat_template_mode,
            limit_tasks=int(limit_tasks),
            limit_seeds=int(limit_seeds),
            concurrency=int(concurrency),
            paired_baseline_dir=paired_baseline_dir or None,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if res.get("returncode", 1) != 0:
            raise SystemExit(int(res["returncode"]))
        return

    if action == "eval_bfcl":
        eff_gpu = gpu if (gpu and gpu.lower() != "auto") else "A10G"
        eff_timeout = int(timeout_sec) if int(timeout_sec) > 0 else 5400
        eff_threads = int(concurrency) if int(concurrency) != 24 else 8
        eff_cpu = int(cpu) if int(cpu) > 0 else 8
        eff_mem_mb = int(memory_gb) * 1024 if int(memory_gb) > 0 else 32768
        fn = _apply_options(eval_bfcl_v4, gpu=eff_gpu, timeout_sec=eff_timeout, cpu=eff_cpu, memory_mb=eff_mem_mb)
        res = fn.remote(
            model_or_ckpt=model_dir,
            eval_name=eval_name,
            base_model_dir=base_model_dir,
            num_threads=eff_threads,
            run_idx=int(bfcl_run_idx),
            categories=bfcl_categories,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if res.get("returncode", 1) != 0:
            raise SystemExit(int(res["returncode"]))
        return

    if action == "inspect":
        res = inspect_run.remote(run_id)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    raise SystemExit(f"Unknown --action {action!r}; choose prepare|train|eval|eval_bfcl|inspect")
