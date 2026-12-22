#!/usr/bin/env python3
"""Kaggle 2xT4 environment probe for AsyncMCP-RL-v2.

Read-only diagnostics only; never claims training success.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("/kaggle/working/probe_report.json")
report = {"ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd, "rc": p.returncode, "stdout": p.stdout[-4000:], "stderr": p.stderr[-2000:]}
    except Exception as e:
        return {"cmd": cmd, "error": repr(e)}


report["python"] = sys.version
report["platform"] = platform.platform()
report["env_bits"] = {k: os.environ.get(k) for k in ["KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_WORKING_DIR", "CUDA_VISIBLE_DEVICES", "PATH"]}
report["nvidia_smi_L"] = run("nvidia-smi -L")
report["nvidia_smi"] = run("nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap --format=csv")
report["df"] = run("df -h / /kaggle/working /kaggle/temp /dev/shm 2>&1 || df -h")
report["mem"] = run("free -h; nproc")
report["ls_root"] = run("ls -la /kaggle /kaggle/working /kaggle/input 2>&1")
report["python_bins"] = run("ls -l /usr/bin/python3* /usr/local/bin/python3* 2>&1; python3 --version; python3.12 --version 2>&1; python3.13 --version 2>&1")
report["apt_policy"] = run("apt-cache policy python3.12 python3.12-venv 2>&1 | head -40")
report["net"] = run("curl -sS -m 15 -o /dev/null -w 'hf=%{http_code}\\n' https://huggingface.co; curl -sS -m 15 -o /dev/null -w 'github=%{http_code}\\n' https://github.com; curl -sS -m 15 -o /dev/null -w 'pypi=%{http_code}\\n' https://pypi.org")
try:
    import torch
    report["torch"] = {
        "version": torch.__version__,
        "cuda": torch.version.cuda,
        "available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "capabilities": [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())],
        "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None,
        "bf16_including_emulation": None,
    }
    try:
        report["torch"]["bf16_including_emulation"] = bool(torch.cuda.is_bf16_supported(including_emulation=True))
    except Exception as e:
        report["torch"]["bf16_including_emulation_err"] = repr(e)
    try:
        x = torch.randn(16, 16, device="cuda", dtype=torch.float16)
        report["fp16_matmul_ok"] = bool(torch.isfinite((x @ x).float()).all().item())
    except Exception as e:
        report["fp16_matmul_err"] = repr(e)
except Exception as e:
    report["torch_import_err"] = repr(e)

OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("PROBE_DONE", OUT)
print(json.dumps({k: report[k] for k in ["torch", "df", "mem"] if k in report}, ensure_ascii=False, indent=2)[:4000])
