#!/usr/bin/env python3
"""Probe SDPA backend support and HF asset availability on Kaggle T4."""
import json
import time
import traceback
from pathlib import Path

report = {"ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

import torch
import torch.nn.functional as F

report["torch"] = torch.__version__
report["cuda"] = torch.version.cuda
report["device"] = torch.cuda.get_device_name(0)
try:
    report["flash_sdp_enabled"] = bool(torch.backends.cuda.flash_sdp_enabled())
    report["mem_efficient_sdp_enabled"] = bool(torch.backends.cuda.mem_efficient_sdp_enabled())
    report["math_sdp_enabled"] = bool(torch.backends.cuda.math_sdp_enabled())
except Exception as e:
    report["sdp_flags_err"] = repr(e)

# test SDPA at small/medium lengths, with each single backend forced
def bench(L, H=16, D=128, mode="default"):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    q = torch.randn(1, H, L, D, device="cuda", dtype=torch.float16)
    k = torch.randn(1, H, L, D, device="cuda", dtype=torch.float16)
    v = torch.randn(1, H, L, D, device="cuda", dtype=torch.float16)
    t0 = time.time()
    try:
        if mode == "mem_efficient_only":
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif mode == "flash_only":
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION]):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif mode == "math_only":
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        return {
            "ok": True,
            "sec": round(time.time() - t0, 3),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "finite": bool(torch.isfinite(out).all().item()),
        }
    except Exception as e:
        return {"ok": False, "err": type(e).__name__ + ": " + str(e)[:300]}

sdpa = {}
for L in (1024, 2048, 4096):
    for mode in ("default", "mem_efficient_only", "flash_only"):
        sdpa[f"L{L}_{mode}"] = bench(L, mode=mode)
report["sdpa"] = sdpa

# GQA shape test: Q heads=16, KV heads=8 (repeat like HF Qwen3)
def bench_gqa(L=4096, Hq=16, Hkv=8, D=128):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    q = torch.randn(1, Hq, L, D, device="cuda", dtype=torch.float16)
    k = torch.randn(1, Hkv, L, D, device="cuda", dtype=torch.float16)
    v = torch.randn(1, Hkv, L, D, device="cuda", dtype=torch.float16)
    k = k.repeat_interleave(Hq // Hkv, dim=1)
    v = v.repeat_interleave(Hq // Hkv, dim=1)
    t0 = time.time()
    try:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        return {"ok": True, "sec": round(time.time() - t0, 3), "peak_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3)}
    except Exception as e:
        return {"ok": False, "err": type(e).__name__ + ": " + str(e)[:300]}
report["sdpa_gqa_L4096_default"] = bench_gqa(4096)

# HF asset availability (system env has huggingface_hub)
hf = {}
try:
    from huggingface_hub import list_repo_files
    for repo, rtype in [("Qwen/Qwen3-1.7B", "model"), ("Snowflake/AgentWorldModel-1K", "dataset")]:
        try:
            t0 = time.time()
            files = list_repo_files(repo, repo_type=rtype)
            hf[repo] = {"ok": True, "n_files": len(files), "sample": files[:10], "sec": round(time.time() - t0, 2)}
        except Exception as e:
            hf[repo] = {"ok": False, "err": type(e).__name__ + ": " + str(e)[:300]}
except Exception as e:
    hf["import_err"] = repr(e)
report["hf"] = hf

# pip availability (no install, just index reachability)
import subprocess
report["pip_version"] = subprocess.run(["python3", "-m", "pip", "--version"], capture_output=True, text=True).stdout.strip()

Path("/kaggle/working/probe_sdpa_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("PROBE_SDPA_DONE")
