#!/usr/bin/env python3
"""Merge a verl.model_merger FSDP export (base + lora_adapter) with PEFT.

Used only in the Kaggle 2xT4 validation job; writes a standalone fp16 merged
directory (base weights + merged LoRA) and gate5b_merge_meta.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", required=True, help="verl.model_merger target dir (base + lora_adapter/)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    args = ap.parse_args()
    src = Path(args.source_dir)
    adapter_dir = src / "lora_adapter"
    if not adapter_dir.is_dir():
        raise SystemExit(f"missing lora_adapter dir in {src}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    t0 = time.time()
    base = AutoModelForCausalLM.from_pretrained(
        str(src), torch_dtype=torch_dtype, trust_remote_code=True, local_files_only=True
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(out), safe_serialization=True)
    try:
        tok = AutoTokenizer.from_pretrained(str(src), trust_remote_code=True, local_files_only=True)
        tok.save_pretrained(str(out))
    except Exception as e:  # noqa: BLE001
        print(f"WARN tokenizer copy failed: {e}")
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    meta = {
        "schema_version": "gate5b_merge_meta_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_dir": str(src),
        "out_dir": str(out),
        "dtype": args.dtype,
        "lora_rank": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "peft_type": adapter_cfg.get("peft_type"),
        "target_modules": adapter_cfg.get("target_modules"),
        "merged_export": True,
        "merge_seconds": round(time.time() - t0, 2),
    }
    (out / "gate5b_merge_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    weights = {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(out.glob("*.safetensors"))}
    meta["weights"] = weights
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
