#!/usr/bin/env python3
"""C1 movement probe: does the LoRA delta actually move the deployed policy?

Binding context
---------------
`docs/reviews/REVIEW-flagship-direction-2026-12-14.md` C1 requires, on the
flagship notebook (`colab-mcp-3` / `Untitled3`), the same 8-16 fixed
prompts to be evaluated under:

1. ``bf16(W0)``         - the base policy the rollout currently uses;
2. ``fp32(W0 + dW)``    - the ideal merged policy;
3. ``bf16(W0 + dW)``    - the actually deployed merged policy.

It records KL(merged || base), ``max|bf16(W0+dW) - W0|``, the fraction of
elements with ``|dW| > 0.5 ULP``, and ``mean |logp_fp32 - logp_bf16|``.

This script is intentionally read-only: it loads the base model and the
adapter, runs forward passes, and writes a JSON report.  It never trains,
never saves weights, and never touches the run directory.

Usage
-----
Weight-level only (CPU, no forward, safe while training is using the GPU):

    python scripts/merge_movement_probe.py \
        --base-model /content/hf_models/Qwen3-4B-Instruct-2507 \
        --adapter-dir /content/work/runs/arm2b_rsc_gvpo_v2_cont/latest_lora \
        --weight-only \
        --out docs/audit/c1_weight_probe_2026-12-14.json

Full C1 on GPU (loads one model at a time; free between):

    python scripts/merge_movement_probe.py \
        --base-model /content/hf_models/Qwen3-4B-Instruct-2507 \
        --adapter-dir /content/work/runs/arm2b_rsc_gvpo_v2_cont/latest_lora \
        --prompts configs/c1_prompts.jsonl \
        --out docs/audit/c1_movement_probe_2026-12-14.json

If the fp32 forward OOMs on the 22.5 GB L4, use ``--fp32-device cpu``
(slow but works for 8 prompts) or wait until the training process frees
the GPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
from typing import Any

import torch


DEFAULT_CONTINUATION = "I will inspect the available tools before taking any action."
DEFAULT_PROMPTS = [
    "You are a tool-using assistant. The user asks: where is order 42?",
    "You are a tool-using assistant. The user asks: create a booking for user 7 tomorrow.",
    "You are a tool-using assistant. The user asks: delete the duplicate invoice.",
    "You are a tool-using assistant. The user asks: what is the status of ticket 19?",
    "You are a tool-using assistant. The user asks: update the shipping address for order 42.",
    "You are a tool-using assistant. The user asks: list the open tasks for project alpha.",
    "You are a tool-using assistant. The user asks: refund the payment for order 42.",
    "You are a tool-using assistant. The user asks: summarize the customer record for user 7.",
]


# ---------------------------------------------------------------------------
# Weight-level metrics
# ---------------------------------------------------------------------------

def bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    xb = x.to(torch.bfloat16)
    inf = torch.tensor(float("inf"), dtype=torch.bfloat16)
    nxt = torch.nextafter(xb, inf)
    return (nxt.float() - xb.float()).abs()


def _lora_modules(model: torch.nn.Module):
    """Yield (name, module) for PEFT LoRA layers."""
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            # PEFT uses ModuleDict keys such as "default".
            if len(module.lora_A) == 0:
                continue
            yield name, module


def _adapter_delta(module: torch.nn.Module) -> torch.Tensor:
    """Return dW = B @ A * scaling for one PEFT LoRA layer."""
    key = next(iter(module.lora_A.keys()))
    a = module.lora_A[key].weight  # (r, in)
    b = module.lora_B[key].weight  # (out, r)
    scaling = float(module.scaling[key]) if key in module.scaling else 1.0
    return (b.float() @ a.float()) * scaling


def _scale_lora_b(model: torch.nn.Module, scale: float) -> None:
    """Scale lora_B in place for a positive-control run (10x/100x)."""
    if scale == 1.0:
        return
    with torch.no_grad():
        for _, module in _lora_modules(model):
            for key in module.lora_B:
                module.lora_B[key].weight.mul_(scale)


def weight_metrics(model: torch.nn.Module, max_layers: int | None = None) -> dict[str, Any]:
    """Aggregate bf16-vs-fp32 merge metrics over all LoRA layers."""
    rows: list[dict[str, Any]] = []
    for i, (name, module) in enumerate(_lora_modules(model)):
        if max_layers is not None and i >= max_layers:
            break
        w0 = module.base_layer.weight.detach()
        delta = _adapter_delta(module).detach()
        w0_bf = w0.to(torch.bfloat16)
        ulp = bf16_ulp(w0_bf)
        delta_abs = delta.abs()

        merged_bf = (w0_bf + delta.to(torch.bfloat16)).to(torch.bfloat16)
        merged_fp = (w0.float() + delta.float()).to(torch.bfloat16)

        def stats(merged: torch.Tensor) -> dict[str, float]:
            diff = (merged.float() - w0_bf.float()).abs()
            return {
                "changed_frac": (merged != w0_bf).float().mean().item(),
                "lost_frac": ((diff == 0) & (delta_abs > 0)).float().mean().item(),
                "gt_half_ulp_frac": (delta_abs > 0.5 * ulp).float().mean().item(),
                "gt_ulp_frac": (diff > ulp).float().mean().item(),
                "diff_max": diff.max().item(),
                "diff_p99": torch.quantile(diff.float(), 0.99).item(),
                "diff_mean": diff.mean().item(),
            }

        rows.append(
            {
                "name": name,
                "shape": list(w0.shape),
                "numel": w0.numel(),
                "delta_max": delta_abs.max().item(),
                "delta_p99": torch.quantile(delta_abs.float(), 0.99).item(),
                "delta_mean": delta_abs.mean().item(),
                "ulp_median": ulp.median().item(),
                "bf16": stats(merged_bf),
                "fp32": stats(merged_fp),
            }
        )

    if not rows:
        return {"num_layers": 0, "note": "no PEFT LoRA layers found"}

    total = sum(r["numel"] for r in rows)
    agg: dict[str, Any] = {"num_layers": len(rows), "numel": total}
    for mode in ("bf16", "fp32"):
        agg[mode] = {}
        for key in (
            "changed_frac",
            "lost_frac",
            "gt_half_ulp_frac",
            "gt_ulp_frac",
            "diff_max",
            "diff_p99",
            "diff_mean",
        ):
            if key == "diff_max":
                agg[mode][key] = max(r[mode][key] for r in rows)
            else:
                agg[mode][key] = sum(r[mode][key] * r["numel"] for r in rows) / total
    agg["delta_max"] = max(r["delta_max"] for r in rows)
    agg["delta_p99"] = sum(r["delta_p99"] * r["numel"] for r in rows) / total
    agg["delta_mean"] = sum(r["delta_mean"] * r["numel"] for r in rows) / total
    agg["ulp_median"] = sum(r["ulp_median"] * r["numel"] for r in rows) / total
    agg["layers"] = rows
    return agg


# ---------------------------------------------------------------------------
# Model-level logp / KL
# ---------------------------------------------------------------------------

def _load_prompts(path: str | None) -> list[dict[str, str]]:
    if not path:
        return [{"prompt": p, "continuation": DEFAULT_CONTINUATION} for p in DEFAULT_PROMPTS]
    items: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                obj = {"prompt": obj}
            obj.setdefault("continuation", DEFAULT_CONTINUATION)
            items.append(obj)
    if not items:
        raise ValueError(f"no prompts in {path}")
    return items


def _tokenize_prompts(tokenizer, items: list[dict[str, str]], max_seq_len: int):
    """Return input_ids, continuation mask, and prompt lengths."""
    all_ids: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    prompt_lens: list[int] = []
    for item in items:
        messages = [{"role": "user", "content": item["prompt"]}]
        prefix = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        text = prefix + item["continuation"]
        enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"][0]
        if ids.numel() > max_seq_len:
            ids = ids[:max_seq_len]
        prefix_ids = tokenizer(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        p_len = min(prefix_ids.numel(), ids.numel())
        mask = torch.zeros_like(ids, dtype=torch.bool)
        if p_len < ids.numel():
            mask[p_len:] = True
        all_ids.append(ids)
        all_masks.append(mask)
        prompt_lens.append(p_len)
    return all_ids, all_masks, prompt_lens


@torch.inference_mode()
def _model_logits(model, tokenizer, items, max_seq_len: int, device: str):
    """Return per-prompt logits and continuation masks/targets."""
    all_ids, all_masks, prompt_lens = _tokenize_prompts(tokenizer, items, max_seq_len)
    out = []
    for ids, mask, p_len in zip(all_ids, all_masks, prompt_lens):
        ids = ids.unsqueeze(0).to(device)
        logits = model(input_ids=ids, use_cache=False).logits[0].float()
        # logits at position p_len-1 ... L-2 predict tokens p_len ... L-1.
        pred = logits[p_len - 1 : ids.shape[1] - 1, :]
        target = ids[0, p_len:].long()
        out.append(
            {
                "logits": pred.detach().cpu(),
                "target": target.detach().cpu(),
                "n_cont": int(target.numel()),
            }
        )
    return out


def _kl_rows(base: list[dict], other: list[dict]) -> list[float]:
    kls = []
    for b, o in zip(base, other):
        # KL(p || q) over the full vocabulary, averaged over continuation tokens.
        p = torch.log_softmax(b["logits"], dim=-1)
        q = torch.log_softmax(o["logits"], dim=-1)
        kl = (p.exp() * (p - q)).sum(dim=-1).mean().item()
        kls.append(kl)
    return kls


def _logp_delta(base: list[dict], other: list[dict]) -> list[float]:
    diffs = []
    for b, o in zip(base, other):
        lb = torch.log_softmax(b["logits"], dim=-1).gather(
            1, b["target"].unsqueeze(1)
        ).squeeze(1)
        lo = torch.log_softmax(o["logits"], dim=-1).gather(
            1, o["target"].unsqueeze(1)
        ).squeeze(1)
        diffs.append((lb - lo).abs().mean().item())
    return diffs


def _load_base(base_model: str, dtype, device: str):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map=device,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )


def _load_merged(
    base_model: str,
    adapter_dir: str,
    dtype,
    device: str,
    delta_scale: float = 1.0,
):
    from peft import PeftModel

    model = _load_base(base_model, dtype, device)
    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    _scale_lora_b(model, delta_scale)
    model = model.merge_and_unload()
    model.eval()
    return model


def _free(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--prompts", default=None, help="JSONL with prompt/continuation")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-prompts", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--weight-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp32-device", default=None, help="override device for fp32 model")
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument(
        "--delta-scale",
        type=float,
        default=1.0,
        help="positive control: scale lora_B by 10/100 to verify the probe detects >1 ULP",
    )
    ap.add_argument(
        "--w0-label",
        default="base_or_parent_unknown",
        help="record whether W0 is the original Base or the parent checkpoint",
    )
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available; use --device cpu")

    items = _load_prompts(args.prompts)[: args.max_prompts]
    report: dict[str, Any] = {
        "meta": {
            "script": "scripts/merge_movement_probe.py",
            "base_model": args.base_model,
            "adapter_dir": args.adapter_dir,
            "prompts": args.prompts or "builtin-8",
            "max_prompts": len(items),
            "max_seq_len": args.max_seq_len,
            "weight_only": args.weight_only,
            "device": args.device,
            "torch": torch.__version__,
            "delta_scale": args.delta_scale,
            "w0_label": args.w0_label,
            "merge_arithmetic": "peft_merge_and_unload_in_model_dtype",
            "binding": "docs/reviews/REVIEW-flagship-direction-2026-12-14.md C1",
        },
        "prompts": items,
    }

    # 1) Weight-level metrics: load the PEFT model on CPU to avoid touching
    # the GPU while training is running.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    from peft import PeftModel

    base_cpu = _load_base(args.base_model, torch.bfloat16, "cpu")
    peft_cpu = PeftModel.from_pretrained(base_cpu, args.adapter_dir, is_trainable=False)
    peft_cpu.eval()
    _scale_lora_b(peft_cpu, args.delta_scale)
    report["weight"] = weight_metrics(peft_cpu, args.max_layers)
    _free(peft_cpu)
    _free(base_cpu)

    if args.weight_only:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(json.dumps(report["weight"], ensure_ascii=False, indent=2))
        print(f"wrote {args.out}")
        return

    # 2) Base bf16 logits.
    base_bf = _load_base(args.base_model, torch.bfloat16, args.device)
    base_bf.eval()
    base_logits = _model_logits(base_bf, tokenizer, items, args.max_seq_len, args.device)
    _free(base_bf)

    # 3) bf16 merged logits.
    merged_bf = _load_merged(
        args.base_model, args.adapter_dir, torch.bfloat16, args.device, args.delta_scale
    )
    bf_logits = _model_logits(merged_bf, tokenizer, items, args.max_seq_len, args.device)
    _free(merged_bf)

    # 4) fp32 merged logits. On a 22.5 GB L4, run this alone; if it OOMs,
    # use --fp32-device cpu.
    fp32_device = args.fp32_device or args.device
    merged_fp = _load_merged(
        args.base_model, args.adapter_dir, torch.float32, fp32_device, args.delta_scale
    )
    fp_logits = _model_logits(merged_fp, tokenizer, items, args.max_seq_len, fp32_device)
    _free(merged_fp)

    # 5) ideal fp32 merge, then bf16 deploy: this is the "fix the merge path"
    # candidate. Cast the fp32-merged model to bf16 and run the same forward.
    merged_fp_bf = _load_merged(
        args.base_model, args.adapter_dir, torch.float32, fp32_device, args.delta_scale
    )
    merged_fp_bf = merged_fp_bf.to(torch.bfloat16)
    if fp32_device != args.device:
        merged_fp_bf = merged_fp_bf.to(args.device)
    fp_bf_logits = _model_logits(
        merged_fp_bf, tokenizer, items, args.max_seq_len, args.device
    )
    _free(merged_fp_bf)

    report["logp"] = {
        "kl_bf16_merged_vs_base": _kl_rows(base_logits, bf_logits),
        "kl_fp32_merged_vs_base": _kl_rows(base_logits, fp_logits),
        "kl_bf16_from_fp32_vs_fp32": _kl_rows(fp_bf_logits, fp_logits),
        "kl_bf16_merged_vs_fp32_merged": _kl_rows(bf_logits, fp_logits),
        "mean_abs_logp_fp32_vs_bf16": _logp_delta(fp_logits, bf_logits),
        "mean_abs_logp_bf16_from_fp32_vs_fp32": _logp_delta(fp_bf_logits, fp_logits),
        "kl_bf16_mean": sum(_kl_rows(base_logits, bf_logits)) / len(items),
        "kl_fp32_mean": sum(_kl_rows(base_logits, fp_logits)) / len(items),
        "kl_bf16_from_fp32_mean": sum(_kl_rows(fp_bf_logits, fp_logits)) / len(items),
        "mean_abs_logp_fp32_vs_bf16_mean": sum(
            _logp_delta(fp_logits, bf_logits)
        ) / len(items),
        "mean_abs_logp_bf16_from_fp32_vs_fp32_mean": sum(
            _logp_delta(fp_bf_logits, fp_logits)
        ) / len(items),
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report["logp"], ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
