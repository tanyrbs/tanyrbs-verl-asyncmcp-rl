#!/usr/bin/env python3
"""Minimal native-Hermes LoRA SFT entry point for Arm 0 (DEC-001 / DEC-011).

Consumes the fail-closed dataset emitted by ``scripts/build_arm0_sft_dataset.py``
(JSONL rows ``{"messages": [...], "tools": [...]}``), renders each row through
the official Qwen3 chat template (native ``role="tool"`` observations and
assistant structured tool_calls), trains an All-Linear LoRA (r=32, alpha=32),
and merges the adapter into the base model on export with explicit metadata so
``scripts/eval_arm0_gates.py`` can verify ``lora_alpha == 32``.

This script is CPU-importable and performs no work until ``main()`` is called.
GPU execution is a Step 4 gate and must not be represented as passed locally.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.arm0_sft import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    Arm0SftError,
    load_arm0_config,
    validate_arm0_config,
)

DEFAULT_DATASET = REPO_ROOT / "runs" / "arm0_sft" / "arm0_sft_train.jsonl"


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Arm0SftError(f"dataset invalid JSON at line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise Arm0SftError(f"dataset line {line_no} must be an object")
            if not isinstance(obj.get("messages"), list) or not obj["messages"]:
                raise Arm0SftError(f"dataset line {line_no} missing messages")
            if not isinstance(obj.get("tools"), list) or not obj["tools"]:
                raise Arm0SftError(f"dataset line {line_no} missing real tools schema")
            rows.append(obj)
    if not rows:
        raise Arm0SftError(f"dataset is empty: {path}")
    return rows


def _assistant_char_spans(rendered: str) -> list[tuple[int, int]]:
    marker = "<|im_start|>assistant\n"
    end_marker = "<|im_end|>"
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        pos = rendered.find(marker, start)
        if pos < 0:
            break
        body_start = pos + len(marker)
        end = rendered.find(end_marker, body_start)
        if end < 0:
            end = len(rendered)
        if end > body_start:
            spans.append((body_start, end))
        start = max(end, body_start + 1)
    return spans


def _encode_row(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    max_seq_len: int,
    assistant_only_loss: bool = True,
) -> dict[str, list[int]]:
    messages = row["messages"]
    tools = row["tools"]
    rendered = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    try:
        enc = tokenizer(
            rendered,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_len,
            return_offsets_mapping=True,
        )
        input_ids = list(enc["input_ids"])
        attention_mask = list(enc.get("attention_mask") or [1] * len(input_ids))
        offsets = list(enc.get("offset_mapping") or [])
    except Exception:  # noqa: BLE001 - slow tokenizer fallback
        enc = tokenizer(
            rendered,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_len,
        )
        input_ids = list(enc["input_ids"])
        attention_mask = list(enc.get("attention_mask") or [1] * len(input_ids))
        offsets = [(0, 0)] * len(input_ids)
    labels = [-100] * len(input_ids)
    if not assistant_only_loss:
        labels = list(input_ids)
    else:
        spans = _assistant_char_spans(rendered)
        for i, (tok_start, tok_end) in enumerate(offsets):
            if not spans or tok_end <= tok_start:
                continue
            if any(tok_end > a and tok_start < b for a, b in spans):
                labels[i] = input_ids[i]
        if all(v == -100 for v in labels):
            # Preserve training signal if a tokenizer lacks offset mappings.
            labels = list(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def build_dataset(rows: list[dict[str, Any]], tokenizer: Any, cfg: dict[str, Any]) -> Any:
    import torch
    from torch.utils.data import Dataset

    max_seq_len = int(cfg["max_seq_len"])
    assistant_only = bool((cfg.get("trainer") or {}).get("assistant_only_loss", True))
    encoded = [
        _encode_row(
            tokenizer,
            row,
            max_seq_len=max_seq_len,
            assistant_only_loss=assistant_only,
        )
        for row in rows
    ]

    class _ListDataset(Dataset):
        def __len__(self) -> int:
            return len(encoded)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = encoded[idx]
            return {
                "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
                "labels": torch.tensor(item["labels"], dtype=torch.long),
            }

    return _ListDataset()


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_arm0_config(args.config)
    validate_arm0_config(cfg)
    dataset_path = Path(args.dataset).resolve()
    if not dataset_path.is_file():
        raise Arm0SftError(f"Arm 0 SFT dataset missing: {dataset_path}")
    rows = _load_rows(dataset_path)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    base_model = str(args.model_path or cfg["model"])
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path or base_model,
        local_files_only=bool(args.local_files_only),
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        local_files_only=bool(args.local_files_only),
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if args.bf16 else None,
    )
    if bool((cfg.get("trainer") or {}).get("gradient_checkpointing", True)):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=0.0,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    dataset = build_dataset(rows, tokenizer, cfg)

    out_dir = Path(args.output_dir or (cfg.get("trainer") or {}).get("output_dir") or "runs/arm0_sft/model")
    out_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=float(cfg["num_train_epochs"]),
        seed=int(cfg["seed"]),
        data_seed=int(cfg["seed"]),
        per_device_train_batch_size=int(args.per_device_train_batch_size),
        gradient_accumulation_steps=int(args.gradient_accumulation_steps),
        learning_rate=float(args.learning_rate),
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        bf16=bool(args.bf16),
        remove_unused_columns=False,
    )
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            n = len(item["input_ids"])
            pad = max_len - n
            input_ids.append(torch.cat([item["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
            attention_mask.append(torch.cat([item["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
            labels.append(torch.cat([item["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate,
    )
    trainer.train()

    if not bool(cfg.get("merge_on_export")):
        raise Arm0SftError("DEC-001 requires merge_on_export=true for Arm 0")
    merged = model.merge_and_unload()
    merged_dir = out_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    meta = {
        "schema_version": "gate5b_merge_meta_v1",
        "base_model": base_model,
        "r": int(cfg["lora_r"]),
        "lora_alpha": int(cfg["lora_alpha"]),
        "merged_export": True,
        "merge_on_export": True,
        "num_train_epochs": float(cfg["num_train_epochs"]),
        "seed": int(cfg["seed"]),
        "dataset_path": str(dataset_path),
        "dataset_rows": len(rows),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path = merged_dir / "gate5b_merge_meta.json"
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "ok": True,
        "merged_dir": str(merged_dir),
        "merge_meta_path": str(meta_path),
        "dataset_rows": len(rows),
        "lora_alpha": int(cfg["lora_alpha"]),
        "lora_r": int(cfg["lora_r"]),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--tokenizer-path", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--per-device-train-batch-size", type=int, default=2)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=1.0e-5)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = run_training(args)
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False, indent=2),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
