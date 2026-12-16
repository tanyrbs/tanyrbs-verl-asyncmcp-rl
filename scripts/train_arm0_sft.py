#!/usr/bin/env python3
"""Minimal native-Hermes LoRA SFT entry point for Arm 0 (DEC-001 / DEC-011).

Consumes the fail-closed dataset emitted by ``scripts/build_arm0_sft_dataset.py``
(JSONL rows ``{"messages": [...], "tools": [...]}``), renders each row through
the official Qwen3 chat template (native ``role="tool"`` observations and
assistant structured tool_calls), trains an All-Linear LoRA (r=32, alpha=32),
and merges the adapter into the base model on export with explicit metadata
recording ``lora_alpha == 32``.

This script is CPU-importable and performs no work until ``main()`` is called.
GPU execution is not performed on import; real training must not be represented
as passed without GPU evidence.

Assistant-only fail-closed contract (``assistant_only_loss=True``):
- Global tokenizer/offset contract failures raise ``Arm0SftError`` for the
  whole batch and never fall back to full-sequence labels. Fixed global reason
  tag: ``offset_contract`` (tokenizer exception on return_offsets_mapping,
  missing/empty/mismatched offset_mapping, all-(0,0) placeholder offsets, or
  truncation_side != "right"). ``offset_contract`` never appears in
  ``skipped_samples``.
- Sample-level skip reasons are deterministic and ordered by priority:
  ``assistant_span_missing`` > ``assistant_span_truncated`` >
  ``no_assistant_labels``. A sample truncated before or inside any assistant
  span is always ``assistant_span_truncated`` (never ``no_assistant_labels``),
  even if no assistant token remains.
- Labels are assigned only to tokens overlapping assistant span text; tokens
  outside spans must remain -100. A post-label invariant failure is a
  whole-batch ``Arm0SftError`` (not a sample skip), because it indicates a
  labeling/tokenizer contract bug.
Explicit ``assistant_only_loss=False`` retains the full-sequence behavior.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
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

GLOBAL_OFFSET_CONTRACT_REASON = "offset_contract"
SAMPLE_SKIP_REASONS: tuple[str, ...] = (
    "assistant_span_missing",
    "assistant_span_truncated",
    "no_assistant_labels",
)


class _RowSkipped(Exception):
    """Deterministic sample-level encode skip (never a full-sequence fallback)."""

    def __init__(self, reason: str) -> None:
        if reason not in SAMPLE_SKIP_REASONS:
            raise ValueError(f"unknown sample skip reason: {reason!r}")
        super().__init__(reason)
        self.reason = reason


def _tokenizer_truncation_side(tokenizer: Any) -> str:
    raw = getattr(tokenizer, "truncation_side", "right")
    if raw is None:
        return "right"
    return str(raw)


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

    if not assistant_only_loss:
        try:
            enc = tokenizer(
                rendered,
                add_special_tokens=False,
                truncation=True,
                max_length=max_seq_len,
                return_offsets_mapping=True,
            )
        except Exception:  # noqa: BLE001 - explicit full-sequence opt-in only
            enc = tokenizer(
                rendered,
                add_special_tokens=False,
                truncation=True,
                max_length=max_seq_len,
            )
        input_ids = list(enc["input_ids"])
        attention_mask = list(enc.get("attention_mask") or [1] * len(input_ids))
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": list(input_ids),
        }

    truncation_side = _tokenizer_truncation_side(tokenizer)
    if truncation_side.strip().lower() != "right":
        raise Arm0SftError(
            f"{GLOBAL_OFFSET_CONTRACT_REASON}: assistant_only_loss requires right-side "
            f"truncation, got truncation_side={truncation_side!r}"
        )
    try:
        enc = tokenizer(
            rendered,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_len,
            return_offsets_mapping=True,
        )
    except Exception as exc:  # noqa: BLE001 - fail closed for assistant-only loss
        raise Arm0SftError(
            f"{GLOBAL_OFFSET_CONTRACT_REASON}: assistant_only_loss requires tokenizer "
            "return_offsets_mapping; refusing full-sequence fallback "
            f"({type(exc).__name__}: {exc})"
        ) from exc

    input_ids = list(enc["input_ids"])
    attention_mask = list(enc.get("attention_mask") or [1] * len(input_ids))
    raw_offsets = enc.get("offset_mapping", None)
    if raw_offsets is None:
        raise Arm0SftError(
            f"{GLOBAL_OFFSET_CONTRACT_REASON}: tokenizer returned no offset_mapping "
            "for assistant_only_loss"
        )
    try:
        offsets = [(int(pair[0]), int(pair[1])) for pair in raw_offsets]
    except Exception as exc:  # noqa: BLE001
        raise Arm0SftError(
            f"{GLOBAL_OFFSET_CONTRACT_REASON}: malformed offset_mapping "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if len(offsets) != len(input_ids):
        raise Arm0SftError(
            f"{GLOBAL_OFFSET_CONTRACT_REASON}: offset_mapping length {len(offsets)} "
            f"!= input_ids length {len(input_ids)}"
        )
    if not offsets:
        raise Arm0SftError(
            f"{GLOBAL_OFFSET_CONTRACT_REASON}: empty input_ids/offset_mapping for assistant_only_loss"
        )
    if all(tok_start == 0 and tok_end == 0 for tok_start, tok_end in offsets):
        raise Arm0SftError(
            f"{GLOBAL_OFFSET_CONTRACT_REASON}: tokenizer returned only (0,0) placeholder offsets"
        )
    if len(input_ids) > max_seq_len:
        raise Arm0SftError(
            f"{GLOBAL_OFFSET_CONTRACT_REASON}: tokenizer returned {len(input_ids)} tokens "
            f"> max_seq_len={max_seq_len} despite truncation=True"
        )

    labels = [-100] * len(input_ids)
    spans = _assistant_char_spans(rendered)
    if not spans:
        raise _RowSkipped("assistant_span_missing")

    nonempty_offsets = [(tok_start, tok_end) for tok_start, tok_end in offsets if tok_end > tok_start]
    if not nonempty_offsets:
        raise Arm0SftError(
            f"{GLOBAL_OFFSET_CONTRACT_REASON}: tokenizer returned no non-empty character offsets"
        )
    max_retained_end = max(tok_end for _, tok_end in nonempty_offsets)

    # Truncation has priority over missing labels: any assistant span not fully
    # covered by the retained token prefix is assistant_span_truncated.
    for span_start, span_end in spans:
        if span_end > max_retained_end:
            residual = rendered[max_retained_end:span_end]
            if residual.strip():
                raise _RowSkipped("assistant_span_truncated")

    token_in_span = [False] * len(input_ids)
    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_end <= tok_start:
            continue
        if any(tok_end > span_start and tok_start < span_end for span_start, span_end in spans):
            token_in_span[i] = True
            labels[i] = input_ids[i]

    for span_start, span_end in spans:
        span_has_label = any(
            token_in_span[i]
            and tok_end > span_start
            and tok_start < span_end
            for i, (tok_start, tok_end) in enumerate(offsets)
        )
        if not span_has_label:
            raise _RowSkipped("no_assistant_labels")
    if not any(token_in_span):
        raise _RowSkipped("no_assistant_labels")

    # Whole-batch invariant: tokens outside assistant spans must stay masked.
    for i, label in enumerate(labels):
        if label != -100 and not token_in_span[i]:
            raise Arm0SftError(
                "assistant_only label invariant violated: non-assistant token "
                f"received label (row prompt_id={row.get('prompt_id')!r})"
            )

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
    truncation_side = _tokenizer_truncation_side(tokenizer)
    encoded: list[dict[str, list[int]]] = []
    skipped_samples: list[dict[str, Any]] = []
    skipped_by_reason: dict[str, int] = {reason: 0 for reason in SAMPLE_SKIP_REASONS}

    for idx, row in enumerate(rows):
        try:
            encoded.append(
                _encode_row(
                    tokenizer,
                    row,
                    max_seq_len=max_seq_len,
                    assistant_only_loss=assistant_only,
                )
            )
        except _RowSkipped as exc:
            skipped_samples.append({"row_index": idx, "reason": exc.reason})
            skipped_by_reason[exc.reason] += 1

    encoding_stats: dict[str, Any] = {
        "input_rows": len(rows),
        "encoded_rows": len(encoded),
        "skipped_rows": len(skipped_samples),
        "skipped_by_reason": skipped_by_reason,
        "skipped_samples": skipped_samples,
        "max_seq_len": max_seq_len,
        "assistant_only_loss": assistant_only,
        "truncation_side": truncation_side,
    }
    if not encoded:
        raise Arm0SftError(
            "Arm 0 SFT assistant-only encoding produced no trainable samples: "
            f"input_rows={encoding_stats['input_rows']}, "
            f"skipped_rows={encoding_stats['skipped_rows']}, "
            f"skipped_by_reason={skipped_by_reason}, "
            f"skipped_samples={skipped_samples}"
        )

    class _ListDataset(Dataset):
        def __init__(self, items: list[dict[str, list[int]]], stats: dict[str, Any]) -> None:
            self._items = items
            self.encoding_stats = stats

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = self._items[idx]
            return {
                "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
                "labels": torch.tensor(item["labels"], dtype=torch.long),
            }

    return _ListDataset(encoded, encoding_stats)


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

    # Encode data before model/LoRA loading so encoding failures surface before
    # any GPU memory allocation.
    dataset = build_dataset(rows, tokenizer, cfg)
    encoding_stats = dict(getattr(dataset, "encoding_stats", {}))
    print(
        json.dumps(
            {
                "event": "arm0_sft_encoding_summary",
                "input_rows": encoding_stats.get("input_rows"),
                "encoded_rows": encoding_stats.get("encoded_rows"),
                "skipped_rows": encoding_stats.get("skipped_rows"),
                "skipped_by_reason": encoding_stats.get("skipped_by_reason", {}),
                "max_seq_len": encoding_stats.get("max_seq_len"),
                "assistant_only_loss": encoding_stats.get("assistant_only_loss"),
                "truncation_side": encoding_stats.get("truncation_side"),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        file=sys.stderr,
    )

    model_kwargs: dict[str, Any] = {
        "local_files_only": bool(args.local_files_only),
        "trust_remote_code": True,
    }
    if args.bf16:
        from_pretrained_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
        if "dtype" in from_pretrained_params:
            model_kwargs["dtype"] = torch.bfloat16
        else:
            model_kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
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

    out_dir = Path(args.output_dir or (cfg.get("trainer") or {}).get("output_dir") or "runs/arm0_sft/model")
    out_dir.mkdir(parents=True, exist_ok=True)
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir / "checkpoints"),
        "num_train_epochs": float(cfg["num_train_epochs"]),
        "max_seq_len": int(cfg["max_seq_len"]),
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "effective_batch_size": int(args.per_device_train_batch_size) * int(args.gradient_accumulation_steps),
        "learning_rate": float(args.learning_rate),
        "bf16": bool(args.bf16),
        "warmup": warmup_param_used,
        "seed": int(cfg["seed"]),
        "data_seed": int(cfg["seed"]),
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "learning_rate": float(args.learning_rate),
        "lr_scheduler_type": "cosine",
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": [],
        "bf16": bool(args.bf16),
        "remove_unused_columns": False,
    }
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = 0.03
        warmup_param_used = {"param": "warmup_ratio", "value": 0.03}
    else:
        # transformers >=5.x accepts float < 1.0 in warmup_steps as exact warmup ratio.
        ta_kwargs["warmup_steps"] = 0.03
        warmup_param_used = {"param": "warmup_steps", "value": 0.03}
    training_args = TrainingArguments(**ta_kwargs)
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
        "max_seq_len": int(cfg["max_seq_len"]),
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "effective_batch_size": int(args.per_device_train_batch_size) * int(args.gradient_accumulation_steps),
        "learning_rate": float(args.learning_rate),
        "bf16": bool(args.bf16),
        "warmup": warmup_param_used,
        "seed": int(cfg["seed"]),
        "dataset_path": str(dataset_path),
        "dataset_rows": len(rows),
        "encoding_stats": encoding_stats,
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
        "encoding_stats": encoding_stats,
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
