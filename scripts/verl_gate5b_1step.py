#!/usr/bin/env python3
"""Stage A Gate 5b true verl@9cd40aa v1 1-step integration runner (1xGPU).

Launches ``python -m verl.trainer.main_ppo`` with composed config:
2 prompts x 2 rollouts, 1 step, vllm==0.35.0 (external lock), Ray + TQ,
env-guarded gate5b plugin, controlled 5xx fault injection, then verifies:
- locked rollout sampling params (top_k=63, top_p=1, topk_log_probs=64,
  max_logprobs=64, logprobs_mode=processed_logprobs);
- 64-slot uniqueness / rank-64 -inf / sc_support_aligned==1.0 /
  sc_support_unknown==0.0;
- merged HF export lora_alpha==32 (verl#6380);
- controlled 5xx routed to failure_keys, absent from finished partition;
- /dev/shm zero leak.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.p0_contracts import (  # noqa: E402
    Gate5bContractError,
    assert_finished_partition_clean,
    assert_rollout_sampling_contract,
    assert_shm_clean,
    get_shm_root,
    list_shm_entries,
    route_trajectory_partitions,
    validate_adapter_weight_files,
    validate_lora_alpha_metadata,
    validate_topk_rows,
)
from gate5b.runner import (  # noqa: E402
    RunnerError,
    build_main_ppo_cmd,
    compose_verl_config,
    extract_filter_group_metrics_from_log,
    find_verl_dir,
    prepare_gate5b_prompt_jsonl,
    resolve_model_path_info,
    run_logged_command,
    run_patch_validation,
    subprocess_env,
    write_meta_and_manifest,
)

DEFAULT_TIMEOUT_SECONDS = 1800.0
from gate5b.telemetry import (  # noqa: E402
    collect_git_provenance,
    write_sha256_manifest,
)


def build_1step_overrides(out_dir: Path, *, inject_5xx: bool = True) -> dict[str, Any]:
    return {
        "trainer.total_training_steps": 1,
        "actor_rollout_ref.actor.optim.total_training_steps": 1,
        "actor_rollout_ref.actor.optim.lr": 1.0e-5,
        # Short 1-step smoke: cosine warmup=5 would make the only optimizer
        # update run at LR=0.0.  Use constant LR with zero warmup.
        "actor_rollout_ref.actor.optim.lr_warmup_steps": 0,
        "actor_rollout_ref.actor.optim.lr_scheduler_type": "constant",
        "data.train_batch_size": 2,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 2,
        "actor_rollout_ref.rollout.n": 2,
        "trainer.save_freq": 1,
        "trainer.experiment_name": "gate5b_1step_colab",
        "trainer.default_local_dir": str(out_dir / "checkpoints"),
        "gate5b.inject_fault_5xx": bool(inject_5xx),
    }


def evaluate_1step_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Pure fail-closed evaluator for verl_gate5b_1step evidence."""
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks[name] = bool(cond)
        if not cond:
            failures.append(f"{name}: {detail}" if detail else name)

    cfg = evidence.get("config", {}) or {}
    try:
        assert_rollout_sampling_contract(
            {
                "top_k": cfg.get("top_k"),
                "top_p": cfg.get("top_p"),
                "topk_log_probs": cfg.get("topk_log_probs"),
                "max_logprobs": cfg.get("max_logprobs"),
                "logprobs_mode": cfg.get("logprobs_mode"),
            },
            context="rollout",
        )
        check("sampling_contract", True)
    except Gate5bContractError as exc:
        check("sampling_contract", False, str(exc))
    seed_val = cfg.get("seed", None)
    check(
        "config_seed_2026",
        seed_val is not None and not isinstance(seed_val, bool) and int(seed_val) == 2026,
        f"config.seed={seed_val!r}",
    )
    warmup_val = cfg.get("lr_warmup_steps", None)
    check(
        "lr_warmup_steps_zero",
        warmup_val is not None and not isinstance(warmup_val, bool) and int(warmup_val) == 0,
        f"config.lr_warmup_steps={warmup_val!r}",
    )
    check(
        "short_lr_scheduler_constant",
        str(cfg.get("lr_scheduler_type", "")) == "constant",
        f"config.lr_scheduler_type={cfg.get('lr_scheduler_type')!r}",
    )
    try:
        lr_val = float(cfg.get("lr"))
        lr_ok = abs(lr_val - 1.0e-5) <= 1e-12
    except (TypeError, ValueError):
        lr_val = None
        lr_ok = False
    check("lr_locked_1e-5", lr_ok, f"config.lr={lr_val!r}")
    actual_lr_raw = evidence.get("actual_lr_values", evidence.get("lr_metrics"))
    if isinstance(actual_lr_raw, dict):
        actual_lr_raw = actual_lr_raw.get("values", actual_lr_raw.get("lr_values"))
    if actual_lr_raw is not None or evidence.get("require_actual_lr"):
        vals: list[float] = []
        try:
            for v in actual_lr_raw or []:
                fv = float(v)
                if math.isfinite(fv):
                    vals.append(fv)
        except (TypeError, ValueError):
            vals = []
        actual_ok = bool(vals) and all(abs(v - 1.0e-5) <= 1e-9 for v in vals)
        check("actual_lr_locked_1e-5", actual_ok, f"actual_lr_values={actual_lr_raw!r}")

    try:
        # Fail-closed: runtime LoRA metadata only; NEVER fall back to composed_cfg.lora_alpha.
        if evidence.get("lora_alpha_source") == "missing_runtime_lora_meta":
            raise Gate5bContractError(
                "runtime LoRA metadata missing (composed_cfg fallback is forbidden; verl#6380)"
            )
        if evidence.get("lora_alpha_runtime_verified") is False:
            raise Gate5bContractError(
                f"runtime LoRA metadata not verified (source={evidence.get('lora_alpha_source')!r}, "
                f"error={evidence.get('lora_alpha_validation_error')!r})"
            )
        lora_meta = evidence.get("lora_meta", {}) if isinstance(evidence.get("lora_meta"), dict) else {}
        meta = {
            "lora_alpha": evidence.get("lora_alpha", None),
            "r": lora_meta.get("r", lora_meta.get("rank", cfg.get("lora_rank", 32))),
        }
        validate_lora_alpha_metadata(meta)
        check("lora_alpha_32", True)
    except Exception as exc:  # noqa: BLE001
        check("lora_alpha_32", False, str(exc))

    topk = evidence.get("topk_check", {}) or {}
    check("dup_slot_rows_zero", int(topk.get("dup_slot_rows", 1)) == 0, f"dup={topk.get('dup_slot_rows')}")
    check(
        "rank64_neginf_all",
        abs(float(topk.get("rank64_neginf_frac", 0.0)) - 1.0) <= 1e-6,
        f"frac={topk.get('rank64_neginf_frac')}",
    )
    # float32 mean over thousands of tokens can be 0.99999994 (1 ULP); use 1e-6 tolerance.
    aligned_val = float(topk.get("sc_support_aligned", 0.0))
    unknown_val = float(topk.get("sc_support_unknown", 1.0))
    check(
        "sc_support_aligned_1",
        abs(aligned_val - 1.0) <= 1e-6,
        f"aligned={topk.get('sc_support_aligned')}",
    )
    check(
        "sc_support_unknown_0",
        abs(unknown_val) <= 1e-6,
        f"unknown={topk.get('sc_support_unknown')}",
    )
    if "unaligned_token_count" in topk and topk.get("unaligned_token_count") is not None:
        check(
            "unaligned_token_count_zero",
            int(topk.get("unaligned_token_count")) == 0,
            f"unaligned_token_count={topk.get('unaligned_token_count')}",
        )
    q_mass_raw = topk.get("q_mass_mean", None)
    q_mass_val = float(q_mass_raw) if q_mass_raw is not None else 0.0
    check(
        "q_mass_normalized",
        q_mass_raw is not None and abs(q_mass_val - 1.0) <= 1e-3,
        f"q_mass_mean={topk.get('q_mass_mean')}",
    )
    aliased = (
        q_mass_raw is not None
        and abs(q_mass_val - 1.0) > 1e-6
        and abs(aligned_val - q_mass_val) <= 1e-9
    )
    checks["support_aligned_not_q_mass"] = not aliased
    if aliased:
        failures.append("support_aligned_not_q_mass: sc_support_aligned appears aliased to q_mass_mean")

    partitions = evidence.get("partitions", {}) or {}
    failure_keys = set(partitions.get("failure_keys", []) or [])
    finished_raw = partitions.get("finished", {}) or {}
    finished_keys = set(partitions.get("finished_keys", []) or finished_raw.keys())
    injected = partitions.get("injected_5xx_key")
    check("controlled_5xx_in_failure_keys", bool(injected) and injected in failure_keys, f"injected={injected}")
    check("controlled_5xx_not_finished", bool(injected) and injected not in finished_keys, f"injected={injected}")
    try:
        if finished_raw:
            assert_finished_partition_clean(finished_raw)
        check("finished_partition_clean", True)
    except Exception as exc:  # noqa: BLE001
        check("finished_partition_clean", False, str(exc))

    shm = evidence.get("shm", {}) or {}
    check("shm_zero_leak", bool(shm.get("clean", False)) and not shm.get("residual"), f"shm={shm}")

    # P0 anti-false-green checks: real AWM tool calls, trajectory metadata,
    # GVPO-TACA hook invocation, real verifier execution, and non-unverified all -1.
    awm = evidence.get("awm", {}) or {}
    awm_tool_calls_total = int(awm.get("awm_tool_calls_total", 0) or 0)
    tool_records_total = int(awm.get("tool_records_total", 0) or 0)
    awm_verifier_invoked = bool(awm.get("verifier_invoked", False))
    tool_calls_positive = awm_tool_calls_total > 0
    check(
        "awm_tool_calls_positive",
        tool_calls_positive,
        f"awm_tool_calls_total={awm_tool_calls_total}",
    )
    check(
        "tool_records_positive",
        tool_records_total > 0,
        f"tool_records_total={tool_records_total}",
    )
    check(
        "tool_calls_match_records",
        tool_records_total > 0 and awm_tool_calls_total == tool_records_total,
        f"tool_records_total={tool_records_total} awm_tool_calls_total={awm_tool_calls_total}",
    )
    check(
        "trajectory_consistency",
        bool(awm.get("trajectory_consistency_ok", False)),
        f"trajectory_consistency_ok={awm.get('trajectory_consistency_ok')}",
    )
    check(
        "gate5b_traj_present_all",
        bool(awm.get("gate5b_traj_present_all", False)),
        f"gate5b_traj_present_all={awm.get('gate5b_traj_present_all')}",
    )
    check(
        "gvpo_taca_invoked",
        bool(awm.get("gvpo_taca_invoked", False)),
        f"gvpo_taca_invoked={awm.get('gvpo_taca_invoked')}",
    )
    adv_records_total = int(awm.get("adv_hook_num_records", 0) or 0)
    adv_kept_records = int(awm.get("adv_hook_kept_records", 0) or 0)
    adv_finite = bool(awm.get("adv_hook_finite", False))
    adv_degenerate = bool(awm.get("adv_hook_degenerate_all_equal", False))
    check(
        "gvpo_taca_records_positive",
        adv_records_total > 0 and int(awm.get("num_adv_hook_calls", 0) or 0) > 0,
        f"adv_hook_num_records={adv_records_total} num_adv_hook_calls={awm.get('num_adv_hook_calls')}",
    )
    check(
        "gvpo_taca_finite",
        adv_finite,
        f"adv_hook_finite={awm.get('adv_hook_finite')}",
    )
    check(
        "gvpo_taca_kept_or_degenerate",
        adv_kept_records > 0 or adv_degenerate,
        f"adv_hook_kept_records={adv_kept_records} degenerate_all_equal={adv_degenerate}",
    )
    check(
        "awm_verifier_invoked",
        awm_verifier_invoked,
        f"verifier_invoked={awm.get('verifier_invoked')}",
    )
    raw_r_tasks = awm.get("r_task_values", evidence.get("r_task_values", [])) or []
    try:
        r_task_values = [float(v) for v in raw_r_tasks]
    except (TypeError, ValueError):
        r_task_values = []
    any_above_minus_one = any(v > -1.0 for v in r_task_values)
    verified_all_minus_one = (
        bool(awm.get("all_minus_one_verified_by_real_tool_calls", False))
        and tool_calls_positive
        and awm_verifier_invoked
    )
    check(
        "r_task_not_unverified_all_minus_one",
        bool(r_task_values) and (any_above_minus_one or verified_all_minus_one),
        f"r_task_values={r_task_values} all_minus_one_verified={verified_all_minus_one}",
    )

    return {"passed": all(checks.values()), "checks": checks, "failures": failures}


def _as_mapping(composed_cfg: Any) -> dict[str, Any]:
    if composed_cfg is None:
        return {}
    if isinstance(composed_cfg, dict):
        return composed_cfg
    if isinstance(composed_cfg, (str, Path)):
        p = Path(composed_cfg)
        if not p.exists():
            return {}
        import yaml

        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    try:
        from omegaconf import OmegaConf

        plain = OmegaConf.to_container(composed_cfg, resolve=True)
        return plain if isinstance(plain, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _nested_get(mapping: dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = mapping
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


def _safe_float(value: Any, default: float) -> float:
    try:
        out = float(value)
        if out != out or out in (float("inf"), float("-inf")):
            return default
        return out
    except (TypeError, ValueError):
        return default


def _extract_lora_alpha_meta(lora_alpha_meta: Any, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fail-closed extraction of runtime-emitted LoRA metadata.

    Only runtime artifacts are accepted (``adapter_config.json`` /
    ``lora_train_meta.json`` / ``gate5b_merge_meta.json`` or an explicit
    runtime metadata dict). Composed config values are NEVER used as fallback.
    When runtime metadata is absent or lacks ``lora_alpha`` the result is
    ``lora_alpha=None``, ``lora_alpha_source="missing_runtime_lora_meta"`` and
    ``lora_alpha_runtime_verified=False``.
    """
    del cfg  # intentionally unused: composed_cfg fallback removed (fail-closed)
    raw: dict[str, Any] = {}
    err: str | None = None
    source = "missing_runtime_lora_meta"
    runtime_verified = False
    candidate = lora_alpha_meta
    if isinstance(candidate, (str, Path)):
        p = Path(candidate)
        if p.exists():
            try:
                if p.is_dir():
                    for name in ("adapter_config.json", "lora_train_meta.json", "gate5b_merge_meta.json"):
                        cp = p / name
                        if cp.exists():
                            p = cp
                            break
                    else:
                        err = f"no adapter_config.json/lora_train_meta.json in {p}"
                        raw = {}
                if not err:
                    loaded = json.loads(p.read_text(encoding="utf-8"))
                    raw = loaded if isinstance(loaded, dict) else {}
                    if p.name == "adapter_config.json":
                        source = "runtime_adapter_config"
                    elif p.name == "lora_train_meta.json":
                        source = "runtime_lora_train_meta"
                    elif p.name == "gate5b_merge_meta.json":
                        source = "runtime_gate5b_merge_meta"
                    else:
                        source = "runtime_metadata_file"
            except Exception as exc:  # noqa: BLE001
                err = f"invalid lora metadata {p}: {exc}"
                raw = {}
        else:
            err = f"LoRA metadata path does not exist: {p}"
    elif isinstance(candidate, dict):
        raw = dict(candidate)
        source = "runtime_metadata_dict"
    elif candidate is not None:
        err = f"unsupported lora metadata type: {type(candidate).__name__}"
    else:
        err = "runtime LoRA metadata missing (no adapter_config.json/lora_train_meta.json produced)"

    alpha = raw.get("lora_alpha", raw.get("alpha"))
    if alpha is None:
        if err is None:
            err = "runtime LoRA metadata lacks lora_alpha"
        return {
            "lora_alpha": None,
            "lora_meta": raw,
            "lora_alpha_validation_error": err,
            "lora_alpha_source": "missing_runtime_lora_meta",
            "lora_alpha_runtime_verified": False,
        }
    try:
        validated = validate_lora_alpha_metadata(raw)
        if source == "runtime_adapter_config":
            # adapter_config.json alone is not a completed PEFT export.
            weight_info = validate_adapter_weight_files(p.parent, require=True)
            validated = {**validated, "adapter_weight_files": weight_info["weight_files"]}
        raw = {**raw, **validated}
        runtime_verified = True
    except Exception as exc:  # noqa: BLE001
        err = err or str(exc)
        runtime_verified = False
    return {
        "lora_alpha": alpha,
        "lora_meta": raw,
        "lora_alpha_validation_error": err,
        "lora_alpha_source": source,
        "lora_alpha_runtime_verified": bool(runtime_verified),
    }


def discover_lora_alpha_meta(
    out_dir: str | Path,
    *,
    since: float | None = None,
    exclude: set[Path] | None = None,
) -> Path | None:
    """Locate runtime LoRA metadata produced by *this* run.

    ``since`` filters out pre-existing files from a reused out_dir and
    ``exclude`` removes candidates snapshotted before launch.  Metadata is
    accepted only when the runtime adapter config has real weight files.
    """
    root = Path(out_dir)
    candidates: list[Path] = []
    for pattern in ("**/adapter_config.json", "**/lora_train_meta.json", "**/gate5b_merge_meta.json"):
        candidates.extend(sorted(root.glob(pattern)))
    seen: set[Path] = set()
    unique = [p for p in candidates if not (p in seen or seen.add(p))]
    excluded = {p.resolve() for p in (exclude or set())}
    first_found: Path | None = None
    for path in unique:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in excluded:
            continue
        if since is not None:
            try:
                if resolved.stat().st_mtime < float(since):
                    continue
            except OSError:
                continue
        if first_found is None:
            first_found = path
        try:
            if _extract_lora_alpha_meta(path, None).get("lora_alpha_runtime_verified") is True:
                return path
        except Exception:  # noqa: BLE001
            continue
    return first_found


def assemble_1step_evidence(
    out_dir: str | Path,
    *,
    composed_cfg: Any,
    shm_check: Any,
    lora_alpha_meta: Any,
    log_text: str | None = None,
    runtime_log_path: str | Path | None = None,
) -> dict[str, Any]:
    """Assemble ``out_dir/evidence.json`` from runtime evidence streams + config.

    This is the missing producer for ``evaluate_1step_evidence()``: it reads
    ``_runtime_evidence/{trajectories,rewards,adv_hook,actor_metrics}.jsonl``
    written by the real worker processes, combines them with the composed
    config / /dev/shm check / LoRA metadata, writes ``evidence.json`` and
    returns the dict for immediate evaluation.
    """
    from gate5b.evidence_collector import collect_runtime_evidence

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = _as_mapping(composed_cfg)
    runtime = collect_runtime_evidence(out_path)
    trajectories = runtime["trajectories"]
    rewards = runtime["rewards"]
    adv_records = runtime["adv_hook"]
    if log_text is None:
        candidate_log = Path(runtime_log_path) if runtime_log_path else out_path / "verl_run.log"
        if candidate_log.is_file():
            log_text = candidate_log.read_text(encoding="utf-8", errors="replace")
            runtime_log_path = candidate_log

    rollout = _nested_get(cfg, "actor_rollout_ref.rollout", {}) or {}
    gate5b = _nested_get(cfg, "gate5b", {}) or {}
    model = _nested_get(cfg, "actor_rollout_ref.model", {}) or {}
    engine_vllm = _nested_get(cfg, "actor_rollout_ref.rollout.engine_kwargs.vllm", {}) or {}
    optim = _nested_get(cfg, "actor_rollout_ref.actor.optim", {}) or {}
    filter_groups = _nested_get(cfg, "algorithm.filter_groups", {}) or {}
    config_block = {
        "top_k": rollout.get("top_k", gate5b.get("top_k")),
        "top_p": rollout.get("top_p", gate5b.get("top_p")),
        "topk_log_probs": rollout.get("topk_log_probs", gate5b.get("topk_log_probs")),
        "max_logprobs": engine_vllm.get("max_logprobs", rollout.get("max_logprobs", gate5b.get("max_logprobs"))),
        "logprobs_mode": rollout.get("logprobs_mode", gate5b.get("logprobs_mode")),
        "lora_alpha": model.get("lora_alpha", gate5b.get("lora_alpha")),
        "lora_rank": model.get("lora_rank", gate5b.get("lora_rank")),
        "seed": _nested_get(cfg, "data.seed", rollout.get("seed", gate5b.get("seed"))),
        "rollout_seed": rollout.get("seed", gate5b.get("seed")),
        "actor_fsdp_seed": _nested_get(cfg, "actor_rollout_ref.actor.fsdp_config.seed"),
        "actor_data_loader_seed": _nested_get(cfg, "actor_rollout_ref.actor.data_loader_seed"),
        "ref_fsdp_seed": _nested_get(cfg, "actor_rollout_ref.ref.fsdp_config.seed"),
        "critic_fsdp_seed": _nested_get(cfg, "critic.fsdp.seed"),
        "critic_data_loader_seed": _nested_get(cfg, "critic.data_loader_seed"),
        "reward_model_rollout_seed": _nested_get(cfg, "reward.reward_model.rollout.seed"),
        "arm_preset": gate5b.get("arm_preset"),
        "loss_mode": gate5b.get("loss_mode"),
        "lr": optim.get("lr"),
        "lr_warmup_steps": optim.get("lr_warmup_steps"),
        "lr_scheduler_type": optim.get("lr_scheduler_type"),
        "min_lr_ratio": optim.get("min_lr_ratio"),
        "filter_groups_enable": filter_groups.get("enable"),
        "filter_groups_metric": filter_groups.get("metric"),
        "filter_groups_max_gen_batches": filter_groups.get("max_num_gen_batches"),
    }
    lora_info = _extract_lora_alpha_meta(lora_alpha_meta, cfg)
    lora_alpha = lora_info["lora_alpha"]
    lora_meta_raw = lora_info["lora_meta"]
    lora_err = lora_info["lora_alpha_validation_error"]
    lora_source = lora_info["lora_alpha_source"]
    lora_runtime_verified = lora_info["lora_alpha_runtime_verified"]

    # Aggregate assistant-token top-k stats weighted by num_rows.
    weighted_keys = (
        "dup_slot_rows",
        "rank64_neginf_frac",
        "sc_support_aligned",
        "sc_support_unknown",
        "q_mass_mean",
    )
    sums = {k: 0.0 for k in weighted_keys}
    total_rows = 0.0
    unaligned_total = 0.0
    any_nan_dup = False
    for traj in trajectories:
        tc = traj.get("topk_check", {}) if isinstance(traj, dict) else {}
        if not isinstance(tc, dict):
            continue
        # Producers include num_rows; hand-written summaries without it count once.
        n = _safe_float(tc.get("num_rows", 1.0), 1.0)
        if "error" in tc:
            any_nan_dup = True
        if not math.isfinite(_safe_float(tc.get("dup_slot_rows", 0.0), 0.0)):
            any_nan_dup = True
        if n <= 0:
            continue
        total_rows += n
        for k in weighted_keys:
            sums[k] += _safe_float(tc.get(k, 0.0), 0.0) * n
        unaligned_total += _safe_float(tc.get("unaligned_token_count", 0.0), 0.0)
    if total_rows > 0:
        topk_check = {k: sums[k] / total_rows for k in weighted_keys}
        topk_check["dup_slot_rows"] = 999999.0 if any_nan_dup else topk_check["dup_slot_rows"]
        topk_check["unaligned_token_count"] = int(round(unaligned_total))
    else:
        topk_check = {
            "dup_slot_rows": 0.0,
            "rank64_neginf_frac": 0.0,
            "sc_support_aligned": 0.0,
            "sc_support_unknown": 1.0,
            "q_mass_mean": 0.0,
            "unaligned_token_count": 0,
        }

    # Partition rewards via the single routing helper; controlled 5xx must be in failure_keys.
    # Evidence keys must be rollout-unique (never collapse prompt-level uid).
    partition_inputs = []
    reward_by_key: dict[str, dict[str, Any]] = {}
    used_reward_keys: set[str] = set()
    for idx, rec in enumerate(rewards):
        if not isinstance(rec, dict):
            continue
        key = rec.get("evidence_uid") or rec.get("trajectory_key") or rec.get("uid")
        if key in (None, ""):
            key = rec.get("prompt_id")
        if key in (None, ""):
            key = f"reward_{idx}"
        key = str(key)
        if key in used_reward_keys:
            alt = None
            if rec.get("prompt_id") not in (None, "") and rec.get("traj_id") not in (None, ""):
                alt = f"{rec['prompt_id']}::{rec['traj_id']}"
            if not alt or alt in used_reward_keys:
                suffix = 2
                base = key
                while f"{base}__{suffix}" in used_reward_keys:
                    suffix += 1
                alt = f"{base}__{suffix}"
            key = alt
        used_reward_keys.add(key)
        reward_by_key[key] = rec
        partition_inputs.append({"key": key, "reward_extra_info": rec})
    routed = route_trajectory_partitions(partition_inputs)
    finished = routed["finished"]
    failure_keys = sorted(routed["failure_keys"])
    injected_key = None
    for key, rec in reward_by_key.items():
        if rec.get("injected_5xx"):
            injected_key = key
            break
    if injected_key is None:
        for key in failure_keys:
            rec = reward_by_key.get(key, {})
            if rec.get("injected_5xx", True):
                injected_key = key
                break
    partitions = {
        "injected_5xx_key": injected_key,
        "failure_keys": failure_keys,
        "finished": finished,
        "finished_keys": sorted(finished.keys()),
    }

    if isinstance(shm_check, dict):
        shm_norm = {
            "clean": bool(shm_check.get("clean", False)),
            "residual": list(shm_check.get("residual", []) or []),
        }
    else:
        shm_norm = {"clean": False, "residual": []}

    non_infra_trajs = [t for t in trajectories if isinstance(t, dict) and not t.get("infra_5xx")]

    # Explicit tool_records list is authoritative.  Never fall back to reward
    # counters or tool_calls_count: an empty/missing record list is a producer
    # failure even if another stream claims calls happened.
    tool_records_total = int(
        sum(
            len(t.get("tool_records") or [])
            for t in trajectories
            if isinstance(t, dict) and isinstance(t.get("tool_records"), list)
        )
    )
    tool_calls_total = int(tool_records_total)
    traj_present_all = bool(trajectories) and all(
        bool(t.get("gate5b_traj_present", False)) for t in trajectories if isinstance(t, dict)
    )
    trajectory_consistency = bool(trajectories)
    if trajectory_consistency:
        for idx, t in enumerate(trajectories):
            if not isinstance(t, dict):
                trajectory_consistency = False
                break
            traj = t.get("gate5b_traj")
            if not (
                isinstance(traj, dict)
                and isinstance(traj.get("prompt_id"), str)
                and isinstance(traj.get("traj_id"), str)
                and "r_task" in traj
                and isinstance(traj.get("turns"), list)
                and isinstance(traj.get("response_mask"), list)
            ):
                trajectory_consistency = False
                break
            if not isinstance(t.get("tool_records"), list):
                trajectory_consistency = False
                break
            if not bool(t.get("gate5b_traj_present", False)):
                trajectory_consistency = False
                break
            traj_r = t.get("r_task")
            if traj_r is not None:
                try:
                    if not math.isfinite(float(traj_r)):
                        trajectory_consistency = False
                        break
                except (TypeError, ValueError):
                    trajectory_consistency = False
                    break
                try:
                    if not math.isfinite(float(traj["r_task"])) or abs(float(traj_r) - float(traj["r_task"])) > 1e-9:
                        trajectory_consistency = False
                        break
                except (TypeError, ValueError):
                    trajectory_consistency = False
                    break
            candidate_keys = []
            for k in ("evidence_uid", "trajectory_key", "uid"):
                val = t.get(k)
                if val not in (None, ""):
                    candidate_keys.append(str(val))
            if t.get("prompt_id") not in (None, "") and t.get("traj_id") not in (None, ""):
                candidate_keys.append(f"{t['prompt_id']}::{t['traj_id']}")
            matched_rec = None
            for ck in candidate_keys:
                if ck in reward_by_key:
                    matched_rec = reward_by_key[ck]
                    break
            if matched_rec is not None:
                rec_r = matched_rec.get("r_task")
                if rec_r is not None and traj_r is not None:
                    try:
                        if abs(float(rec_r) - float(traj_r)) > 1e-9:
                            trajectory_consistency = False
                            break
                    except (TypeError, ValueError):
                        trajectory_consistency = False
                        break
    gvpo_taca_invoked = bool(adv_records) and any(
        r.get("gvpo_taca_invoked") is True for r in adv_records if isinstance(r, dict)
    )
    adv_num_records = int(
        sum(int(_safe_float(r.get("num_records", 0), 0.0)) for r in adv_records if isinstance(r, dict))
    )
    adv_kept_records = int(
        sum(int(_safe_float(r.get("kept_records", 0), 0.0)) for r in adv_records if isinstance(r, dict))
    )
    adv_finite = bool(adv_records) and all(
        r.get("advantages_finite") is True for r in adv_records if isinstance(r, dict)
    )
    adv_degenerate = bool(adv_records) and all(
        r.get("degenerate_all_equal") is True
        for r in adv_records
        if isinstance(r, dict) and int(_safe_float(r.get("num_records", 0), 0.0)) > 0
    )
    verifier_invoked = bool(non_infra_trajs) and all(
        bool(t.get("verifier_invoked", False)) for t in non_infra_trajs
    )
    r_task_values: list[float] = []
    for key in sorted(finished.keys()):
        try:
            r_task_values.append(float(finished[key]["r_task"]))
        except (KeyError, TypeError, ValueError):
            continue
    all_minus_one_verified = (
        bool(r_task_values)
        and all(abs(v + 1.0) <= 1e-12 for v in r_task_values)
        and tool_calls_total > 0
        and verifier_invoked
    )
    awm_block = {
        "awm_tool_calls_total": tool_calls_total,
        "tool_records_total": tool_records_total,
        "gate5b_traj_present_all": traj_present_all,
        "trajectory_consistency_ok": bool(trajectory_consistency),
        "gvpo_taca_invoked": gvpo_taca_invoked,
        "adv_hook_num_records": adv_num_records,
        "adv_hook_kept_records": adv_kept_records,
        "adv_hook_finite": adv_finite,
        "adv_hook_degenerate_all_equal": adv_degenerate,
        "verifier_invoked": verifier_invoked,
        "r_task_values": r_task_values,
        "all_minus_one_verified_by_real_tool_calls": all_minus_one_verified,
        "num_trajectories": len(trajectories),
        "num_rewards": len(rewards),
        "num_adv_hook_calls": len(adv_records),
    }

    git_prov = collect_git_provenance()
    evidence: dict[str, Any] = {
        "schema": "gate5b_1step_evidence_v2",
        "git_head": git_prov["git_head"],
        "git_head_short": git_prov["git_head_short"],
        "git_dirty": git_prov["git_dirty"],
        "git_error": git_prov["git_error"],
        "config": config_block,
        "lora_alpha": lora_alpha,
        "lora_alpha_source": lora_source,
        "lora_alpha_runtime_verified": bool(lora_runtime_verified),
        "lora_meta": lora_meta_raw,
        "lora_alpha_validation_error": lora_err,
        "topk_check": topk_check,
        "partitions": partitions,
        "shm": shm_norm,
        "awm": awm_block,
        "runtime_evidence_dir": runtime["evidence_dir"],
        "counts": {
            "trajectories": len(trajectories),
            "rewards": len(rewards),
            "adv_hook": len(adv_records),
            "actor_metrics": len(runtime["actor_metrics"]),
        },
    }
    if log_text is not None:
        from gate5b.runner import extract_lr_values_from_log

        evidence["actual_lr_values"] = extract_lr_values_from_log(log_text)
        evidence["filter_groups"] = extract_filter_group_metrics_from_log(log_text)
        evidence["require_actual_lr"] = True
        evidence["runtime_log_path"] = str(runtime_log_path) if runtime_log_path else None
    evidence_path = out_path / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_sha256_manifest(out_path)
    return evidence


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "gate5b_colab.yaml"))
    ap.add_argument("--verl-dir", default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "gate5b_colab" / "1step"))
    ap.add_argument("--no-inject-5xx", action="store_true")
    ap.add_argument(
        "--pool-jsonl",
        default=None,
        help="Optional pool_prod_2000.jsonl / candidates.jsonl source (preserves boundary metadata + heavy bucket)",
    )
    ap.add_argument(
        "--max-num-tools",
        type=int,
        default=None,
        help="Optional num_tools cap (CSV smoke defaults to 42; pool JSONL defaults to no cap)",
    )
    ap.add_argument(
        "--no-boundary",
        action="store_true",
        help="Disable Track-B boundary smoke prompts (default includes 3 subclass prompts when available)",
    )
    ap.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Hard wall-clock watchdog for the verl process (mitigates N5 unbounded filter_groups refill)",
    )
    ap.add_argument("--model-path", default=None, help="Override base model path (else GATE5B_MODEL_PATH/local/HF id)")
    ap.add_argument(
        "--arm-preset",
        default=None,
        help="Select gate5b.arm_presets entry (arm2b|arm1|arm2a); default uses overlay gate5b.loss_mode",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Read existing <out-dir>/evidence.json and evaluate fail-closed (nonzero on fail/missing)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.evaluate_only:
        evidence_path = out_dir / "evidence.json"
        if not evidence_path.exists():
            print(f"ERROR: missing evidence.json: {evidence_path}", file=sys.stderr)
            return 3
        try:
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: invalid evidence.json: {exc}", file=sys.stderr)
            return 3
        verdict = evaluate_1step_evidence(evidence if isinstance(evidence, dict) else {})
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return 0 if verdict["passed"] else 1
    verl_dir = find_verl_dir(args.verl_dir)
    try:
        patch_status = run_patch_validation(verl_dir)
    except RunnerError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if verl_dir is None:
        print("ERROR: --verl-dir (or GATE5B_VERL_DIR) is required to compose/launch verl", file=sys.stderr)
        return 2
    from gate5b.evidence_collector import reset_runtime_evidence

    if not args.dry_run:
        reset_runtime_evidence(out_dir)
    preexisting_adapters = {
        p.resolve()
        for pattern in ("**/adapter_config.json", "**/lora_train_meta.json", "**/gate5b_merge_meta.json")
        for p in out_dir.glob(pattern)
    }
    run_started_at = time.time()
    overrides = build_1step_overrides(out_dir, inject_5xx=not args.no_inject_5xx)
    csv_max_tools = args.max_num_tools if args.max_num_tools is not None else (None if args.pool_jsonl else 42)
    prompt_info = prepare_gate5b_prompt_jsonl(
        out_dir,
        limit=16,
        inject_5xx=not args.no_inject_5xx,
        source_jsonl=args.pool_jsonl,
        max_num_tools=csv_max_tools,
        include_boundary=not args.no_boundary,
    )
    overrides["data.train_files"] = prompt_info["path"]
    overrides["data.val_files"] = prompt_info["path"]
    model_info = resolve_model_path_info(args.model_path)
    model_path = model_info["model_path"]
    overrides["actor_rollout_ref.model.path"] = model_path
    config_path = compose_verl_config(
        verl_dir,
        args.config,
        out_dir,
        overrides,
        model_path=model_path,
        arm_preset=args.arm_preset,
    )
    cmd = build_main_ppo_cmd(config_path)
    meta: dict[str, Any] = {
        "script": "scripts/verl_gate5b_1step.py",
        "stage": "Gate 5b-Colab 1-step",
        "verl_commit": "9cd40aac10c2412ddb31fcc1728a14d0501e83a4",
        "config": str(config_path),
        "model_path_resolved": model_path,
        "model_path_source": model_info["model_path_source"],
        "model_path_is_local": bool(model_info["model_path_is_local"]),
        "data_train_files": prompt_info["path"],
        "data_val_files": prompt_info["path"],
        "data_files_prepared_jsonl": True,
        "data_source_kind": prompt_info.get("source_kind", "frozen_csv"),
        "data_source_path": prompt_info.get("source_jsonl") or prompt_info.get("source_csv"),
        "data_source_sha256": prompt_info.get("source_sha256"),
        "data_source_jsonl_sha256": prompt_info.get("source_jsonl_sha256"),
        "data_source_frozen_csv_sha256": prompt_info.get("source_csv_sha256"),
        "data_source_frozen_csv_expected_sha256": prompt_info.get("source_expected"),
        "data_boundary_subclass_counts": prompt_info.get("boundary_subclass_counts"),
        "prompts_source": prompt_info,
        "overrides": overrides,
        "command": cmd,
        "timeout_seconds": float(args.timeout_seconds),
        "patch_validation": patch_status,
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        meta["status"] = "dry_run"
        paths = write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_1step"})
        meta.update(paths)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    shm_root = get_shm_root()
    shm_before = list_shm_entries(shm_root)
    log_path = out_dir / "verl_run.log"
    run = run_logged_command(
        cmd,
        cwd=REPO_ROOT,
        env=subprocess_env(verl_dir, composed_config=config_path),
        log_path=log_path,
        timeout_seconds=args.timeout_seconds,
    )
    meta["returncode"] = run["returncode"]
    meta["runtime_log_path"] = run["log_path"]
    meta["elapsed_seconds"] = run["elapsed_seconds"]
    meta["timed_out"] = bool(run["timed_out"])
    meta["filter_groups"] = extract_filter_group_metrics_from_log(run["log_text"])
    evidence_path = out_dir / "evidence.json"
    if run["returncode"] != 0:
        meta["status"] = "watchdog_timeout" if run["timed_out"] else "verl_failed"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_1step"})
        return 124 if run["timed_out"] else run["returncode"]
    try:
        shm_result = assert_shm_clean(shm_before, list_shm_entries(shm_root), shm_root)
    except Exception as exc:  # noqa: BLE001
        after = sorted(list_shm_entries(shm_root) - set(shm_before))
        shm_result = {"clean": False, "residual": after, "error": str(exc)}
    meta["shm_check"] = shm_result
    lora_meta_path = discover_lora_alpha_meta(
        out_dir,
        since=run_started_at,
        exclude=preexisting_adapters,
    )
    meta["lora_alpha_meta_path"] = str(lora_meta_path) if lora_meta_path else None
    # P0-1 producer: always assemble evidence.json from runtime streams right after main_ppo exits 0.
    evidence = assemble_1step_evidence(
        out_dir,
        composed_cfg=config_path,
        shm_check=shm_result,
        lora_alpha_meta=lora_meta_path,
        log_text=run["log_text"],
        runtime_log_path=run["log_path"],
    )
    meta["actual_lr_values"] = evidence.get("actual_lr_values")
    meta["filter_groups"] = evidence.get("filter_groups", meta.get("filter_groups"))
    evidence_path = out_dir / "evidence.json"
    meta["evidence_path"] = str(evidence_path)
    if not evidence_path.exists():
        meta["status"] = "missing_evidence"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_1step"})
        print(f"ERROR: evidence assembly failed to write: {evidence_path}", file=sys.stderr)
        return 3
    verdict = evaluate_1step_evidence(evidence)
    meta["verdict"] = verdict
    meta["status"] = "pass" if verdict["passed"] else "fail"
    write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_1step", "passed": verdict["passed"]})
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
