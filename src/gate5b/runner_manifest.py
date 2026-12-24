"""Unified run manifest writing for gate5b runner."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from .runner_config import (
    _RC_ALL_TYPED_FIELDS,
    _RC_COMMON_MANIFEST_FIELDS,
    _RC_TYPED_FIELDS_BY_LOSS_MODE,
)
from .runner_runtime import REPO_ROOT, load_yaml

logger = logging.getLogger(__name__)


def _zero_var_groups_filtered_by_r_task(cfg: dict[str, Any]) -> bool:
    algorithm_cfg = cfg.get("algorithm") if isinstance(cfg.get("algorithm"), dict) else {}
    filter_groups_cfg = (
        algorithm_cfg.get("filter_groups")
        if isinstance(algorithm_cfg.get("filter_groups"), dict)
        else {}
    )
    return bool(
        filter_groups_cfg.get("enable") is True
        and filter_groups_cfg.get("metric") == "r_task"
    )


def _warn_if_zero_var_groups_filtered_by_r_task(conflict: bool) -> None:
    if not conflict:
        return
    logger.warning(
        "gate5b filter_groups guard: algorithm.filter_groups.enable=true with "
        "metric='r_task' will filter zero-variance (0/8 all-fail and 8/8 all-pass) "
        "groups before advantage computation (affects both gvpo_taca and group_centered). "
        "Proceeding (Scheme B r_task ablation); manifest records "
        "zero_var_groups_filtered_by_r_task=true."
    )


def _manifest_rollout_correction(cfg: dict[str, Any]) -> dict[str, Any]:
    arr = cfg.get("actor_rollout_ref") or {}
    actor = arr.get("actor") or {}
    rc = (actor.get("policy_loss") or {}).get("rollout_correction") or {}
    gate5b_cfg = cfg.get("gate5b") or {}
    raw_mode = gate5b_cfg.get("loss_mode")
    if raw_mode is None:
        raw_mode = rc.get("gate5b_loss_mode")
    mode = str(raw_mode).strip().lower() if raw_mode is not None else None
    active_names = _RC_TYPED_FIELDS_BY_LOSS_MODE.get(mode, ()) if mode else ()
    active_fields = {name: rc.get(name) for name in active_names}
    inactive_fields = [name for name in _RC_ALL_TYPED_FIELDS if name not in active_names]
    out: dict[str, Any] = {
        "loss_mode": mode if mode is not None else raw_mode,
        "active_fields": active_fields,
        "inactive_fields": inactive_fields,
    }
    for name in _RC_COMMON_MANIFEST_FIELDS:
        out[name] = rc.get(name)
    return out


def write_run_manifest(
    run_dir: str | os.PathLike[str],
    *,
    config_path: str | os.PathLike[str] | None = None,
    config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the single unified run manifest (config + SHAs + key params + logs)."""
    import json

    from .telemetry import collect_git_provenance, sha256_file

    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    resolved_cfg: dict[str, Any] = {}
    cfg_sha = None
    if config_path is not None:
        p = Path(config_path)
        if p.is_file():
            cfg_sha = sha256_file(p)
            try:
                resolved_cfg = load_yaml(p)
            except Exception:  # noqa: BLE001
                resolved_cfg = {}
    elif isinstance(config, dict):
        resolved_cfg = dict(config)
    data_sha: dict[str, Any] = {}
    for key in ("train_files", "val_files"):
        val = ((resolved_cfg.get("data") or {}).get(key)) if isinstance(resolved_cfg, dict) else None
        values = val if isinstance(val, list) else [val]
        for raw in values:
            if not isinstance(raw, str) or not raw:
                continue
            p = Path(raw)
            data_sha[raw] = sha256_file(p) if p.is_file() else None
    prov = collect_git_provenance(REPO_ROOT)
    key_params: dict[str, Any] = {}
    zero_var_groups_filtered_by_r_task = False
    if isinstance(resolved_cfg, dict):
        arr = resolved_cfg.get("actor_rollout_ref") or {}
        actor = arr.get("actor") or {}
        model = arr.get("model") or {}
        rollout = arr.get("rollout") or {}
        trainer_cfg = resolved_cfg.get("trainer") or {}
        gate5b_cfg = resolved_cfg.get("gate5b") or {}
        algorithm_cfg = resolved_cfg.get("algorithm") or {}
        filter_groups_cfg = (
            algorithm_cfg.get("filter_groups")
            if isinstance(algorithm_cfg.get("filter_groups"), dict)
            else {}
        )
        data_cfg = resolved_cfg.get("data") or {}
        multi_turn_cfg = rollout.get("multi_turn") or {}
        reward_cfg = resolved_cfg.get("reward") or {}
        reward_fn_cfg = (
            reward_cfg.get("custom_reward_function")
            if isinstance(reward_cfg.get("custom_reward_function"), dict)
            else {}
        )
        seed_resolution = gate5b_cfg.get("seed_resolution")
        init_model_resolution = gate5b_cfg.get("init_model_resolution")
        zero_var_groups_filtered_by_r_task = _zero_var_groups_filtered_by_r_task(resolved_cfg)
        _warn_if_zero_var_groups_filtered_by_r_task(zero_var_groups_filtered_by_r_task)
        v1_cfg = trainer_cfg.get("v1") or {}
        t_mode = str(v1_cfg.get("trainer_mode") or "").strip().lower()
        mode_block = (
            (v1_cfg.get("separate_async") or {})
            if t_mode == "separate_async"
            else (v1_cfg.get("colocate_async") or {})
        )
        key_params = {
            "hardware": {
                "nnodes": trainer_cfg.get("nnodes"),
                "n_gpus_per_node": trainer_cfg.get("n_gpus_per_node"),
                "rollout_nnodes": rollout.get("nnodes"),
                "rollout_n_gpus_per_node": rollout.get("n_gpus_per_node"),
                "trainer_mode": v1_cfg.get("trainer_mode"),
                "total_training_steps": trainer_cfg.get("total_training_steps"),
                "watermark_batches": mode_block.get("watermark_batches"),
                "parameter_sync_step": (v1_cfg.get("separate_async") or {}).get("parameter_sync_step")
                if t_mode == "separate_async"
                else None,
                "checkpoint_backend": (rollout.get("checkpoint_engine") or {}).get("backend"),
                "gpu_memory_utilization": rollout.get("gpu_memory_utilization"),
                "standalone_gpu_memory_utilization": rollout.get("standalone_gpu_memory_utilization"),
                "offload_policy": (actor.get("fsdp_config") or {}).get("offload_policy"),
                "fsdp_size": (actor.get("fsdp_config") or {}).get("fsdp_size"),
            },
            "model": model.get("path"),
            "init_model": dict(init_model_resolution) if isinstance(init_model_resolution, dict) else {},
            "seeds": dict(seed_resolution) if isinstance(seed_resolution, dict) else {},
            "reward": {
                "path": reward_fn_cfg.get("path"),
                "name": reward_fn_cfg.get("name"),
            },
            "lora": {
                "rank": model.get("lora_rank"),
                "alpha": model.get("lora_alpha"),
                "merge": (model.get("lora") or {}).get("merge"),
            },
            "loss_scale_factor": actor.get("loss_scale_factor"),
            "loss_mode": gate5b_cfg.get("loss_mode"),
            "policy_loss_mode": (actor.get("policy_loss") or {}).get("loss_mode"),
            "advantage_mode": gate5b_cfg.get("advantage_mode"),
            "gate5b": {
                "init_model_path": gate5b_cfg.get("init_model_path"),
                "advantage_mode": gate5b_cfg.get("advantage_mode"),
                "b_max": gate5b_cfg.get("b_max"),
                "c_hard": gate5b_cfg.get("c_hard"),
                "b_exec_enabled": gate5b_cfg.get("b_exec_enabled"),
                "match_protect_alpha": gate5b_cfg.get("match_protect_alpha"),
                "match_protect_min_k": gate5b_cfg.get("match_protect_min_k"),
                "match_protect_redistrib_cap": gate5b_cfg.get("match_protect_redistrib_cap"),
                "boundary_adv_weight": gate5b_cfg.get("boundary_adv_weight"),
                "skip_strict_zero_actor_update": gate5b_cfg.get("skip_strict_zero_actor_update"),
                "taca_v3_strength": gate5b_cfg.get("taca_v3_strength"),
                "taca_v3_text_weight": gate5b_cfg.get("taca_v3_text_weight"),
                "zv_fault_budget_ratio": gate5b_cfg.get("zv_fault_budget_ratio"),
                "zv_fault_c_zv": gate5b_cfg.get("zv_fault_c_zv"),
            },
            "algorithm": {
                "filter_groups": {
                    "enable": filter_groups_cfg.get("enable"),
                    "metric": filter_groups_cfg.get("metric"),
                },
            },
            "zero_var_groups_filtered_by_r_task": zero_var_groups_filtered_by_r_task,
            "advantage": {
                "mode": gate5b_cfg.get("advantage_mode"),
                "b_exec_enabled": gate5b_cfg.get("b_exec_enabled"),
                "b_exec": gate5b_cfg.get("b_exec"),
                "c_hard": gate5b_cfg.get("c_hard"),
                "b_max": gate5b_cfg.get("b_max"),
                "a_clip": gate5b_cfg.get("a_clip"),
                "include_first_404": gate5b_cfg.get("include_first_404"),
                "match_protect_alpha": gate5b_cfg.get("match_protect_alpha"),
                "match_protect_min_k": gate5b_cfg.get("match_protect_min_k"),
                "match_protect_redistrib_cap": gate5b_cfg.get("match_protect_redistrib_cap"),
                "boundary_adv_weight": gate5b_cfg.get("boundary_adv_weight"),
                "taca_v3_strength": gate5b_cfg.get("taca_v3_strength"),
                "taca_v3_text_weight": gate5b_cfg.get("taca_v3_text_weight"),
                "zv_fault_budget_ratio": gate5b_cfg.get("zv_fault_budget_ratio"),
                "zv_fault_c_zv": gate5b_cfg.get("zv_fault_c_zv"),
                "gamma": algorithm_cfg.get("gamma"),
                "lam": algorithm_cfg.get("lam"),
                "norm_adv_by_std_in_grpo": algorithm_cfg.get("norm_adv_by_std_in_grpo"),
                "zero_var_groups_filtered_by_r_task": zero_var_groups_filtered_by_r_task,
                "filter_groups": {
                    "enable": filter_groups_cfg.get("enable"),
                    "metric": filter_groups_cfg.get("metric"),
                    "max_num_gen_batches": filter_groups_cfg.get("max_num_gen_batches"),
                    "max_inflight_gen_batches": filter_groups_cfg.get("max_inflight_gen_batches"),
                },
            },
            "budget_policy": {
                "max_tokens_per_turn": gate5b_cfg.get("max_tokens_per_turn"),
                "max_prompt_length": data_cfg.get("max_prompt_length"),
                "max_response_length": data_cfg.get("max_response_length"),
                "max_assistant_turns": multi_turn_cfg.get("max_assistant_turns"),
                "max_tool_response_length": multi_turn_cfg.get("max_tool_response_length"),
                "response_budget_includes_obs": True,
                "response_budget_scope": "shared_assistant_plus_observation",
            },
            "rollout_correction": _manifest_rollout_correction(resolved_cfg),
            "rollout_n": rollout.get("n"),
            "batch": {
                "train_batch_size": (resolved_cfg.get("data") or {}).get("train_batch_size"),
                "ppo_mini_batch_size": actor.get("ppo_mini_batch_size"),
            },
        }
    manifest = {
        "schema_version": "run_manifest_v1",
        "git_head": prov.get("git_head"),
        "git_head_short": prov.get("git_head_short"),
        "git_dirty": prov.get("git_dirty"),
        "config_path": str(config_path) if config_path is not None else None,
        "config_sha256": cfg_sha,
        "config": resolved_cfg,
        "data_sha256": data_sha,
        "zero_var_groups_filtered_by_r_task": zero_var_groups_filtered_by_r_task,
        "key_params": key_params,
        "logs": {},
    }
    if extra:
        manifest.update(extra)
    manifest_path = out / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest_path
