"""Shared runner utilities for Gate 5b scripts (CPU-only; no GPU calls)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATCH = REPO_ROOT / "patches" / "verl_9cd40aa_gate5b.patch"
VALIDATOR = REPO_ROOT / "scripts" / "validate_verl_patch.py"
MODEL_HF_ID = "Qwen/Qwen3-4B-Instruct-2507"
ALLOWED_DATA_FILE_SUFFIXES = (".jsonl", ".parquet")


class RunnerError(RuntimeError):
    pass


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (overlay or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise RunnerError(f"YAML root must be a mapping: {path}")
    return data


def local_model_candidates() -> list[Path]:
    """Known local/Drive cache model directories, in priority order."""
    candidates = [
        REPO_ROOT / "hf_cache" / "Qwen3-4B-Instruct-2507",
        Path.cwd() / "hf_cache" / "Qwen3-4B-Instruct-2507",
        Path("/content/drive/MyDrive/AsyncMCP-RL/hf_cache/Qwen3-4B-Instruct-2507"),
        Path("/content/hf_models/Qwen3-4B-Instruct-2507"),
    ]
    seen: set[str] = set()
    unique: list[Path] = []
    for cand in candidates:
        key = str(cand)
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


def _is_local_model_dir(value: str | os.PathLike[str]) -> bool:
    try:
        return Path(value).expanduser().is_dir()
    except OSError:
        return False


def resolve_model_path_info(explicit: str | None = None) -> dict[str, Any]:
    """Resolve base model path with provenance.

    Priority: explicit ``--model-path`` -> ``GATE5B_MODEL_PATH`` env ->
    known local/Drive cache dirs (``hf_cache/Qwen3-4B-Instruct-2507``,
    ``/content/drive/MyDrive/AsyncMCP-RL/hf_cache/Qwen3-4B-Instruct-2507``)
    -> HF id ``Qwen/Qwen3-4B-Instruct-2507``.
    """
    if explicit:
        path = str(explicit)
        return {
            "model_path": path,
            "model_path_source": "explicit",
            "model_path_is_local": _is_local_model_dir(path),
        }
    env_path = os.environ.get("GATE5B_MODEL_PATH")
    if env_path:
        path = str(env_path)
        return {
            "model_path": path,
            "model_path_source": "env:GATE5B_MODEL_PATH",
            "model_path_is_local": _is_local_model_dir(path),
        }
    for cand in local_model_candidates():
        if _is_local_model_dir(str(cand)):
            path = str(cand)
            return {
                "model_path": path,
                "model_path_source": "local_cache",
                "model_path_is_local": True,
            }
    return {
        "model_path": MODEL_HF_ID,
        "model_path_source": "hf_id",
        "model_path_is_local": False,
    }


def resolve_model_path(explicit: str | None = None) -> str:
    """Resolve base model path string (see ``resolve_model_path_info``)."""
    return str(resolve_model_path_info(explicit)["model_path"])


def find_verl_dir(cli_value: str | None = None) -> Path | None:
    candidate = cli_value or os.environ.get("GATE5B_VERL_DIR") or os.environ.get("VERL_DIR")
    if not candidate:
        return None
    p = Path(candidate)
    return p if p.exists() else None


def run_patch_validation(verl_dir: Path | None, patch_path: Path = DEFAULT_PATCH) -> dict[str, Any]:
    cmd = [sys.executable, str(VALIDATOR), "--patch", str(patch_path)]
    if verl_dir is not None:
        cmd += ["--verl-dir", str(verl_dir)]
    else:
        cmd += ["--check-structure"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise RunnerError(f"patch validation failed (rc={proc.returncode}):\n{out}")
    return {
        "ok": True,
        "mode": "apply_check" if verl_dir is not None else "structure_only",
        "status": (
            "PATCH_APPLY_CHECK: PASS_VERL_9CD40AA"
            if verl_dir is not None
            else "PATCH_APPLY_CHECK: PENDING_VERL_9CD40AA_TARGET_ENV"
        ),
        "output": out.strip(),
    }


def apply_arm_preset(cfg: dict[str, Any], preset: str | None) -> dict[str, Any]:
    """Apply a declared ``gate5b.arm_presets`` entry to the composed config.

    This is the missing runtime consumer for the Arm 1 / Arm 2a / Arm 2b YAML
    presets.  It updates both root ``gate5b.*`` fields and the two
    ``rollout_correction`` scopes used by verl's actual loss path.
    """
    if preset in (None, "", "default"):
        return cfg
    gate5b = cfg.get("gate5b")
    presets = gate5b.get("arm_presets") if isinstance(gate5b, dict) else None
    if not isinstance(presets, dict) or preset not in presets:
        raise RunnerError(f"unknown gate5b arm preset: {preset!r}; available={sorted(presets or {})}")
    values = presets[preset]
    if not isinstance(values, dict):
        raise RunnerError(f"gate5b.arm_presets.{preset} must be a mapping")
    gate5b["arm_preset"] = preset
    gate5b_direct = {
        "loss_mode",
        "beta",
        "lambda_leak",
        "tis_cap",
        "l_norm",
        "sfc_beta_0",
        "effective_lag",
    }
    actor_direct = {"clip_ratio_low", "clip_ratio_high", "loss_mode"}
    rollout_fields = {"rollout_is", "rollout_is_threshold", "score_centering", "rollout_rs", "rollout_rs_threshold"}
    for key, value in values.items():
        if key in gate5b_direct:
            gate5b[key] = value
        elif key in actor_direct:
            actor = cfg.setdefault("actor_rollout_ref", {}).setdefault("actor", {})
            target = actor
            if key == "loss_mode":
                target = actor.setdefault("policy_loss", {})
            target[key] = value
        elif key in rollout_fields:
            for scope_path in (
                "actor_rollout_ref.actor.policy_loss.rollout_correction",
                "algorithm.rollout_correction",
            ):
                node: Any = cfg
                for part in scope_path.split("."):
                    node = node.setdefault(part, {})
                node[key] = value
        else:
            gate5b[key] = value
    # Keep gate5b.loss_mode as the effective runtime selector.
    if "loss_mode" in values:
        gate5b["loss_mode"] = values["loss_mode"]
    return cfg


def gate5b_runtime_env(cfg: dict[str, Any]) -> dict[str, str]:
    """Resolve root gate5b config -> env vars consumed by the patched actor loss."""
    gate5b = cfg.get("gate5b") if isinstance(cfg.get("gate5b"), dict) else {}
    env: dict[str, str] = {}
    direct = {
        "loss_mode": "GATE5B_LOSS_MODE",
        "beta": "GATE5B_BETA",
        "lambda_leak": "GATE5B_LAMBDA_LEAK",
        "tis_cap": "GATE5B_TIS_CAP",
        "l_norm": "GATE5B_L_NORM",
        "sfc_beta_0": "GATE5B_SFC_BETA_0",
        "effective_lag": "GATE5B_EFFECTIVE_LAG",
    }
    for key, env_name in direct.items():
        if key in gate5b and gate5b[key] is not None:
            env[env_name] = str(gate5b[key])
    return env


def _apply_overrides_plain(cfg: dict[str, Any], overrides: dict[str, Any]) -> None:
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        node = cfg
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value


def build_runtime_env(
    verl_dir: Path | None,
    *,
    evidence_dir: str | os.PathLike[str] | None = None,
    extra_env: dict[str, Any] | None = None,
) -> dict[str, str]:
    paths = [str(REPO_ROOT), str(REPO_ROOT / "src")]
    if verl_dir is not None:
        paths.append(str(verl_dir))
    existing = os.environ.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    env = {
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths)),
        "GATE5B_ENABLE_PLUGIN": "1",
        "GATE5B_PLUGIN_MODULE": "gate5b.register",
        "GATE5B_BETA": "0.01",
        "GATE5B_LAMBDA_LEAK": "0.5",
        "GATE5B_LOSS_MODE": "rsc_tis",
        "GATE5B_L_NORM": "512",
    }
    for key, value in (extra_env or {}).items():
        if value is not None:
            env[str(key)] = str(value)
    if evidence_dir is not None:
        env["GATE5B_EVIDENCE_DIR"] = str(Path(evidence_dir).resolve())
    return env


def _resolve_existing_repo_path(value: Any, key: str) -> str:
    raw = str(value)
    p = Path(raw)
    if not p.is_absolute():
        p = REPO_ROOT / p
    resolved = p.resolve()
    if not resolved.exists():
        raise RunnerError(f"{key} path does not exist: {raw} -> {resolved}")
    return str(resolved)


def validate_data_file_paths(
    config: dict[str, Any],
    *,
    require_exists: bool = True,
) -> dict[str, Any]:
    """Fail-closed check that ``data.{train_files,val_files}`` are real JSONL/parquet.

    Raw frozen ``.csv`` files must never be fed directly to verl; runners must
    convert them via ``prepare_gate5b_prompt_jsonl()`` (or a pre-built pool
    JSONL) and keep the source frozen CSV SHA256 in meta.  Missing local files
    are rejected at compose time instead of failing later inside Ray workers.
    """
    data = config.get("data")
    if not isinstance(data, dict):
        raise RunnerError("gate5b fail-closed: composed config missing data mapping")
    validated: dict[str, Any] = {}
    for key in ("train_files", "val_files"):
        if key not in data:
            raise RunnerError(f"gate5b fail-closed: data.{key} missing from composed config")
        raw = data[key]
        values = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        if not values:
            raise RunnerError(f"gate5b fail-closed: data.{key} is empty")
        resolved_values: list[str] = []
        for val in values:
            if not isinstance(val, (str, os.PathLike)):
                raise RunnerError(
                    f"gate5b fail-closed: data.{key} entries must be path strings, got {type(val).__name__}"
                )
            path_str = str(val).strip()
            if not path_str:
                raise RunnerError(f"gate5b fail-closed: data.{key} contains empty path")
            suffix = Path(path_str).suffix.lower()
            if suffix == ".csv":
                raise RunnerError(
                    f"gate5b fail-closed: raw .csv path forbidden in data.{key}: {path_str}; "
                    "convert via prepare_gate5b_prompt_jsonl() or a pre-built pool JSONL/parquet "
                    "(never feed raw CSV directly to verl)"
                )
            if suffix not in ALLOWED_DATA_FILE_SUFFIXES:
                raise RunnerError(
                    f"gate5b fail-closed: data.{key} path must end with one of "
                    f"{ALLOWED_DATA_FILE_SUFFIXES}, got {path_str}"
                )
            p = Path(path_str)
            if not p.is_absolute():
                p = REPO_ROOT / p
            resolved = p.resolve()
            if require_exists and not resolved.is_file():
                raise RunnerError(
                    f"gate5b fail-closed: data.{key} file does not exist: {path_str} -> {resolved}"
                )
            resolved_values.append(str(resolved))
        validated[key] = resolved_values[0] if not isinstance(raw, (list, tuple)) else resolved_values
    return validated


def compose_verl_config(
    verl_dir: Path,
    overlay_path: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    overrides: dict[str, Any] | None = None,
    *,
    config_name: str = "composed_config",
    model_path: str | None = None,
    arm_preset: str | None = None,
) -> Path:
    """Compose verl ppo_trainer.yaml + Gate5b overlay + runtime_env into a standalone YAML.

    ``model_path`` (if supplied) overrides ``actor_rollout_ref.model.path`` and
    is recorded in the composed config so local Colab weights are used.
    Fail-closed: raw ``.csv`` paths in ``data.train_files`` / ``data.val_files``
    are rejected; only converted ``.jsonl`` / ``.parquet`` files are allowed.
    """
    config_root = verl_dir / "verl" / "trainer" / "config"
    if not (config_root / "ppo_trainer.yaml").exists():
        raise RunnerError(f"verl config dir not found: {config_root}")
    overlay = load_yaml(overlay_path)
    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
    except Exception as exc:  # noqa: BLE001
        raise RunnerError(f"hydra/omegaconf unavailable: {exc}") from exc
    with initialize_config_dir(version_base=None, config_dir=str(config_root)):
        cfg = compose(config_name="ppo_trainer", overrides=[])
    # IMPORTANT: resolve=False preserves Hydra interpolations such as
    # rollout.prompt_length=${oc.select:data.max_prompt_length,512}.  Resolving
    # before applying the Gate5b overlay freezes the 512 defaults and causes
    # runtime prompt truncation.  Resolve exactly once after all overrides.
    plain = OmegaConf.to_container(cfg, resolve=False)
    if not isinstance(plain, dict):
        raise RunnerError("composed verl config is not a mapping")
    merged = deep_merge(plain, overlay)
    apply_arm_preset(merged, arm_preset)
    _apply_overrides_plain(merged, overrides or {})
    if model_path:
        _apply_overrides_plain(merged, {"actor_rollout_ref.model.path": str(model_path)})
    # Lock all actor/ref/critic/reward seed paths to 2026 (overlay only covered
    # data/rollout; verl base YAML still carried seed=42 elsewhere).
    for dotted in (
        "seed",
        "actor_rollout_ref.actor.fsdp_config.seed",
        "actor_rollout_ref.actor.data_loader_seed",
        "actor_rollout_ref.ref.fsdp_config.seed",
        "critic.fsdp.seed",
        "critic.data_loader_seed",
        "reward.reward_model.rollout.seed",
        "reward_model.rollout.seed",
        "actor_rollout_ref.rollout.seed",
        "data.seed",
    ):
        _apply_overrides_plain(merged, {dotted: 2026})
    merged_oc = OmegaConf.create(merged)
    resolved = OmegaConf.to_container(merged_oc, resolve=True)
    if not isinstance(resolved, dict):
        raise RunnerError("resolved verl config is not a mapping")
    validated_paths = validate_data_file_paths(resolved)
    if isinstance(resolved.get("data"), dict):
        resolved["data"].update(validated_paths)
    # DEC-010: Ray workers may run with cwd != repo_root; force absolute paths
    # for reward and agent loop config modules.
    for dotted in (
        "custom_reward_function.path",
        "reward.custom_reward_function.path",
        "actor_rollout_ref.rollout.agent.agent_loop_config_path",
    ):
        node: Any = resolved
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict) and node.get(parts[-1]) not in (None, ""):
            node[parts[-1]] = _resolve_existing_repo_path(node[parts[-1]], dotted)
    evidence_dir = (Path(out_dir).resolve() / "_runtime_evidence")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    env_vars = build_runtime_env(
        verl_dir,
        evidence_dir=evidence_dir,
        extra_env=gate5b_runtime_env(resolved),
    )
    ray_cfg = resolved.setdefault("ray_kwargs", {}).setdefault("ray_init", {})
    runtime_env = ray_cfg.setdefault("runtime_env", {})
    existing_env = dict(runtime_env.get("env_vars", {}) or {})
    existing_env.update(env_vars)
    runtime_env["env_vars"] = existing_env
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{config_name}.yaml"
    out_path.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_path


def prepare_gate5b_prompt_jsonl(
    out_dir: str | os.PathLike[str],
    *,
    limit: int = 16,
    source_csv: str | os.PathLike[str] | None = None,
    inject_5xx: bool = False,
    max_num_tools: int | None = 42,
) -> dict[str, Any]:
    """Build a verl-loadable JSONL prompt file from frozen AWM CSV (read-only source).

    DEC-010: applies ``filter_quarantined_train_rows`` (immutable quarantine set
    + short task-text filter), optional ``max_num_tools`` smoke safety filter,
    and round-robin selection across distinct scenarios so the first N prompts
    are not concentrated in only a couple of scenarios.
    """
    from .env_adapter import (
        FROZEN_DIR,
        assert_frozen_sha256,
        filter_quarantined_train_rows,
        sha256_file,
    )
    from .telemetry import sha256_file as telemetry_sha256

    source = Path(source_csv) if source_csv else FROZEN_DIR / "awm_train_candidates.csv"
    frozen_info = assert_frozen_sha256([source])
    import csv
    import json

    frozen_sha = frozen_info[str(source)]["sha256"]
    with open(source, newline="", encoding="utf-8") as f:
        all_raw_rows = list(csv.DictReader(f))
    clean_rows, quarantined_rows = filter_quarantined_train_rows(all_raw_rows)

    candidates: list[dict[str, Any]] = []
    num_tools_filtered_count = 0
    for idx, row in enumerate(clean_rows):
        scenario = str(row.get("scenario", ""))
        try:
            task_idx_int = int(row.get("task_idx", idx))
        except (TypeError, ValueError):
            task_idx_int = int(idx)
        task = str(row.get("task", ""))
        if not task:
            continue
        try:
            num_tools_declared = int(row.get("num_tools") or 0)
        except (TypeError, ValueError):
            num_tools_declared = 0
        if max_num_tools is not None and num_tools_declared > int(max_num_tools):
            num_tools_filtered_count += 1
            continue
        schema_sig = str(row.get("schema_sig", ""))
        awm_env_spec = {
            "scenario": scenario,
            "task_idx": task_idx_int,
            "boundary_mode": "normal",
            "seed": 0,
            "server_url_env": "GATE5B_AWM_SERVER_URL",
            "reset_endpoint": "/reset",
            "call_tool_endpoint": "/call_tool",
            "list_tools_action": "list_tools",
            "verify_endpoint": "/verify_and_close",
            "done_keep_session": False,
            "sqlite_dir_policy": "/dev/shm",
        }
        verifier_spec = {
            "verifier_mode": "code",
            "verify_endpoint": "/verify_and_close",
            "track": "A",
            "deterministic": True,
            "db_hash_tables": True,
        }
        metadata = {
            "scenario": scenario,
            "task_idx": task_idx_int,
            "boundary_mode": "normal",
            "tools": [],
            "num_tools_declared": num_tools_declared,
            "awm_env_spec": awm_env_spec,
            "verifier_spec": verifier_spec,
            "frozen_source": source.name,
            "frozen_sha256": frozen_sha,
            "schema_sig": schema_sig,
            "agent_name": "awm_mcp_agent",
        }
        candidates.append(
            {
                "scenario": scenario,
                "metadata": metadata,
                "task": task,
                "task_idx": task_idx_int,
                "extra_info": dict(metadata),
            }
        )

    # Round-robin across distinct scenarios (preserves first-appearance order).
    buckets: dict[str, list[dict[str, Any]]] = {}
    scenario_order: list[str] = []
    for cand in candidates:
        sc = cand["scenario"]
        if sc not in buckets:
            buckets[sc] = []
            scenario_order.append(sc)
        buckets[sc].append(cand)
    selected: list[dict[str, Any]] = []
    target = max(0, int(limit))
    while len(selected) < target:
        progressed = False
        for sc in scenario_order:
            bucket = buckets.get(sc)
            if bucket:
                selected.append(bucket.pop(0))
                progressed = True
                if len(selected) >= target:
                    break
        if not progressed:
            break

    rows: list[dict[str, Any]] = []
    for out_idx, cand in enumerate(selected):
        metadata = dict(cand["metadata"])
        extra_info = dict(metadata)
        if inject_5xx and out_idx == 0:
            extra_info["force_5xx"] = True
            extra_info["injected_5xx"] = True
        row_payload = {
            "prompt": [{"role": "user", "content": cand["task"]}],
            "data_source": "awm",
            "agent_name": "awm_mcp_agent",
            "reward_model": {
                "ground_truth": {"scenario": cand["scenario"], "task_idx": cand["task_idx"]}
            },
            "extra_info": extra_info,
            **metadata,
        }
        rows.append(row_payload)
    if not rows:
        raise RunnerError(f"no prompts extracted from frozen CSV: {source}")

    quarantined_tasks = []
    for q in quarantined_rows:
        if isinstance(q, dict):
            try:
                q_idx = int(q.get("task_idx"))
            except (TypeError, ValueError):
                q_idx = q.get("task_idx")
            quarantined_tasks.append([str(q.get("scenario", "")), q_idx])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gate5b_prompts.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "path": str(out_path),
        "sha256": telemetry_sha256(out_path),
        "num_prompts": len(rows),
        "inject_5xx": bool(inject_5xx),
        "injected_5xx_prompt_index": 0 if inject_5xx else None,
        "source_csv": str(source),
        "source_sha256": sha256_file(source),
        "source_expected": frozen_info[str(source)]["expected"],
        "source_total_rows": len(all_raw_rows),
        "quarantined_count": len(quarantined_rows),
        "quarantined_tasks": quarantined_tasks,
        "num_tools_filtered_count": num_tools_filtered_count,
        "max_num_tools": max_num_tools,
        "round_robin": True,
        "distinct_scenarios": len({r["scenario"] for r in rows}),
    }


def build_main_ppo_cmd(config_path: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        "--config-path",
        str(config_path.parent.resolve()),
        "--config-name",
        config_path.stem,
    ]


def subprocess_env(
    verl_dir: Path | None,
    *,
    composed_config: str | os.PathLike[str] | None = None,
    extra_env: dict[str, Any] | None = None,
) -> dict[str, str]:
    env = dict(os.environ)
    env.update(build_runtime_env(verl_dir, extra_env=extra_env))
    if composed_config is not None:
        try:
            cfg = load_yaml(composed_config)
            runtime = (
                ((cfg.get("ray_kwargs") or {}).get("ray_init") or {}).get("runtime_env") or {}
            ).get("env_vars") or {}
            if isinstance(runtime, dict):
                env.update({str(k): str(v) for k, v in runtime.items()})
        except Exception:  # noqa: BLE001
            pass
    return env


def write_meta_and_manifest(out_dir: Path, meta: dict[str, Any], manifest_extra: dict[str, Any] | None = None) -> dict[str, Any]:
    from .telemetry import collect_git_provenance, write_sha256_manifest

    import json

    del manifest_extra  # sha256sum-format manifest carries hashes only; stage/verdict live in meta.json
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = collect_git_provenance(REPO_ROOT)
    for key in ("git_head", "git_head_short", "git_dirty", "git_error"):
        meta.setdefault(key, prov.get(key))
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = write_sha256_manifest(out_dir)
    return {"meta_path": str(meta_path), "manifest_path": str(manifest)}
