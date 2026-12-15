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

_SEED_PATHS: tuple[str, ...] = (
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
)
_RC_FIELD_TO_GATE5B: dict[str, str] = {
    "gate5b_loss_mode": "loss_mode",
    "rsc_beta": "beta",
    "rsc_lambda_leak": "lambda_leak",
    "sfc_beta_0": "sfc_beta_0",
}
_RC_TYPED_FIELDS_BY_LOSS_MODE: dict[str, tuple[str, ...]] = {
    "rsc_tis": ("gate5b_loss_mode", "rsc_beta", "rsc_lambda_leak"),
    "sfc_kl": ("gate5b_loss_mode", "sfc_beta_0"),
    "ppo_clip": ("gate5b_loss_mode",),
}
_RC_ALL_TYPED_FIELDS: tuple[str, ...] = (
    "gate5b_loss_mode",
    "rsc_beta",
    "rsc_lambda_leak",
    "sfc_beta_0",
)
_RC_COMMON_MANIFEST_FIELDS: tuple[str, ...] = (
    "rollout_is",
    "rollout_is_threshold",
    "rollout_is_batch_normalize",
    "loss_type",
    "score_centering",
)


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


def load_recipe_config(
    *,
    configs_dir: str | os.PathLike[str] | None = None,
    hardware: str = "autodl_4x4090",
    arm: str = "arm2b_rsc",
) -> dict[str, Any]:
    """Load layered recipe: base.yaml -> hardware/<hw>.yaml -> arms/<arm>.yaml."""
    root = Path(configs_dir) if configs_dir is not None else REPO_ROOT / "configs"
    base_path = root / "base.yaml"
    if not base_path.is_file():
        raise RunnerError(f"recipe base config missing: {base_path}")
    merged = load_yaml(base_path)
    hw_path = root / "hardware" / f"{hardware}.yaml"
    if not hw_path.is_file():
        raise RunnerError(f"unknown hardware overlay {hardware!r}: {hw_path}")
    merged = deep_merge(merged, load_yaml(hw_path))
    arm_path = root / "arms" / f"{arm}.yaml"
    if not arm_path.is_file():
        raise RunnerError(f"unknown arm overlay {arm!r}: {arm_path}")
    merged = deep_merge(merged, load_yaml(arm_path))
    return merged


def _apply_overrides_plain(cfg: dict[str, Any], overrides: dict[str, Any]) -> None:
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        node = cfg
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value


def _explicit_lookup(mapping: Any, dotted: str) -> tuple[bool, Any]:
    """Return (found, value) for an explicit dotted/nested key in a mapping."""
    if not isinstance(mapping, dict):
        return False, None
    if dotted in mapping:
        return True, mapping[dotted]
    node: Any = mapping
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _resolve_seed_resolution(
    recipe: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Resolve seed values/sources from recipe layers, CLI overrides, and default.

    Explicit config values only come from base/hardware/arm layers (``recipe``);
    upstream ppo_trainer defaults are never treated as explicit config sources.
    Unset dependent paths inherit the resolved root seed and record the root's
    effective source plus ``inherited_from: "seed"``.
    """
    root_ov_found, root_ov = _explicit_lookup(overrides, "seed")
    root_cfg_found, root_cfg = _explicit_lookup(recipe, "seed")
    if root_ov_found and root_ov is not None:
        root_value, root_source = root_ov, "cli override"
    elif root_cfg_found and root_cfg is not None:
        root_value, root_source = root_cfg, "config"
    else:
        root_value, root_source = 2026, "default"
    resolution: dict[str, dict[str, Any]] = {}
    for path in _SEED_PATHS:
        if path == "seed":
            resolution[path] = {"value": root_value, "source": root_source}
            continue
        ov_found, ov_value = _explicit_lookup(overrides, path)
        cfg_found, cfg_value = _explicit_lookup(recipe, path)
        if ov_found and ov_value is not None:
            resolution[path] = {"value": ov_value, "source": "cli override"}
        elif cfg_found and cfg_value is not None:
            resolution[path] = {"value": cfg_value, "source": "config"}
        else:
            resolution[path] = {
                "value": root_value,
                "source": root_source,
                "inherited_from": "seed",
            }
    return resolution


def _is_local_model_path_shape(value: str) -> bool:
    """Fixed local-shape rule from the M2 contract (absolute/drive/./../runs/)."""
    text = str(value or "").strip()
    if not text:
        return False
    if text.startswith(("./", "../", "runs/")):
        return True
    if len(text) >= 3 and text[0].isalpha() and text[1] == ":" and text[2] in ("/", "\\"):
        return True
    return Path(text).expanduser().is_absolute()


def _local_model_dir_exists(value: str) -> bool:
    try:
        return Path(value).expanduser().is_dir()
    except OSError:
        return False


def _resolve_init_model_resolution(
    merged: dict[str, Any],
    overrides: dict[str, Any],
    model_path_arg: str | None,
) -> dict[str, Any]:
    """Resolve initialization model path/priority: CLI > config > base default.

    CLI explicit covers both ``--model-path`` (``model_path_arg``) and
    ``--override actor_rollout_ref.model.path=...``; conflicting non-empty
    values fail closed. ``gate5b.init_model_path`` local-shaped values must be
    an existing directory at compose time, while CLI explicit paths retain the
    existing lenient behavior.
    """
    cli_arg = str(model_path_arg).strip() if model_path_arg not in (None, "") else None
    ov_found, ov_value = _explicit_lookup(overrides, "actor_rollout_ref.model.path")
    cli_override = (
        str(ov_value).strip()
        if ov_found and ov_value is not None and str(ov_value).strip() != ""
        else None
    )
    if cli_arg is not None and cli_override is not None and cli_arg != cli_override:
        raise RunnerError(
            "conflicting explicit model paths: --model-path="
            f"{cli_arg!r} vs --override actor_rollout_ref.model.path={cli_override!r}"
        )
    cli_path = cli_arg or cli_override
    if cli_path is not None:
        if cli_arg is not None and cli_override is not None:
            detail = "--model-path + --override actor_rollout_ref.model.path"
        elif cli_arg is not None:
            detail = "--model-path"
        else:
            detail = "--override actor_rollout_ref.model.path"
        is_local = _is_local_model_path_shape(cli_path)
        return {
            "path": cli_path,
            "source": "cli",
            "detail": detail,
            "is_local": bool(is_local),
            "exists": bool(_local_model_dir_exists(cli_path)) if is_local else False,
        }

    gate5b_cfg = merged.get("gate5b") if isinstance(merged.get("gate5b"), dict) else {}
    raw_cfg = gate5b_cfg.get("init_model_path")
    if isinstance(raw_cfg, str) and raw_cfg.strip():
        raw = raw_cfg.strip()
        if _is_local_model_path_shape(raw):
            raw_path = Path(raw).expanduser()
            resolved = raw_path.resolve() if raw_path.is_absolute() else (REPO_ROOT / raw_path).resolve()
            if not resolved.is_dir():
                raise RunnerError(
                    "gate5b.init_model_path local path does not exist or is not a directory: "
                    f"{raw} -> {resolved}; 请先跑 Arm0 SFT 或显式 --model-path"
                )
            return {
                "path": str(resolved),
                "source": "config",
                "detail": "gate5b.init_model_path",
                "is_local": True,
                "exists": True,
            }
        return {
            "path": raw,
            "source": "config",
            "detail": "gate5b.init_model_path",
            "is_local": False,
            "exists": False,
        }

    model_info = resolve_model_path_info(None)
    path = str(model_info["model_path"])
    is_local = _is_local_model_path_shape(path) or bool(model_info.get("model_path_is_local", False))
    return {
        "path": path,
        "source": "base",
        "detail": f"base default ({model_info.get('model_path_source', 'unknown')})",
        "is_local": bool(is_local),
        "exists": bool(_local_model_dir_exists(path)) if is_local else False,
    }


def _mirror_rollout_correction(cfg: dict[str, Any]) -> None:
    """Project only loss_mode-active RSC/SFC fields and mirror to algorithm scope.

    Root ``gate5b`` remains the single source; inactive typed fields are removed
    from the actor rollout_correction block and never mirrored. TIS cap has one
    source: ``rollout_correction.rollout_is_threshold`` (``gate5b.tis_cap`` is
    rejected if it conflicts).
    """
    actor = cfg.get("actor_rollout_ref", {}).get("actor", {})
    policy_loss = actor.get("policy_loss", {}) if isinstance(actor, dict) else {}
    rc = policy_loss.get("rollout_correction") if isinstance(policy_loss, dict) else None
    if not isinstance(rc, dict):
        raise RunnerError(
            "composed config missing actor_rollout_ref.actor.policy_loss.rollout_correction; "
            "cannot project RSC/Arm settings"
        )
    gate5b_cfg = cfg.get("gate5b")
    if not isinstance(gate5b_cfg, dict):
        raise RunnerError("composed config missing root gate5b mapping; cannot project RSC settings")
    raw_mode = gate5b_cfg.get("loss_mode")
    if raw_mode is None or str(raw_mode).strip() == "":
        raise RunnerError("composed gate5b.loss_mode missing; cannot project RSC/Arm settings")
    mode = str(raw_mode).strip().lower()
    if mode not in _RC_TYPED_FIELDS_BY_LOSS_MODE:
        raise RunnerError(
            f"unsupported gate5b.loss_mode={raw_mode!r}; expected one of "
            f"{sorted(_RC_TYPED_FIELDS_BY_LOSS_MODE)}"
        )
    active_fields = _RC_TYPED_FIELDS_BY_LOSS_MODE[mode]
    for field in _RC_ALL_TYPED_FIELDS:
        rc.pop(field, None)
    for rc_field in active_fields:
        gate5b_field = _RC_FIELD_TO_GATE5B[rc_field]
        if gate5b_field not in gate5b_cfg or gate5b_cfg.get(gate5b_field) is None:
            raise RunnerError(
                f"composed gate5b.{gate5b_field} missing for loss_mode={mode}; cannot project "
                f"to rollout_correction.{rc_field}"
            )
        rc[rc_field] = mode if rc_field == "gate5b_loss_mode" else gate5b_cfg[gate5b_field]
    if "tis_cap" in gate5b_cfg and gate5b_cfg.get("tis_cap") is not None:
        threshold = rc.get("rollout_is_threshold")
        if threshold is None or isinstance(threshold, bool):
            raise RunnerError(
                "gate5b.tis_cap requires rollout_correction.rollout_is_threshold numeric value"
            )
        try:
            same = abs(float(threshold) - float(gate5b_cfg["tis_cap"])) <= 1e-12
        except (TypeError, ValueError):
            same = False
        if not same:
            raise RunnerError(
                "gate5b.tis_cap conflicts with rollout_correction.rollout_is_threshold "
                f"({gate5b_cfg['tis_cap']!r} != {threshold!r}); keep only rollout_is_threshold"
            )
    cfg.setdefault("algorithm", {})["rollout_correction"] = dict(rc)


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
    }
    # Ray workers do not reliably inherit driver env vars; propagate the AWM server
    # endpoint (and optional shm override) explicitly into runtime_env.
    for passthrough in ("GATE5B_AWM_SERVER_URL", "GATE5B_SHM_DIR"):
        if os.environ.get(passthrough):
            env[passthrough] = str(os.environ[passthrough])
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
    out_dir: str | os.PathLike[str],
    overrides: dict[str, Any] | None = None,
    *,
    hardware: str = "autodl_4x4090",
    arm: str = "arm2b_rsc",
    config_name: str = "composed_config",
    model_path: str | None = None,
    max_gpus: int | None = None,
    configs_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Compose verl ppo_trainer.yaml + layered recipe via OmegaConf.

    Layers: verl base <- configs/base.yaml <- hardware/<hardware>.yaml
    <- arms/<arm>.yaml <- explicit dotted overrides.  Resolves OmegaConf
    interpolations exactly once after all layers are merged, mirrors the
    single rollout_correction source into algorithm scope, validates topology
    and JSONL/parquet data paths, and writes the resolved config.
    """
    config_root = verl_dir / "verl" / "trainer" / "config"
    if not (config_root / "ppo_trainer.yaml").exists():
        raise RunnerError(f"verl config dir not found: {config_root}")
    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
    except Exception as exc:  # noqa: BLE001
        raise RunnerError(f"hydra/omegaconf unavailable: {exc}") from exc
    with initialize_config_dir(version_base=None, config_dir=str(config_root)):
        base_cfg = compose(config_name="ppo_trainer", overrides=[])
    # Keep interpolations unresolved until every recipe layer/override is merged.
    plain = OmegaConf.to_container(base_cfg, resolve=False)
    if not isinstance(plain, dict):
        raise RunnerError("composed verl config is not a mapping")
    recipe = load_recipe_config(configs_dir=configs_dir, hardware=hardware, arm=arm)
    merged = deep_merge(plain, recipe)
    overrides_dict = dict(overrides or {})
    _apply_overrides_plain(merged, overrides_dict)
    seed_resolution = _resolve_seed_resolution(recipe, overrides_dict)
    for seed_path, entry in seed_resolution.items():
        _apply_overrides_plain(merged, {seed_path: entry["value"]})
    init_model_resolution = _resolve_init_model_resolution(merged, overrides_dict, model_path)
    _apply_overrides_plain(merged, {"actor_rollout_ref.model.path": init_model_resolution["path"]})
    gate5b_meta = merged.get("gate5b")
    if not isinstance(gate5b_meta, dict):
        raise RunnerError("composed config missing root gate5b mapping; cannot record resolutions")
    gate5b_meta["seed_resolution"] = seed_resolution
    gate5b_meta["init_model_resolution"] = init_model_resolution
    _mirror_rollout_correction(merged)
    merged_oc = OmegaConf.create(merged)
    resolved = OmegaConf.to_container(merged_oc, resolve=True)
    if not isinstance(resolved, dict):
        raise RunnerError("resolved verl config is not a mapping")
    from .p0_contracts import Gate5bContractError, validate_gate5b_topology

    try:
        validate_gate5b_topology(resolved, context=f"{hardware}/{arm}", max_gpus=max_gpus)
    except Gate5bContractError as exc:
        raise RunnerError(str(exc)) from exc
    validated_paths = validate_data_file_paths(resolved)
    if isinstance(resolved.get("data"), dict):
        resolved["data"].update(validated_paths)
    # DEC-010: Ray workers may run with cwd != repo_root; force absolute paths
    # for reward and agent loop config modules.
    reward_cfg = resolved.get("reward") if isinstance(resolved.get("reward"), dict) else {}
    reward_fn_cfg = (
        reward_cfg.get("custom_reward_function")
        if isinstance(reward_cfg.get("custom_reward_function"), dict)
        else {}
    )
    if not isinstance(reward_fn_cfg.get("path"), str) or not reward_fn_cfg.get("path").strip():
        raise RunnerError("composed config missing reward.custom_reward_function.path")
    for dotted in (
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
    env_vars = build_runtime_env(verl_dir, evidence_dir=evidence_dir)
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
    if isinstance(resolved_cfg, dict):
        arr = resolved_cfg.get("actor_rollout_ref") or {}
        actor = arr.get("actor") or {}
        model = arr.get("model") or {}
        rollout = arr.get("rollout") or {}
        trainer_cfg = resolved_cfg.get("trainer") or {}
        gate5b_cfg = resolved_cfg.get("gate5b") or {}
        reward_cfg = resolved_cfg.get("reward") or {}
        reward_fn_cfg = (
            reward_cfg.get("custom_reward_function")
            if isinstance(reward_cfg.get("custom_reward_function"), dict)
            else {}
        )
        seed_resolution = gate5b_cfg.get("seed_resolution")
        init_model_resolution = gate5b_cfg.get("init_model_resolution")
        key_params = {
            "hardware": {
                "nnodes": trainer_cfg.get("nnodes"),
                "n_gpus_per_node": trainer_cfg.get("n_gpus_per_node"),
                "trainer_mode": (trainer_cfg.get("v1") or {}).get("trainer_mode"),
                "total_training_steps": trainer_cfg.get("total_training_steps"),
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
            "advantage_mode": gate5b_cfg.get("advantage_mode"),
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


def _load_jsonl_rows(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    import json

    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RunnerError(f"invalid JSON at {p}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise RunnerError(f"{p}:{line_no} must be a JSON object")
            rows.append(obj)
    return rows


def _row_task_text(row: dict[str, Any], extra: dict[str, Any]) -> str:
    for src in (row, extra):
        for key in ("task", "task_text", "task_variant", "original_task"):
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                return val
    prompt = row.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        for msg in reversed(prompt):
            if isinstance(msg, dict) and str(msg.get("role", "")) == "user":
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    return content
    return ""


def _sibling_source_csv_sha256(source_jsonl: Path) -> str | None:
    import json

    for name in ("pool_meta.json", "screening_manifest.json"):
        p = source_jsonl.parent / name
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict):
            sha = data.get("source_csv_sha256")
            if isinstance(sha, str) and len(sha) == 64:
                return sha
    return None


def normalize_pool_row_to_verl(
    row: dict[str, Any],
    *,
    source_name: str = "",
    source_sha256: str = "",
    source_csv_sha256: str | None = None,
) -> dict[str, Any]:
    """Normalize a candidate/pool/verl row into a full verl prompt JSONL row.

    Preserves Track B ``boundary_mode`` / ``boundary_spec`` / task variant and
    builds the full ``awm_env_spec`` + ``verifier_spec`` metadata consumed by
    ``AWMMCPAgentLoop`` and ``awm_env_server.py``.
    """
    if not isinstance(row, dict):
        raise RunnerError("pool row must be a JSON object")
    existing_extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
    extra_base = dict(existing_extra)

    def _pick(key: str, default: Any = None) -> Any:
        val = row.get(key, None)
        if val is not None:
            return val
        val = existing_extra.get(key, None)
        return default if val is None else val

    scenario = str(_pick("scenario", "") or "")
    if not scenario:
        raise RunnerError(f"pool row missing scenario: {row.get('prompt_id')!r}")
    try:
        task_idx = int(_pick("task_idx", 0))
    except (TypeError, ValueError) as exc:
        raise RunnerError(f"pool row invalid task_idx: {_pick('task_idx')!r}") from exc
    mode_raw = _pick("boundary_mode", "normal")
    boundary_mode = str(mode_raw or "normal")
    if boundary_mode not in ("normal", "state_deficient", "tool_missing", "param_missing"):
        raise RunnerError(f"pool row invalid boundary_mode={boundary_mode!r}")
    boundary_spec_raw = _pick("boundary_spec", {})
    boundary_spec = dict(boundary_spec_raw) if isinstance(boundary_spec_raw, dict) else {}
    task = _row_task_text(row, existing_extra)
    if not task.strip():
        raise RunnerError(f"pool row missing task text: prompt_id={row.get('prompt_id')!r}")
    prompt_id = str(_pick("prompt_id", "") or f"{scenario}:{task_idx}")
    tools = _pick("tools", [])
    if not isinstance(tools, list):
        tools = []
    try:
        num_tools = int(_pick("num_tools", _pick("num_tools_declared", 0)) or 0)
    except (TypeError, ValueError):
        num_tools = 0
    track = str(_pick("track", "") or ("B" if boundary_mode != "normal" else "A"))
    seed = int(_pick("seed", 2026) or 2026)
    source_csv_sha = str(_pick("source_csv_sha256", "") or source_csv_sha256 or "")
    schema_sig = str(_pick("schema_sig", "") or "")

    task_variant = task if boundary_mode != "normal" else str(_pick("task_variant", task) or task)
    awm_env_spec = dict(existing_extra.get("awm_env_spec") or row.get("awm_env_spec") or {})
    awm_env_spec.update(
        {
            "scenario": scenario,
            "task_idx": task_idx,
            "boundary_mode": boundary_mode,
            "boundary_spec": boundary_spec,
            "seed": seed,
            "task_variant": task_variant,
            "server_url_env": "GATE5B_AWM_SERVER_URL",
            "reset_endpoint": "/reset",
            "call_tool_endpoint": "/call_tool",
            "list_tools_action": "list_tools",
            "verify_endpoint": "/verify_and_close",
            "done_keep_session": False,
            "sqlite_dir_policy": "/dev/shm",
        }
    )
    if tools:
        awm_env_spec["tools"] = list(tools)
    verifier_spec = dict(existing_extra.get("verifier_spec") or row.get("verifier_spec") or {})
    verifier_spec.update(
        {
            "verifier_mode": "code",
            "verify_endpoint": "/verify_and_close",
            "track": "B" if boundary_mode != "normal" else "A",
            "deterministic": True,
            "db_hash_tables": True,
        }
    )
    extra = dict(extra_base)
    extra.update(
        {
            "prompt_id": prompt_id,
            "scenario": scenario,
            "task_idx": task_idx,
            "boundary_mode": boundary_mode,
            "boundary_subclass": boundary_mode if boundary_mode != "normal" else None,
            "boundary_spec": boundary_spec,
            "track": track,
            "task_variant": task_variant,
            "original_task": str(_pick("original_task", task) or task),
            "tools": list(tools),
            "num_tools_declared": num_tools,
            "awm_env_spec": awm_env_spec,
            "verifier_spec": verifier_spec,
            "schema_sig": schema_sig,
            "agent_name": "awm_mcp_agent",
            "source_jsonl": source_name,
            "source_jsonl_sha256": source_sha256,
            "source_csv_sha256": source_csv_sha,
        }
    )
    if "boundary_smoke" in row:
        extra["boundary_smoke"] = bool(row["boundary_smoke"])
    for key in ("bucket", "candidate_class", "pass_count", "k_rollouts", "boundary_smoke"):
        val = _pick(key, None)
        if val is not None and key not in extra:
            extra[key] = val
    metadata = {
        k: extra[k]
        for k in (
            "prompt_id",
            "scenario",
            "task_idx",
            "boundary_mode",
            "boundary_subclass",
            "boundary_spec",
            "track",
            "task_variant",
            "original_task",
            "tools",
            "num_tools_declared",
            "awm_env_spec",
            "verifier_spec",
            "schema_sig",
            "agent_name",
            "source_jsonl",
            "source_jsonl_sha256",
            "source_csv_sha256",
        )
    }
    if "boundary_smoke" in extra:
        metadata["boundary_smoke"] = extra["boundary_smoke"]
    return {
        "prompt": [{"role": "user", "content": task_variant}],
        "data_source": "awm",
        "agent_name": "awm_mcp_agent",
        "reward_model": {
            "ground_truth": {"scenario": scenario, "task_idx": task_idx}
        },
        "extra_info": extra,
        **metadata,
    }


def export_pool_to_verl_jsonl(
    source_jsonl: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    limit: int | None = None,
    inject_5xx: bool = False,
    include_boundary: bool = True,
    max_num_tools: int | None = None,
    output_name: str = "gate5b_prompts.jsonl",
) -> dict[str, Any]:
    """Convert ``pool_prod_2000.jsonl`` / ``candidates.jsonl`` to verl JSONL.

    Unlike the raw frozen CSV path, pool/candidate conversion preserves all
    Track-B boundary metadata (``boundary_spec``, task variant, subclass) and
    never silently drops the heavy ``num_tools > 42`` bucket unless a caller
    explicitly supplies ``max_num_tools``.
    """
    import json

    from .env_adapter import sha256_file

    source = Path(source_jsonl)
    if not source.is_file():
        raise RunnerError(f"pool/candidate JSONL not found: {source}")
    raw_rows = _load_jsonl_rows(source)
    if not raw_rows:
        raise RunnerError(f"empty pool/candidate JSONL: {source}")
    source_sha = sha256_file(source)
    csv_sha = _sibling_source_csv_sha256(source)
    if not csv_sha:
        hexchars = set("0123456789abcdefABCDEF")
        for row in raw_rows:
            extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
            val = row.get("source_csv_sha256") or extra.get("source_csv_sha256")
            if isinstance(val, str) and len(val.strip()) == 64 and all(c in hexchars for c in val.strip()):
                csv_sha = val.strip()
                break

    normalized_all: list[dict[str, Any]] = []
    filtered_boundary = 0
    filtered_tools = 0
    for row in raw_rows:
        existing_extra = row.get("extra_info") if isinstance(row.get("extra_info"), dict) else {}
        mode = str(row.get("boundary_mode", existing_extra.get("boundary_mode", "normal")) or "normal")
        if not include_boundary and mode != "normal":
            filtered_boundary += 1
            continue
        try:
            n_tools = int(
                row.get("num_tools", existing_extra.get("num_tools_declared", existing_extra.get("num_tools", 0)))
                or 0
            )
        except (TypeError, ValueError):
            n_tools = 0
        if max_num_tools is not None and n_tools > int(max_num_tools):
            filtered_tools += 1
            continue
        normalized_all.append(
            normalize_pool_row_to_verl(
                row,
                source_name=source.name,
                source_sha256=source_sha,
                source_csv_sha256=csv_sha,
            )
        )
    if not normalized_all:
        raise RunnerError(f"no prompts selected from {source} (filters removed all rows)")

    def _row_mode(row: dict[str, Any]) -> str:
        return str((row.get("extra_info") or {}).get("boundary_mode", "normal"))

    if limit is None or int(limit) >= len(normalized_all):
        selected = list(normalized_all)
    else:
        target = max(0, int(limit))
        normal_rows = [r for r in normalized_all if _row_mode(r) == "normal"]
        boundary_rows = [r for r in normalized_all if _row_mode(r) != "normal"]
        selected = []
        if target == 0:
            pass
        elif include_boundary and boundary_rows:
            subclasses_present = {m for m in ("tool_missing", "state_deficient", "param_missing") if any(_row_mode(r) == m for r in boundary_rows)}
            import math

            desired_boundary = max(
                min(len(subclasses_present), target),
                min(len(boundary_rows), int(math.ceil(target * 0.165))),
            )
            if target < len(subclasses_present):
                desired_boundary = target
            desired_boundary = min(desired_boundary, len(boundary_rows), target)
            # Round-robin boundary subclasses first (guarantees 3-subclass coverage).
            buckets: dict[str, list[dict[str, Any]]] = {}
            order: list[str] = []
            for r in boundary_rows:
                m = _row_mode(r)
                if m not in buckets:
                    buckets[m] = []
                    order.append(m)
                buckets[m].append(r)
            picked_boundary: list[dict[str, Any]] = []
            while len(picked_boundary) < desired_boundary:
                progressed = False
                for m in order:
                    bucket = buckets[m]
                    if bucket and len(picked_boundary) < desired_boundary:
                        picked_boundary.append(bucket.pop(0))
                        progressed = True
                if not progressed:
                    break
            selected.extend(picked_boundary)
        remaining = target - len(selected)
        if remaining > 0:
            if normal_rows:
                # Round-robin across scenarios to avoid single-env concentration.
                buckets_n: dict[str, list[dict[str, Any]]] = {}
                order_n: list[str] = []
                for r in normal_rows:
                    sc = str((r.get("extra_info") or {}).get("scenario", ""))
                    if sc not in buckets_n:
                        buckets_n[sc] = []
                        order_n.append(sc)
                    buckets_n[sc].append(r)
                while len(selected) < target:
                    progressed = False
                    for sc in order_n:
                        bucket = buckets_n[sc]
                        if bucket and len(selected) < target:
                            selected.append(bucket.pop(0))
                            progressed = True
                    if not progressed:
                        break
            else:
                extras = [r for r in boundary_rows if r not in selected]
                selected.extend(extras[:remaining])
        if len(selected) > target:
            selected = selected[:target]

    for idx, row in enumerate(selected):
        extra = dict(row.get("extra_info") or {})
        if inject_5xx and idx == 0:
            extra["force_5xx"] = True
            extra["injected_5xx"] = True
        else:
            extra.pop("force_5xx", None)
            extra.pop("injected_5xx", None)
        row["extra_info"] = extra

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    out_path = out_dir_p / output_name
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    boundary_counts = {m: 0 for m in ("tool_missing", "state_deficient", "param_missing")}
    for row in selected:
        m = _row_mode(row)
        if m in boundary_counts:
            boundary_counts[m] += 1
    num_boundary = sum(boundary_counts.values())
    num_normal = len(selected) - num_boundary
    return {
        "path": str(out_path),
        "sha256": sha256_file(out_path),
        "num_prompts": len(selected),
        "inject_5xx": bool(inject_5xx),
        "injected_5xx_prompt_index": 0 if inject_5xx else None,
        "source_kind": "pool_jsonl",
        "source_jsonl": str(source),
        "source_jsonl_sha256": source_sha,
        "source_sha256": source_sha,
        "source_csv_sha256": csv_sha,
        "source_total_rows": len(raw_rows),
        "selected_rows": len(selected),
        "limit": limit,
        "include_boundary": bool(include_boundary),
        "max_num_tools": max_num_tools,
        "num_tools_filtered_count": filtered_tools,
        "boundary_filtered_count": filtered_boundary,
        "num_normal": num_normal,
        "num_boundary": num_boundary,
        "boundary_subclass_counts": boundary_counts,
        "round_robin": True,
        "distinct_scenarios": len(
            {str((r.get("extra_info") or {}).get("scenario", "")) for r in selected}
        ),
    }


# Backward/friendly alias for callers that name the converter as a JSONL exporter.
export_verl_prompt_jsonl = export_pool_to_verl_jsonl


def prepare_pool_prompt_jsonl(
    source_jsonl: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    **kwargs: Any,
) -> dict[str, Any]:
    return export_pool_to_verl_jsonl(source_jsonl, out_dir, **kwargs)


_UNSET_MAX_TOOLS = object()


def prepare_gate5b_prompt_jsonl(
    out_dir: str | os.PathLike[str],
    *,
    limit: int = 16,
    source_csv: str | os.PathLike[str] | None = None,
    source_jsonl: str | os.PathLike[str] | None = None,
    pool_jsonl: str | os.PathLike[str] | None = None,
    inject_5xx: bool = False,
    max_num_tools: Any = _UNSET_MAX_TOOLS,
    include_boundary: bool = False,
    boundary_per_subclass: int = 1,
) -> dict[str, Any]:
    """Build a verl-loadable JSONL prompt file from frozen AWM CSV (read-only source).

    DEC-010: applies ``filter_quarantined_train_rows`` (immutable quarantine set
    + short task-text filter), optional ``max_num_tools`` smoke safety filter,
    and round-robin selection across distinct scenarios so the first N prompts
    are not concentrated in only a couple of scenarios.  With
    ``include_boundary=True`` a deterministic Track-B smoke set (one per
    ``tool_missing`` / ``state_deficient`` / ``param_missing``) is appended with
    full ``boundary_spec`` metadata so the boundary reward/advantage path is
    exercised by Stage A smoke runs.
    """
    jsonl_source = source_jsonl or pool_jsonl
    if max_num_tools is _UNSET_MAX_TOOLS:
        # CSV Stage-A smoke keeps the 42-tool cap; pool/candidate JSONL preserves
        # the production heavy bucket unless a caller explicitly sets a cap.
        effective_max_tools = None if jsonl_source is not None else 42
    else:
        effective_max_tools = max_num_tools
    if jsonl_source is not None:
        return export_pool_to_verl_jsonl(
            jsonl_source,
            out_dir,
            limit=limit if limit is not None else None,
            inject_5xx=inject_5xx,
            include_boundary=include_boundary,
            max_num_tools=effective_max_tools,
            output_name="gate5b_prompts.jsonl",
        )
    max_num_tools = effective_max_tools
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
            "task_variant": task,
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
            "prompt_id": f"{scenario}:{task_idx_int}",
            "scenario": scenario,
            "task_idx": task_idx_int,
            "boundary_mode": "normal",
            "task_variant": task,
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
    boundary_smoke_candidates: list[dict[str, Any]] = []
    boundary_per_subclass = max(0, int(boundary_per_subclass))
    if include_boundary and boundary_per_subclass > 0 and int(limit) > 0:
        from .boundary_gen import BOUNDARY_SUBCLASSES, generate_boundary_candidates, load_frozen_csv_rows

        max_boundary = min(int(limit), len(BOUNDARY_SUBCLASSES) * boundary_per_subclass)
        # reserve slots for boundary smoke prompts; normal prompts fill the rest
        normal_target = max(0, int(limit) - max_boundary)
    else:
        normal_target = max(0, int(limit))
        max_boundary = 0

    selected: list[dict[str, Any]] = []
    while len(selected) < normal_target:
        progressed = False
        for sc in scenario_order:
            bucket = buckets.get(sc)
            if bucket:
                selected.append(bucket.pop(0))
                progressed = True
                if len(selected) >= normal_target:
                    break
        if not progressed:
            break

    if include_boundary and max_boundary > 0:
        normal_pairs = {(str(c["scenario"]), int(c["task_idx"])) for c in selected}
        boundary_pool = [
            dict(r)
            for r in clean_rows
            if (str(r.get("scenario", "")), int(r.get("task_idx", 0))) not in normal_pairs
        ]
        counts: dict[str, int] = {}
        remaining = max_boundary
        for subclass in BOUNDARY_SUBCLASSES:
            if remaining <= 0:
                break
            take = min(boundary_per_subclass, remaining)
            if take > 0:
                counts[subclass] = take
                remaining -= take
        unseen_path = FROZEN_DIR / "awm_unseen_250.csv"
        unseen_rows = load_frozen_csv_rows(unseen_path) if unseen_path.exists() else []
        boundary_raw = generate_boundary_candidates(
            boundary_pool,
            count=sum(counts.values()),
            seed=2026,
            subclass_counts=counts,
            unseen_rows=unseen_rows,
        )
        for cand in boundary_raw:
            mode = str(cand.get("boundary_mode", "normal"))
            bspec = dict(cand.get("boundary_spec") or {})
            scenario = str(cand.get("scenario", ""))
            task_idx_int = int(cand.get("task_idx", 0))
            task = str(cand.get("task", ""))
            num_tools_declared = int(cand.get("num_tools") or 0)
            awm_env_spec = {
                "scenario": scenario,
                "task_idx": task_idx_int,
                "boundary_mode": mode,
                "boundary_spec": bspec,
                "task_variant": task,
                "seed": 2026,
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
                "track": "B" if mode != "normal" else "A",
                "deterministic": True,
                "db_hash_tables": True,
            }
            metadata = {
                "prompt_id": str(cand.get("prompt_id", "") or ""),
                "scenario": scenario,
                "task_idx": task_idx_int,
                "boundary_mode": mode,
                "boundary_subclass": mode if mode != "normal" else None,
                "boundary_spec": bspec,
                "track": "B" if mode != "normal" else "A",
                "task_variant": task,
                "original_task": str(cand.get("original_task", task)),
                "tools": [],
                "num_tools_declared": num_tools_declared,
                "awm_env_spec": awm_env_spec,
                "verifier_spec": verifier_spec,
                "frozen_source": source.name,
                "frozen_sha256": frozen_sha,
                "schema_sig": str(cand.get("schema_sig", "")),
                "agent_name": "awm_mcp_agent",
                "boundary_smoke": True,
            }
            boundary_smoke_candidates.append(
                {
                    "scenario": scenario,
                    "metadata": metadata,
                    "task": task,
                    "task_idx": task_idx_int,
                    "extra_info": dict(metadata),
                }
            )

    rows: list[dict[str, Any]] = []
    all_selected = selected + boundary_smoke_candidates
    for out_idx, cand in enumerate(all_selected):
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
    boundary_subclass_counts = {m: 0 for m in ("tool_missing", "state_deficient", "param_missing")}
    for row in rows:
        mode = str(
            row.get("boundary_mode")
            or (row.get("extra_info") or {}).get("boundary_mode")
            or "normal"
        )
        if mode in boundary_subclass_counts:
            boundary_subclass_counts[mode] += 1
    num_boundary = int(sum(boundary_subclass_counts.values()))
    num_normal = int(len(rows) - num_boundary)
    return {
        "path": str(out_path),
        "sha256": telemetry_sha256(out_path),
        "num_prompts": len(rows),
        "inject_5xx": bool(inject_5xx),
        "injected_5xx_prompt_index": 0 if inject_5xx else None,
        "source_kind": "frozen_csv",
        "source_csv": str(source),
        "source_sha256": sha256_file(source),
        "source_csv_sha256": frozen_sha,
        "source_expected": frozen_info[str(source)]["expected"],
        "source_total_rows": len(all_raw_rows),
        "quarantined_count": len(quarantined_rows),
        "quarantined_tasks": quarantined_tasks,
        "num_tools_filtered_count": num_tools_filtered_count,
        "max_num_tools": max_num_tools,
        "include_boundary": bool(include_boundary),
        "boundary_per_subclass": int(boundary_per_subclass),
        "num_normal": num_normal,
        "num_boundary": num_boundary,
        "boundary_subclass_counts": boundary_subclass_counts,
        "round_robin": True,
        "distinct_scenarios": len({r["scenario"] for r in rows}),
    }


def extract_lr_values_from_log(text: str) -> list[float]:
    """Extract trainer learning-rate metric values from captured verl output.

    Supports common console/JSONL renderings of ``lr`` / ``actor/lr`` /
    ``train/lr`` keys (e.g. ``actor/lr: 1e-05`` or ``"actor/lr": 1e-05``)
    without matching compound keys such as ``lr_warmup_steps``.
    """
    import re

    pat = re.compile(
        r"""(?:^|[\s,{"'])["']?(?:(?:train|training|actor)/)?lr["']?\s*[:=]\s*["']?"""
        r"""(?:(?:np|torch)\.[A-Za-z_]+\(\s*)?([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)""",
        re.IGNORECASE | re.MULTILINE,
    )
    vals: list[float] = []
    for m in pat.finditer(text or ""):
        try:
            val = float(m.group(1))
        except (TypeError, ValueError):
            continue
        if val == val and val not in (float("inf"), float("-inf")):
            vals.append(val)
    return vals


def extract_filter_group_metrics_from_log(text: str) -> dict[str, Any]:
    """Parse actual DAPO/filter-group discard counts from captured verl logs."""
    import re

    evicted: int | None = None
    surplus: int | None = None
    failed: int | None = None
    for m in re.finditer(
        r"""(?:training/)?filter_groups/evicted_samples["']?\s*[:=]\s*["']?(\d+)""",
        text or "",
    ):
        evicted = (evicted or 0) + int(m.group(1))
    for m in re.finditer(
        r"""(?:training/)?filter_groups/discarded_surplus_samples["']?\s*[:=]\s*["']?(\d+)""",
        text or "",
    ):
        surplus = (surplus or 0) + int(m.group(1))
    for m in re.finditer(
        r"""(?:training/)?rollout_failure/evicted_samples["']?\s*[:=]\s*["']?(\d+)""",
        text or "",
    ):
        failed = (failed or 0) + int(m.group(1))
    inferred_zero = False
    if evicted is None and re.search(r"(?:^|\n)\s*step:\d+\b", text or ""):
        # verl only emits the evicted_samples key when >0 groups are evicted;
        # a completed trainer step line without the key means zero evictions.
        evicted = 0
        inferred_zero = True
    return {
        "evicted_samples": evicted,
        "discarded_surplus_samples": surplus,
        "rollout_failure_evicted_samples": failed,
        "inferred_zero": inferred_zero,
        "dropped_groups_recorded": evicted is not None,
        "zero_dropped_groups": evicted == 0,
    }


def extract_staleness_metrics_from_log(text: str) -> dict[str, Any]:
    """Parse real verl v1 off-policy staleness metric from captured trainer output.

    verl prints ``step:<N> - training/off_policy/trajectory_staleness/mean:<v>``
    from the real Trainer._compute_metrics path.  ``staleness_age`` is the mean
    of the last up to 3 observed steps (steady-state window).
    """
    import re

    pat = re.compile(
        r"""(?:^|[\s,{"'])["']?(?:training/)?off_policy/trajectory_staleness/mean["']?\s*[:=]\s*["']?"""
        r"""(?:(?:np|torch)\.[A-Za-z_]+\(\s*)?([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)""",
        re.IGNORECASE | re.MULTILINE,
    )
    vals: list[float] = []
    for m in pat.finditer(text or ""):
        try:
            val = float(m.group(1))
        except (TypeError, ValueError):
            continue
        if val == val and val not in (float("inf"), float("-inf")):
            vals.append(val)
    if not vals:
        return {
            "values": [],
            "count": 0,
            "mean": None,
            "max": None,
            "min": None,
            "last": None,
            "steady_values": [],
            "steady_mean": None,
            "staleness_age": None,
        }
    steady = vals[-3:]
    steady_mean = sum(steady) / len(steady)
    return {
        "values": vals,
        "count": len(vals),
        "mean": sum(vals) / len(vals),
        "max": max(vals),
        "min": min(vals),
        "last": vals[-1],
        "steady_values": steady,
        "steady_mean": steady_mean,
        "staleness_age": steady_mean,
    }


def extract_staleness_age_from_log(text: str) -> float | None:
    """Return the steady-state staleness age from real verl trainer logs."""
    return extract_staleness_metrics_from_log(text).get("staleness_age")


def extract_kv_cache_stats_from_log(text: str) -> dict[str, Any]:
    """Parse real vLLM/verl log evidence for available KV-cache blocks.

    Supports direct ``num_gpu_blocks``/``kv_blocks`` fields, or vLLM's
    ``GPU KV cache size: <N> tokens`` log with ``block_size`` (default 16).
    Multiple replicas/ranks are summarized conservatively with ``min``.
    """
    import re

    body = text or ""
    direct_blocks: list[int] = []
    for m in re.finditer(
        r"""(?:num_gpu_blocks|kv_cache_blocks|kv_blocks)["']?\s*[:=]\s*["']?(\d+)""",
        body,
        re.IGNORECASE,
    ):
        try:
            direct_blocks.append(int(m.group(1)))
        except ValueError:
            pass
    token_sizes: list[int] = []
    for m in re.finditer(
        r"""(?:GPU\s+KV\s+cache\s+size|KV\s+cache\s+size)["']?\s*[:=]\s*([\d,]+)\s*tokens""",
        body,
        re.IGNORECASE,
    ):
        try:
            token_sizes.append(int(m.group(1).replace(",", "")))
        except ValueError:
            pass
    for m in re.finditer(
        r"""(?:gpu_kv_cache_size|kv_cache_tokens|kv_cache_size)["']?\s*[:=]\s*["']?([\d,]+)""",
        body,
        re.IGNORECASE,
    ):
        try:
            token_sizes.append(int(m.group(1).replace(",", "")))
        except ValueError:
            pass
    block_size: int | None = None
    for m in re.finditer(
        r"""block[_-]size["']?\s*[:= ]\s*["']?(\d+)""",
        body,
        re.IGNORECASE,
    ):
        try:
            candidate = int(m.group(1))
        except ValueError:
            continue
        if candidate > 0:
            block_size = candidate
            break
    block_size_source = "parsed" if block_size is not None else None
    if direct_blocks:
        blocks = min(direct_blocks)
        return {
            "kv_blocks": int(blocks),
            "direct_blocks": direct_blocks,
            "kv_cache_tokens": (min(token_sizes) if token_sizes else None),
            "block_size": block_size,
            "block_size_source": block_size_source,
            "match_count": len(direct_blocks) + len(token_sizes),
        }
    if token_sizes:
        effective_block_size = block_size if block_size is not None else 16
        if block_size is None:
            block_size_source = "vllm_default_16"
        blocks = min(token_sizes) // effective_block_size
        return {
            "kv_blocks": int(blocks) if blocks > 0 else None,
            "direct_blocks": [],
            "kv_cache_tokens": min(token_sizes),
            "block_size": effective_block_size,
            "block_size_source": block_size_source,
            "match_count": len(token_sizes),
        }
    return {
        "kv_blocks": None,
        "direct_blocks": [],
        "kv_cache_tokens": None,
        "block_size": block_size,
        "block_size_source": block_size_source,
        "match_count": 0,
    }


def extract_peak_vram_from_log(text: str) -> float | None:
    """Parse real verl worker ``perf/max_memory_allocated_gb`` metric values."""
    import re

    pat = re.compile(
        r"""(?:^|[\s,{"'])["']?(?:perf/)?max_memory_allocated_gb["']?\s*[:=]\s*["']?"""
        r"""(?:(?:np|torch)\.[A-Za-z_]+\(\s*)?([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)""",
        re.IGNORECASE | re.MULTILINE,
    )
    vals: list[float] = []
    for m in pat.finditer(text or ""):
        try:
            val = float(m.group(1))
        except (TypeError, ValueError):
            continue
        if val == val and val not in (float("inf"), float("-inf")) and val > 0:
            vals.append(val)
    return max(vals) if vals else None


def run_logged_command(
    cmd: list[str],
    *,
    cwd: str | os.PathLike[str],
    env: dict[str, str],
    log_path: str | os.PathLike[str],
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Run a training command while persisting full stdout/stderr to ``log_path``.

    When ``timeout_seconds > 0`` the child process tree is terminated on expiry
    (N5 mitigation: never burn unbounded GPU time waiting for mixed groups).
    Returns ``returncode``, ``timed_out``, ``log_path`` and captured ``log_text``.
    """
    import os
    import signal
    import subprocess
    import time

    log_p = Path(log_path)
    log_p.parent.mkdir(parents=True, exist_ok=True)
    popen_kwargs: dict[str, Any] = {}
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    started = time.time()
    timed_out = False
    with open(log_p, "wb") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )
        timeout = float(timeout_seconds) if timeout_seconds and float(timeout_seconds) > 0 else None
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                try:
                    if os.name != "nt":
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    else:
                        proc.terminate()
                except Exception:  # noqa: BLE001
                    try:
                        proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    try:
                        proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
                rc = 124
                break
            time.sleep(0.25)
    text = log_p.read_text(encoding="utf-8", errors="replace")
    return {
        "returncode": int(rc if rc is not None else (124 if timed_out else 1)),
        "timed_out": bool(timed_out),
        "log_path": str(log_p),
        "log_text": text,
        "elapsed_seconds": float(time.time() - started),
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
