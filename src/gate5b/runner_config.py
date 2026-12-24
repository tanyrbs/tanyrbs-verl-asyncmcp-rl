"""Recipe loading, override resolution, rollout-correction projection, and verl config composition."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import yaml

from .runner_runtime import (
    REPO_ROOT,
    RunnerError,
    build_runtime_env,
    load_yaml,
    resolve_model_path_info,
)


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
    "turn_ratio_mode": "turn_ratio_mode",
    "cispo_granularity": "cispo_granularity",
}


_RC_TYPED_FIELDS_BY_LOSS_MODE: dict[str, tuple[str, ...]] = {
    "rsc_tis": ("gate5b_loss_mode", "rsc_beta", "rsc_lambda_leak"),
    "rsc_gspo": ("gate5b_loss_mode", "rsc_beta", "rsc_lambda_leak"),
    "rsc_cispo": ("gate5b_loss_mode", "rsc_beta", "rsc_lambda_leak"),
    "sfc_kl": ("gate5b_loss_mode", "sfc_beta_0"),
    "ppo_clip": ("gate5b_loss_mode",),
    "no_rsc": ("gate5b_loss_mode",),
    "gspo": ("gate5b_loss_mode",),
    "cispo": ("gate5b_loss_mode",),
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
    "turn_ratio_mode",
    "cispo_granularity",
)


def _validate_verl_score_centering_mirror(cfg: dict[str, Any]) -> None:
    """Mirror verl/trainer/utils/config.py::_validate_score_centering_config at --dry-run time."""
    arr = cfg.get("actor_rollout_ref") if isinstance(cfg.get("actor_rollout_ref"), dict) else {}
    actor = arr.get("actor") if isinstance(arr.get("actor"), dict) else {}
    rollout = arr.get("rollout") if isinstance(arr.get("rollout"), dict) else {}
    pl = actor.get("policy_loss") if isinstance(actor.get("policy_loss"), dict) else {}
    actor_rc = pl.get("rollout_correction") if isinstance(pl.get("rollout_correction"), dict) else {}
    algo = cfg.get("algorithm") if isinstance(cfg.get("algorithm"), dict) else {}
    algo_rc = algo.get("rollout_correction") if isinstance(algo.get("rollout_correction"), dict) else {}
    if not (algo_rc.get("score_centering", False) or actor_rc.get("score_centering", False)):
        return
    if not (algo_rc.get("score_centering", False) and actor_rc.get("score_centering", False)):
        raise RunnerError(
            "score centering must be enabled on both algorithm.rollout_correction and "
            "actor_rollout_ref.actor.policy_loss.rollout_correction."
        )
    allowed_sc_loss_modes = (
        "bypass_mode",
        "async_rsc_tis",
        "async_rsc_gspo",
        "async_rsc_cispo",
        "async_sfc_kl",
        "async_ppo_clip",
    )
    pl_mode = pl.get("loss_mode", "vanilla")
    if pl_mode not in allowed_sc_loss_modes:
        raise RunnerError(
            "score centering requires actor_rollout_ref.actor.policy_loss.loss_mode in "
            f"{allowed_sc_loss_modes}, got {pl_mode!r}."
        )
    for key in ("bypass_mode", "loss_type", "rollout_is", "rollout_is_threshold"):
        if actor_rc.get(key) != algo_rc.get(key):
            raise RunnerError(
                f"score centering requires actor_rollout_ref.actor.policy_loss.rollout_correction.{key} "
                f"to match algorithm.rollout_correction.{key}."
            )
    if actor.get("strategy") not in ("fsdp", "fsdp2", "veomni", "megatron"):
        raise RunnerError("score centering requires actor_rollout_ref.actor.strategy=fsdp, fsdp2, veomni or megatron.")
    if rollout.get("name") not in ("vllm", "sglang"):
        raise RunnerError("score centering requires actor_rollout_ref.rollout.name to be vllm or sglang.")
    if (rollout.get("topk_log_probs") or 0) <= 0:
        raise RunnerError("score centering requires actor_rollout_ref.rollout.topk_log_probs > 0.")
    if (rollout.get("temperature") if rollout.get("temperature") is not None else 1.0) <= 0:
        raise RunnerError("score centering requires stochastic training rollouts with temperature > 0.")


def _validate_advantage_config(cfg: dict[str, Any]) -> None:
    """Fail-fast compose-time validation of gate5b advantage/budget settings."""
    gate5b_cfg = cfg.get("gate5b")
    if not isinstance(gate5b_cfg, dict):
        raise RunnerError(
            "gate5b fail-closed: composed config missing root gate5b mapping; "
            "cannot validate advantage config"
        )
    mode_raw = gate5b_cfg.get("advantage_mode", "gvpo_taca")
    mode = str(mode_raw).strip().lower() if mode_raw is not None else ""
    if mode not in {"gvpo_taca", "group_centered", "grpo_std"}:
        raise RunnerError(
            f"gate5b fail-closed: unsupported gate5b.advantage_mode={mode_raw!r}; "
            "expected 'gvpo_taca', 'group_centered', or 'grpo_std'"
        )
    numeric_defaults = {"b_exec": 0.20, "c_hard": 0.25, "b_max": 0.0}
    for key, default in numeric_defaults.items():
        raw = gate5b_cfg.get(key, default)
        if raw is None or isinstance(raw, bool):
            raise RunnerError(
                f"gate5b fail-closed: gate5b.{key} must be a finite number >= 0, got {raw!r}"
            )
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise RunnerError(
                f"gate5b fail-closed: gate5b.{key} must be numeric, got {raw!r}"
            ) from exc
        if not math.isfinite(val) or val < 0.0:
            raise RunnerError(
                f"gate5b fail-closed: gate5b.{key} must be finite and >= 0, got {raw!r}"
            )
    raw_clip = gate5b_cfg.get("a_clip", 2.5)
    if raw_clip is None or isinstance(raw_clip, bool):
        raise RunnerError(f"gate5b fail-closed: gate5b.a_clip must be > 0, got {raw_clip!r}")
    try:
        clip_val = float(raw_clip)
    except (TypeError, ValueError) as exc:
        raise RunnerError(
            f"gate5b fail-closed: gate5b.a_clip must be numeric, got {raw_clip!r}"
        ) from exc
    if not math.isfinite(clip_val) or clip_val <= 0.0:
        raise RunnerError(f"gate5b fail-closed: gate5b.a_clip must be > 0, got {raw_clip!r}")
    raw_b_exec_enabled = gate5b_cfg.get("b_exec_enabled", True)
    if not isinstance(raw_b_exec_enabled, bool):
        raise RunnerError(
            f"gate5b fail-closed: gate5b.b_exec_enabled must be bool, got {raw_b_exec_enabled!r}"
        )
    raw_match_protect_alpha = gate5b_cfg.get("match_protect_alpha", 0.0)
    if raw_match_protect_alpha is None or isinstance(raw_match_protect_alpha, bool):
        raise RunnerError(
            "gate5b fail-closed: gate5b.match_protect_alpha must be a finite float in [0.0, 0.85], "
            f"got {raw_match_protect_alpha!r}"
        )
    try:
        match_protect_alpha_val = float(raw_match_protect_alpha)
    except (TypeError, ValueError) as exc:
        raise RunnerError(
            "gate5b fail-closed: gate5b.match_protect_alpha must be numeric, "
            f"got {raw_match_protect_alpha!r}"
        ) from exc
    if not math.isfinite(match_protect_alpha_val) or not (0.0 <= match_protect_alpha_val <= 0.85):
        raise RunnerError(
            "gate5b fail-closed: gate5b.match_protect_alpha must be finite and in [0.0, 0.85], "
            f"got {raw_match_protect_alpha!r}"
        )
    raw_match_protect_min_k = gate5b_cfg.get("match_protect_min_k", 2)
    if (
        isinstance(raw_match_protect_min_k, bool)
        or not isinstance(raw_match_protect_min_k, int)
        or raw_match_protect_min_k < 1
    ):
        raise RunnerError(
            "gate5b fail-closed: gate5b.match_protect_min_k must be a positive integer >= 1, "
            f"got {raw_match_protect_min_k!r}"
        )
    raw_match_protect_redistrib_cap = gate5b_cfg.get("match_protect_redistrib_cap", 0.0)
    if raw_match_protect_redistrib_cap is None or isinstance(
        raw_match_protect_redistrib_cap, bool
    ):
        raise RunnerError(
            "gate5b fail-closed: gate5b.match_protect_redistrib_cap must be a finite float in "
            f"[0.0, 2.0], got {raw_match_protect_redistrib_cap!r}"
        )
    try:
        match_protect_redistrib_cap_val = float(raw_match_protect_redistrib_cap)
    except (TypeError, ValueError) as exc:
        raise RunnerError(
            "gate5b fail-closed: gate5b.match_protect_redistrib_cap must be numeric, "
            f"got {raw_match_protect_redistrib_cap!r}"
        ) from exc
    if not math.isfinite(match_protect_redistrib_cap_val) or not (
        0.0 <= match_protect_redistrib_cap_val <= 2.0
    ):
        raise RunnerError(
            "gate5b fail-closed: gate5b.match_protect_redistrib_cap must be finite and in "
            f"[0.0, 2.0], got {raw_match_protect_redistrib_cap!r}"
        )
    raw_boundary_adv_weight = gate5b_cfg.get("boundary_adv_weight", 1.0)
    if raw_boundary_adv_weight is None or isinstance(raw_boundary_adv_weight, bool):
        raise RunnerError(
            "gate5b fail-closed: gate5b.boundary_adv_weight must be a finite float in [0.0, 1.0], "
            f"got {raw_boundary_adv_weight!r}"
        )
    try:
        boundary_adv_weight_val = float(raw_boundary_adv_weight)
    except (TypeError, ValueError) as exc:
        raise RunnerError(
            "gate5b fail-closed: gate5b.boundary_adv_weight must be numeric, "
            f"got {raw_boundary_adv_weight!r}"
        ) from exc
    if not math.isfinite(boundary_adv_weight_val) or not (0.0 <= boundary_adv_weight_val <= 1.0):
        raise RunnerError(
            "gate5b fail-closed: gate5b.boundary_adv_weight must be finite and in [0.0, 1.0], "
            f"got {raw_boundary_adv_weight!r}"
        )

    def _taca_v3_bounded_float(name: str, default: float, lo: float, hi: float) -> float:
        raw = gate5b_cfg.get(name, default)
        if raw is None or isinstance(raw, bool):
            raise RunnerError(
                f"gate5b fail-closed: gate5b.{name} must be a finite number in [{lo}, {hi}], "
                f"got {raw!r}"
            )
        try:
            parsed = float(raw)
        except (TypeError, ValueError) as exc:
            raise RunnerError(
                f"gate5b fail-closed: gate5b.{name} must be numeric, got {raw!r}"
            ) from exc
        if not math.isfinite(parsed) or parsed < lo or parsed > hi:
            raise RunnerError(
                f"gate5b fail-closed: gate5b.{name} must be finite and in [{lo}, {hi}], "
                f"got {raw!r}"
            )
        return parsed

    taca_v3_strength_val = _taca_v3_bounded_float("taca_v3_strength", 0.0, 0.0, 3.0)
    taca_v3_text_weight_val = _taca_v3_bounded_float("taca_v3_text_weight", 1.0, 0.1, 1.0)
    zv_fault_budget_ratio_val = _taca_v3_bounded_float("zv_fault_budget_ratio", 0.0, 0.0, 0.20)
    zv_fault_c_zv_val = _taca_v3_bounded_float("zv_fault_c_zv", 0.15, 0.0, 0.50)
    if zv_fault_budget_ratio_val > 0.0 and zv_fault_c_zv_val <= 0.0:
        raise RunnerError(
            "gate5b fail-closed: zv_fault_budget_ratio>0 requires zv_fault_c_zv>0 "
            f"(got ratio={zv_fault_budget_ratio_val}, zv_fault_c_zv={zv_fault_c_zv_val})"
        )
    c_hard_val = float(gate5b_cfg.get("c_hard", 0.25))
    b_max_val = float(gate5b_cfg.get("b_max", 0.0))
    if taca_v3_strength_val > 0.0 or zv_fault_budget_ratio_val > 0.0:
        if mode != "gvpo_taca":
            raise RunnerError(
                "gate5b fail-closed: taca_v3_strength>0 or zv_fault_budget_ratio>0 requires "
                f"gate5b.advantage_mode='gvpo_taca', got {mode_raw!r} (group_centered would "
                "silently ignore them)"
            )
        if match_protect_redistrib_cap_val > 0.0:
            raise RunnerError(
                "gate5b fail-closed: gate5b.match_protect_redistrib_cap>0 cannot be combined "
                "with taca_v3_strength>0 or zv_fault_budget_ratio>0"
            )
    if taca_v3_strength_val > 0.0:
        if (
            match_protect_alpha_val > 0.0
            or c_hard_val > 0.0
            or bool(raw_b_exec_enabled)
            or b_max_val > 0.0
        ):
            raise RunnerError(
                "gate5b fail-closed: taca_v3_strength>0 requires legacy TACA-v1/v2 switches "
                "disabled: match_protect_alpha=0.0, c_hard=0.0, b_exec_enabled=false, b_max=0.0; "
                f"got alpha={match_protect_alpha_val}, c_hard={c_hard_val}, "
                f"b_exec_enabled={raw_b_exec_enabled}, b_max={b_max_val}"
            )
    if zv_fault_budget_ratio_val > 0.0:
        if c_hard_val > 0.0 or bool(raw_b_exec_enabled):
            raise RunnerError(
                "gate5b fail-closed: zv_fault_budget_ratio>0 requires c_hard=0.0 and "
                f"b_exec_enabled=false; got c_hard={c_hard_val}, b_exec_enabled={raw_b_exec_enabled}"
            )
        algorithm_cfg = cfg.get("algorithm")
        filter_groups_cfg = (
            algorithm_cfg.get("filter_groups") if isinstance(algorithm_cfg, dict) else None
        )
        if (
            isinstance(filter_groups_cfg, dict)
            and filter_groups_cfg.get("enable") is True
            and str(filter_groups_cfg.get("metric", "")).strip().lower() == "r_task"
        ):
            raise RunnerError(
                "gate5b fail-closed: zv_fault_budget_ratio>0 conflicts with "
                "algorithm.filter_groups.enable=true & metric='r_task' (upstream deletion of "
                "0/8 zero-var groups would silently disable the zero-var fault budget)"
            )

    raw_skip_strict_zero = gate5b_cfg.get("skip_strict_zero_actor_update", True)
    if not isinstance(raw_skip_strict_zero, bool):
        raise RunnerError(
            "gate5b fail-closed: gate5b.skip_strict_zero_actor_update must be bool, "
            f"got {raw_skip_strict_zero!r}"
        )
    raw_mtpt = gate5b_cfg.get("max_tokens_per_turn", 512)
    if raw_mtpt is None or isinstance(raw_mtpt, bool):
        raise RunnerError(
            f"gate5b fail-closed: gate5b.max_tokens_per_turn must be > 0, got {raw_mtpt!r}"
        )
    try:
        mtpt_val = float(raw_mtpt)
        mtpt = int(mtpt_val)
        if not math.isfinite(mtpt_val) or mtpt_val != float(mtpt):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise RunnerError(
            f"gate5b fail-closed: gate5b.max_tokens_per_turn must be a positive integer, "
            f"got {raw_mtpt!r}"
        ) from exc
    if mtpt <= 0:
        raise RunnerError(
            f"gate5b fail-closed: gate5b.max_tokens_per_turn must be > 0, got {raw_mtpt!r}"
        )


validate_advantage_config = _validate_advantage_config


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (overlay or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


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
    for opt_rc_field in ("turn_ratio_mode", "cispo_granularity"):
        if opt_rc_field in gate5b_cfg and gate5b_cfg.get(opt_rc_field) is not None:
            rc[opt_rc_field] = gate5b_cfg[opt_rc_field]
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
    convert them to prompt JSONL first (or use a pre-built pool JSONL) and keep
    the source frozen CSV SHA256 in meta.  Missing local files are rejected at
    compose time instead of failing later inside Ray workers.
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
                    "convert to prompt JSONL first or use a pre-built pool JSONL/parquet "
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
    verl_dir = Path(verl_dir).resolve()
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
    # Sync actor.optim.total_training_steps with actual optimizer step count:
    # separate_async calls _update_actor parameter_sync_step times per global_step.
    if "actor_rollout_ref.actor.optim.total_training_steps" not in overrides_dict:
        tr_cfg = resolved.get("trainer") if isinstance(resolved.get("trainer"), dict) else {}
        v1_cfg = tr_cfg.get("v1") if isinstance(tr_cfg.get("v1"), dict) else {}
        t_mode = str(v1_cfg.get("trainer_mode") or "").strip().lower()
        t_steps = tr_cfg.get("total_training_steps")
        if isinstance(t_steps, int) and not isinstance(t_steps, bool) and t_steps > 0:
            sync_mult = 1
            if t_mode == "separate_async":
                sep_cfg = v1_cfg.get("separate_async") if isinstance(v1_cfg.get("separate_async"), dict) else {}
                raw_sync = sep_cfg.get("parameter_sync_step", 1)
                if isinstance(raw_sync, int) and not isinstance(raw_sync, bool) and raw_sync > 0:
                    sync_mult = raw_sync
            if "trainer.total_training_steps" in overrides_dict or sync_mult > 1:
                arr_cfg = resolved.get("actor_rollout_ref")
                if isinstance(arr_cfg, dict) and isinstance(arr_cfg.get("actor"), dict):
                    optim_cfg = arr_cfg["actor"].get("optim")
                    if isinstance(optim_cfg, dict):
                        optim_cfg["total_training_steps"] = int(t_steps) * int(sync_mult)
    _validate_advantage_config(resolved)
    from . import rsc_tis

    try:
        loss_mode = rsc_tis.resolve_loss_mode(resolved)
        rsc_tis._assert_arm_matches_rollout_correction(resolved, loss_mode)
    except (ValueError, RuntimeError) as exc:
        raise RunnerError(str(exc)) from exc
    _validate_verl_score_centering_mirror(resolved)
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
