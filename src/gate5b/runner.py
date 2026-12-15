"""Compatibility facade for split gate5b runner modules.

All behavior lives in ``runner_runtime``, ``runner_config``, ``runner_manifest``,
and ``runner_pool_export``; this module preserves the historical
``gate5b.runner`` import surface.
"""

from __future__ import annotations

from .runner_config import (
    ALLOWED_DATA_FILE_SUFFIXES,
    _RC_ALL_TYPED_FIELDS,
    _RC_COMMON_MANIFEST_FIELDS,
    _RC_FIELD_TO_GATE5B,
    _RC_TYPED_FIELDS_BY_LOSS_MODE,
    _SEED_PATHS,
    _apply_overrides_plain,
    _explicit_lookup,
    _is_local_model_path_shape,
    _local_model_dir_exists,
    _mirror_rollout_correction,
    _resolve_existing_repo_path,
    _resolve_init_model_resolution,
    _resolve_seed_resolution,
    compose_verl_config,
    deep_merge,
    load_recipe_config,
    validate_data_file_paths,
)
from .runner_manifest import _manifest_rollout_correction, write_run_manifest
from .runner_pool_export import (
    _load_jsonl_rows,
    _row_task_text,
    _sibling_source_csv_sha256,
    export_pool_to_verl_jsonl,
    normalize_pool_row_to_verl,
)
from .runner_runtime import (
    MODEL_HF_ID,
    REPO_ROOT,
    RunnerError,
    _is_local_model_dir,
    build_main_ppo_cmd,
    build_runtime_env,
    find_verl_dir,
    load_yaml,
    local_model_candidates,
    resolve_model_path_info,
    run_logged_command,
    subprocess_env,
)
