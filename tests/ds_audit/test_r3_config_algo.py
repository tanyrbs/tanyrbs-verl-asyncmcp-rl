"""Round 3 DS audit tests: config/environment reproducibility (M5) + algorithm/patch consistency (M6)."""

from __future__ import annotations

import ast
import copy
import inspect
import json
import math
import os
import subprocess
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
for extra_path in (ROOT / "src", ROOT / "scripts"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from gate5b import p0_contracts, runner as gate5b_runner  # noqa: E402
from gate5b import rsc_tis  # noqa: E402
from gate5b.rsc_tis import (  # noqa: E402
    LOCKED_L_NORM,
    compute_rsc_tis_loss,
    mount_support_guarded_kl,
    resolve_effective_lag,
    resolve_sfc_beta_0,
    sfc_effective_beta,
    support_kl_in,
)
from gate5b.env_adapter import sha256_file  # noqa: E402
import bootstrap_repro_env as repro_env  # noqa: E402
import drive_upload_bundle as drive_bundle  # noqa: E402
import validate_verl_patch as patch_validator  # noqa: E402

COLAB = ROOT / "configs" / "gate5b_colab.yaml"
AUTODL = ROOT / "configs" / "gate5b_autodl.yaml"
ASYNC_PROD = ROOT / "configs" / "gate5b_async_prod.yaml"
COLOCATE_ASYNC = ROOT / "configs" / "gate5b_colocate_async.yaml"
LOCK_PATH = ROOT / "docs" / "audit" / "environment.lock"

HW_WHITELIST_6 = {
    "trainer.n_gpus_per_node",
    "actor_rollout_ref.actor.fsdp_config.fsdp_size",
    "data.train_batch_size",
    "actor_rollout_ref.actor.ppo_mini_batch_size",
    "trainer.experiment_name",
    "trainer.default_local_dir",
}


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in d.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(_flatten(value, dotted))
        else:
            out[dotted] = value
    return out


def _get(d: dict[str, Any], dotted: str) -> Any:
    node: Any = d
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def _fake_verl(root: Path) -> Path:
    cfg_dir = root / "verl" / "trainer" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "ppo_trainer.yaml").write_text("defaults: []\nseed: 42\n", encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# M5: config & environment reproducibility
# ---------------------------------------------------------------------------


def test_compose_verl_config_rejects_raw_csv_fail_closed(tmp_path: Path) -> None:
    fake_verl = _fake_verl(tmp_path / "fake_verl")
    train_jsonl = tmp_path / "gate5b_prompts.jsonl"
    val_jsonl = tmp_path / "val_prompts.jsonl"
    train_jsonl.write_text("{}\n", encoding="utf-8")
    val_jsonl.write_text("{}\n", encoding="utf-8")

    composed = gate5b_runner.compose_verl_config(
        fake_verl,
        COLAB,
        tmp_path / "out_ok",
        {"data.train_files": str(train_jsonl), "data.val_files": str(val_jsonl)},
    )
    cfg = yaml.safe_load(composed.read_text(encoding="utf-8"))
    assert cfg["data"]["train_files"] == str(train_jsonl)
    assert cfg["data"]["val_files"] == str(val_jsonl)
    assert str(cfg["data"]["train_files"]).endswith(".jsonl")

    # Raw CSV overrides must fail closed for train_files and val_files (str or list).
    for key in ("data.train_files", "data.val_files"):
        overrides = {
            "data.train_files": str(train_jsonl),
            "data.val_files": str(val_jsonl),
        }
        overrides[key] = str(ROOT / "data" / "frozen" / "awm_train_candidates.csv")
        with pytest.raises(gate5b_runner.RunnerError, match="raw \\.csv path forbidden"):
            gate5b_runner.compose_verl_config(fake_verl, COLAB, tmp_path / f"out_bad_{key}", overrides)
    with pytest.raises(gate5b_runner.RunnerError, match="raw \\.csv path forbidden"):
        gate5b_runner.compose_verl_config(
            fake_verl,
            COLAB,
            tmp_path / "out_bad_list",
            {
                "data.train_files": [str(train_jsonl), str(ROOT / "data" / "frozen" / "awm_unseen_250.csv")],
                "data.val_files": str(val_jsonl),
            },
        )
    with pytest.raises(gate5b_runner.RunnerError, match="must end with"):
        gate5b_runner.compose_verl_config(
            fake_verl,
            COLAB,
            tmp_path / "out_bad_ext",
            {"data.train_files": str(tmp_path / "raw.json"), "data.val_files": str(val_jsonl)},
        )
    # An overlay that itself ships a raw CSV path without override fails closed.
    bad_overlay = copy.deepcopy(_load(COLAB))
    bad_overlay["data"]["train_files"] = "data/frozen/awm_train_candidates.csv"
    bad_overlay_path = tmp_path / "bad_overlay.yaml"
    bad_overlay_path.write_text(yaml.safe_dump(bad_overlay), encoding="utf-8")
    with pytest.raises(gate5b_runner.RunnerError, match="raw \\.csv path forbidden"):
        gate5b_runner.compose_verl_config(fake_verl, bad_overlay_path, tmp_path / "out_bad_overlay", {})

    # Every shipped Gate 5b overlay uses converted JSONL/parquet paths only.
    for cfg_path in (COLAB, AUTODL, ASYNC_PROD, COLOCATE_ASYNC):
        loaded = _load(cfg_path)
        for key in ("train_files", "val_files"):
            raw = _get(loaded, f"data.{key}")
            values = raw if isinstance(raw, list) else [raw]
            assert values
            for val in values:
                suffix = Path(str(val)).suffix.lower()
                assert suffix in (".jsonl", ".parquet"), (cfg_path, key, val)
                assert suffix != ".csv"

    # prepare_gate5b_prompt_jsonl produces JSONL with frozen source CSV SHA256 provenance.
    info = gate5b_runner.prepare_gate5b_prompt_jsonl(tmp_path / "prepared", limit=2)
    assert str(info["path"]).endswith(".jsonl")
    assert info["source_sha256"] == "f590c2650e5dfb534837b29d9e0a07a4a8397e08df3bb74745700d51af158e89"
    assert Path(info["path"]).exists()


def test_resolve_model_path_priority_and_local_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GATE5B_MODEL_PATH", raising=False)
    # 1) explicit --model-path always wins.
    explicit_dir = tmp_path / "explicit_model"
    info = gate5b_runner.resolve_model_path_info(str(explicit_dir))
    assert info["model_path"] == str(explicit_dir)
    assert info["model_path_source"] == "explicit"
    assert info["model_path_is_local"] is False
    explicit_dir.mkdir()
    info_local = gate5b_runner.resolve_model_path_info(str(explicit_dir))
    assert info_local["model_path_source"] == "explicit"
    assert info_local["model_path_is_local"] is True
    assert gate5b_runner.resolve_model_path(str(explicit_dir)) == str(explicit_dir)

    # 2) GATE5B_MODEL_PATH env beats local candidates.
    env_dir = tmp_path / "env_model"
    env_dir.mkdir()
    local_cand = tmp_path / "local_cache_candidate"
    local_cand.mkdir()
    monkeypatch.setattr(gate5b_runner, "local_model_candidates", lambda: [local_cand])
    monkeypatch.setenv("GATE5B_MODEL_PATH", str(env_dir))
    env_info = gate5b_runner.resolve_model_path_info()
    assert env_info["model_path"] == str(env_dir)
    assert env_info["model_path_source"] == "env:GATE5B_MODEL_PATH"
    assert env_info["model_path_is_local"] is True
    monkeypatch.delenv("GATE5B_MODEL_PATH", raising=False)

    # 3) local cache candidate beats HF id; local detection reflects directory existence.
    local_info = gate5b_runner.resolve_model_path_info()
    assert local_info["model_path"] == str(local_cand)
    assert local_info["model_path_source"] == "local_cache"
    assert local_info["model_path_is_local"] is True

    monkeypatch.setattr(gate5b_runner, "local_model_candidates", lambda: [tmp_path / "missing_model_dir"])
    missing_info = gate5b_runner.resolve_model_path_info()
    assert missing_info["model_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert missing_info["model_path_source"] == "hf_id"
    assert missing_info["model_path_is_local"] is False
    assert gate5b_runner.resolve_model_path() == "Qwen/Qwen3-4B-Instruct-2507"

    # Known default cache candidates include hf_cache and Drive cache paths.
    monkeypatch.undo()
    default_candidates = [str(p).replace("\\", "/") for p in gate5b_runner.local_model_candidates()]
    assert any(p.endswith("hf_cache/Qwen3-4B-Instruct-2507") for p in default_candidates)
    assert any(
        "/content/drive/MyDrive/AsyncMCP-RL/hf_cache/Qwen3-4B-Instruct-2507" in p
        for p in default_candidates
    )


def test_async_prod_and_colocate_overlays_contract_invariants() -> None:
    prod = _load(ASYNC_PROD)
    colocate = _load(COLOCATE_ASYNC)
    for name, cfg in (("colab", _load(COLAB)), ("autodl", _load(AUTODL)), ("async_prod", prod), ("colocate_async", colocate)):
        report = p0_contracts.validate_gate5b_locked_config(cfg, context=name)
        assert report["ok"] is True and report["verified"] is True
        assert report["locked_l_norm"] == 512.0
        assert report["num_checks"] > 80

    # colab vs autodl hardware-only diff stays exactly the locked 6 keys.
    f_colab, f_autodl = _flatten(_load(COLAB)), _flatten(_load(AUTODL))
    assert set(f_colab) == set(f_autodl)
    diff_hw = {k for k in f_colab if f_colab[k] != f_autodl[k]}
    assert diff_hw == HW_WHITELIST_6
    for cfg in (_load(COLAB), _load(AUTODL)):
        assert float(_get(cfg, "gate5b.l_norm")) == 512.0

    # Production high-lag async overlay: 80 steps, 16x8, a ≈ 8-14, G=8, l_norm=512.
    assert _get(prod, "trainer.total_training_steps") == 80
    assert _get(prod, "actor_rollout_ref.actor.optim.total_training_steps") == 80
    assert _get(prod, "data.train_batch_size") == 16
    assert _get(prod, "actor_rollout_ref.actor.ppo_mini_batch_size") == 16
    assert _get(prod, "actor_rollout_ref.rollout.n") == 8
    assert _get(prod, "gate5b.n_prompts") == 16
    assert _get(prod, "gate5b.group_size") == 8
    assert _get(prod, "data.seed") == 2026
    assert _get(prod, "actor_rollout_ref.rollout.seed") == 2026
    assert _get(prod, "data.max_prompt_length") == 4096
    assert _get(prod, "actor_rollout_ref.rollout.max_model_len") == 8192
    assert _get(prod, "gate5b.target_staleness_min") == 8
    assert _get(prod, "gate5b.target_staleness_max") == 14
    assert _get(prod, "gate5b.max_off_policy_threshold") == 14
    assert _get(prod, "trainer.v1.sampler.max_off_policy_threshold") == 14
    assert _get(prod, "gate5b.trainer_mode") == "separate_async"
    assert _get(prod, "trainer.v1.trainer_mode") == "separate_async"
    assert _get(prod, "gate5b.rollout_vs_learner_separation") is True
    assert _get(prod, "gate5b.colocate_sleep_wake") is False
    assert _get(prod, "trainer.v1.separate_async.max_outstanding_batches") == 4
    assert _get(prod, "trainer.v1.separate_async.watermark_batches") == 2
    assert _get(prod, "trainer.v1.separate_async.parameter_sync_step") == 1
    assert _get(prod, "gate5b.max_outstanding_batches") == 4
    assert _get(prod, "gate5b.watermark_batches") == 2
    assert _get(prod, "gate5b.parameter_sync_step") == 1
    assert _get(prod, "gate5b.poll_interval") == pytest.approx(2.0)
    assert float(_get(prod, "gate5b.l_norm")) == 512.0
    assert _get(prod, "gate5b.b_exec_enabled") is False
    assert _get(prod, "gate5b.lr") == pytest.approx(1.0e-5)
    assert _get(prod, "gate5b.loss_mode") == "rsc_tis"
    assert _get(prod, "algorithm.filter_groups.metric") == "r_task"
    assert _get(prod, "actor_rollout_ref.model.lora.merge") is True
    assert _get(prod, "actor_rollout_ref.model.lora_rank") == 32
    assert _get(prod, "actor_rollout_ref.model.lora_alpha") == 32
    assert _get(prod, "actor_rollout_ref.actor.loss_agg_mode") == "seq-mean-token-sum-norm"

    presets = _get(prod, "gate5b.arm_presets")
    assert set(presets) == {"arm2b", "arm1", "arm2a"}
    assert presets["arm2b"]["loss_mode"] == "rsc_tis"
    assert presets["arm2b"]["beta"] == pytest.approx(0.01)
    assert presets["arm1"]["loss_mode"] == "dapo_tis"
    assert presets["arm1"]["clip_ratio_low"] == pytest.approx(0.20)
    assert presets["arm1"]["clip_ratio_high"] == pytest.approx(0.28)
    assert presets["arm2a"]["loss_mode"] == "sfc_kl"
    assert presets["arm2a"]["sfc_beta_0"] == pytest.approx(0.08)
    assert presets["arm2a"]["rollout_is"] is None
    assert all(float(p["l_norm"]) == 512.0 for p in presets.values())

    # Colocate async probe shares every locked invariant; differs only in colocate
    # sleep/wake + total_training_steps=20 (+ output labels).
    assert _get(colocate, "trainer.total_training_steps") == 20
    assert _get(colocate, "actor_rollout_ref.actor.optim.total_training_steps") == 20
    assert _get(colocate, "trainer.v1.trainer_mode") == "colocate_async"
    assert _get(colocate, "gate5b.trainer_mode") == "colocate_async"
    assert _get(colocate, "gate5b.rollout_vs_learner_separation") is False
    assert _get(colocate, "gate5b.colocate_sleep_wake") is True
    assert _get(colocate, "trainer.v1.colocate_async.watermark_batches") == 2
    f_prod, f_col = _flatten(prod), _flatten(colocate)
    assert set(f_prod) == set(f_col)
    diff = {k for k in f_prod if f_prod[k] != f_col[k]}
    allowed_diff = {
        "trainer.total_training_steps",
        "actor_rollout_ref.actor.optim.total_training_steps",
        "trainer.experiment_name",
        "trainer.default_local_dir",
        "trainer.v1.trainer_mode",
        "gate5b.trainer_mode",
        "gate5b.rollout_vs_learner_separation",
        "gate5b.colocate_sleep_wake",
    }
    assert diff <= allowed_diff, f"unexpected colocate_async diff: {sorted(diff - allowed_diff)}"
    assert {
        "trainer.total_training_steps",
        "actor_rollout_ref.actor.optim.total_training_steps",
        "trainer.v1.trainer_mode",
        "gate5b.trainer_mode",
        "gate5b.colocate_sleep_wake",
    } <= diff

    # Validator catches locked-contract violations fail-closed.
    bad_cases: list[tuple[str, Any, str]] = []
    c = copy.deepcopy(prod)
    c["actor_rollout_ref"]["rollout"]["top_k"] = 64
    bad_cases.append(("top_k", c, "top_k"))
    c = copy.deepcopy(prod)
    c["gate5b"]["l_norm"] = 2048
    bad_cases.append(("l_norm", c, "l_norm"))
    c = copy.deepcopy(prod)
    c["gate5b"]["b_exec_enabled"] = True
    bad_cases.append(("b_exec_enabled", c, "b_exec_enabled"))
    c = copy.deepcopy(prod)
    c["actor_rollout_ref"]["actor"]["optim"]["lr"] = 2.0e-5
    bad_cases.append(("lr", c, "optim.lr"))
    c = copy.deepcopy(prod)
    c["data"]["train_files"] = "data/frozen/awm_train_candidates.csv"
    bad_cases.append(("csv", c, "raw .csv"))
    for name, bad_cfg, needle in bad_cases:
        with pytest.raises(p0_contracts.Gate5bContractError) as exc_info:
            p0_contracts.validate_gate5b_locked_config(bad_cfg, context=name)
        assert needle in str(exc_info.value)


def test_bootstrap_repro_env_lock_refusal_install_commands_and_patch_validator(tmp_path: Path) -> None:
    lock = repro_env.load_repro_env_lock()
    raw_lock = tomllib.loads(LOCK_PATH.read_text(encoding="utf-8"))
    assert lock["git_commits"]["verl"] == raw_lock["git_commits"]["verl_commit"]
    assert lock["git_commits"]["openenv"] == raw_lock["git_commits"]["openenv_commit"]
    assert lock["lock_sha256"] == sha256_file(LOCK_PATH)
    verl_pkgs = lock["profiles"]["verl"]["packages"]
    assert verl_pkgs["torch"] == raw_lock["packages_verl_venv"]["torch"]
    assert verl_pkgs["vllm"] == raw_lock["packages_verl_venv"]["vllm_installed_verified"]
    assert verl_pkgs["peft"] == raw_lock["packages_verl_venv"]["peft"]
    assert verl_pkgs["transformers"] == raw_lock["packages_verl_venv"]["transformers"]
    assert verl_pkgs["ray"] == raw_lock["packages_verl_venv"]["ray"]
    assert verl_pkgs["flash-attn"] == raw_lock["packages_verl_venv"]["flash_attn"]
    openenv_pkgs = lock["profiles"]["openenv"]["packages"]
    assert openenv_pkgs["mcp"] == raw_lock["packages_openenv_venv"]["mcp"]
    assert openenv_pkgs["fastmcp"] == raw_lock["packages_openenv_venv"]["fastmcp"]
    assert openenv_pkgs["fastapi-mcp"] == raw_lock["packages_openenv_venv"]["fastapi_mcp"]
    assert openenv_pkgs["sqlalchemy"] == raw_lock["packages_openenv_venv"]["sqlalchemy"]
    bfcl_pkgs = lock["profiles"]["bfcl"]["packages"]
    assert bfcl_pkgs["bfcl-eval"] == raw_lock["packages_bfcl_venv"]["bfcl_eval"]
    assert bfcl_pkgs["transformers"] == raw_lock["packages_bfcl_venv"]["transformers"]

    # --print-install-commands renders pinned commits + versions from the lockfile only.
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "bootstrap_repro_env.py"), "--print-install-commands"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert lock["git_commits"]["verl"] in out
    assert lock["git_commits"]["openenv"] in out
    assert "git clone" in out and "checkout --detach" in out
    for profile_name, profile in lock["profiles"].items():
        assert f"[profile: {profile_name}]" in out
        for pkg, version in profile["packages"].items():
            assert f"{pkg}=={version}" in out, (profile_name, pkg, version)
    assert "C:\\" not in out and "AppData" not in out

    # Mutating the lockfile changes generated commands (single source of truth, no drift).
    altered_lock = tmp_path / "altered.lock"
    lock_text = LOCK_PATH.read_text(encoding="utf-8")
    old_vllm = raw_lock["packages_verl_venv"]["vllm_installed_verified"]
    altered_lock.write_text(
        lock_text.replace(f'vllm_installed_verified = "{old_vllm}"', 'vllm_installed_verified = "9.9.9"'),
        encoding="utf-8",
    )
    altered = repro_env.load_repro_env_lock(altered_lock)
    assert altered["profiles"]["verl"]["packages"]["vllm"] == "9.9.9"
    altered_cmd = repro_env.render_install_commands(altered)
    assert "vllm==9.9.9" in altered_cmd and f"vllm=={old_vllm}" not in altered_cmd

    # --check-env emits JSON report against all 3 locked profiles and exit code 0/1.
    check_proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "bootstrap_repro_env.py"), "--check-env"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert check_proc.returncode in (0, 1), check_proc.stderr
    report = json.loads(check_proc.stdout)
    assert report["lock_sha256"] == sha256_file(LOCK_PATH)
    assert report["profiles_selected"] == ["verl", "openenv", "bfcl"]
    assert set(report["profiles"]) == {"verl", "openenv", "bfcl"}
    for profile_name in ("verl", "openenv", "bfcl"):
        prof = report["profiles"][profile_name]
        assert prof["python_expected"] == str(raw_lock[f"packages_{profile_name}_venv"]["python"])
        assert prof["ok"] is False or prof["ok"] is True
    assert report["profiles"]["verl"]["packages"]["vllm"]["expected"] == old_vllm
    assert check_proc.returncode == (0 if report["ok"] else 1)

    # Deterministic positive/negative check via query_fn injection.
    good_pkgs = {
        name: ver for name, ver in lock["profiles"]["verl"]["packages"].items()
    }
    report_good = repro_env.check_current_env(
        "verl",
        lock=lock,
        python_version=lock["profiles"]["verl"]["python"],
        query_fn=lambda name: good_pkgs.get(name),
    )
    assert report_good["ok"] is True
    report_bad = repro_env.check_current_env(
        "verl",
        lock=lock,
        python_version=lock["profiles"]["verl"]["python"],
        query_fn=lambda name: "0.0.0" if name == "vllm" else good_pkgs.get(name),
    )
    assert report_bad["ok"] is False
    assert report_bad["profiles"]["verl"]["packages"]["vllm"]["status"] == "mismatch"

    # Ensure-* fails closed inside the repository root (no clone/write attempted).
    forbidden_verl = ROOT / "forbidden_verl_checkout_r3"
    assert not forbidden_verl.exists()
    with pytest.raises(repro_env.ContractViolationError, match="inside repo root"):
        repro_env.ensure_verl_readonly(forbidden_verl)
    proc_in_repo = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "bootstrap_repro_env.py"),
            "--ensure-verl-readonly",
            str(forbidden_verl),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_in_repo.returncode == 2
    assert "inside repo root" in (proc_in_repo.stdout + proc_in_repo.stderr)
    assert not forbidden_verl.exists()
    forbidden_openenv = ROOT / "forbidden_openenv_checkout_r3"
    assert not forbidden_openenv.exists()
    with pytest.raises(repro_env.ContractViolationError, match="inside repo root"):
        repro_env.ensure_openenv_readonly(forbidden_openenv)
    proc_openenv = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "bootstrap_repro_env.py"),
            "--ensure-openenv-readonly",
            str(forbidden_openenv),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_openenv.returncode == 2
    assert not forbidden_openenv.exists()
    # Existing non-git destination fails closed without touching it.
    non_git = tmp_path / "not_a_git_checkout"
    non_git.mkdir()
    with pytest.raises(repro_env.ContractViolationError, match="not a git checkout"):
        repro_env.ensure_openenv_readonly(non_git)

    # validate_verl_patch.py: fail-closed exit 2 without target env, lock cross-check,
    # structure mode works, in-repo auto-checkout refused.
    clean_env = {k: v for k, v in os.environ.items() if k != "VERL_DIR"}
    no_args = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_verl_patch.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=clean_env,
    )
    assert no_args.returncode == 2
    assert "PENDING_VERL_9CD40AA_TARGET_ENV" in (no_args.stdout + no_args.stderr)
    structure = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_verl_patch.py"), "--check-structure", "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=clean_env,
    )
    assert structure.returncode == 0, structure.stderr
    structure_json = json.loads(structure.stdout)
    assert structure_json["status"] == "PATCH_STRUCTURE_CHECK: PASS"
    assert structure_json["lock_check"]["checked"] is True
    assert set(structure_json["lock_check"]["matched_paths"]) == {
        "verl/trainer/ppo/score_centering.py",
        "verl/experimental/agent_loop/agent_loop.py",
    }
    auto_in_repo = ROOT / "forbidden_auto_checkout_r3"
    auto_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "validate_verl_patch.py"),
            "--auto-checkout-dir",
            str(auto_in_repo),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=clean_env,
    )
    assert auto_proc.returncode != 0
    assert "inside repo root" in (auto_proc.stdout + auto_proc.stderr)
    assert not auto_in_repo.exists()
    # Pre-image hashes match environment.lock entries where present.
    for rel in ("verl/trainer/ppo/score_centering.py", "verl/experimental/agent_loop/agent_loop.py"):
        assert patch_validator.EXPECTED_PREIMAGE_SHA256[rel] == raw_lock["verl_file_hashes"][rel]["sha256"]

    # Drive bundle lists include new reproducibility assets.
    gate5b_rels = set(drive_bundle.GATE5B_BUNDLE_RELPATHS)
    assert {
        "configs/gate5b_async_prod.yaml",
        "configs/gate5b_colocate_async.yaml",
        "scripts/bootstrap_repro_env.py",
        "tests/ds_audit/test_r3_config_algo.py",
        "docs/audit/environment.lock",
    } <= gate5b_rels
    step4_rels = set(drive_bundle.STEP4_DATA_BUNDLE_RELPATHS)
    assert {"scripts/bootstrap_repro_env.py", "docs/audit/environment.lock"} <= step4_rels

    # Zero hardcoded machine/temp verl checkout paths in src/scripts/configs/tests.
    forbidden_verl_checkout_tmp = "verl" + "-9cd40aa-" + "readonly"
    forbidden_patterns = [
        "238" + "99",
        "App" + "Data" + "\\Local\\Temp",
        "App" + "Data" + "/Local/Temp",
        forbidden_verl_checkout_tmp,
        "%TEMP%" + "\\" + forbidden_verl_checkout_tmp,
        "$env:TEMP" + "\\" + forbidden_verl_checkout_tmp,
    ]
    scanned = 0
    for root in (ROOT / "src", ROOT / "scripts", ROOT / "configs", ROOT / "tests"):
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() not in {".py", ".sh", ".yaml", ".yml", ".md", ".json", ".ini", ".txt"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            scanned += 1
            for pattern in forbidden_patterns:
                assert pattern.lower() not in text.lower(), f"hardcoded machine/temp path {pattern!r} in {path}"
    assert scanned > 10


# ---------------------------------------------------------------------------
# M6: exact forward KL (sc_d_kl_fwd_in) for sfc_kl & l_norm=512 unification
# ---------------------------------------------------------------------------


def _kl_fixture(n_rows: int = 3, V: int = 80, K: int = 64, seed: int = 17):
    head_ids = torch.arange(K, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    q_logits = torch.randn(n_rows, K - 1, generator=gen)
    q_support = torch.log_softmax(q_logits, dim=-1)
    q_lp = torch.cat([q_support, torch.full((n_rows, 1), float("-inf"))], dim=-1)
    return head_ids, q_lp


def test_sfc_forward_kl_exact_math_and_effective_lag_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(5)
    n_rows, V, K = 3, 80, 64
    head_ids, q_lp = _kl_fixture(n_rows=n_rows, V=V, K=K)
    logits = torch.randn(n_rows, V, generator=torch.Generator().manual_seed(99), requires_grad=True)
    full_lp = torch.log_softmax(logits.float(), dim=-1)
    train_head_lp = full_lp.gather(-1, head_ids.unsqueeze(0).expand(n_rows, -1))

    kl = support_kl_in(train_head_lp, q_lp)
    in_support = q_lp.isfinite()
    masked_train = train_head_lp.float().masked_fill(~in_support, float("-inf"))
    direct_lsm = torch.logsumexp(masked_train, dim=-1)
    direct_log_p_s = torch.log_softmax(masked_train, dim=-1)
    direct_sampler = q_lp.float().masked_fill(~in_support, float("-inf"))
    direct_log_q = torch.log_softmax(direct_sampler, dim=-1)
    direct_q = torch.where(in_support, direct_log_q.exp(), torch.zeros_like(direct_log_q))
    safe_log_q = torch.where(in_support, direct_log_q, torch.zeros_like(direct_log_q))
    safe_log_p = torch.where(in_support, direct_log_p_s, torch.zeros_like(direct_log_p_s))
    direct_d_kl_fwd = (direct_q * (safe_log_q - safe_log_p)).sum(dim=-1)
    assert torch.allclose(kl["d_kl_fwd_in"], direct_d_kl_fwd, atol=1e-6)
    assert torch.all(kl["d_kl_fwd_in"] >= -1e-6)
    assert torch.all(kl["d_kl_rev_in"] >= -1e-6)
    # Arm 2a exact total = D_KL(q || p^S) + (-log p(S)).
    direct_total = direct_d_kl_fwd + (-direct_lsm)
    assert torch.allclose(kl["d_kl_fwd_in"] + (-kl["log_support_mass"]), direct_total, atol=1e-6)
    # Non-zero gradient w.r.t. train logits (differentiable w.r.t. theta).
    d_fwd = kl["d_kl_fwd_in"].sum()
    d_fwd.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and logits.grad.abs().max() > 0

    # Zero iff q == p^S (exact renormalized support distribution).
    q_logits = torch.log_softmax(torch.randn(1, K - 1, generator=torch.Generator().manual_seed(23)), dim=-1)
    q_match = torch.cat([q_logits, torch.tensor([[float("-inf")]])], dim=-1)
    match_logits = torch.full((1, V), -60.0)
    match_logits[0, : K - 1] = q_logits[0]
    match_train_lp = torch.log_softmax(match_logits, dim=-1).gather(
        -1, torch.arange(K).unsqueeze(0)
    )
    kl_match = support_kl_in(match_train_lp, q_match)
    assert abs(float(kl_match["d_kl_fwd_in"].sum().item())) <= 1e-6
    assert abs(float(kl_match["d_kl_rev_in"].sum().item())) <= 1e-6

    # compute_rsc_tis_loss sfc_kl uses exact D_KL(q || p^S) - log p(S).
    sampled_ids = torch.tensor([1, 4, 7], dtype=torch.long)
    sampler_sampled_lp = torch.stack([q_lp[i, sampled_ids[i]] for i in range(n_rows)])
    advantages = torch.tensor([1.0, -1.0, 0.5])
    mask = torch.ones(n_rows, dtype=torch.bool)
    beta = 0.08
    logits2 = logits.detach().clone().requires_grad_(True)
    (pg_comp, kl_comp), stats = compute_rsc_tis_loss(
        logits2,
        sampled_ids=sampled_ids,
        sampler_sampled_lp=sampler_sampled_lp,
        sampler_head_ids=head_ids.unsqueeze(0).expand(n_rows, -1),
        sampler_head_lp=q_lp,
        support_complete=torch.ones(n_rows, dtype=torch.bool),
        response_mask=mask,
        advantages=advantages,
        mode="sfc_kl",
        beta=beta,
        l_norm=512.0,
        return_components=True,
    )
    assert stats["l_norm"] == 512.0
    assert stats["d_kl_fwd_in"] == pytest.approx(float(direct_d_kl_fwd.mean().item()), abs=1e-5)
    assert stats["d_kl_fwd_total"] == pytest.approx(float(direct_total.mean().item()), abs=1e-5)
    assert float((kl_comp * 512.0 / beta).item()) == pytest.approx(
        float(direct_total.sum().item()), abs=1e-5
    )
    assert torch.isfinite(pg_comp) and torch.isfinite(kl_comp)

    # Effective-lag schedule beta_t = 1[e_t >= 1] * beta_0 / sqrt(e_t).
    assert sfc_effective_beta(0.0, 0.08) == 0.0
    assert sfc_effective_beta(1.0, 0.08) == pytest.approx(0.08)
    assert sfc_effective_beta(4.0, 0.08) == pytest.approx(0.04)
    cfg = {"gate5b": {"sfc_beta_0": 0.16, "effective_lag": 4.0}}
    assert resolve_sfc_beta_0(cfg) == pytest.approx(0.16)
    assert resolve_effective_lag(cfg) == pytest.approx(4.0)
    assert sfc_effective_beta(None, None, config=cfg) == pytest.approx(0.08)
    monkeypatch.setenv("GATE5B_SFC_BETA_0", "0.32")
    monkeypatch.setenv("GATE5B_EFFECTIVE_LAG", "16")
    assert resolve_sfc_beta_0() == pytest.approx(0.32)
    assert resolve_effective_lag() == pytest.approx(16.0)
    assert sfc_effective_beta() == pytest.approx(0.32 / 4.0)
    with pytest.raises(ValueError, match="sfc_beta_0"):
        resolve_sfc_beta_0({"gate5b": {"sfc_beta_0": -0.1}})
    with pytest.raises(ValueError, match="effective_lag"):
        resolve_effective_lag({"gate5b": {"effective_lag": -1.0}})


def _install_fake_verl_loss_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeAgg:
        MEAN = "mean"
        SUM = "sum"

    class FakeMetric:
        def __init__(self, value: Any = 0.0, aggregation: Any = None) -> None:
            self.value = value
            self.values = [value]
            self.aggregation = aggregation

        def init_list(self) -> "FakeMetric":
            return FakeMetric(0.0, self.aggregation)

        def append(self, value: Any) -> None:
            if isinstance(value, FakeMetric):
                self.value = value.value
                self.values = [value.value]
            else:
                self.value = value
                self.values = [value]

        def extend(self, values: Any) -> None:
            if isinstance(values, FakeMetric):
                self.value = values.value

        def aggregate(self) -> Any:
            return self.value

    def no_padding_2_padding(tensor: Any, data: Any) -> Any:
        del data
        return tensor

    def agg_loss(loss_mat: torch.Tensor, loss_mask: torch.Tensor, loss_agg_mode: str, **kwargs: Any) -> torch.Tensor:
        del loss_agg_mode, kwargs
        mask = loss_mask.bool()
        if mask.shape != loss_mat.shape:
            loss_mat = loss_mat.expand_as(mask)
        selected = loss_mat[mask]
        if selected.numel() == 0:
            return loss_mat.sum() * 0.0
        return selected.mean()

    mods: dict[str, Any] = {}
    for name in (
        "verl",
        "verl.utils",
        "verl.utils.tensor",
        "verl.utils.tensor.padding",
        "verl.trainer",
        "verl.trainer.ppo",
        "verl.trainer.ppo.core_algos",
        "verl.utils.logger",
        "verl.utils.logger.metric",
    ):
        mods[name] = types.ModuleType(name)
    mods["verl.utils.tensor.padding"].no_padding_2_padding = no_padding_2_padding
    mods["verl.trainer.ppo.core_algos"].agg_loss = agg_loss
    mods["verl.utils.logger.metric"].AggregationType = FakeAgg
    mods["verl.utils.logger.metric"].Metric = FakeMetric
    mods["verl"].utils = mods["verl.utils"]
    mods["verl"].trainer = mods["verl.trainer"]
    mods["verl.utils"].tensor = mods["verl.utils.tensor"]
    mods["verl.utils.tensor"].padding = mods["verl.utils.tensor.padding"]
    mods["verl.utils"].logger = mods["verl.utils.logger"]
    mods["verl.utils.logger"].metric = mods["verl.utils.logger.metric"]
    mods["verl.trainer"].ppo = mods["verl.trainer.ppo"]
    mods["verl.trainer.ppo"].core_algos = mods["verl.trainer.ppo.core_algos"]
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)


class _FakePaddedMask:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def to(self, dtype: torch.dtype) -> torch.Tensor:
        return self._tensor.to(dtype)


class _FakeSelectedMask:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def to_padded_tensor(self) -> dict[str, torch.Tensor]:
        return {"response_mask": self._tensor}


class _FakeLossData(dict):
    def select(self, field: str) -> _FakeSelectedMask:
        return _FakeSelectedMask(self[field])


def test_mount_sfc_kl_exact_forward_kl_fail_closed_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_verl_loss_modules(monkeypatch)
    ev_dir = tmp_path / "ev"
    monkeypatch.setenv("GATE5B_EVIDENCE_DIR", str(ev_dir))
    monkeypatch.delenv("GATE5B_LOSS_MODE", raising=False)
    monkeypatch.delenv("GATE5B_SFC_BETA_0", raising=False)
    monkeypatch.delenv("GATE5B_EFFECTIVE_LAG", raising=False)

    mask = torch.tensor([[True, True, True], [True, False, False]])
    data = _FakeLossData(
        {
            "response_mask": mask,
            "dp_size": 1,
            "batch_num_tokens": None,
            "global_batch_size": None,
        }
    )
    log_support = torch.tensor([[-0.2, -0.3, -0.4], [-0.1, -0.2, -0.5]], requires_grad=True)
    d_kl_fwd = torch.tensor([[0.20, 0.25, 0.30], [0.10, 0.15, 0.20]])
    model_out = {
        "sc_d_kl_fwd_in": d_kl_fwd,
        "sc_d_kl_rev_in": torch.tensor([[0.10, 0.20, 0.30], [0.05, 0.10, 0.20]]),
        "sc_log_support_mass": log_support,
        "sc_support_aligned": torch.tensor([1.0, 1.0]),
        "sc_support_unknown": torch.tensor([0.0, 0.0]),
        "sc_sampler_head_mass": torch.tensor([0.9, 0.8]),
    }
    cfg_sfc = {
        "gate5b": {"loss_mode": "sfc_kl", "sfc_beta_0": 0.08, "effective_lag": 4.0},
        "global_batch_info": {},
        "loss_agg_mode": "seq-mean-token-sum-norm",
        "loss_scale_factor": None,
    }
    pg_loss = torch.tensor(2.0, requires_grad=True)
    loss, metrics = mount_support_guarded_kl(cfg_sfc, model_out, data, pg_loss, {})
    fwd_total = d_kl_fwd - log_support
    expected_kl_loss = fwd_total[mask].mean()
    beta_t = 0.08 / 2.0
    assert torch.allclose(loss, pg_loss + beta_t * expected_kl_loss, atol=1e-6)
    assert metrics["actor/gate5b_loss_mode"].aggregate() == "sfc_kl"
    assert torch.allclose(metrics["actor/gate5b_d_kl_fwd_in"].aggregate(), d_kl_fwd[mask].mean(), atol=1e-6)
    assert torch.allclose(
        metrics["actor/gate5b_d_kl_fwd_total"].aggregate(), expected_kl_loss, atol=1e-6
    )
    assert metrics["actor/gate5b_sfc_beta_t"].aggregate() == pytest.approx(beta_t)
    assert metrics["actor/gate5b_sfc_effective_lag"].aggregate() == pytest.approx(4.0)
    assert metrics["actor/gate5b_sfc_beta_0"].aggregate() == pytest.approx(0.08)
    assert metrics["actor/gate5b_l_norm"].aggregate() == pytest.approx(512.0)
    assert "actor/gate5b_sfc_kl_fallback" not in metrics

    # Fail-closed: sfc_kl WITHOUT sc_d_kl_fwd_in raises (zero silent fallback).
    model_no_fwd = {k: v for k, v in model_out.items() if k != "sc_d_kl_fwd_in"}
    with pytest.raises(
        ValueError,
        match="gate5b fail-closed: sfc_kl requires exact sc_d_kl_fwd_in in model_output; refusing silent fallback to -log_support",
    ):
        mount_support_guarded_kl(cfg_sfc, model_no_fwd, data, pg_loss, {})
    model_no_lsm = {k: v for k, v in model_out.items() if k != "sc_log_support_mass"}
    with pytest.raises(ValueError, match="sfc_kl requires sc_log_support_mass"):
        mount_support_guarded_kl(cfg_sfc, model_no_lsm, data, pg_loss, {})

    # Fail-closed: rsc_tis WITHOUT sc_d_kl_rev_in raises; valid path logs rev KL + mode.
    cfg_rsc = {
        "gate5b": {"loss_mode": "rsc_tis"},
        "global_batch_info": {},
        "loss_agg_mode": "seq-mean-token-sum-norm",
        "loss_scale_factor": None,
    }
    model_no_rev = {k: v for k, v in model_out.items() if k != "sc_d_kl_rev_in"}
    with pytest.raises(ValueError, match="rsc_tis requires exact sc_d_kl_rev_in"):
        mount_support_guarded_kl(cfg_rsc, model_no_rev, data, pg_loss, {})
    loss_rsc, metrics_rsc = mount_support_guarded_kl(cfg_rsc, model_out, data, pg_loss, {})
    rsc_kl = model_out["sc_d_kl_rev_in"] + 0.5 * (-log_support)
    assert torch.allclose(loss_rsc, pg_loss + 0.01 * rsc_kl[mask].mean(), atol=1e-6)
    assert metrics_rsc["actor/gate5b_loss_mode"].aggregate() == "rsc_tis"
    assert torch.allclose(
        metrics_rsc["actor/gate5b_d_kl_rev_in"].aggregate(),
        model_out["sc_d_kl_rev_in"][mask].mean(),
        atol=1e-6,
    )

    # dapo_tis unchanged: zero extra KL + forced-KL switch assertion.
    cfg_dapo = dict(cfg_rsc, gate5b={"loss_mode": "dapo_tis"})
    loss_dapo, metrics_dapo = mount_support_guarded_kl(cfg_dapo, {}, data, pg_loss, {})
    assert torch.equal(loss_dapo, pg_loss)
    assert metrics_dapo["actor/gate5b_kl_loss_zero"] == pytest.approx(1.0)
    forced_cfg = {
        "actor_rollout_ref": {"actor": {"use_kl_loss": True}},
        "gate5b": {"loss_mode": "dapo_tis"},
    }
    with pytest.raises(RuntimeError, match="forced reverse-KL"):
        mount_support_guarded_kl(forced_cfg, {}, data, pg_loss, {})

    # Actor evidence rows record exact mode/fallback=False/l_norm.
    from gate5b import evidence_collector

    rows = evidence_collector.read_evidence_jsonl(ev_dir, "actor_metrics.jsonl")
    assert [r["loss_mode"] for r in rows] == ["sfc_kl", "rsc_tis", "dapo_tis"]
    assert all(r["fallback"] is False for r in rows)
    assert rows[0]["d_kl_fwd_in"] == pytest.approx(float(d_kl_fwd[mask].mean().item()), abs=1e-6)
    assert rows[0]["d_kl_fwd_total"] == pytest.approx(float(expected_kl_loss.item()), abs=1e-6)
    assert rows[0]["l_norm"] == pytest.approx(512.0)
    assert rows[0]["actor/gate5b_loss_mode"] == "sfc_kl"


def test_locked_l_norm_512_defaults_configs_and_signatures() -> None:
    import gate5b as gate5b_pkg

    assert LOCKED_L_NORM == 512.0
    assert gate5b_pkg.LOCKED_L_NORM == 512.0
    assert "LOCKED_L_NORM" in gate5b_pkg.__all__
    sig_compute = inspect.signature(compute_rsc_tis_loss)
    assert sig_compute.parameters["l_norm"].default == 512.0
    sig_mount = inspect.signature(mount_support_guarded_kl)
    assert sig_mount.parameters["l_norm"].default == 512.0

    # No 2048/2048.0 literal or l_norm=2048 default anywhere in rsc_tis.py / src.
    rsc_src = (ROOT / "src" / "gate5b" / "rsc_tis.py").read_text(encoding="utf-8")
    assert "2048" not in rsc_src
    tree = ast.parse(rsc_src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            for default in defaults:
                if isinstance(default, ast.Constant) and isinstance(default.value, (int, float)):
                    assert float(default.value) != 2048.0, f"{node.name} has 2048.0 default"
    for path in (ROOT / "src" / "gate5b").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "l_norm: float = 2048" not in text
        assert "l_norm=2048" not in text
    for cfg_path in (COLAB, AUTODL, ASYNC_PROD, COLOCATE_ASYNC):
        cfg = _load(cfg_path)
        assert float(_get(cfg, "gate5b.l_norm")) == 512.0

    # Default loss normalizer applied at runtime is 512.0 (not 2048.0).
    torch.manual_seed(5)
    head_ids, q_lp = _kl_fixture(n_rows=2, V=80, K=64)
    logits = torch.randn(2, 80, generator=torch.Generator().manual_seed(77))
    sampled_ids = torch.tensor([1, 2])
    sampled_lp = torch.stack([q_lp[i, sampled_ids[i]] for i in range(2)])
    loss_default, stats = compute_rsc_tis_loss(
        logits,
        sampled_ids=sampled_ids,
        sampler_sampled_lp=sampled_lp,
        sampler_head_ids=head_ids.unsqueeze(0).expand(2, -1),
        sampler_head_lp=q_lp,
        support_complete=torch.ones(2, dtype=torch.bool),
        response_mask=torch.ones(2, dtype=torch.bool),
        advantages=torch.tensor([1.0, -1.0]),
        mode="rsc_tis",
    )
    assert stats["l_norm"] == 512.0
    assert math.isfinite(float(loss_default.item()))
    (pg, kl), _ = compute_rsc_tis_loss(
        logits,
        sampled_ids=sampled_ids,
        sampler_sampled_lp=sampled_lp,
        sampler_head_ids=head_ids.unsqueeze(0).expand(2, -1),
        sampler_head_lp=q_lp,
        support_complete=torch.ones(2, dtype=torch.bool),
        response_mask=torch.ones(2, dtype=torch.bool),
        advantages=torch.tensor([1.0, -1.0]),
        mode="rsc_tis",
        return_components=True,
    )
    assert float(loss_default.item()) == pytest.approx(float((pg + kl).item()), abs=1e-6)
    for bad_l_norm in (0.0, -4.0, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="l_norm"):
            compute_rsc_tis_loss(
                logits,
                sampled_ids=sampled_ids,
                sampler_sampled_lp=sampled_lp,
                sampler_head_ids=head_ids.unsqueeze(0).expand(2, -1),
                sampler_head_lp=q_lp,
                support_complete=torch.ones(2, dtype=torch.bool),
                response_mask=torch.ones(2, dtype=torch.bool),
                advantages=torch.tensor([1.0, -1.0]),
                l_norm=bad_l_norm,
            )
    for bad_l_norm in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="l_norm"):
            mount_support_guarded_kl({}, {}, None, torch.tensor(1.0), {}, loss_mode="dapo_tis", l_norm=bad_l_norm)


def test_patch_score_centering_forward_kl_hunk_and_py_compile(tmp_path: Path) -> None:
    patch_path = ROOT / "patches" / "verl_9cd40aa_gate5b.patch"
    raw = patch_path.read_bytes()
    assert b"\r\n" not in raw
    patch_text = raw.decode("utf-8")
    for target in (
        "verl/experimental/agent_loop/agent_loop.py",
        "verl/trainer/ppo/score_centering.py",
        "verl/trainer/ppo/v1/trainer_base.py",
        "verl/trainer/ppo/v1/agent_loop_tq.py",
    ):
        assert f"diff --git a/{target} b/{target}" in patch_text, target
    start = patch_text.index("diff --git a/verl/trainer/ppo/score_centering.py")
    end = patch_text.index("diff --git ", start + 10)
    section = patch_text[start:end]
    for needle in (
        "gate5b_masked = gate5b_train_head_fp32.masked_fill(~gate5b_in_support, float(\"-inf\"))",
        "gate5b_log_p_s = torch.log_softmax(gate5b_masked, dim=-1).masked_fill(~gate5b_in_support, 0.0)",
        "gate5b_log_q = torch.log_softmax(gate5b_sampler_unnorm, dim=-1).masked_fill(~gate5b_in_support, 0.0)",
        "gate5b_d_kl_fwd_in = (gate5b_q * (gate5b_log_q - gate5b_log_p_s)).sum(-1)",
        '"sc_d_kl_fwd_in": gate5b_d_kl_fwd_in.unsqueeze(0)',
        '"sc_d_kl_rev_in": gate5b_d_kl_rev_in.unsqueeze(0)',
        "gate5b_model_output = dict(model_output)",
        "\"sc_d_kl_rev_in\" in gate5b_model_output or \"sc_d_kl_fwd_in\" in gate5b_model_output",
        "mount_support_guarded_kl(\n+            config,\n+            gate5b_model_output,",
    ):
        assert needle in section, needle

    # Always-available compile check of patch-added score_centering code.
    section_lines = section.splitlines()
    func_start = next(
        i for i, ln in enumerate(section_lines) if ln.startswith("+def pad_rollout_topk_with_support(")
    )
    func_lines: list[str] = []
    for ln in section_lines[func_start:]:
        if not ln.startswith("+"):
            break
        func_lines.append(ln[1:])
    func_src = "\n".join(func_lines).rstrip() + "\n"
    func_file = tmp_path / "patched_helper.py"
    func_file.write_text(func_src, encoding="utf-8")
    compile(func_file.read_text(encoding="utf-8"), str(func_file), "exec")

    kl_start = next(
        i for i, ln in enumerate(section_lines) if ln.startswith("+    # GATE5B: exact in-support fp32 KL components")
    )
    kl_block: list[str] = []
    for ln in section_lines[kl_start:]:
        if not ln.startswith("+"):
            break
        kl_block.append(ln[1:])
    assert kl_block and any("gate5b_d_kl_fwd_in" in ln for ln in kl_block)
    probe_src = (
        "import torch\n\n"
        "def _probe(train_head_log_probs, topk_log_probs):\n"
        + "\n".join(kl_block)
        + "\n    return gate5b_d_kl_fwd_in, gate5b_d_kl_rev_in\n"
    )
    probe_file = tmp_path / "patched_kl_probe.py"
    probe_file.write_text(probe_src, encoding="utf-8")
    compile(probe_file.read_text(encoding="utf-8"), str(probe_file), "exec")

    # Full isolated temp apply + py_compile when a locked verl checkout is supplied via env.
    source_verl = os.environ.get("VERL_DIR") or os.environ.get("GATE5B_VERL_DIR")
    if source_verl and Path(source_verl).is_dir():
        tree = tmp_path / "isolated_verl"
        targets = (
            "verl/experimental/agent_loop/agent_loop.py",
            "verl/trainer/ppo/score_centering.py",
            "verl/trainer/ppo/v1/trainer_base.py",
            "verl/trainer/ppo/v1/agent_loop_tq.py",
        )
        for rel in targets:
            src = Path(source_verl) / rel
            dst = tree / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
        apply_proc = subprocess.run(
            ["git", "-C", str(tree), "apply", "--whitespace=error", str(patch_path)],
            capture_output=True,
            text=True,
        )
        assert apply_proc.returncode == 0, apply_proc.stderr
        patched_sc = tree / "verl/trainer/ppo/score_centering.py"
        compile_proc = subprocess.run(
            [sys.executable, "-m", "py_compile", str(patched_sc)],
            capture_output=True,
            text=True,
        )
        assert compile_proc.returncode == 0, compile_proc.stderr
        patched_text = patched_sc.read_text(encoding="utf-8")
        assert "sc_d_kl_fwd_in" in patched_text
        assert "gate5b_model_output" in patched_text
