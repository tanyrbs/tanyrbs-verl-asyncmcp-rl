"""Round 3 DS audit tests: config/environment reproducibility (M5) + algorithm/patch consistency (M6)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
for extra_path in (ROOT / "src", ROOT / "scripts"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from gate5b import p0_contracts, runner as gate5b_runner  # noqa: E402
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
