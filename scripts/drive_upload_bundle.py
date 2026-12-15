#!/usr/bin/env python3
"""DEC-009 Plan A Drive upload wrapper (local -> Colab bidirectional single channel).

Uploads a deterministic bundle of Stage A Gate 5b deliverables into an immutable
Google Drive folder ``local_to_colab/<YYYY-MM-DD_HHMM>_<short_git_sha>_<tag>``
preserving repo-relative subdirectories so that in Colab:

    cd <bundle_dir> && sha256sum -c MANIFEST.sha256

works out of the box.  Every individual file must be <= 570 KB (DEC-009 hard
limit; larger files require the DEC-009 GitHub addendum process).  Supports
``--dry-run`` (no ``orca drive`` network mutations) and refuses to reuse an
existing destination folder.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 570 * 1024  # 583,680 bytes (DEC-009 hard limit)
# Stage A gate5b bundle includes src/gate5b/awm_agent_loop.py via sorted *.py glob.
DRIVE_ROOT_FOLDER = "local_to_colab"
DEFAULT_TAG = "gate5b"

GATE5B_BUNDLE_RELPATHS = [
    "patches/verl_9cd40aa_gate5b.patch",
    "configs/gate5b_colab.yaml",
    "configs/gate5b_autodl.yaml",
    "configs/gate5b_async_prod.yaml",
    "configs/gate5b_colocate_async.yaml",
    "configs/gate5b_agent_loop.yaml",
    "configs/c1_prompts.jsonl",
    "pytest.ini",
    "pyproject.toml",
    "docs/audit/environment.lock",
    "scripts/validate_verl_patch.py",
    "scripts/bootstrap_repro_env.py",
    "scripts/verl_gate5b_1step.py",
    "scripts/verl_movement_gate_3step.py",
    "scripts/gate5b_autodl_run.py",
    "scripts/verify_openenv_e2e_1task.py",
    "scripts/awm_env_server.py",
    "scripts/colab_bootstrap_verl.sh",
    "scripts/merge_movement_probe.py",
    "scripts/bf16_merge_ulp_probe.py",
    "tests/ds_audit/gate5b_smoke.py",
    "tests/ds_audit/test_r3_config_algo.py",
]

# Step 4 [4][5] data/Arm 0 pipeline bundle (DEC-009: every file <= 570 KB).
STEP4_ONLY_SRC_FILES = {"boundary_gen.py", "pool_builder.py", "arm0_sft.py"}
STEP4_DATA_BUNDLE_RELPATHS = [
    "configs/arm0_sft.yaml",
    "docs/audit/environment.lock",
    "scripts/audit_gate7_reproducible.py",
    "scripts/audit_tool_schema_lengths.py",
    "scripts/build_prod_pool_2000.py",
    "scripts/build_arm0_sft_dataset.py",
    "scripts/export_arm0_messages.py",
    "scripts/merge_pool_outcomes.py",
    "scripts/bootstrap_repro_env.py",
    "scripts/eval_arm0_gates.py",
    "src/gate5b/__init__.py",
    "src/gate5b/boundary_gen.py",
    "src/gate5b/pool_builder.py",
    "src/gate5b/arm0_sft.py",
    "src/gate5b/runner.py",
    "src/gate5b/env_adapter.py",
    "src/gate5b/p0_contracts.py",
    "src/gate5b/gvpo_taca.py",
    "src/gate5b/reward.py",
    "src/gate5b/telemetry.py",
    "tests/ds_audit/test_r2_data_arm0.py",
]


class DriveUploadError(RuntimeError):
    pass


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gate5b_bundle_files() -> list[Path]:
    rels = list(GATE5B_BUNDLE_RELPATHS)
    src_dir = REPO_ROOT / "src" / "gate5b"
    if not src_dir.is_dir():
        raise DriveUploadError(f"missing src/gate5b directory: {src_dir}")
    src_rels = sorted(
        f"src/gate5b/{p.name}"
        for p in src_dir.glob("*.py")
        if p.is_file() and "__pycache__" not in p.parts and p.name not in STEP4_ONLY_SRC_FILES
    )
    # Insert src files after configs for deterministic ordering.
    prefix = [
        "patches/verl_9cd40aa_gate5b.patch",
        "configs/gate5b_colab.yaml",
        "configs/gate5b_autodl.yaml",
        "configs/gate5b_async_prod.yaml",
        "configs/gate5b_colocate_async.yaml",
        "configs/gate5b_agent_loop.yaml",
        "configs/c1_prompts.jsonl",
        "pytest.ini",
        "pyproject.toml",
    ]
    suffix = [r for r in rels if r not in prefix]
    rels = prefix + src_rels + suffix
    files: list[Path] = []
    missing: list[str] = []
    for rel in rels:
        p = REPO_ROOT / rel
        if not p.is_file():
            missing.append(rel)
        else:
            files.append(p)
    if missing:
        raise DriveUploadError(f"bundle gate5b missing required files: {missing}")
    return files


def step4_data_bundle_files() -> list[Path]:
    files: list[Path] = []
    missing: list[str] = []
    for rel in STEP4_DATA_BUNDLE_RELPATHS:
        p = REPO_ROOT / rel
        if not p.is_file():
            missing.append(rel)
        else:
            files.append(p)
    if missing:
        raise DriveUploadError(f"bundle step4_data missing required files: {missing}")
    return files


def _resolve_override_files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    missing: list[str] = []
    for raw in paths:
        p = Path(raw)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.is_file():
            missing.append(str(raw))
        else:
            out.append(p.resolve())
    if missing:
        raise DriveUploadError(f"--files missing/non-file paths: {missing}")
    return out


def _relpath_for(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def git_info() -> dict[str, Any]:
    def _git(args: list[str]) -> str:
        try:
            proc = subprocess.run(
                ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=30
            )
            return (proc.stdout or "").strip() if proc.returncode == 0 else ""
        except Exception:  # noqa: BLE001
            return ""

    head = _git(["rev-parse", "HEAD"])
    porcelain = _git(["status", "--porcelain"])
    short = head[:7] if head else "nogit"
    return {
        "git_head": head or "unknown",
        "git_short_sha": short,
        "git_dirty": bool(porcelain.strip()),
        "git_status_porcelain": porcelain,
    }


def _sanitize_tag(tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tag or DEFAULT_TAG)).strip("._-")
    return cleaned or DEFAULT_TAG


def _default_out_dir(bundle_id: str) -> Path:
    safe = bundle_id.replace("/", "__")
    return Path(tempfile.gettempdir()) / "gate5b_drive_uploads" / safe


def _check_out_dir_safe(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    repo = REPO_ROOT.resolve()
    if resolved == repo or repo in resolved.parents:
        raise DriveUploadError(
            f"DEC-009: refusing to write upload artifacts inside repo root ({resolved}); "
            "use --out-dir outside the git repository or leave default"
        )


def build_plan(
    *,
    files: list[Path],
    bundle: str,
    tag: str,
) -> tuple[list[dict[str, Any]], list[str], str, str]:
    entries: list[dict[str, Any]] = []
    seen_rel: set[str] = set()
    for path in files:
        rel = _relpath_for(path)
        if rel in seen_rel:
            raise DriveUploadError(f"duplicate bundle relpath (DEC-009 requires unambiguous paths): {rel}")
        seen_rel.add(rel)
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise DriveUploadError(
                f"DEC-009: file exceeds 570 KB hard limit ({size} > {MAX_FILE_BYTES} bytes): {rel} "
                f"({path}). Follow the DEC-009 GitHub addendum process (split payload or use an "
                "approved GitHub/external channel) instead of uploading a >570 KB Drive file."
            )
        entries.append(
            {
                "relpath": rel,
                "source_path": str(path),
                "bytes": size,
                "sha256": sha256_file(path),
                "drive_file_id": None,
            }
        )
    entries.sort(key=lambda e: e["relpath"])
    folder_set: set[str] = set()
    for entry in entries:
        rel = str(entry["relpath"]).replace("\\", "/")
        parts = [part for part in rel.split("/")[:-1] if part and part != "."]
        for depth in range(1, len(parts) + 1):
            folder_set.add("/".join(parts[:depth]))
    folders = sorted(folder_set, key=lambda s: (s.count("/"), s))
    return entries, folders, bundle, tag


def write_manifest_file(out_dir: Path, entries: list[dict[str, Any]]) -> Path:
    manifest_path = out_dir / "MANIFEST.sha256"
    lines = [f"{e['sha256']}  {e['relpath']}\n" for e in entries]
    manifest_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return manifest_path


def colab_snippet(
    folder_name: str, manifest_sha256: str, parent_folder: str | None = None
) -> str:
    safe_leaf = folder_name.split("/")[-1]
    parent_line = f"# Drive parent folder: {parent_folder}\n" if parent_folder else ""
    return (
        f"# DEC-009 Colab apply snippet for bundle {folder_name}\n"
        f"{parent_line}"
        f"# 1) Sync the Drive folder {safe_leaf} locally (e.g. /content/uploaded_bundle)\n"
        "cd /content/uploaded_bundle\n"
        "sha256sum -c MANIFEST.sha256\n"
        "# 2) Copy bundle files into the repo root preserving relative paths, then validate:\n"
        "#    cp -a patches configs src scripts tests docs /content/AsyncMCP-RL-v2/\n"
        "cd /content/AsyncMCP-RL-v2\n"
        "python scripts/validate_verl_patch.py --verl-dir \"${VERL_DIR:-/content/verl-9cd40aa}\"\n"
        f"# expected MANIFEST.sha256 sha256: {manifest_sha256}\n"
    )


# ---------------------------------------------------------------------------
# orca drive live operations
# ---------------------------------------------------------------------------


def _orca_base(orca_bin: str) -> list[str]:
    if Path(orca_bin).exists():
        return [orca_bin]
    parts = shlex.split(orca_bin)
    if not parts:
        raise DriveUploadError("empty --orca-bin")
    return parts


def _drive_json(
    orca_bin: str,
    args: list[str],
    *,
    account: str | None = None,
) -> Any:
    cmd = [*_orca_base(orca_bin), "drive", *args]
    if account:
        cmd += ["--account", account]
    cmd += ["--json"]
    last_err = ""
    for _attempt in range(3):
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = (proc.stdout or "").strip()
        if not out:
            last_err = f"empty stdout (rc={proc.returncode}) stderr={proc.stderr[-500:]}"
            continue
        try:
            payload = json.loads(out)
        except json.JSONDecodeError as exc:
            last_err = f"invalid JSON: {exc}; raw={out[:500]}"
            continue
        if payload.get("ok") is False:
            last_err = f"orca error: {json.dumps(payload, ensure_ascii=False)[:800]}"
            continue
        if "result" not in payload:
            last_err = f"no result in orca response: {out[:500]}"
            continue
        return payload["result"]
    raise DriveUploadError(f"orca drive command failed ({' '.join(cmd)}): {last_err}")


def _extract_id(result: Any, *, forbidden_ids: set[str] | None = None) -> str:
    if not isinstance(result, dict):
        raise DriveUploadError(f"unexpected orca result type: {type(result).__name__}")
    # Real orca drive responses put the newly created folder/file id in
    # result["file"]["id"] while result["folder"]["id"] is the PARENT folder id.
    # Check file.id first, then top-level id, and only fall back to folder.id for
    # backward-compatible mocks that return {"folder": {"id": ...}} alone.
    extracted: str | None = None
    for path in (("file", "id"), ("id",), ("folder", "id")):
        cur: Any = result
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                cur = None
                break
        if isinstance(cur, str) and cur:
            extracted = cur
            break
    if extracted is None:
        raise DriveUploadError(f"could not extract Drive id from result: {json.dumps(result)[:500]}")
    if forbidden_ids and extracted in forbidden_ids:
        raise DriveUploadError(
            f"orca drive returned parent/forbidden id {extracted!r} instead of newly created object id"
        )
    return extracted


def _list_folder(orca_bin: str, folder: str, *, account: str | None) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    page_token: str | None = None
    for _ in range(20):
        args = ["list", folder, "--limit", "50"]
        if page_token:
            args += ["--page", page_token]
        res = _drive_json(orca_bin, args, account=account)
        if not isinstance(res, dict):
            break
        batch = res.get("files", []) or []
        if isinstance(batch, list):
            files.extend(batch)
        page_token = res.get("nextPageToken") or res.get("next_page_token")
        if not page_token:
            break
    return files


def _is_folder_entry(entry: Any) -> bool:
    return isinstance(entry, dict) and str(entry.get("mimeType", "")).endswith("folder")


def _normalize_parent_folder(parent_folder: str | None) -> str | None:
    if parent_folder is None:
        return None
    value = str(parent_folder).strip()
    if not value:
        raise DriveUploadError("--parent-folder must be a non-empty folder name or Drive folder id")
    if "/" in value or "\\" in value:
        raise DriveUploadError(
            f"--parent-folder must be a single folder name or Drive folder id, not a path: {value!r}"
        )
    return value


def _looks_like_drive_folder_id(value: str) -> bool:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        return False
    if value.startswith("1") and len(value) >= 10:
        return True
    return len(value) >= 12


def _find_child_folder(
    entries: list[dict[str, Any]], folder_name: str, scope: str
) -> str | None:
    matches = [
        f for f in entries if _is_folder_entry(f) and f.get("name") == folder_name
    ]
    if len(matches) > 1:
        raise DriveUploadError(
            f"multiple '{folder_name}' folders in {scope}; resolve ambiguity first"
        )
    if matches:
        return str(matches[0]["id"])
    return None


def _mkdir_drive_folder(
    orca_bin: str, *, account: str | None, folder_name: str, parent: str = "root"
) -> str:
    args = ["mkdir", folder_name]
    forbidden_ids: set[str] | None = None
    if parent and parent != "root":
        args += ["--in", parent]
        forbidden_ids = {parent}
    return _extract_id(
        _drive_json(orca_bin, args, account=account), forbidden_ids=forbidden_ids
    )


def _ensure_drive_root(
    orca_bin: str, *, account: str | None, folder_name: str, parent: str = "root"
) -> str:
    scope = "Drive root" if parent == "root" else f"Drive folder {parent!r}"
    entries = _list_folder(orca_bin, parent, account=account)
    existing = _find_child_folder(entries, folder_name, scope)
    if existing is not None:
        return existing
    return _mkdir_drive_folder(
        orca_bin, account=account, folder_name=folder_name, parent=parent
    )


def _resolve_drive_parent_folder_id(
    orca_bin: str, *, account: str | None, parent_folder: str
) -> str:
    value = _normalize_parent_folder(parent_folder)
    assert value is not None
    if value.lower() == "root":
        return "root"
    entries = _list_folder(orca_bin, "root", account=account)
    existing = _find_child_folder(entries, value, "Drive root")
    if existing is not None:
        return existing
    if _looks_like_drive_folder_id(value):
        return value
    return _mkdir_drive_folder(
        orca_bin, account=account, folder_name=value, parent="root"
    )


def _assert_distinct_drive_ids(
    *,
    root_id: str,
    parent_id: str | None,
    folder_ids: dict[str, str],
    file_ids: list[str],
    expected_file_count: int,
    context: str,
) -> None:
    """Fail closed unless folder/file ids are non-empty, distinct, and non-colliding."""
    folder_values = list(folder_ids.values())
    if any(not isinstance(fid, str) or not fid for fid in folder_values):
        raise DriveUploadError(f"{context}: empty/missing created folder id in {folder_values!r}")
    if len(set(folder_values)) != len(folder_values):
        raise DriveUploadError(f"{context}: duplicate created folder ids: {folder_values!r}")
    forbidden_folder_ids = {root_id}
    if parent_id is not None:
        forbidden_folder_ids.add(parent_id)
    folder_collisions = sorted(set(folder_values) & forbidden_folder_ids)
    if folder_collisions:
        raise DriveUploadError(
            f"{context}: created folder id collides with root/parent folder id: {folder_collisions!r}"
        )
    if len(file_ids) != expected_file_count:
        raise DriveUploadError(
            f"{context}: expected {expected_file_count} uploaded file ids, got {len(file_ids)}"
        )
    if any(not isinstance(fid, str) or not fid for fid in file_ids):
        raise DriveUploadError(f"{context}: empty/missing uploaded file id in {file_ids!r}")
    if len(set(file_ids)) != len(file_ids):
        raise DriveUploadError(f"{context}: duplicate uploaded file ids: {file_ids!r}")
    all_folder_ids = set(folder_values) | forbidden_folder_ids
    file_folder_collisions = sorted(set(file_ids) & all_folder_ids)
    if file_folder_collisions:
        raise DriveUploadError(
            f"{context}: uploaded file id collides with folder id: {file_folder_collisions!r}"
        )


def execute_live_upload(
    *,
    entries: list[dict[str, Any]],
    folders: list[str],
    bundle_id: str,
    leaf_name: str,
    out_dir: Path,
    manifest_path: Path,
    manifest_sha256: str,
    upload_manifest: dict[str, Any],
    orca_bin: str,
    account: str | None,
    parent_folder: str | None = None,
) -> dict[str, Any]:
    drive_parent_folder = _normalize_parent_folder(parent_folder)
    resolved_parent_id: str | None = None
    if drive_parent_folder is None:
        root_id = _ensure_drive_root(orca_bin, account=account, folder_name=DRIVE_ROOT_FOLDER)
    else:
        resolved_parent_id = _resolve_drive_parent_folder_id(
            orca_bin, account=account, parent_folder=drive_parent_folder
        )
        root_id = _ensure_drive_root(
            orca_bin,
            account=account,
            folder_name=DRIVE_ROOT_FOLDER,
            parent=resolved_parent_id,
        )
    ancestor_ids = {root_id}
    if resolved_parent_id is not None:
        ancestor_ids.add(resolved_parent_id)
    existing = _list_folder(orca_bin, root_id, account=account)
    if any(f.get("name") == leaf_name for f in existing):
        raise DriveUploadError(
            f"DEC-009: refusing to reuse existing immutable folder {bundle_id!r}; retry after the minute/tag changes"
        )
    target_id = _extract_id(
        _drive_json(orca_bin, ["mkdir", leaf_name, "--in", root_id], account=account),
        forbidden_ids=ancestor_ids,
    )

    folder_ids: dict[str, str] = {"": target_id}
    for rel_dir in folders:
        parts = rel_dir.split("/")
        name = parts[-1]
        parent_rel = "/".join(parts[:-1])
        parent_folder_id = folder_ids.get(parent_rel)
        if parent_folder_id is None:
            raise DriveUploadError(f"internal folder plan error: missing parent {parent_rel} for {rel_dir}")
        res = _drive_json(orca_bin, ["mkdir", name, "--in", parent_folder_id], account=account)
        folder_ids[rel_dir] = _extract_id(res, forbidden_ids=ancestor_ids | {parent_folder_id})

    all_folder_ids = set(folder_ids.values()) | ancestor_ids
    _assert_distinct_drive_ids(
        root_id=root_id,
        parent_id=resolved_parent_id,
        folder_ids=folder_ids,
        file_ids=[],
        expected_file_count=0,
        context="orca drive mkdir guard",
    )

    def _upload_forbidden_ids(folder_id: str) -> set[str]:
        return {folder_id, target_id, root_id} | all_folder_ids

    for entry in entries:
        rel_parent = str(Path(entry["relpath"]).parent).replace("\\", "/")
        if rel_parent == ".":
            rel_parent = ""
        folder_id = folder_ids.get(rel_parent)
        if folder_id is None:
            raise DriveUploadError(f"internal folder plan error: missing parent for {entry['relpath']}")
        res = _drive_json(
            orca_bin,
            ["upload", entry["source_path"], "--folder", folder_id],
            account=account,
        )
        entry["drive_file_id"] = _extract_id(
            res, forbidden_ids=_upload_forbidden_ids(folder_id)
        )

    manifest_res = _drive_json(
        orca_bin, ["upload", str(manifest_path), "--folder", target_id], account=account
    )
    upload_manifest["drive_parent_folder"] = drive_parent_folder
    upload_manifest["manifest_drive_file_id"] = _extract_id(
        manifest_res, forbidden_ids=_upload_forbidden_ids(target_id)
    )
    _assert_distinct_drive_ids(
        root_id=root_id,
        parent_id=resolved_parent_id,
        folder_ids=folder_ids,
        file_ids=[entry["drive_file_id"] for entry in entries]
        + [upload_manifest["manifest_drive_file_id"]],
        expected_file_count=len(entries) + 1,
        context="orca drive upload guard before upload_manifest.json",
    )
    upload_manifest["files"] = [
        {k: v for k, v in entry.items() if k != "source_path"} for entry in entries
    ]
    upload_manifest_path = out_dir / "upload_manifest.json"
    upload_manifest_path.write_text(
        json.dumps(upload_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    um_res = _drive_json(
        orca_bin, ["upload", str(upload_manifest_path), "--folder", target_id], account=account
    )
    upload_manifest["upload_manifest_drive_file_id"] = _extract_id(
        um_res, forbidden_ids=_upload_forbidden_ids(target_id)
    )
    _assert_distinct_drive_ids(
        root_id=root_id,
        parent_id=resolved_parent_id,
        folder_ids=folder_ids,
        file_ids=[entry["drive_file_id"] for entry in entries]
        + [
            upload_manifest["manifest_drive_file_id"],
            upload_manifest["upload_manifest_drive_file_id"],
        ],
        expected_file_count=len(entries) + 2,
        context="orca drive upload receipt guard",
    )
    # Keep a local receipt for the uploaded upload_manifest (file itself is already uploaded above).
    (out_dir / "upload_receipt.json").write_text(
        json.dumps(
            {
                "bundle_id": bundle_id,
                "drive_parent_folder": drive_parent_folder,
                "destination_folder_id": target_id,
                "manifest_drive_file_id": upload_manifest["manifest_drive_file_id"],
                "upload_manifest_drive_file_id": upload_manifest["upload_manifest_drive_file_id"],
                "manifest_sha256": manifest_sha256,
                "files": upload_manifest["files"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "ok": True,
        "dry_run": False,
        "bundle_id": bundle_id,
        "drive_parent_folder": drive_parent_folder,
        "destination_folder_id": target_id,
        "manifest_drive_file_id": upload_manifest["manifest_drive_file_id"],
        "upload_manifest_drive_file_id": upload_manifest["upload_manifest_drive_file_id"],
        "files_uploaded": len(entries),
        "out_dir": str(out_dir),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", choices=["gate5b", "step4_data"], default="gate5b")
    ap.add_argument("--files", nargs="+", default=None, help="Override bundle with explicit file paths")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=None, help="Local artifact directory (must be outside git repo unless default)")
    ap.add_argument(
        "--parent-folder",
        default=None,
        help="Optional Drive parent folder name or folder ID under Drive root (default: Drive root; local_to_colab is ensured inside it)",
    )
    ap.add_argument("--account", default=None, help="Google account for orca drive --account pass-through")
    ap.add_argument(
        "--orca-bin",
        default=os.environ.get("ORCA_CLI_COMMAND") or "orca",
        help="orca executable (default $env:ORCA_CLI_COMMAND or orca)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Compute hashes/manifests without orca drive network calls")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.files:
            files = _resolve_override_files(list(args.files))
        elif args.bundle == "step4_data":
            files = step4_data_bundle_files()
        else:
            files = gate5b_bundle_files()
        tag_arg = _sanitize_tag(args.tag if args.tag is not None else args.bundle)
        entries, folders, bundle, tag = build_plan(files=files, bundle=args.bundle, tag=tag_arg)
        drive_parent_folder = _normalize_parent_folder(args.parent_folder)
        git = git_info()
        now = _dt.datetime.now(_dt.timezone.utc)
        stamp = now.strftime("%Y-%m-%d_%H%M")
        leaf = f"{stamp}_{git['git_short_sha']}_{_sanitize_tag(tag)}"
        bundle_prefix = (
            f"{drive_parent_folder}/{DRIVE_ROOT_FOLDER}"
            if drive_parent_folder
            else DRIVE_ROOT_FOLDER
        )
        bundle_id = f"{bundle_prefix}/{leaf}"
        out_dir = Path(args.out_dir).resolve() if args.out_dir else _default_out_dir(bundle_id)
        _check_out_dir_safe(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        manifest_path = write_manifest_file(out_dir, entries)
        manifest_sha256 = sha256_file(manifest_path)
        snippet = colab_snippet(bundle_id, manifest_sha256, parent_folder=drive_parent_folder)
        snippet_path = out_dir / "colab_apply_snippet.sh"
        snippet_path.write_text(snippet, encoding="utf-8", newline="\n")

        upload_manifest: dict[str, Any] = {
            "schema_version": "gate5b_drive_upload_v1",
            "dec_decision": "DEC-009",
            "bundle": bundle,
            "tag": tag,
            "bundle_id": bundle_id,
            "folder_name": bundle_id,
            "destination_folder": bundle_id,
            "leaf_folder": leaf,
            "drive_root_folder": DRIVE_ROOT_FOLDER,
            "drive_parent_folder": drive_parent_folder,
            "git_head": git["git_head"],
            "git_short_sha": git["git_short_sha"],
            "git_dirty": git["git_dirty"],
            "git_status_porcelain": git["git_status_porcelain"],
            "max_file_bytes": MAX_FILE_BYTES,
            "dry_run": bool(args.dry_run),
            "generated_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "manifest_sha256": manifest_sha256,
            "manifest_local_path": str(manifest_path),
            "colab_snippet_path": str(snippet_path),
            "colab_snippet": snippet,
            "total_bytes": sum(e["bytes"] for e in entries),
            "num_files": len(entries),
            "folders_required": folders,
            "files": [
                {
                    "relpath": e["relpath"],
                    "bytes": e["bytes"],
                    "sha256": e["sha256"],
                    "drive_file_id": None,
                }
                for e in entries
            ],
        }

        if args.dry_run:
            upload_manifest_path = out_dir / "upload_manifest.json"
            upload_manifest_path.write_text(
                json.dumps(upload_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            result = {
                "ok": True,
                "dry_run": True,
                "bundle_id": bundle_id,
                "drive_parent_folder": drive_parent_folder,
                "out_dir": str(out_dir),
                "manifest_path": str(manifest_path),
                "upload_manifest_path": str(upload_manifest_path),
                "colab_snippet_path": str(snippet_path),
                "num_files": len(entries),
                "max_file_bytes": MAX_FILE_BYTES,
                "max_observed_file_bytes": max((e["bytes"] for e in entries), default=0),
                "manifest_sha256": manifest_sha256,
            }
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
            return 0

        result = execute_live_upload(
            entries=entries,
            folders=folders,
            bundle_id=bundle_id,
            leaf_name=leaf,
            out_dir=out_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
            upload_manifest=upload_manifest,
            orca_bin=args.orca_bin,
            account=args.account,
            parent_folder=drive_parent_folder,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except DriveUploadError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
