#!/usr/bin/env python3
"""Stage B Gate 5b-AutoDL one-shot runner (4xRTX 4090, <=1.0 GPU-h).

Verifies only multi-GPU incremental contracts before approving TASK-matrix:
1. n_gpus_per_node=4, fsdp_size=4 multi-GPU FSDP sharding / NCCL / weight sync;
2. 4x4090 concurrent KV blocks + peak VRAM < 18.5 GiB;
3. 10-step real step-time gate (16x8) recording wall clock, GPU-h/step <= 0.30,
   steady staleness_age and cold-start kl_0.
Never launches the 80-step production matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gate5b.runner import (  # noqa: E402
    RunnerError,
    build_main_ppo_cmd,
    compose_verl_config,
    extract_filter_group_metrics_from_log,
    extract_kv_cache_stats_from_log,
    extract_lr_values_from_log,
    extract_peak_vram_from_log,
    extract_staleness_age_from_log,
    extract_staleness_metrics_from_log,
    find_verl_dir,
    prepare_gate5b_prompt_jsonl,
    resolve_model_path_info,
    run_logged_command,
    run_patch_validation,
    subprocess_env,
    write_meta_and_manifest,
)
from gate5b.telemetry import (  # noqa: E402
    collect_git_provenance,
    sha256_file,
    write_sha256_manifest,
)

MAX_GPU_HOURS_TOTAL = 1.0
MAX_GPU_HOURS_PER_STEP = 0.30
MAX_VRAM_GIB = 18.5
MAX_STEPS = 10
EXPECTED_STAGEB_GPUS = 4
DEFAULT_TIMEOUT_SECONDS = 3600.0
DEFAULT_PROBE_TIMEOUT_SECONDS = 180.0
STAGEB_PROBE_SCHEMA = "gate5b_stageb_probe_v1"
STAGEB_PROBE_FILENAME = "stage_b_probe.json"
STAGEB_TELEMETRY_SCHEMA = "gate5b_stageb_telemetry_v1"
STAGEB_TELEMETRY_FILENAME = "stage_b_telemetry.json"
STAGEB_LOG_SUFFIXES = {".log", ".out", ".err", ".txt"}


def build_stageb_probe_cmd(
    out_path: str | os.PathLike[str],
    *,
    nproc: int = EXPECTED_STAGEB_GPUS,
    world_size: int | None = None,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes",
        "1",
        "--nproc_per_node",
        str(int(nproc)),
        "--max_restarts",
        "0",
        str(Path(__file__).resolve()),
        "--probe-worker",
        "--probe-out",
        str(Path(out_path)),
        "--probe-world-size",
        str(int(world_size if world_size is not None else nproc)),
    ]


def run_probe_worker(out_path: str | os.PathLike[str], *, world_size: int | None = None) -> int:
    """Real multi-GPU probe worker launched by ``torch.distributed.run``.

    Rank 0 writes ``stage_b_probe.json`` with measured NCCL collectives:
    - NCCL ``all_reduce(SUM)`` across all ranks (``nccl_ok``);
    - rank-0 -> all-ranks weight tensor ``broadcast`` with exact checksum
      verification (``weight_sync_ok``).
    """
    import torch
    import torch.distributed as dist

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    expected_world = int(world_size if world_size is not None else env_world)
    artifact: dict[str, Any] = {
        "schema_version": STAGEB_PROBE_SCHEMA,
        "probe_kind": "torch_distributed_nccl_allreduce_plus_root_weight_broadcast",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": "nccl",
        "world_size": int(expected_world),
        "rank_count": 0,
        "nccl_ok": False,
        "weight_sync_ok": False,
        "passed": False,
        "torch_version": str(getattr(torch, "__version__", "")),
        "cuda_version": str(getattr(torch.version, "cuda", "")),
        "observed_gpu_name": None,
        "expected_allreduce_sum": None,
        "expected_broadcast_checksum": None,
        "broadcast_elements": None,
        "ranks": [],
        "error": None,
    }
    initialized = False
    try:
        if env_world != expected_world:
            raise RuntimeError(
                f"probe world_size mismatch: env WORLD_SIZE={env_world} expected={expected_world}"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("NCCL probe requires CUDA GPU runtime")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if rank == 0:
            artifact["observed_gpu_name"] = str(torch.cuda.get_device_name(local_rank))
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            world_size=env_world,
            rank=rank,
        )
        initialized = True
        expected_sum = float(env_world * (env_world + 1) / 2)
        allreduce_buf = torch.tensor([float(rank + 1)], dtype=torch.float64, device=device)
        dist.all_reduce(allreduce_buf, op=dist.ReduceOp.SUM)
        allreduce_val = float(allreduce_buf.item())
        allreduce_ok = abs(allreduce_val - expected_sum) <= 1e-6

        n_elem = 4096
        expected_checksum = float(
            (torch.arange(n_elem, dtype=torch.float64) * 0.5 + 1.0).sum().item()
        )
        if rank == 0:
            weight_buf = (
                torch.arange(n_elem, dtype=torch.float32, device=device) * 0.5 + 1.0
            )
        else:
            weight_buf = torch.zeros(n_elem, dtype=torch.float32, device=device)
        dist.broadcast(weight_buf, src=0)
        broadcast_checksum = float(weight_buf.double().sum().item())
        broadcast_ok = abs(broadcast_checksum - expected_checksum) <= 1e-2
        payload = torch.tensor(
            [
                float(rank),
                allreduce_val,
                broadcast_checksum,
                1.0 if allreduce_ok else 0.0,
                1.0 if broadcast_ok else 0.0,
            ],
            dtype=torch.float64,
            device=device,
        )
        gathered = [
            torch.zeros(5, dtype=torch.float64, device=device) for _ in range(env_world)
        ]
        dist.all_gather(gathered, payload)
        dist.barrier()
        if rank == 0:
            ranks = []
            for row in gathered:
                ranks.append(
                    {
                        "rank": int(round(float(row[0].item()))),
                        "allreduce_sum": float(row[1].item()),
                        "broadcast_checksum": float(row[2].item()),
                        "allreduce_ok": bool(float(row[3].item()) > 0.5),
                        "broadcast_ok": bool(float(row[4].item()) > 0.5),
                    }
                )
            ranks.sort(key=lambda r: int(r["rank"]))
            nccl_ok = bool(
                len(ranks) == expected_world
                and all(r["allreduce_ok"] for r in ranks)
            )
            weight_sync_ok = bool(
                len(ranks) == expected_world
                and all(r["broadcast_ok"] for r in ranks)
                and len({round(float(r["broadcast_checksum"]), 6) for r in ranks}) == 1
            )
            artifact.update(
                {
                    "rank_count": len(ranks),
                    "nccl_ok": nccl_ok,
                    "weight_sync_ok": weight_sync_ok,
                    "passed": bool(nccl_ok and weight_sync_ok),
                    "expected_allreduce_sum": expected_sum,
                    "expected_broadcast_checksum": expected_checksum,
                    "broadcast_elements": n_elem,
                    "ranks": ranks,
                }
            )
            out_p.write_text(
                json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return 0
    except Exception as exc:  # noqa: BLE001
        artifact["error"] = f"{type(exc).__name__}: {exc}"
        if rank == 0:
            try:
                out_p.write_text(
                    json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            except Exception:  # noqa: BLE001
                pass
        print(f"stageb probe rank={rank} failed: {artifact['error']}", file=sys.stderr)
        return 1
    finally:
        if initialized:
            try:
                dist.destroy_process_group()
            except Exception:  # noqa: BLE001
                pass


def load_stage_b_probe_artifact(
    artifact_or_path: str | os.PathLike[str] | dict[str, Any],
    *,
    expected_world_size: int = EXPECTED_STAGEB_GPUS,
) -> dict[str, Any]:
    """Load and validate independent Stage-B NCCL/weight-sync probe artifact."""
    if isinstance(artifact_or_path, dict):
        artifact = dict(artifact_or_path)
        source_path = None
    else:
        source_path = Path(artifact_or_path)
        if not source_path.is_file():
            raise RunnerError(f"Stage B probe artifact not found: {source_path}")
        try:
            raw = json.loads(source_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise RunnerError(f"invalid Stage B probe artifact JSON {source_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise RunnerError(f"Stage B probe artifact must be a JSON object: {source_path}")
        artifact = raw

    for key in ("nccl_ok", "weight_sync_ok"):
        if not isinstance(artifact.get(key), bool):
            raise RunnerError(f"Stage B probe artifact missing boolean {key}")
    backend = str(artifact.get("backend", "nccl") or "nccl").strip().lower()
    if backend != "nccl":
        raise RunnerError(f"Stage B probe artifact backend must be 'nccl', got {backend!r}")
    if "world_size" in artifact and artifact.get("world_size") is not None:
        try:
            ws = int(artifact["world_size"])
        except (TypeError, ValueError) as exc:
            raise RunnerError(f"invalid probe world_size={artifact.get('world_size')!r}") from exc
        if ws != int(expected_world_size):
            raise RunnerError(
                f"Stage B probe world_size={ws} != expected {expected_world_size}"
            )
    if "rank_count" in artifact and artifact.get("rank_count") is not None:
        try:
            rc = int(artifact["rank_count"])
        except (TypeError, ValueError) as exc:
            raise RunnerError(f"invalid probe rank_count={artifact.get('rank_count')!r}") from exc
        if rc not in (0, int(expected_world_size)):
            raise RunnerError(
                f"Stage B probe rank_count={rc} not in (0, {expected_world_size})"
            )
    ranks = artifact.get("ranks")
    if ranks is not None:
        if not isinstance(ranks, list):
            raise RunnerError("Stage B probe ranks must be a list")
        if not ranks and (bool(artifact["nccl_ok"]) or bool(artifact["weight_sync_ok"])):
            raise RunnerError("Stage B probe has no rank entries but claims success")
        if ranks:
            if len(ranks) != int(expected_world_size):
                raise RunnerError(
                    f"Stage B probe ranks length {len(ranks)} != {expected_world_size}"
                )
            seen_ranks = set()
            for idx, entry in enumerate(ranks):
                if not isinstance(entry, dict):
                    raise RunnerError(f"Stage B probe ranks[{idx}] must be an object")
                if "rank" not in entry:
                    raise RunnerError(f"Stage B probe ranks[{idx}] missing rank")
                seen_ranks.add(int(entry["rank"]))
            if seen_ranks != set(range(int(expected_world_size))):
                raise RunnerError(f"Stage B probe ranks ids mismatch: {sorted(seen_ranks)}")
            ar_vals = [entry.get("allreduce_ok") for entry in ranks]
            bc_vals = [entry.get("broadcast_ok") for entry in ranks]
            if all(isinstance(v, bool) for v in ar_vals):
                if bool(artifact["nccl_ok"]) != bool(all(ar_vals)):
                    raise RunnerError("Stage B probe nccl_ok disagrees with per-rank allreduce_ok")
            if all(isinstance(v, bool) for v in bc_vals):
                if bool(artifact["weight_sync_ok"]) != bool(all(bc_vals)):
                    raise RunnerError(
                        "Stage B probe weight_sync_ok disagrees with per-rank broadcast_ok"
                    )
    result = dict(artifact)
    result["backend"] = backend
    result["world_size"] = int(artifact.get("world_size", expected_world_size) or expected_world_size)
    result.setdefault("rank_count", len(ranks) if isinstance(ranks, list) else int(expected_world_size))
    if source_path is not None:
        result["_artifact_path"] = str(source_path)
        result["_artifact_sha256"] = sha256_file(source_path)
    return result


def run_stageb_probe(
    out_dir: str | os.PathLike[str],
    *,
    nproc: int = EXPECTED_STAGEB_GPUS,
    timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute the real NCCL + weight-broadcast probe and validate its artifact."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    artifact_path = out_p / STAGEB_PROBE_FILENAME
    log_path = out_p / "stage_b_probe.log"
    if artifact_path.exists():
        try:
            artifact_path.unlink()
        except OSError:
            pass
    env = dict(os.environ)
    python_paths = [str(REPO_ROOT), str(REPO_ROOT / "src")]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_paths))
    cmd = build_stageb_probe_cmd(artifact_path, nproc=nproc)
    run = run_logged_command(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        log_path=log_path,
        timeout_seconds=timeout_seconds,
    )
    summary: dict[str, Any] = {
        "ok": False,
        "command": cmd,
        "returncode": run["returncode"],
        "timed_out": bool(run["timed_out"]),
        "elapsed_seconds": run["elapsed_seconds"],
        "log_path": run["log_path"],
        "artifact_path": str(artifact_path),
        "artifact_sha256": None,
        "artifact": None,
        "error": None,
    }
    if run["timed_out"]:
        summary["error"] = f"Stage B probe timed out after {timeout_seconds}s"
        return summary
    if run["returncode"] != 0 and not artifact_path.exists():
        tail = (run.get("log_text") or "")[-800:]
        summary["error"] = f"Stage B probe exited rc={run['returncode']}: {tail}"
        return summary
    if not artifact_path.exists():
        summary["error"] = f"Stage B probe produced no artifact: {artifact_path}"
        return summary
    try:
        artifact = load_stage_b_probe_artifact(artifact_path, expected_world_size=int(nproc))
    except RunnerError as exc:
        summary["error"] = str(exc)
        return summary
    summary["artifact"] = artifact
    summary["artifact_sha256"] = sha256_file(artifact_path)
    summary["ok"] = bool(
        run["returncode"] == 0
        and artifact["nccl_ok"]
        and artifact["weight_sync_ok"]
    )
    if not summary["ok"]:
        summary["error"] = str(
            artifact.get("error")
            or f"probe failed: nccl_ok={artifact['nccl_ok']} weight_sync_ok={artifact['weight_sync_ok']}"
        )
    return summary


def _read_log_text(path: Path, *, max_bytes: int = 8 * 1024 * 1024) -> str:
    try:
        if not path.is_file():
            return ""
        size = path.stat().st_size
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            if size <= max_bytes:
                return f.read()
            return f.read(max_bytes)
    except OSError:
        return ""


def _iter_stageb_log_files(root: Path, seen: set[str]) -> list[Path]:
    out: list[Path] = []
    if not root.is_dir():
        return out
    try:
        candidates = sorted(p for p in root.rglob("*") if p.is_file())
    except OSError:
        return out
    for path in candidates:
        if path.suffix.lower() not in STAGEB_LOG_SUFFIXES:
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
        if len(out) >= 250:
            break
    return out


def _ray_log_dirs() -> list[Path]:
    candidates: list[Path] = []
    ray_tmp = os.environ.get("RAY_TMPDIR")
    if ray_tmp:
        candidates.extend(
            [
                Path(ray_tmp) / "session_latest" / "logs",
                Path(ray_tmp) / "logs",
            ]
        )
    candidates.extend(
        [
            Path("/tmp/ray/session_latest/logs"),
            Path.home() / "ray" / "session_latest" / "logs",
        ]
    )
    return candidates


def collect_stage_b_telemetry(
    *,
    staleness_log_text: str = "",
    staleness_log_path: str | os.PathLike[str] | None = None,
    kv_sources: list[dict[str, Any]] | None = None,
    scan_dirs: list[str | os.PathLike[str]] | None = None,
    ray_log_dirs: list[str | os.PathLike[str]] | None = None,
) -> dict[str, Any]:
    """Collect real Stage-B telemetry from verl/vLLM logs and artifacts.

    Producers (no hand-set env vars):
    - ``staleness_age``: verl v1 trainer metric
      ``training/off_policy/trajectory_staleness/mean`` parsed from the real
      10-step run log;
    - ``kv_blocks``: real vLLM engine log ``GPU KV cache size: ... tokens`` /
      ``block_size`` (or direct ``num_gpu_blocks``) from stage dirs + Ray logs;
    - ``peak_vram_gib``: verl worker ``perf/max_memory_allocated_gb`` and
      ``_emit_actor_metrics`` CUDA peak.
    """
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()
    kv_entries: list[dict[str, Any]] = []
    for src in kv_sources or []:
        if not isinstance(src, dict):
            continue
        text = str(src.get("text", "") or "")
        path_str = str(src.get("path", "") or "")
        label = str(src.get("label", "") or path_str or "log_text")
        if path_str:
            try:
                key = str(Path(path_str).resolve())
            except OSError:
                key = path_str
            if key in seen and not text:
                continue
            seen.add(key)
        if not text:
            continue
        sources.append({"kind": "kv_log", "path": path_str or None, "label": label})
        kv_entries.append({"path": path_str or None, "label": label, "text": text})
    scan_paths: list[Path] = []
    for raw in scan_dirs or []:
        if raw is not None:
            scan_paths.append(Path(raw))
    for raw in ray_log_dirs if ray_log_dirs is not None else _ray_log_dirs():
        if raw is not None:
            scan_paths.append(Path(raw))
    for root in scan_paths:
        for path in _iter_stageb_log_files(root, seen):
            text = _read_log_text(path)
            if not text:
                continue
            sources.append({"kind": "kv_log_file", "path": str(path), "label": path.name})
            kv_entries.append({"path": str(path), "label": path.name, "text": text})

    staleness_metrics = extract_staleness_metrics_from_log(staleness_log_text)
    staleness_age = staleness_metrics.get("staleness_age")
    staleness_source: dict[str, Any] | None = None
    if staleness_age is not None:
        staleness_source = {
            "path": str(staleness_log_path) if staleness_log_path else None,
            "sha256": sha256_file(staleness_log_path)
            if staleness_log_path and Path(staleness_log_path).is_file()
            else None,
            "kind": "verl_training_log_metric",
            "metric_key": "training/off_policy/trajectory_staleness/mean",
        }
    if staleness_age is None:
        for entry in kv_entries:
            m = extract_staleness_metrics_from_log(entry["text"])
            if m.get("staleness_age") is not None:
                staleness_metrics = m
                staleness_age = m.get("staleness_age")
                staleness_source = {
                    "path": entry.get("path"),
                    "sha256": sha256_file(entry["path"])
                    if entry.get("path") and Path(entry["path"]).is_file()
                    else None,
                    "kind": "verl_training_log_metric",
                    "metric_key": "training/off_policy/trajectory_staleness/mean",
                }
                break

    best_kv: dict[str, Any] | None = None
    best_kv_source: dict[str, Any] | None = None
    for entry in kv_entries:
        stats = extract_kv_cache_stats_from_log(entry["text"])
        blocks = stats.get("kv_blocks")
        if blocks is None:
            continue
        if best_kv is None or int(blocks) < int(best_kv["kv_blocks"]):
            best_kv = stats
            best_kv_source = {
                "path": entry.get("path"),
                "label": entry.get("label"),
                "sha256": sha256_file(entry["path"])
                if entry.get("path") and Path(entry["path"]).is_file()
                else None,
                "kind": "vllm_kv_cache_log",
                "match_count": stats.get("match_count"),
            }
    if best_kv is None:
        best_kv = extract_kv_cache_stats_from_log("")

    peak_vram: float | None = None
    peak_source: dict[str, Any] | None = None
    all_texts: list[tuple[str | None, str]] = []
    if staleness_log_text:
        all_texts.append((str(staleness_log_path) if staleness_log_path else None, staleness_log_text))
    all_texts.extend((entry.get("path"), entry["text"]) for entry in kv_entries)
    for path_str, text in all_texts:
        val = extract_peak_vram_from_log(text)
        if val is not None and (peak_vram is None or val > peak_vram):
            peak_vram = val
            peak_source = {
                "path": path_str,
                "sha256": sha256_file(path_str)
                if path_str and Path(path_str).is_file()
                else None,
                "kind": "verl_worker_perf_metric",
                "metric_key": "perf/max_memory_allocated_gb",
            }
    return {
        "schema_version": STAGEB_TELEMETRY_SCHEMA,
        "staleness_age": staleness_age,
        "staleness_metrics": staleness_metrics,
        "staleness_source": staleness_source,
        "kv_blocks": best_kv.get("kv_blocks"),
        "kv_cache_stats": best_kv,
        "kv_blocks_source": best_kv_source,
        "peak_vram_gib": peak_vram,
        "peak_vram_source": peak_source,
        "sources": sources,
    }


def check_autodl_gates(
    report: dict[str, Any],
    *,
    max_gpu_hours_per_step: float = MAX_GPU_HOURS_PER_STEP,
    max_total_gpu_hours: float = MAX_GPU_HOURS_TOTAL,
    max_vram_gib: float = MAX_VRAM_GIB,
) -> dict[str, Any]:
    """Pure evaluator for Gate 5b-AutoDL report."""
    stage_b = report.get("stage_b_1step", {}) or {}
    gate10 = report.get("step_time_gate", {}) or {}
    failures: list[str] = []

    def _finite_num(value: Any) -> float | None:
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        out = float(value)
        return out if math.isfinite(out) else None

    if int(stage_b.get("fsdp_size", 0) or 0) != 4:
        failures.append("stage_b_1step.fsdp_size != 4")
    if int(stage_b.get("n_gpus_per_node", 0) or 0) != 4:
        failures.append("stage_b_1step.n_gpus_per_node != 4")
    if not bool(stage_b.get("nccl_ok", False)):
        failures.append("stage_b_1step.nccl_ok is false/missing")
    if not bool(stage_b.get("weight_sync_ok", False)):
        failures.append("stage_b_1step.weight_sync_ok is false/missing")
    if not bool(stage_b.get("ok", False)):
        failures.append("stage_b_1step.ok is false/missing")
    kv_blocks = int(stage_b.get("kv_blocks", 0) or 0)
    if kv_blocks <= 0:
        failures.append("stage_b_1step.kv_blocks missing/non-positive")
    stage_b_peak = _finite_num(stage_b.get("peak_vram_gib"))
    if stage_b_peak is None or stage_b_peak <= 0:
        failures.append("stage_b_1step.peak_vram_gib missing/non-positive")
    elif stage_b_peak > max_vram_gib:
        failures.append(f"stage_b_1step.peak_vram_gib={stage_b_peak:.2f} > {max_vram_gib}")

    steps = int(gate10.get("steps", 0) or 0)
    n_gpus = int(gate10.get("n_gpus", 0) or 0)
    wall_seconds = float(gate10.get("wall_seconds", 0.0) or 0.0)
    batch = gate10.get("batch", [16, 8])
    peak_vram = _finite_num(gate10.get("peak_vram_gib"))
    if steps != MAX_STEPS:
        failures.append(f"step_time_gate.steps={steps} != {MAX_STEPS}")
    if steps > MAX_STEPS:
        failures.append("step_time_gate launches more than the 10-step gate (80-step is forbidden)")
    if n_gpus != 4:
        failures.append(f"step_time_gate.n_gpus={n_gpus} != 4")
    if list(batch) != [16, 8]:
        failures.append(f"step_time_gate.batch={batch} != [16, 8]")
    if wall_seconds <= 0:
        failures.append("step_time_gate.wall_seconds must be > 0")
    gpu_hours = wall_seconds * n_gpus / 3600.0
    gpu_hours_per_step = gpu_hours / steps if steps > 0 else float("inf")
    if gpu_hours_per_step > max_gpu_hours_per_step:
        failures.append(f"gpu_hours_per_step={gpu_hours_per_step:.4f} > {max_gpu_hours_per_step}")
    if gpu_hours > max_total_gpu_hours:
        failures.append(f"total_gpu_hours={gpu_hours:.4f} > {max_total_gpu_hours}")
    if peak_vram is None or peak_vram <= 0:
        failures.append("step_time_gate.peak_vram_gib missing/non-positive")
    elif peak_vram > max_vram_gib:
        failures.append(f"peak_vram_gib={peak_vram:.2f} > {max_vram_gib}")
    staleness = _finite_num(gate10.get("staleness_age"))
    kl0 = _finite_num(gate10.get("kl_0"))
    if staleness is None:
        failures.append("step_time_gate.staleness_age missing/non-numeric")
    elif not (8.0 <= staleness <= 14.0):
        failures.append(f"step_time_gate.staleness_age={staleness:.3f} outside locked [8,14]")
    if kl0 is None:
        failures.append("step_time_gate.kl_0 missing/non-numeric")
    elif kl0 <= 0.0:
        failures.append(f"step_time_gate.kl_0={kl0!r} must be > 0")

    return {
        "passed": not failures,
        "verdict": "PASS" if not failures else "NO_GO",
        "failures": failures,
        "gpu_hours_total": gpu_hours,
        "gpu_hours_per_step": gpu_hours_per_step,
        "limits": {
            "max_gpu_hours_per_step": max_gpu_hours_per_step,
            "max_total_gpu_hours": max_total_gpu_hours,
            "max_vram_gib": max_vram_gib,
            "max_steps": MAX_STEPS,
        },
        "note": "Stage B only; 80-step matrix remains blocked until anti/Reviewer approve docs/audit/gate5b.md",
    }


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


def assemble_autodl_report(
    out_dir: str | Path,
    *,
    composed_cfg: Any,
    step_wall_secs: float,
    peak_vram_gib: float,
    kv_blocks: int,
    stage_b_metrics: dict[str, Any] | None = None,
    step_metrics: dict[str, Any] | None = None,
    stage_b_probe_path: str | Path | None = None,
    telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble ``out_dir/autodl_report.json`` from measured Stage B evidence.

    Never hardcodes NCCL/weight-sync success and never coerces missing
    staleness/kl_0/kv_blocks to 0.0.  ``nccl_ok`` / ``weight_sync_ok`` are
    consumed from the real probe artifact produced by ``run_stageb_probe()``
    (or an explicitly injected independent artifact via
    ``stage_b_probe_path``).  ``kv_blocks``/``staleness_age`` come from real
    verl/vLLM log telemetry or explicit measured evidence; no manual env-var
    fallback is used.  Missing telemetry stays missing and fails closed.
    """
    from gate5b.evidence_collector import collect_runtime_evidence

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = _as_mapping(composed_cfg)
    runtime = collect_runtime_evidence(out_path)
    actor_metrics = runtime["actor_metrics"]
    stage_metrics = dict(stage_b_metrics or (actor_metrics[0] if actor_metrics else {}) or {})
    final_metrics = dict(step_metrics or (actor_metrics[-1] if actor_metrics else {}) or {})

    probe_path: Path | None = None
    if stage_b_probe_path is not None:
        probe_path = Path(stage_b_probe_path)
    elif (out_path / STAGEB_PROBE_FILENAME).is_file():
        probe_path = out_path / STAGEB_PROBE_FILENAME
    probe_summary: dict[str, Any] | None = None
    if probe_path is not None:
        probe_artifact = load_stage_b_probe_artifact(
            probe_path, expected_world_size=EXPECTED_STAGEB_GPUS
        )
        stage_metrics["nccl_ok"] = bool(probe_artifact["nccl_ok"])
        stage_metrics["weight_sync_ok"] = bool(probe_artifact["weight_sync_ok"])
        probe_summary = {
            "artifact_path": str(probe_path),
            "artifact_sha256": probe_artifact.get("_artifact_sha256")
            or sha256_file(probe_path),
            "schema_version": probe_artifact.get("schema_version"),
            "probe_kind": probe_artifact.get("probe_kind"),
            "backend": probe_artifact.get("backend"),
            "world_size": int(probe_artifact.get("world_size", EXPECTED_STAGEB_GPUS)),
            "rank_count": int(probe_artifact.get("rank_count", 0) or 0),
            "nccl_ok": bool(probe_artifact["nccl_ok"]),
            "weight_sync_ok": bool(probe_artifact["weight_sync_ok"]),
            "passed": bool(probe_artifact["nccl_ok"] and probe_artifact["weight_sync_ok"]),
            "error": probe_artifact.get("error"),
        }

    fsdp_size = int(_safe_float(_nested_get(cfg, "actor_rollout_ref.actor.fsdp_config.fsdp_size", 0), 0))
    n_gpus_per_node = int(_safe_float(_nested_get(cfg, "trainer.n_gpus_per_node", 0), 0))
    nnodes = int(_safe_float(_nested_get(cfg, "trainer.nnodes", 1), 1))
    train_batch_size = int(_safe_float(_nested_get(cfg, "data.train_batch_size", 0), 0))
    rollout_n = int(_safe_float(_nested_get(cfg, "actor_rollout_ref.rollout.n", 0), 0))
    steps = int(_safe_float(_nested_get(cfg, "trainer.total_training_steps", 0), 0))

    def _metric_float(source: dict[str, Any], *keys: str) -> float | None:
        for key in keys:
            if key in source and source[key] is not None:
                value = _safe_float(source[key], float("nan"))
                if math.isfinite(value):
                    return value
        return None

    telemetry = dict(telemetry or {})
    if "staleness_age" in telemetry and telemetry.get("staleness_age") is not None:
        try:
            final_metrics.setdefault("staleness_age", float(telemetry["staleness_age"]))
        except (TypeError, ValueError):
            pass
    if "kv_blocks" in telemetry and telemetry.get("kv_blocks") is not None:
        try:
            stage_metrics.setdefault("kv_blocks", int(telemetry["kv_blocks"]))
        except (TypeError, ValueError):
            pass
    if "peak_vram_gib" in telemetry and telemetry.get("peak_vram_gib") is not None:
        try:
            tv = float(telemetry["peak_vram_gib"])
            if tv > float(peak_vram_gib or 0.0):
                peak_vram_gib = tv
            final_metrics.setdefault("peak_vram_gib", tv)
        except (TypeError, ValueError):
            pass

    staleness_age = _metric_float(final_metrics, "staleness_age")
    kl_0 = _metric_float(stage_metrics, "kl_0", "d_kl_ps_q")
    if staleness_age is not None and not math.isfinite(float(staleness_age)):
        staleness_age = None
    if kl_0 is not None and not math.isfinite(float(kl_0)):
        kl_0 = None

    peak_vram = _safe_float(peak_vram_gib, 0.0)
    if peak_vram <= 0:
        measured_peak = _metric_float(final_metrics, "peak_vram_gib") or _metric_float(stage_metrics, "peak_vram_gib")
        if measured_peak is not None:
            peak_vram = float(measured_peak)
    effective_kv_blocks = int(kv_blocks or 0)
    if effective_kv_blocks <= 0:
        measured_blocks = _metric_float(stage_metrics, "kv_blocks") or _metric_float(final_metrics, "kv_blocks")
        if measured_blocks is not None:
            effective_kv_blocks = int(measured_blocks)
    nccl_ok = bool(stage_metrics.get("nccl_ok", False))
    weight_sync_ok = bool(stage_metrics.get("weight_sync_ok", False))
    stage_b_ok = bool(
        fsdp_size == 4
        and n_gpus_per_node == 4
        and nccl_ok
        and weight_sync_ok
        and effective_kv_blocks > 0
        and peak_vram > 0
        and peak_vram <= MAX_VRAM_GIB
    )

    git_prov = collect_git_provenance()
    report: dict[str, Any] = {
        "schema": "gate5b_autodl_report_v2",
        "git_head": git_prov["git_head"],
        "git_head_short": git_prov["git_head_short"],
        "git_dirty": git_prov["git_dirty"],
        "git_error": git_prov["git_error"],
        "stage_b_1step": {
            "ok": bool(stage_b_ok),
            "fsdp_size": fsdp_size,
            "n_gpus_per_node": n_gpus_per_node,
            "nccl_ok": bool(nccl_ok),
            "weight_sync_ok": bool(weight_sync_ok),
            "kv_blocks": int(effective_kv_blocks),
            "peak_vram_gib": float(peak_vram),
            "telemetry_present": bool(stage_metrics),
            "probe": probe_summary,
            "probe_verified": bool(probe_summary is not None and probe_summary.get("passed")),
        },
        "step_time_gate": {
            "steps": steps,
            "n_gpus": n_gpus_per_node * max(1, nnodes),
            "batch": [train_batch_size, rollout_n],
            "wall_seconds": _safe_float(step_wall_secs, 0.0),
            "peak_vram_gib": float(peak_vram),
            "staleness_age": (float(staleness_age) if staleness_age is not None else None),
            "kl_0": (float(kl_0) if kl_0 is not None else None),
            "telemetry_present": bool(final_metrics),
        },
        "runtime_evidence_dir": runtime["evidence_dir"],
        "stage_b_telemetry": telemetry if telemetry else None,
        "counts": {
            "trajectories": len(runtime["trajectories"]),
            "rewards": len(runtime["rewards"]),
            "adv_hook": len(runtime["adv_hook"]),
            "actor_metrics": len(actor_metrics),
        },
    }
    report_path = out_path / "autodl_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_sha256_manifest(out_path)
    return report


def build_autodl_overrides(out_dir: Path, *, steps: int) -> dict[str, Any]:
    if steps not in (1, MAX_STEPS):
        raise ValueError(f"Stage B allows 1-step multigpu check or 10-step timing gate only, got {steps}")
    overrides: dict[str, Any] = {
        "trainer.total_training_steps": steps,
        "actor_rollout_ref.actor.optim.total_training_steps": steps,
        "data.train_batch_size": 16 if steps == MAX_STEPS else 2,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 16 if steps == MAX_STEPS else 2,
        "actor_rollout_ref.rollout.n": 8 if steps == MAX_STEPS else 2,
        "trainer.save_freq": 1,
        "trainer.experiment_name": f"gate5b_autodl_{steps}step",
        "trainer.default_local_dir": str(out_dir / f"checkpoints_{steps}step"),
        "gate5b.inject_fault_5xx": False,
    }
    if steps == 1:
        overrides["actor_rollout_ref.actor.optim.lr_warmup_steps"] = 0
        overrides["actor_rollout_ref.actor.optim.lr_scheduler_type"] = "constant"
    return overrides


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "gate5b_autodl.yaml"))
    ap.add_argument(
        "--step10-config",
        default=str(REPO_ROOT / "configs" / "gate5b_async_prod.yaml"),
        help="10-step step-time gate overlay (production high-lag async overlay, steps overridden to 10)",
    )
    ap.add_argument("--verl-dir", default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "gate5b_autodl"))
    ap.add_argument("--model-path", default=None, help="Override base model path")
    ap.add_argument(
        "--pool-jsonl",
        default=None,
        help="Optional pool_prod_2000.jsonl / candidates.jsonl source (preserves boundary metadata + heavy bucket)",
    )
    ap.add_argument("--max-num-tools", type=int, default=None)
    ap.add_argument("--no-boundary", action="store_true")
    ap.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    ap.add_argument(
        "--stage-b-probe-json",
        default=None,
        help="Independent measured Stage-B NCCL/weight-sync probe artifact JSON (else auto-run torchrun 4-GPU probe)",
    )
    ap.add_argument(
        "--probe-timeout-seconds",
        type=float,
        default=DEFAULT_PROBE_TIMEOUT_SECONDS,
        help="Watchdog timeout for the auto-run Stage-B NCCL/weight-sync probe",
    )
    ap.add_argument(
        "--probe-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--probe-out",
        default=None,
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--probe-world-size",
        type=int,
        default=EXPECTED_STAGEB_GPUS,
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--arm-preset",
        default=None,
        help="Select gate5b.arm_presets entry (arm2b|arm1|arm2a)",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Read existing <out-dir>/autodl_report.json and evaluate fail-closed (nonzero on fail/missing)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if getattr(args, "probe_worker", False):
        if not getattr(args, "probe_out", None):
            print("ERROR: --probe-out is required with --probe-worker", file=sys.stderr)
            return 2
        return run_probe_worker(
            args.probe_out,
            world_size=int(getattr(args, "probe_world_size", EXPECTED_STAGEB_GPUS)),
        )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.evaluate_only:
        report_path = out_dir / "autodl_report.json"
        if not report_path.exists():
            print(f"ERROR: missing Stage B report: {report_path}", file=sys.stderr)
            return 3
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: invalid autodl_report.json: {exc}", file=sys.stderr)
            return 3
        verdict = check_autodl_gates(report if isinstance(report, dict) else {})
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return 0 if verdict["passed"] else 1
    verl_dir = find_verl_dir(args.verl_dir)
    try:
        patch_status = run_patch_validation(verl_dir)
    except RunnerError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if verl_dir is None:
        print("ERROR: --verl-dir (or GATE5B_VERL_DIR) is required", file=sys.stderr)
        return 2
    csv_max_tools = args.max_num_tools if args.max_num_tools is not None else (None if args.pool_jsonl else 42)
    prompt_info = prepare_gate5b_prompt_jsonl(
        out_dir,
        limit=16,
        source_jsonl=args.pool_jsonl,
        max_num_tools=csv_max_tools,
        include_boundary=not args.no_boundary,
    )
    model_info = resolve_model_path_info(getattr(args, "model_path", None))
    model_path = model_info["model_path"]
    ov_1 = build_autodl_overrides(out_dir, steps=1)
    ov_1["data.train_files"] = prompt_info["path"]
    ov_1["data.val_files"] = prompt_info["path"]
    ov_1["actor_rollout_ref.model.path"] = model_path
    ov_10 = build_autodl_overrides(out_dir, steps=MAX_STEPS)
    ov_10["data.train_files"] = prompt_info["path"]
    ov_10["data.val_files"] = prompt_info["path"]
    ov_10["actor_rollout_ref.model.path"] = model_path
    stage_b_dir = out_dir / "1step"
    step_dir = out_dir / "10step"
    cfg_1step_path = compose_verl_config(
        verl_dir,
        args.config,
        stage_b_dir,
        ov_1,
        config_name="composed_1step",
        model_path=model_path,
        arm_preset=args.arm_preset,
    )
    cfg_10step_path = compose_verl_config(
        verl_dir,
        args.step10_config,
        step_dir,
        ov_10,
        config_name="composed_10step",
        model_path=model_path,
        arm_preset=args.arm_preset,
    )
    cmd_1step = build_main_ppo_cmd(cfg_1step_path)
    cmd_10step = build_main_ppo_cmd(cfg_10step_path)
    meta: dict[str, Any] = {
        "script": "scripts/gate5b_autodl_run.py",
        "stage": "Gate 5b-AutoDL (4xRTX 4090, <=1.0 GPU-h)",
        "verl_commit": "9cd40aac10c2412ddb31fcc1728a14d0501e83a4",
        "config_1step": str(cfg_1step_path),
        "config_10step": str(cfg_10step_path),
        "config_1step_overlay": str(args.config),
        "config_10step_overlay": str(args.step10_config),
        "configs": [str(cfg_1step_path), str(cfg_10step_path)],
        "commands": [cmd_1step, cmd_10step],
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
        "timeout_seconds_per_stage": float(args.timeout_seconds),
        "patch_validation": patch_status,
        "dry_run": bool(args.dry_run),
        "budget_gpu_hours": MAX_GPU_HOURS_TOTAL,
        "step_time_gate": {"steps": MAX_STEPS, "batch": [16, 8], "limit_gpu_hours_per_step": MAX_GPU_HOURS_PER_STEP},
    }
    if args.dry_run:
        meta["status"] = "dry_run"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    from gate5b.evidence_collector import collect_runtime_evidence, reset_runtime_evidence

    reset_runtime_evidence(stage_b_dir)
    env1 = subprocess_env(verl_dir, composed_config=cfg_1step_path)
    run1 = run_logged_command(
        cmd_1step,
        cwd=REPO_ROOT,
        env=env1,
        log_path=stage_b_dir / "verl_run.log",
        timeout_seconds=args.timeout_seconds,
    )
    meta["returncode_1step"] = run1["returncode"]
    meta["wall_seconds_1step"] = run1["elapsed_seconds"]
    meta["timed_out_1step"] = bool(run1["timed_out"])
    meta["logs_1step"] = run1["log_path"]
    meta["actual_lr_values_1step"] = extract_lr_values_from_log(run1["log_text"])
    meta["filter_groups_1step"] = extract_filter_group_metrics_from_log(run1["log_text"])
    if run1["returncode"] != 0:
        meta["status"] = "stage_b_1step_timeout" if run1["timed_out"] else "stage_b_1step_failed"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        return 124 if run1["timed_out"] else run1["returncode"]

    # Real Stage-B NCCL + weight-sync probe producer (or explicit independent artifact).
    probe_artifact_path: Path | None = None
    probe_summary: dict[str, Any] = {}
    if args.stage_b_probe_json:
        src_probe = Path(args.stage_b_probe_json).resolve()
        try:
            artifact = load_stage_b_probe_artifact(
                src_probe, expected_world_size=EXPECTED_STAGEB_GPUS
            )
        except RunnerError as exc:
            meta["status"] = "stage_b_probe_failed"
            meta["stage_b_probe"] = {
                "ok": False,
                "source_artifact_path": str(src_probe),
                "error": str(exc),
            }
            write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
            print(f"ERROR: Stage B probe artifact invalid: {exc}", file=sys.stderr)
            return 7
        dest_probe = out_dir / STAGEB_PROBE_FILENAME
        try:
            if src_probe.resolve() != dest_probe.resolve():
                shutil.copyfile(src_probe, dest_probe)
            artifact = load_stage_b_probe_artifact(
                dest_probe, expected_world_size=EXPECTED_STAGEB_GPUS
            )
            probe_artifact_path = dest_probe
            probe_summary = {
                "ok": bool(artifact["nccl_ok"] and artifact["weight_sync_ok"]),
                "source": "independent_artifact",
                "source_artifact_path": str(src_probe),
                "artifact_path": str(dest_probe),
                "artifact_sha256": sha256_file(dest_probe),
                "nccl_ok": bool(artifact["nccl_ok"]),
                "weight_sync_ok": bool(artifact["weight_sync_ok"]),
                "world_size": int(artifact.get("world_size", EXPECTED_STAGEB_GPUS)),
                "rank_count": int(artifact.get("rank_count", 0) or 0),
                "error": artifact.get("error"),
            }
        except Exception as exc:  # noqa: BLE001
            meta["status"] = "stage_b_probe_failed"
            meta["stage_b_probe"] = {
                "ok": False,
                "source": "independent_artifact",
                "source_artifact_path": str(src_probe),
                "error": str(exc),
            }
            write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
            print(f"ERROR: Stage B probe artifact copy failed: {exc}", file=sys.stderr)
            return 7
    else:
        probe_run = run_stageb_probe(
            out_dir,
            nproc=EXPECTED_STAGEB_GPUS,
            timeout_seconds=float(args.probe_timeout_seconds),
        )
        probe_artifact = probe_run.get("artifact") if isinstance(probe_run.get("artifact"), dict) else {}
        probe_summary = {
            "ok": bool(probe_run.get("ok")),
            "source": "auto_torchrun_probe",
            "command": probe_run.get("command"),
            "returncode": probe_run.get("returncode"),
            "timed_out": bool(probe_run.get("timed_out", False)),
            "elapsed_seconds": probe_run.get("elapsed_seconds"),
            "log_path": probe_run.get("log_path"),
            "artifact_path": probe_run.get("artifact_path"),
            "artifact_sha256": probe_run.get("artifact_sha256"),
            "nccl_ok": bool(probe_artifact.get("nccl_ok", False)),
            "weight_sync_ok": bool(probe_artifact.get("weight_sync_ok", False)),
            "world_size": int(probe_artifact.get("world_size", EXPECTED_STAGEB_GPUS) or 0),
            "rank_count": int(probe_artifact.get("rank_count", 0) or 0),
            "error": probe_run.get("error"),
        }
        if probe_run.get("artifact_path") and Path(str(probe_run["artifact_path"])).is_file():
            probe_artifact_path = Path(str(probe_run["artifact_path"]))
    meta["stage_b_probe"] = probe_summary
    if not probe_summary.get("ok"):
        meta["status"] = "stage_b_probe_failed"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        print(
            f"ERROR: Stage B NCCL/weight-sync probe failed: {probe_summary.get('error')}",
            file=sys.stderr,
        )
        return 7
    reset_runtime_evidence(step_dir)
    env10 = subprocess_env(verl_dir, composed_config=cfg_10step_path)
    run10 = run_logged_command(
        cmd_10step,
        cwd=REPO_ROOT,
        env=env10,
        log_path=step_dir / "verl_run.log",
        timeout_seconds=args.timeout_seconds,
    )
    meta["returncode_10step"] = run10["returncode"]
    wall_10 = run10["elapsed_seconds"]
    meta["wall_seconds_10step"] = wall_10
    meta["timed_out_10step"] = bool(run10["timed_out"])
    meta["logs_10step"] = run10["log_path"]
    meta["actual_lr_values_10step"] = extract_lr_values_from_log(run10["log_text"])
    meta["filter_groups_10step"] = extract_filter_group_metrics_from_log(run10["log_text"])
    if run10["returncode"] != 0:
        meta["status"] = "step_time_gate_timeout" if run10["timed_out"] else "step_time_gate_failed"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        return 124 if run10["timed_out"] else run10["returncode"]
    stage_b_ev = collect_runtime_evidence(stage_b_dir)
    step_ev = collect_runtime_evidence(step_dir)
    stage_b_metrics = dict(stage_b_ev["actor_metrics"][0]) if stage_b_ev["actor_metrics"] else {}
    step_metrics = dict(step_ev["actor_metrics"][-1]) if step_ev["actor_metrics"] else {}
    if probe_artifact_path is not None:
        try:
            artifact = load_stage_b_probe_artifact(
                probe_artifact_path, expected_world_size=EXPECTED_STAGEB_GPUS
            )
            stage_b_metrics["nccl_ok"] = bool(artifact["nccl_ok"])
            stage_b_metrics["weight_sync_ok"] = bool(artifact["weight_sync_ok"])
        except RunnerError as exc:
            meta["status"] = "stage_b_probe_failed"
            meta["stage_b_probe_error"] = str(exc)
            write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
            print(f"ERROR: Stage B probe artifact disappeared/invalid: {exc}", file=sys.stderr)
            return 7
    peak_from_metrics = [
        _safe_float(m.get("peak_vram_gib", 0.0), 0.0)
        for m in (stage_b_ev["actor_metrics"] + step_ev["actor_metrics"])
        if isinstance(m, dict)
    ]
    peak_vram = max(peak_from_metrics) if peak_from_metrics else 0.0
    # Real Stage-B telemetry producer: parse real verl/vLLM logs/artifacts
    # (staleness from 10-step trainer metric, KV blocks from vLLM logs, peak
    # VRAM from worker perf metrics) instead of relying on manual env vars.
    telemetry = collect_stage_b_telemetry(
        staleness_log_text=run10["log_text"],
        staleness_log_path=run10["log_path"],
        kv_sources=[
            {"path": run1["log_path"], "label": "1step_verl_run", "text": run1["log_text"]},
            {"path": run10["log_path"], "label": "10step_verl_run", "text": run10["log_text"]},
        ],
        scan_dirs=[stage_b_dir, step_dir],
    )
    telemetry_path = out_dir / STAGEB_TELEMETRY_FILENAME
    telemetry_path.write_text(
        json.dumps(telemetry, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    telemetry_summary = {
        "schema_version": telemetry.get("schema_version"),
        "artifact_path": str(telemetry_path),
        "artifact_sha256": sha256_file(telemetry_path),
        "staleness_age": telemetry.get("staleness_age"),
        "staleness_source": telemetry.get("staleness_source"),
        "kv_blocks": telemetry.get("kv_blocks"),
        "kv_blocks_source": telemetry.get("kv_blocks_source"),
        "peak_vram_gib": telemetry.get("peak_vram_gib"),
        "peak_vram_source": telemetry.get("peak_vram_source"),
    }
    meta["stage_b_telemetry"] = telemetry_summary
    if telemetry.get("kv_blocks"):
        stage_b_metrics["kv_blocks"] = int(telemetry["kv_blocks"])
    if telemetry.get("staleness_age") is not None:
        step_metrics["staleness_age"] = float(telemetry["staleness_age"])
    if telemetry.get("peak_vram_gib") is not None:
        peak_vram = max(float(peak_vram), float(telemetry["peak_vram_gib"]))
        step_metrics.setdefault("peak_vram_gib", float(peak_vram))
    kv_blocks = int(telemetry["kv_blocks"] or 0) if telemetry.get("kv_blocks") else 0
    # P0-1 producer: assemble report from separate 1-step/10-step evidence dirs.
    report = assemble_autodl_report(
        out_dir,
        composed_cfg=cfg_10step_path,
        step_wall_secs=wall_10,
        peak_vram_gib=peak_vram,
        kv_blocks=kv_blocks,
        stage_b_metrics=stage_b_metrics,
        step_metrics=step_metrics,
        stage_b_probe_path=probe_artifact_path,
        telemetry=telemetry,
    )
    report_path = out_dir / "autodl_report.json"
    meta["report_path"] = str(report_path)
    if not report_path.exists():
        meta["status"] = "missing_report"
        write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl"})
        print(f"ERROR: missing Stage B report: {report_path}", file=sys.stderr)
        return 3
    report = json.loads(report_path.read_text(encoding="utf-8"))
    verdict = check_autodl_gates(report)
    meta["verdict"] = verdict
    meta["status"] = "pass" if verdict["passed"] else "no_go"
    write_meta_and_manifest(out_dir, meta, {"stage": "gate5b_autodl", "verdict": verdict["verdict"]})
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
