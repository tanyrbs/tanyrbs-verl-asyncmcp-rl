#!/usr/bin/env python3
"""One-command watchdog for long GPU / OpenEnv runs.

Starts (or attaches to) a long-running process and drives the full operational
loop without repeated shell polling:

  startup readiness -> data-flow proof -> heartbeat -> step-file progress ->
  rsync to Drive every N steps -> immediate failure/stall exit + diagnostics.

Checks (all configured via CLI, recorded in ``runs/<run_id>/watchdog_manifest.json``):
  * process liveness / exit code (launch mode returns the exact child rc);
  * monitored log failure patterns (Traceback, ERROR, OOM/out of memory, Killed,
    CUDA error/NCCL error + optional ``--extra-fail-pattern`` regexes);
  * startup readiness: AWM ``GET /health`` shows real data flow
    (``explicit_concurrent``/``active_sessions``/reset counters grow,
    ``serialized_fallback == 0``) AND target GPU utilization rises for
    consecutive samples with non-trivial VRAM use;
  * runtime health: AWM health/fallback, GPU util/memory + nvidia-smi visible
    target (descendant) PIDs, stall timeout on log/progress-file growth,
    sustained GPU-idle timeout, optional AWM no-activity warning;
  * /dev/shm baseline (``GATE5B_SHM_DIR`` or ``/dev/shm``) and post-exit
    residual ``openenv_awm_*`` / ``gate5b_*`` check;
  * progress-based rsync to ``--drive-dir`` at every ``--sync-every-steps``
    multiple (step markers in log, else line counts of actor_metrics.jsonl /
    rollouts.jsonl / trajectories.jsonl), plus one final rsync at exit.
    Missing Drive mount or rsync failure is reported explicitly, never silent.

Outputs (fixed, machine-readable; no repeated shell):
  * ``runs/<run_id>/watchdog_events.jsonl``  heartbeat/event stream
  * ``runs/<run_id>/watchdog_manifest.json`` resolved config at start
  * ``runs/<run_id>/watchdog_summary.json``   final summary (also printed as
    ``WATCHDOG_SUMMARY <json>`` on stdout; nonzero exit on failure)

Examples:
  # launch and supervise a training run (exact child exit code)
  python scripts/watch_run.py --run-id arm2b_80step \\
    --run-dir runs/arm2b_80step --log runs/arm2b_80step/verl_run.log \\
    --drive-dir /content/drive/MyDrive/AsyncMCP-RL/runs/arm2b_80step \\
    --awm-url http://127.0.0.1:18900 --gpu-index 0 --sync-every-steps 10 \\
    --stall-timeout 900 --health-interval 20 -- \\
    python scripts/train_verl.py --arm arm2b_rsc --steps 80 --out-dir runs/arm2b_80step ...

  # attach to an already-running process
  python scripts/watch_run.py --run-id s2_teacher_pilot_think \\
    --run-dir runs/s2_teacher_pilot_think --log /tmp/s2_think.log \\
    --pid 123456 --drive-dir /content/drive/MyDrive/AsyncMCP-RL/runs/s2_teacher_pilot_think \\
    --awm-url http://127.0.0.1:18900

  # CPU-only / SFT steps without OpenEnv + GPU checks (honest skip flags recorded)
  python scripts/watch_run.py ... --skip-awm --skip-gpu -- python scripts/train_arm0_sft.py ...

Exit codes: 0 = clean success; 1 = run/health/stall/shm/backup failure;
2 = CLI/config/Drive/lock/startup validation failure; 128+sig on signal.
No new config/env hyperparameter chains: all knobs are CLI args in the manifest.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AWM_URL = "http://127.0.0.1:18900"
SHM_PREFIXES = ("openenv_awm_", "gate5b_")
DEFAULT_FAIL_PATTERNS = (
    r"Traceback \(most recent call last\)",
    r"\bERROR\b",
    r"(?i)out of memory",
    r"(?i)OutOfMemoryError|OOMKilled",
    r"\bKilled\b|\bSIGKILL\b",
    r"(?i)CUDA error|NCCL error|ncclSystemError|CUDA failure",
)
# Per-prompt agent-loop failures are recoverable by design: verl logs the
# exception, marks the prompt PROMPT_FAILURE and evicts the sample while the
# step continues.  Keep them visible as warnings instead of killing training.
DEFAULT_RECOVERABLE_PATTERNS = (
    r"Error in _run_prompt for uid=",
    r"Error in _run_prompt:",
    r"AgentLoopWorkerTQ[^\n]*Traceback \(most recent call last\):",
)
LOG_STEP_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])(?:global_)?step[\s:=]+(\d+)(?![0-9])")
PROGRESS_CANDIDATES = (
    ("_runtime_evidence", "actor_metrics.jsonl"),
    (None, "rollouts.jsonl"),
    (None, "trajectories.jsonl"),
)


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if isinstance(value, bool):
            return int(value)
        if value is None:
            return default
        return int(str(value).strip())
    except Exception:  # noqa: BLE001
        return default


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.upper() in {"N/A", "[N/A]", "NA", "NONE"}:
            return None
        return float(text)
    except Exception:  # noqa: BLE001
        return None


def _short(value: Any, limit: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--run-id", required=True, help="run identifier (writes under runs/<run_id>/ by default)")
    ap.add_argument("--run-dir", type=Path, default=None, help="run directory (default: <repo>/runs/<run_id>)")
    ap.add_argument(
        "--log",
        action="append",
        default=None,
        help="monitored log path (repeatable; default: <run-dir>/verl_run.log)",
    )
    ap.add_argument("--pid", type=int, default=None, help="attach to an existing PID (mutually exclusive with command)")
    ap.add_argument("--drive-dir", type=Path, required=True, help="destination dir for runs/<run_id>/ contents on Drive")
    ap.add_argument("--awm-url", default=DEFAULT_AWM_URL, help="AWM env server base URL (default 127.0.0.1:18900)")
    ap.add_argument("--skip-awm", action="store_true", help="skip AWM checks (non-OpenEnv/SFT runs; recorded honestly)")
    ap.add_argument("--gpu-index", type=int, default=0, help="target GPU index for nvidia-smi checks (default 0)")
    ap.add_argument("--skip-gpu", action="store_true", help="skip nvidia-smi GPU checks (CPU-only/static runs; recorded)")
    ap.add_argument("--sync-every-steps", type=int, default=10, help="rsync every N progress steps/records (default 10)")
    ap.add_argument("--stall-timeout", type=float, default=900.0, help="exit if log/progress show no growth for S seconds")
    ap.add_argument("--startup-timeout", type=float, default=180.0, help="exit if no real data flow within S seconds")
    ap.add_argument("--health-interval", type=float, default=20.0, help="runtime health/heartbeat interval seconds")
    ap.add_argument("--poll-interval", type=float, default=1.0, help="fast process/log poll interval seconds")
    ap.add_argument("--gpu-ready-util", type=float, default=40.0, help="startup GPU util threshold %%")
    ap.add_argument("--gpu-ready-samples", type=int, default=3, help="consecutive startup samples above threshold")
    ap.add_argument("--gpu-idle-util", type=float, default=5.0, help="runtime GPU idle util threshold %%")
    ap.add_argument("--gpu-idle-timeout", type=float, default=600.0, help="exit after sustained GPU idle for S seconds")
    ap.add_argument("--min-gpu-mem-mb", type=float, default=512.0, help="startup VRAM-use threshold MiB")
    ap.add_argument("--awm-idle-timeout", type=float, default=300.0, help="warn if AWM counters/sessions show no activity for S seconds")
    ap.add_argument("--awm-max-failures", type=int, default=3, help="consecutive AWM health failures before exit")
    ap.add_argument("--tail-lines", type=int, default=80, help="log tail lines printed/stored on failure")
    ap.add_argument("--extra-fail-pattern", action="append", default=[], help="extra log failure regex (repeatable)")
    ap.add_argument("--shm-dir", type=Path, default=None, help="shm root (default GATE5B_SHM_DIR or /dev/shm)")
    ap.add_argument("--progress-file", type=Path, default=None, help="explicit line-count progress file (overrides auto-detect)")
    ap.add_argument("--sync-timeout", type=float, default=600.0, help="per-rsync timeout seconds")
    ap.add_argument("--event-log", type=Path, default=None, help="event JSONL path (default <run-dir>/watchdog_events.jsonl)")
    ap.add_argument("--summary-path", type=Path, default=None, help="summary JSON path (default <run-dir>/watchdog_summary.json)")
    ap.add_argument("--rsync-bin", default="rsync", help="rsync executable (default rsync)")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="command to launch after -- (omit when using --pid)")
    args = ap.parse_args(argv)
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    args.command = cmd
    if args.pid is not None and cmd:
        ap.error("use either --pid or a command after --, not both")
    if args.pid is None and not cmd:
        ap.error("provide --pid <pid> (attach) or a command after -- (launch)")
    if args.sync_every_steps <= 0:
        ap.error("--sync-every-steps must be > 0")
    for name in (
        "stall_timeout",
        "startup_timeout",
        "health_interval",
        "poll_interval",
        "gpu_ready_samples",
        "gpu_idle_timeout",
        "min_gpu_mem_mb",
        "awm_idle_timeout",
        "awm_max_failures",
        "tail_lines",
        "sync_timeout",
    ):
        if getattr(args, name) < 0:
            ap.error(f"--{name.replace('_', '-')} must be >= 0")
    if args.health_interval <= 0:
        ap.error("--health-interval must be > 0")
    if args.poll_interval <= 0:
        ap.error("--poll-interval must be > 0")
    if args.gpu_ready_samples < 1:
        ap.error("--gpu-ready-samples must be >= 1")
    if args.awm_max_failures < 1:
        ap.error("--awm-max-failures must be >= 1")
    if args.pid is not None and args.pid <= 0:
        ap.error("--pid must be > 0")
    return args


# ---------------------------------------------------------------------------
# Low-level probes / helpers (stdlib only)
# ---------------------------------------------------------------------------


def _http_json(url: str, timeout: float) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - localhost/configured URL
        status = getattr(resp, "status", 200)
        if int(status) != 200:
            raise RuntimeError(f"HTTP {status}")
        body = resp.read().decode("utf-8", errors="replace")
    return json.loads(body)


def sample_awm(awm_url: str, timeout: float = 2.0) -> dict[str, Any]:
    ts = time.time()
    out: dict[str, Any] = {
        "ts": ts,
        "ok": False,
        "http_ok": False,
        "active_sessions": 0,
        "pending_resets": 0,
        "reaped_sessions": 0,
        "explicit_concurrent": 0,
        "serialized_fallback": 0,
        "reset_modes_present": False,
        "session_ttl_sec": None,
        "error": None,
    }
    try:
        data = _http_json(awm_url.rstrip("/") + "/health", timeout)
        if not isinstance(data, dict):
            raise RuntimeError(f"unexpected /health payload type={type(data).__name__}")
        rm = data.get("reset_modes") if isinstance(data.get("reset_modes"), dict) else {}
        out.update(
            {
                "ok": bool(data.get("ok", False)),
                "http_ok": True,
                "active_sessions": _safe_int(data.get("active_sessions")),
                "pending_resets": _safe_int(data.get("pending_resets")),
                "reaped_sessions": _safe_int(data.get("reaped_sessions")),
                "explicit_concurrent": _safe_int(rm.get("explicit_concurrent")),
                "serialized_fallback": _safe_int(rm.get("serialized_fallback")),
                "reset_modes_present": bool(rm),
                "session_ttl_sec": data.get("session_ttl_sec"),
                "owned_shm_root": data.get("owned_shm_root"),
            }
        )
        if not out["reset_modes_present"]:
            out["error"] = "reset_modes missing in /health payload"
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _run_cmd(cmd: Sequence[str], timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)


def _proc_table() -> dict[int, tuple[int, int, str]]:
    """Linux /proc table: pid -> (ppid, pgrp, state). Empty on non-Linux."""
    table: dict[int, tuple[int, int, str]] = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return table
    try:
        entries = list(proc.iterdir())
    except OSError:
        return table
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            rparen = text.rfind(")")
            if rparen < 0:
                continue
            rest = text[rparen + 2 :].split()
            if len(rest) < 3:
                continue
            table[int(entry.name)] = (int(rest[1]), int(rest[2]), rest[0])
        except Exception:  # noqa: BLE001
            continue
    return table


def collect_target_pids(root_pid: int) -> set[int]:
    """Target PID plus descendants (and process-group members when leader)."""
    pids = {int(root_pid)}
    table = _proc_table()
    if not table:
        return pids
    changed = True
    while changed:
        changed = False
        for pid, (ppid, _pgrp, _state) in table.items():
            if pid not in pids and ppid in pids:
                pids.add(pid)
                changed = True
    info = table.get(int(root_pid))
    if info is not None and info[1] == int(root_pid):
        for pid, (_ppid, pgrp, _state) in table.items():
            if pgrp == int(root_pid):
                pids.add(pid)
    return {pid for pid in pids if table.get(pid, (0, 0, "Z"))[2] != "Z"}


def process_status(pid: int) -> tuple[bool, int | None]:
    """Return (alive, returncode_if_known). Works on POSIX and Windows."""
    try:
        pid = int(pid)
    except Exception:  # noqa: BLE001
        return False, None
    if pid <= 0:
        return False, None
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False, None
            try:
                code = ctypes.c_ulong(0)
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False, None
                if code.value == 259:  # STILL_ACTIVE
                    return True, None
                return False, int(code.value)
            finally:
                kernel32.CloseHandle(handle)
        except Exception:  # noqa: BLE001
            return False, None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, None
    except PermissionError:
        return True, None
    except OSError:
        return False, None
    # Linux: treat zombies as exited and try to recover exit status.
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            text = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = text.rfind(")")
            rest = text[rparen + 2 :].split() if rparen >= 0 else []
            if rest and rest[0] == "Z":
                rc: int | None = None
                if len(rest) > 49:
                    raw = int(rest[49])
                    if raw & 0x7F:
                        rc = -(raw & 0x7F)
                    else:
                        rc = raw >> 8
                return False, rc
        except Exception:  # noqa: BLE001
            pass
    return True, None


def sample_gpu(gpu_index: int, target_pid: int | None = None, timeout: float = 5.0) -> dict[str, Any]:
    res: dict[str, Any] = {
        "ts": time.time(),
        "index": int(gpu_index),
        "util_pct": None,
        "mem_used_mb": None,
        "mem_total_mb": None,
        "target_pids_visible": [],
        "tracked_pid_count": 0,
        "error": None,
        "compute_apps_error": None,
    }
    try:
        p = _run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout,
        )
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"nvidia-smi query-gpu failed: {type(exc).__name__}: {exc}"
        return res
    if p.returncode != 0:
        res["error"] = f"nvidia-smi query-gpu rc={p.returncode}: {(p.stderr or '').strip()[:200]}"
        return res
    found = False
    for line in (p.stdout or "").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        if idx != int(gpu_index):
            continue
        found = True
        res["util_pct"] = _safe_float(parts[1])
        res["mem_used_mb"] = _safe_float(parts[2])
        res["mem_total_mb"] = _safe_float(parts[3])
        break
    if not found:
        res["error"] = f"GPU index {gpu_index} not found in nvidia-smi output"
        return res
    if target_pid is not None:
        tracked = collect_target_pids(int(target_pid))
        res["tracked_pid_count"] = len(tracked)
        try:
            pa = _run_cmd(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                timeout,
            )
            if pa.returncode == 0:
                app_pids: set[int] = set()
                for line in (pa.stdout or "").splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if parts and parts[0].isdigit():
                        app_pids.add(int(parts[0]))
                res["target_pids_visible"] = sorted(app_pids & tracked)
            else:
                res["compute_apps_error"] = (
                    f"nvidia-smi query-compute-apps rc={pa.returncode}: {(pa.stderr or '').strip()[:200]}"
                )
        except Exception as exc:  # noqa: BLE001
            res["compute_apps_error"] = f"{type(exc).__name__}: {exc}"
    return res


def list_shm_entries(shm_dir: Path) -> list[str] | None:
    if not shm_dir.is_dir():
        return None
    try:
        return sorted(name for name in os.listdir(shm_dir) if name.startswith(SHM_PREFIXES))
    except OSError:
        return None


def check_drive_target(drive_dir: Path) -> tuple[bool, str]:
    text = str(drive_dir)
    if text.startswith("/content/drive"):
        if not Path("/content/drive/MyDrive").is_dir() and not os.path.ismount("/content/drive"):
            return False, "Google Drive not mounted (/content/drive/MyDrive missing); refusing silent local backup"
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        return False, f"cannot create drive dir {drive_dir}: {type(exc).__name__}: {exc}"
    if not drive_dir.is_dir():
        return False, f"drive target is not a directory: {drive_dir}"
    if not os.access(drive_dir, os.W_OK):
        return False, f"drive target not writable: {drive_dir}"
    return True, "ok"


def collect_tail(paths: Sequence[Path], max_lines: int) -> list[str]:
    if max_lines <= 0:
        return []
    collected: list[str] = []
    chunk_bytes = 256 * 1024
    for path in paths:
        try:
            if not path.exists():
                continue
            with path.open("rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - chunk_bytes))
                data = f.read()
            lines = data.decode("utf-8", errors="replace").splitlines()
            prefixed = [f"[{path.name}] {ln}" for ln in lines]
            collected.extend(prefixed[-max_lines:])
        except Exception:  # noqa: BLE001
            continue
    return collected[-max_lines:]


def _git_head() -> str | None:
    try:
        p = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if p.returncode == 0:
            return (p.stdout or "").strip() or None
    except Exception:  # noqa: BLE001
        pass
    return None


# ---------------------------------------------------------------------------
# Watchdog runtime
# ---------------------------------------------------------------------------


class Watchdog:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.t0 = time.monotonic()
        self.started_mono = self.t0
        self.run_id = str(args.run_id)
        run_dir = args.run_dir if args.run_dir is not None else (REPO_ROOT / "runs" / self.run_id)
        self.run_dir = Path(os.path.abspath(os.path.expanduser(str(run_dir))))
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.drive_dir = Path(os.path.abspath(os.path.expanduser(str(args.drive_dir))))
        self.event_log = Path(args.event_log) if args.event_log is not None else (self.run_dir / "watchdog_events.jsonl")
        self.summary_path = (
            Path(args.summary_path) if args.summary_path is not None else (self.run_dir / "watchdog_summary.json")
        )
        self.manifest_path = self.run_dir / "watchdog_manifest.json"
        self.lock_path = self.run_dir / "watchdog.lock"
        if args.log:
            self.log_paths = [Path(os.path.abspath(os.path.expanduser(str(x)))) for x in args.log]
        else:
            self.log_paths = [self.run_dir / "verl_run.log"]
        # dedupe preserving order
        seen: set[str] = set()
        uniq: list[Path] = []
        for p in self.log_paths:
            key = str(p)
            if key not in seen:
                seen.add(key)
                uniq.append(p)
        self.log_paths = uniq
        self.shm_dir = Path(args.shm_dir) if args.shm_dir is not None else Path(
            os.environ.get("GATE5B_SHM_DIR") or "/dev/shm"
        )
        self.fail_regexes = [re.compile(p) for p in DEFAULT_FAIL_PATTERNS] + [
            re.compile(p) for p in (args.extra_fail_pattern or [])
        ]
        self.fail_patterns_raw = list(DEFAULT_FAIL_PATTERNS) + list(args.extra_fail_pattern or [])
        self.recoverable_regexes = [re.compile(p) for p in DEFAULT_RECOVERABLE_PATTERNS]

        self.events_fh = self.event_log.open("a", encoding="utf-8")
        self.lock_acquired = False
        self.child: subprocess.Popen[bytes] | None = None
        self.child_log_fh: Any = None
        self.child_log_path: Path | None = None
        self.attach_mode = args.pid is not None
        self.target_pid: int | None = args.pid
        self.rsync_path: str | None = None
        self.signals_received: list[int] = []
        self.finalized = False
        self.final_exit_code = 1

        # log/progress state
        self.log_states: dict[str, dict[str, Any]] = {}
        self.progress_state: dict[str, Any] = {"path": None, "offset": 0, "lines": 0}
        self.progress_path: Path | None = None
        self.progress_lines = 0
        self.max_step_marker = 0
        self.progress = 0
        self.last_progress_ts = time.monotonic()
        self.last_log_growth_ts = self.last_progress_ts

        # shm
        self.shm_baseline: set[str] = set()
        self.shm_dir_exists = False
        self.shm_runtime_warned = False

        # awm / gpu
        self.awm_baseline: dict[str, Any] | None = None
        self.last_awm: dict[str, Any] | None = None
        self.awm_flow_observed = False
        self.ready_evidence: list[str] = []
        self.awm_fail_count = 0
        self.awm_fatal_reason: str | None = None
        self.awm_activity_key: tuple[int, int, int] | None = None
        self.awm_last_activity_ts = self.t0
        self.awm_idle_warned = False
        self.last_gpu: dict[str, Any] | None = None
        self.gpu_ready_streak = 0
        self.gpu_idle_since: float | None = None
        self.gpu_pid_warned = False

        # readiness / timing
        self.ready = False
        self.ready_mono: float | None = None
        self.last_health_ts = 0.0
        self.last_startup_awm_ts = 0.0
        self.last_startup_gpu_ts = 0.0
        self.fatal_reason: str | None = None

        # sync state
        self.last_synced_bucket = 0
        self.last_sync_step = 0
        self.sync_count = 0
        self.sync_failures = 0
        self.last_sync_ok: bool | None = None
        self.last_sync_ts: str | None = None
        self.next_sync_retry_ts = 0.0
        self.sync_in_progress = False

        self._init_log_states()

    # -- events / persistence ------------------------------------------------

    def emit(self, event: str, **fields: Any) -> None:
        rec: dict[str, Any] = {
            "ts": _iso_now(),
            "elapsed_s": round(time.monotonic() - self.t0, 3),
            "event": event,
        }
        rec.update(fields)
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True, default=str)
        try:
            self.events_fh.write(line + "\n")
            self.events_fh.flush()
        except Exception:  # noqa: BLE001
            pass
        # fixed one-line stdout event stream
        print(f"WATCHDOG_EVENT {line}", flush=True)

    def _config_dict(self) -> dict[str, Any]:
        a = self.args
        return {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "log_paths": [str(p) for p in self.log_paths],
            "attach_pid": a.pid,
            "command": list(a.command) if a.command else None,
            "drive_dir": str(self.drive_dir),
            "awm_url": None if a.skip_awm else a.awm_url,
            "skip_awm": bool(a.skip_awm),
            "gpu_index": int(a.gpu_index),
            "skip_gpu": bool(a.skip_gpu),
            "sync_every_steps": int(a.sync_every_steps),
            "stall_timeout_s": float(a.stall_timeout),
            "startup_timeout_s": float(a.startup_timeout),
            "health_interval_s": float(a.health_interval),
            "poll_interval_s": float(a.poll_interval),
            "gpu_ready_util_pct": float(a.gpu_ready_util),
            "gpu_ready_samples": int(a.gpu_ready_samples),
            "gpu_idle_util_pct": float(a.gpu_idle_util),
            "gpu_idle_timeout_s": float(a.gpu_idle_timeout),
            "min_gpu_mem_mb": float(a.min_gpu_mem_mb),
            "awm_idle_timeout_s": float(a.awm_idle_timeout),
            "awm_max_failures": int(a.awm_max_failures),
            "tail_lines": int(a.tail_lines),
            "extra_fail_patterns": list(a.extra_fail_pattern or []),
            "effective_fail_patterns": self.fail_patterns_raw,
            "shm_dir": str(self.shm_dir),
            "shm_dir_exists": bool(self.shm_dir_exists),
            "progress_file_explicit": str(a.progress_file) if a.progress_file else None,
            "sync_timeout_s": float(a.sync_timeout),
            "rsync_bin": a.rsync_bin,
            "event_log": str(self.event_log),
            "summary_path": str(self.summary_path),
            "rsync_destination_semantics": "contents of run_dir are synced into drive_dir/",
        }

    def _write_manifest(self, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "schema_version": "watchdog_manifest_v1",
            "run_id": self.run_id,
            "started_at_utc": _iso_now(),
            "watchdog_pid": os.getpid(),
            "argv": list(sys.argv),
            "git_head": _git_head(),
            "cwd": os.getcwd(),
            "platform": sys.platform,
            "config": self._config_dict(),
            "monitored_logs": [str(p) for p in self.log_paths],
            "child_stdout_log": str(self.child_log_path) if self.child_log_path else None,
            "shm_baseline_entries": sorted(self.shm_baseline),
            "target_pid": self.target_pid,
        }
        if extra:
            payload.update(extra)
        self.manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _write_summary(self, summary: dict[str, Any]) -> None:
        self.summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _acquire_lock(self) -> None:
        for _ in range(2):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
                os.close(fd)
                self.lock_acquired = True
                return
            except FileExistsError:
                try:
                    old_pid = int(self.lock_path.read_text(encoding="utf-8").strip().splitlines()[0])
                except Exception:  # noqa: BLE001
                    old_pid = 0
                alive, _ = process_status(old_pid) if old_pid else (False, None)
                if alive:
                    raise RuntimeError(f"another watchdog is alive for this run_dir (pid={old_pid})")
                try:
                    self.lock_path.unlink()
                except OSError:
                    pass
        raise RuntimeError(f"could not acquire watchdog lock {self.lock_path}")

    def _release_lock(self) -> None:
        if self.lock_acquired:
            try:
                self.lock_path.unlink()
            except OSError:
                pass
            self.lock_acquired = False

    # -- logs & progress -----------------------------------------------------

    def _init_log_states(self) -> None:
        for path in self.log_paths:
            self.log_states[str(path)] = {
                "path": path,
                "offset": 0,
                "partial": "",
                "lines": 0,
                "bytes": 0,
                "last_growth": time.monotonic(),
            }

    def _add_log_path(self, path: Path) -> None:
        key = str(path)
        if key in self.log_states:
            return
        self.log_paths.append(path)
        self.log_states[key] = {
            "path": path,
            "offset": 0,
            "partial": "",
            "lines": 0,
            "bytes": 0,
            "last_growth": time.monotonic(),
        }

    def _scan_logs(self) -> tuple[bool, dict[str, Any] | None]:
        new_activity = False
        matched: dict[str, Any] | None = None
        for key, state in self.log_states.items():
            path: Path = state["path"]
            try:
                if not path.exists():
                    continue
                size = path.stat().st_size
                if size < state["offset"]:
                    state["offset"] = 0
                    state["partial"] = ""
                if size == state["offset"]:
                    continue
                with path.open("rb") as f:
                    f.seek(state["offset"])
                    chunk = f.read(min(8 * 1024 * 1024, size - state["offset"]))
                if not chunk:
                    continue
                state["offset"] += len(chunk)
                state["bytes"] += len(chunk)
                state["last_growth"] = time.monotonic()
                new_activity = True
                text = state["partial"] + chunk.decode("utf-8", errors="replace")
                lines = text.split("\n")
                state["partial"] = lines.pop()
                for line in lines:
                    state["lines"] += 1
                    m = LOG_STEP_RE.search(line)
                    if m:
                        try:
                            step = int(m.group(1))
                            if step > self.max_step_marker:
                                self.max_step_marker = step
                        except ValueError:
                            pass
                    if matched is None:
                        recoverable = None
                        for rx in self.recoverable_regexes:
                            if rx.search(line):
                                recoverable = rx.pattern
                                break
                        if recoverable is not None:
                            self.emit(
                                "recoverable_log_error_ignored",
                                path=str(path),
                                pattern=recoverable,
                                line=line[-500:],
                            )
                            continue
                        for rx in self.fail_regexes:
                            if rx.search(line):
                                matched = {
                                    "path": str(path),
                                    "line": line[-2000:],
                                    "pattern": rx.pattern,
                                    "ts": time.time(),
                                }
                                break
            except OSError:
                continue
        return new_activity, matched

    def _detect_progress_file(self) -> Path | None:
        if self.args.progress_file is not None:
            return Path(os.path.abspath(os.path.expanduser(str(self.args.progress_file))))
        for subdir, filename in PROGRESS_CANDIDATES:
            candidate = (self.run_dir / subdir / filename) if subdir else (self.run_dir / filename)
            if candidate.exists():
                return candidate
        if (self.run_dir / "_runtime_evidence").is_dir():
            return self.run_dir / "_runtime_evidence" / "actor_metrics.jsonl"
        return None

    def _scan_progress_file(self) -> bool:
        path = self._detect_progress_file()
        self.progress_path = path
        if path is None:
            return False
        key = str(path)
        if self.progress_state.get("path") != key:
            # Line count is per-file; when auto-detect first appears start from 0.
            self.progress_state = {"path": key, "offset": 0, "lines": 0}
        if not path.exists():
            self.progress_lines = int(self.progress_state["lines"])
            return False
        try:
            size = path.stat().st_size
            offset = int(self.progress_state["offset"])
            if size < offset:
                offset = 0
                self.progress_state["offset"] = 0
                self.progress_state["lines"] = 0
            if size == offset:
                self.progress_lines = int(self.progress_state["lines"])
                return False
            with path.open("rb") as f:
                f.seek(offset)
                chunk = f.read(min(8 * 1024 * 1024, size - offset))
            if not chunk:
                self.progress_lines = int(self.progress_state["lines"])
                return False
            self.progress_state["offset"] = offset + len(chunk)
            self.progress_state["lines"] = int(self.progress_state["lines"]) + chunk.count(b"\n")
            self.progress_lines = int(self.progress_state["lines"])
            return True
        except OSError:
            self.progress_lines = int(self.progress_state["lines"])
            return False

    def _update_progress(self, now: float) -> None:
        raw = self.max_step_marker if self.max_step_marker > 0 else self.progress_lines
        if raw > self.progress:
            self.progress = raw

    # -- AWM / GPU / shm probes ---------------------------------------------

    def _capture_shm_baseline(self) -> None:
        self.shm_dir_exists = self.shm_dir.is_dir()
        entries = list_shm_entries(self.shm_dir) if self.shm_dir_exists else None
        self.shm_baseline = set(entries or [])
        self.emit(
            "shm_baseline",
            shm_dir=str(self.shm_dir),
            exists=self.shm_dir_exists,
            count=len(self.shm_baseline),
            entries=sorted(self.shm_baseline)[:20],
        )

    def _capture_awm_baseline(self) -> None:
        if self.args.skip_awm:
            self.awm_baseline = None
            return
        s = sample_awm(self.args.awm_url, timeout=1.5)
        if s["http_ok"] and s["ok"]:
            self.awm_baseline = {
                "active_sessions": s["active_sessions"],
                "pending_resets": s["pending_resets"],
                "explicit_concurrent": s["explicit_concurrent"],
                "serialized_fallback": s["serialized_fallback"],
            }
        else:
            # Keep zeros; first successful sample will decide flow from scratch.
            self.awm_baseline = {
                "active_sessions": 0,
                "pending_resets": 0,
                "explicit_concurrent": 0,
                "serialized_fallback": 0,
            }
        self.last_awm = s
        self.emit(
            "awm_baseline",
            baseline=self.awm_baseline,
            reachable=bool(s["http_ok"] and s["ok"]),
            error=s.get("error"),
        )

    def _startup_awm_check(self, now: float) -> None:
        sample = sample_awm(self.args.awm_url, timeout=2.0)
        self.last_awm = sample
        if not (sample["http_ok"] and sample["ok"]):
            return
        if int(sample.get("serialized_fallback") or 0) > 0:
            self.awm_fatal_reason = "awm_serialized_fallback"
            return
        base = self.awm_baseline or {
            "active_sessions": 0,
            "pending_resets": 0,
            "explicit_concurrent": 0,
            "serialized_fallback": 0,
        }
        active = int(sample["active_sessions"])
        pending = int(sample["pending_resets"])
        explicit = int(sample["explicit_concurrent"])
        b_active = int(base.get("active_sessions", 0))
        b_explicit = int(base.get("explicit_concurrent", 0))
        if b_active == 0 and b_explicit == 0:
            flow = active > 0 or pending > 0 or explicit > 0
        else:
            flow = explicit > b_explicit or active > b_active or pending > 0
        if flow and not self.awm_flow_observed:
            self.awm_flow_observed = True
            self.ready_evidence.append(
                f"awm_flow: explicit_concurrent={explicit} (baseline {b_explicit}), "
                f"active_sessions={active} (baseline {b_active}), pending_resets={pending}"
            )
            self.emit(
                "awm_dataflow",
                explicit_concurrent=explicit,
                baseline_explicit_concurrent=b_explicit,
                active_sessions=active,
                baseline_active_sessions=b_active,
                pending_resets=pending,
                serialized_fallback=int(sample.get("serialized_fallback") or 0),
            )
        self.awm_fail_count = 0
        self._update_awm_activity(now, sample)

    def _update_awm_activity(self, now: float, sample: dict[str, Any]) -> None:
        key = (
            int(sample.get("explicit_concurrent") or 0),
            int(sample.get("active_sessions") or 0),
            int(sample.get("pending_resets") or 0),
        )
        if key[1] > 0 or key != self.awm_activity_key:
            self.awm_activity_key = key
            self.awm_last_activity_ts = now
            self.awm_idle_warned = False

    def _sample_gpu_startup(self, now: float) -> None:
        if self.args.skip_gpu:
            return
        gpu = sample_gpu(self.args.gpu_index, self.target_pid)
        self.last_gpu = gpu
        util = gpu.get("util_pct")
        mem = gpu.get("mem_used_mb")
        if (
            gpu.get("error") is None
            and util is not None
            and mem is not None
            and float(util) >= float(self.args.gpu_ready_util)
            and float(mem) >= float(self.args.min_gpu_mem_mb)
        ):
            self.gpu_ready_streak += 1
        else:
            self.gpu_ready_streak = 0

    def _ready_conditions_met(self) -> bool:
        if self.args.skip_awm and self.args.skip_gpu:
            return True
        awm_ok = True if self.args.skip_awm else self.awm_flow_observed
        gpu_ok = True if self.args.skip_gpu else (self.gpu_ready_streak >= int(self.args.gpu_ready_samples))
        return bool(awm_ok and gpu_ok)

    def _mark_ready(self, now: float) -> None:
        self.ready = True
        self.ready_mono = now
        self.last_progress_ts = now
        if self.args.skip_gpu and self.args.skip_awm:
            self.ready_evidence.append("skip_awm+skip_gpu: readiness checks disabled by explicit CLI flags")
        if not self.args.skip_gpu and self.last_gpu:
            self.ready_evidence.append(
                f"gpu_ready: util_pct={self.last_gpu.get('util_pct')} >= {self.args.gpu_ready_util} "
                f"for {self.gpu_ready_streak} consecutive samples, "
                f"mem_used_mb={self.last_gpu.get('mem_used_mb')} >= {self.args.min_gpu_mem_mb}"
            )
        elif self.args.skip_gpu:
            self.ready_evidence.append("gpu checks skipped by explicit --skip-gpu")
        if self.args.skip_awm:
            self.ready_evidence.append("awm checks skipped by explicit --skip-awm")
        self.emit(
            "ready",
            ready_after_s=round(now - self.started_mono, 3),
            evidence=list(self.ready_evidence),
            target_pid=self.target_pid,
        )
        self.last_health_ts = now

    def _health_tick(self, now: float) -> None:
        if not self.args.skip_awm:
            sample = sample_awm(self.args.awm_url, timeout=2.5)
            self.last_awm = sample
            healthy = bool(sample["http_ok"] and sample["ok"])
            if not healthy:
                self.awm_fail_count += 1
                self.emit(
                    "warn_awm_unhealthy",
                    failures=self.awm_fail_count,
                    max_failures=int(self.args.awm_max_failures),
                    error=sample.get("error"),
                )
                if self.awm_fail_count >= int(self.args.awm_max_failures):
                    self.fatal_reason = "awm_unhealthy"
                    return
            else:
                self.awm_fail_count = 0
                if int(sample.get("serialized_fallback") or 0) > 0:
                    self.fatal_reason = "awm_serialized_fallback"
                    return
                self._update_awm_activity(now, sample)
                if (
                    self.args.awm_idle_timeout > 0
                    and not self.awm_idle_warned
                    and now - self.awm_last_activity_ts >= float(self.args.awm_idle_timeout)
                ):
                    self.awm_idle_warned = True
                    self.emit(
                        "warn_awm_no_growth",
                        idle_s=round(now - self.awm_last_activity_ts, 2),
                        explicit_concurrent=sample.get("explicit_concurrent"),
                        active_sessions=sample.get("active_sessions"),
                        pending_resets=sample.get("pending_resets"),
                    )
        if not self.args.skip_gpu:
            gpu = sample_gpu(self.args.gpu_index, self.target_pid)
            self.last_gpu = gpu
            util = gpu.get("util_pct")
            if gpu.get("error") is None and util is not None:
                if float(util) < float(self.args.gpu_idle_util):
                    if self.gpu_idle_since is None:
                        self.gpu_idle_since = now
                else:
                    self.gpu_idle_since = None
                visible = gpu.get("target_pids_visible") or []
                if visible:
                    self.gpu_pid_warned = False
                elif not self.gpu_pid_warned and int(gpu.get("tracked_pid_count") or 0) > 0:
                    self.gpu_pid_warned = True
                    self.emit(
                        "warn_gpu_target_pid_not_visible",
                        tracked_pid_count=gpu.get("tracked_pid_count"),
                        compute_apps_error=gpu.get("compute_apps_error"),
                    )
            else:
                self.emit("warn_gpu_sample_error", error=gpu.get("error"))
        # runtime shm heuristic warning (authoritative check is post-exit)
        entries = list_shm_entries(self.shm_dir) if self.shm_dir_exists else None
        if entries is not None:
            new = sorted(set(entries) - self.shm_baseline)
            active = None
            if self.last_awm and self.last_awm.get("http_ok") and self.last_awm.get("ok"):
                active = int(self.last_awm.get("active_sessions") or 0)
            threshold = (active if isinstance(active, int) else 0) + 2 + len(self.shm_baseline)
            if len(new) > threshold and not self.shm_runtime_warned:
                self.shm_runtime_warned = True
                self.emit(
                    "warn_shm_residual",
                    new_count=len(new),
                    active_sessions=active,
                    threshold=threshold,
                    sample=new[:10],
                )

    def _emit_heartbeat(self, now: float) -> None:
        entries = list_shm_entries(self.shm_dir) if self.shm_dir_exists else None
        if entries is None:
            shm_info: dict[str, Any] = {"exists": bool(self.shm_dir_exists), "entries": None}
        else:
            new = sorted(set(entries) - self.shm_baseline)
            shm_info = {
                "exists": True,
                "baseline": len(self.shm_baseline),
                "current": len(entries),
                "new": len(new),
                "new_sample": new[:5],
            }
        gpu = self.last_gpu or {"skipped": bool(self.args.skip_gpu)}
        awm = {"skipped": True} if self.args.skip_awm else (self.last_awm or {})
        self.emit(
            "heartbeat",
            ready=self.ready,
            target_pid=self.target_pid,
            progress=self.progress,
            max_step_marker=self.max_step_marker,
            progress_lines=self.progress_lines,
            progress_file=str(self.progress_path) if self.progress_path else None,
            gpu={
                "index": gpu.get("index"),
                "util_pct": gpu.get("util_pct"),
                "mem_used_mb": gpu.get("mem_used_mb"),
                "mem_total_mb": gpu.get("mem_total_mb"),
                "target_pids_visible": gpu.get("target_pids_visible"),
                "error": gpu.get("error"),
            }
            if not self.args.skip_gpu
            else {"skipped": True},
            awm={
                k: awm.get(k)
                for k in (
                    "ok",
                    "http_ok",
                    "active_sessions",
                    "pending_resets",
                    "reaped_sessions",
                    "explicit_concurrent",
                    "serialized_fallback",
                    "error",
                )
            }
            if not self.args.skip_awm
            else {"skipped": True},
            shm=shm_info,
            sync={
                "count": self.sync_count,
                "failures": self.sync_failures,
                "last_bucket": self.last_synced_bucket,
                "last_step": self.last_sync_step,
                "last_ok": self.last_sync_ok,
                "last_ts": self.last_sync_ts,
            },
        )

    # -- process launch / state ---------------------------------------------

    def _spawn_or_attach(self) -> None:
        if self.attach_mode:
            assert self.args.pid is not None
            alive, rc = process_status(int(self.args.pid))
            if not alive:
                raise RuntimeError(f"target pid {self.args.pid} is not alive (rc={rc})")
            self.target_pid = int(self.args.pid)
            return
        assert self.args.command
        self.child_log_path = self.run_dir / "watchdog_child.log"
        self.child_log_fh = self.child_log_path.open("ab")
        self._add_log_path(self.child_log_path)
        self.emit("launching", command=list(self.args.command), child_log=str(self.child_log_path))
        self.child = subprocess.Popen(  # noqa: S603
            list(self.args.command),
            stdout=self.child_log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True if os.name == "posix" else False,
        )
        self.target_pid = int(self.child.pid)
        self.emit("launched", target_pid=self.target_pid, child_log=str(self.child_log_path))

    def _target_state(self) -> tuple[bool, int | None]:
        if self.child is not None:
            rc = self.child.poll()
            if rc is None:
                return True, None
            return False, int(rc)
        if self.target_pid is None:
            return False, None
        return process_status(self.target_pid)

    def _terminate_child(self) -> None:
        if self.child is None:
            return
        if self.child.poll() is not None:
            return
        try:
            self.emit("terminating_child", target_pid=self.child.pid)
            if os.name == "posix":
                # The child was started with start_new_session=True, so its
                # process group also contains train_verl.py's main_ppo child.
                # Terminating only the wrapper would leave training orphaned.
                pgid = os.getpgid(self.child.pid)
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    self.child.terminate()
                try:
                    self.child.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        self.child.kill()
                    self.child.wait(timeout=5.0)
            else:
                self.child.terminate()
                try:
                    self.child.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                    self.child.wait(timeout=5.0)
        except Exception as exc:  # noqa: BLE001
            self.emit("warn_terminate_child_failed", error=f"{type(exc).__name__}: {exc}")

    # -- rsync ---------------------------------------------------------------

    def _run_sync_once(self, label: str, step: int) -> bool:
        if self.sync_in_progress:
            return False
        self.sync_in_progress = True
        t_start = time.monotonic()
        ok_drive, msg = check_drive_target(self.drive_dir)
        if not ok_drive:
            self.emit("sync_failed", label=label, step=int(step), error=f"drive_unavailable: {msg}")
            self.last_sync_ok = False
            self.last_sync_ts = _iso_now()
            self.sync_in_progress = False
            return False
        rsync_bin = self.rsync_path or shutil.which(self.args.rsync_bin)
        if not rsync_bin:
            self.emit("sync_failed", label=label, step=int(step), error=f"rsync executable not found: {self.args.rsync_bin}")
            self.last_sync_ok = False
            self.last_sync_ts = _iso_now()
            self.sync_in_progress = False
            return False
        src = str(self.run_dir) + os.sep
        dst = str(self.drive_dir) + os.sep
        cmd = [
            rsync_bin,
            "-ah",
            "--info=progress2",
            "--timeout=120",
            "--exclude=watchdog.lock",
            src,
            dst,
        ]
        try:
            p = subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                text=True,
                timeout=float(self.args.sync_timeout),
            )
            dur = round(time.monotonic() - t_start, 2)
            if p.returncode == 0:
                self.emit(
                    "sync_ok",
                    label=label,
                    step=int(step),
                    rc=0,
                    duration_s=dur,
                    src=src,
                    dst=dst,
                )
                self.last_sync_ok = True
                self.last_sync_ts = _iso_now()
                self.sync_in_progress = False
                return True
            err_lines = ((p.stderr or "") + "\n" + (p.stdout or "")).strip().splitlines()[-6:]
            self.emit(
                "sync_failed",
                label=label,
                step=int(step),
                rc=int(p.returncode),
                duration_s=dur,
                error="\n".join(err_lines)[-1200:],
            )
            self.last_sync_ok = False
            self.last_sync_ts = _iso_now()
            self.sync_in_progress = False
            return False
        except Exception as exc:  # noqa: BLE001
            self.emit(
                "sync_failed",
                label=label,
                step=int(step),
                error=f"{type(exc).__name__}: {exc}",
                duration_s=round(time.monotonic() - t_start, 2),
            )
            self.last_sync_ok = False
            self.last_sync_ts = _iso_now()
            self.sync_in_progress = False
            return False

    def _periodic_sync(self, bucket: int, now: float) -> None:
        step = int(self.progress)
        ok = self._run_sync_once("periodic", step)
        if ok:
            self.last_synced_bucket = int(bucket)
            self.last_sync_step = step
            self.sync_count += 1
            self.next_sync_retry_ts = 0.0
        else:
            self.sync_failures += 1
            self.next_sync_retry_ts = now + max(5.0, min(float(self.args.health_interval), 60.0))

    # -- finalization --------------------------------------------------------

    def _finalize(
        self,
        kind: str,
        reason: str,
        *,
        exit_code: int | None = None,
        process_rc: int | None = None,
        error_match: dict[str, Any] | None = None,
        fatal_detail: str | None = None,
        terminate_child: bool = False,
    ) -> int:
        if self.finalized:
            return self.final_exit_code
        now = time.monotonic()
        if terminate_child:
            self._terminate_child()
        if process_rc is None:
            if self.child is not None:
                process_rc = self.child.poll()
            elif self.target_pid is not None:
                _alive, rc = process_status(self.target_pid)
                process_rc = rc
        # Post-exit /dev/shm residual check (baseline-relative).
        entries_after = list_shm_entries(self.shm_dir) if self.shm_dir_exists else None
        if entries_after is None:
            shm_after: dict[str, Any] = {
                "shm_dir": str(self.shm_dir),
                "exists": False,
                "baseline": sorted(self.shm_baseline),
                "after": None,
                "leaked": [],
                "leak": False,
                "skipped": True,
            }
            shm_leak = False
        else:
            leaked = sorted(set(entries_after) - self.shm_baseline)
            shm_leak = bool(leaked)
            shm_after = {
                "shm_dir": str(self.shm_dir),
                "exists": True,
                "baseline": sorted(self.shm_baseline),
                "after": entries_after,
                "leaked": leaked,
                "leak": shm_leak,
                "skipped": False,
            }
        if shm_leak:
            self.emit(
                "warn_shm_leak",
                shm_dir=str(self.shm_dir),
                residual_count=len(shm_after["leaked"]),
                residual_sample=shm_after["leaked"][:20],
            )

        # Determine final exit code / status.
        final_exit = exit_code
        if final_exit is None:
            if kind in {"exited", "process_exit"}:
                if process_rc == 0:
                    if self.ready:
                        final_exit = 0
                    else:
                        final_exit = 1
                        reason = reason if reason != "process_exit" else "exited_before_dataflow"
                elif process_rc is None:
                    # attach-mode exit where /proc/pid/stat rc was unavailable
                    final_exit = 0 if (self.ready and error_match is None) else 1
                else:
                    final_exit = int(process_rc) if 1 <= int(process_rc) <= 255 else 1
            else:
                final_exit = 1
        final_exit = int(final_exit)
        if final_exit == 0 and not self.ready:
            final_exit = 1
            reason = "exited_before_dataflow"
        if final_exit == 0 and error_match is not None:
            final_exit = 1
            reason = "log_error"
        if final_exit == 0 and shm_leak:
            final_exit = 1
            reason = "shm_leak"

        self.emit(
            "finalizing",
            kind=kind,
            reason=reason,
            exit_code=final_exit,
            process_returncode=process_rc,
            ready=self.ready,
        )
        # Final rsync before writing final summary; status may flip to failed on sync error.
        final_sync_ok = self._run_sync_once("final", int(self.progress))
        final_sync_failures = self.sync_failures + (0 if final_sync_ok else 1)
        if not final_sync_ok and final_exit == 0:
            final_exit = 1
            reason = "final_sync_failed"

        status = "success" if final_exit == 0 else "failed"
        tail = collect_tail(self.log_paths, int(self.args.tail_lines))
        gpu_now = self.last_gpu
        if gpu_now is None and not self.args.skip_gpu:
            gpu_now = sample_gpu(self.args.gpu_index, self.target_pid)
        awm_now = self.last_awm
        if awm_now is None and not self.args.skip_awm:
            awm_now = sample_awm(self.args.awm_url, timeout=1.0)
        entries_now = list_shm_entries(self.shm_dir) if self.shm_dir_exists else None
        summary: dict[str, Any] = {
            "schema_version": "watchdog_summary_v1",
            "run_id": self.run_id,
            "status": status,
            "kind": kind,
            "reason": reason,
            "exit_code": final_exit,
            "process_returncode": process_rc,
            "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started_mono_epoch))
            if hasattr(self, "started_mono_epoch")
            else None,
            "ended_at_utc": _iso_now(),
            "wall_seconds": round(now - self.started_mono, 3),
            "target_pid": self.target_pid,
            "attach_mode": bool(self.attach_mode),
            "command": list(self.args.command) if self.args.command else None,
            "run_dir": str(self.run_dir),
            "drive_dir": str(self.drive_dir),
            "manifest_path": str(self.manifest_path),
            "events_path": str(self.event_log),
            "summary_path": str(self.summary_path),
            "monitored_logs": [str(p) for p in self.log_paths],
            "child_stdout_log": str(self.child_log_path) if self.child_log_path else None,
            "ready": bool(self.ready),
            "ready_after_s": round(self.ready_mono - self.started_mono, 3) if self.ready_mono else None,
            "ready_evidence": list(self.ready_evidence),
            "fatal_detail": fatal_detail,
            "last_error_match": error_match,
            "progress": int(self.progress),
            "max_step_marker": int(self.max_step_marker),
            "progress_lines": int(self.progress_lines),
            "progress_file": str(self.progress_path) if self.progress_path else None,
            "log_lines": {Path(k).name: int(v["lines"]) for k, v in self.log_states.items()},
            "last_log_tail": tail,
            "gpu": gpu_now if not self.args.skip_gpu else {"skipped": True, "skip_gpu": True},
            "awm": {
                "skipped": bool(self.args.skip_awm),
                "url": None if self.args.skip_awm else self.args.awm_url,
                "baseline": self.awm_baseline,
                "last": awm_now,
            },
            "shm": {
                "baseline": sorted(self.shm_baseline),
                "exists": bool(self.shm_dir_exists),
                "baseline_entries_count": len(self.shm_baseline),
                "after": entries_now,
                "leaked": shm_after["leaked"],
                "leak": bool(shm_leak),
                "skipped": bool(shm_after["skipped"]),
            },
            "sync": {
                "drive_dir": str(self.drive_dir),
                "every_steps": int(self.args.sync_every_steps),
                "count": int(self.sync_count),
                "failures": int(final_sync_failures),
                "last_bucket": int(self.last_synced_bucket),
                "last_step": int(self.last_sync_step),
                "last_ok": self.last_sync_ok,
                "last_ts": self.last_sync_ts,
                "final_ok": bool(final_sync_ok),
                "final_step": int(self.progress),
            },
            "config": self._config_dict(),
        }
        self._write_summary(summary)
        self.emit(
            "finished",
            status=status,
            reason=reason,
            exit_code=final_exit,
            process_returncode=process_rc,
            ready=self.ready,
            progress=int(self.progress),
            shm_leak=bool(shm_leak),
            sync_failures=int(final_sync_failures),
            final_sync_ok=bool(final_sync_ok),
            summary_path=str(self.summary_path),
        )
        # Failure diagnostics to stderr: tail + current GPU/AWM/shm state.
        if final_exit != 0:
            print("=" * 78, file=sys.stderr)
            print(
                f"WATCHDOG_FAILED run_id={self.run_id} reason={reason} exit_code={final_exit} "
                f"process_returncode={process_rc}",
                file=sys.stderr,
            )
            if error_match:
                print(
                    f"FIRST_ERROR_MATCH path={error_match.get('path')} pattern={error_match.get('pattern')!r}",
                    file=sys.stderr,
                )
                print(str(error_match.get("line") or "")[-2000:], file=sys.stderr)
            if fatal_detail:
                print(f"DETAIL: {fatal_detail}", file=sys.stderr)
            print(f"--- last {len(tail)} log lines ---", file=sys.stderr)
            for ln in tail:
                print(ln, file=sys.stderr)
            print(
                "--- current state ---\n"
                + json.dumps(
                    {
                        "gpu": summary["gpu"],
                        "awm": summary["awm"],
                        "shm": {k: summary["shm"][k] for k in ("exists", "baseline_entries_count", "after", "leaked", "leak")},
                        "sync": summary["sync"],
                        "progress": summary["progress"],
                    },
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                ),
                file=sys.stderr,
            )
            print("=" * 78, file=sys.stderr)
        print("WATCHDOG_SUMMARY " + json.dumps(summary, ensure_ascii=False, sort_keys=True, default=str), flush=True)
        self.finalized = True
        self.final_exit_code = final_exit
        return final_exit

    # -- main loop -----------------------------------------------------------

    def run(self) -> int:
        self.started_mono_epoch = time.time()
        try:
            self._acquire_lock()
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        try:
            self._write_validation_stub = None
            ok_drive, msg_drive = check_drive_target(self.drive_dir)
            if not ok_drive:
                self.emit("fatal", reason="drive_unavailable", error=msg_drive)
                return 2
            self.rsync_path = shutil.which(self.args.rsync_bin)
            if not self.rsync_path:
                self.emit("fatal", reason="rsync_not_found", error=f"rsync executable not found: {self.args.rsync_bin}")
                return 2
            self._capture_shm_baseline()
            self._capture_awm_baseline()
            try:
                self._spawn_or_attach()
            except Exception as exc:  # noqa: BLE001
                self.emit("fatal", reason="launch_failed", error=f"{type(exc).__name__}: {exc}")
                return 2
            self._write_manifest()
            self.emit(
                "start",
                run_id=self.run_id,
                target_pid=self.target_pid,
                run_dir=str(self.run_dir),
                drive_dir=str(self.drive_dir),
                awm_url=None if self.args.skip_awm else self.args.awm_url,
                skip_awm=bool(self.args.skip_awm),
                skip_gpu=bool(self.args.skip_gpu),
                sync_every_steps=int(self.args.sync_every_steps),
            )
            return self._loop()
        finally:
            self._release_lock()
            try:
                self.events_fh.close()
            except Exception:  # noqa: BLE001
                pass
            if self.child_log_fh is not None:
                try:
                    self.child_log_fh.close()
                except Exception:  # noqa: BLE001
                    pass

    def _loop(self) -> int:
        while True:
            now = time.monotonic()
            if self.signals_received:
                sig = self.signals_received[0]
                return self._finalize(
                    "signal",
                    f"signal_{sig}",
                    exit_code=128 + int(sig),
                    terminate_child=True,
                )
            # 1) scan monitored logs + progress file (fast path every poll)
            log_growth, err_match = self._scan_logs()
            prog_growth = self._scan_progress_file()
            self._update_progress(now)
            if log_growth or prog_growth:
                self.last_log_growth_ts = now
                self.last_progress_ts = now
            if err_match is not None:
                return self._finalize(
                    "log_error",
                    "log_error",
                    exit_code=1,
                    error_match=err_match,
                    terminate_child=True,
                )
            # 2) target liveness / exit
            alive, proc_rc = self._target_state()
            if not alive:
                if not self.ready:
                    if proc_rc == 0 and self.args.skip_awm and self.args.skip_gpu:
                        self._mark_ready(now)
                    else:
                        return self._finalize(
                            "exited",
                            "exited_before_dataflow",
                            process_rc=proc_rc,
                            exit_code=1,
                        )
                if proc_rc is None:
                    rc_final = 0 if (self.attach_mode and self.ready) else 1
                    reason = "process_exit" if rc_final == 0 else "process_exit_unknown_rc"
                elif proc_rc == 0:
                    rc_final = 0
                    reason = "process_exit"
                else:
                    rc_final = int(proc_rc) if 1 <= int(proc_rc) <= 255 else 1
                    reason = "process_nonzero_exit"
                return self._finalize("exited", reason, process_rc=proc_rc, exit_code=rc_final)
            # 3) startup readiness vs runtime health
            if not self.ready:
                if not self.args.skip_awm and (now - self.last_startup_awm_ts >= min(2.0, float(self.args.health_interval)) or self.last_startup_awm_ts == 0.0):
                    self.last_startup_awm_ts = now
                    self._startup_awm_check(now)
                    if self.awm_fatal_reason:
                        return self._finalize(
                            "awm_fatal",
                            self.awm_fatal_reason,
                            exit_code=1,
                            fatal_detail=f"serialized_fallback={self.last_awm.get('serialized_fallback') if self.last_awm else None}",
                            terminate_child=True,
                        )
                if not self.args.skip_gpu and (now - self.last_startup_gpu_ts >= min(1.0, float(self.args.health_interval)) or self.last_startup_gpu_ts == 0.0):
                    self.last_startup_gpu_ts = now
                    self._sample_gpu_startup(now)
                if self._ready_conditions_met():
                    self._mark_ready(now)
                elif now - self.started_mono > float(self.args.startup_timeout):
                    return self._finalize(
                        "startup_timeout",
                        "startup_timeout",
                        exit_code=1,
                        fatal_detail=(
                            f"no real data flow within startup_timeout={self.args.startup_timeout}s "
                            f"(awm_flow_observed={self.awm_flow_observed}, "
                            f"gpu_ready_streak={self.gpu_ready_streak}, "
                            f"gpu_ready_samples={self.args.gpu_ready_samples})"
                        ),
                        terminate_child=True,
                    )
            else:
                if now - self.last_health_ts >= float(self.args.health_interval):
                    self.last_health_ts = now
                    self._health_tick(now)
                    if self.fatal_reason:
                        return self._finalize(
                            "health",
                            self.fatal_reason,
                            exit_code=1,
                            terminate_child=True,
                        )
                    self._emit_heartbeat(now)
                # stall checks
                if now - self.last_progress_ts > float(self.args.stall_timeout):
                    return self._finalize(
                        "stall",
                        "stall_timeout",
                        exit_code=1,
                        fatal_detail=(
                            f"no log/progress growth for {round(now - self.last_progress_ts, 1)}s "
                            f"> stall_timeout={self.args.stall_timeout}s "
                            f"(progress={self.progress}, log_lines={ {Path(k).name: int(v['lines']) for k, v in self.log_states.items()} })"
                        ),
                        terminate_child=True,
                    )
                if (
                    self.gpu_idle_since is not None
                    and float(self.args.gpu_idle_timeout) > 0
                    and now - self.gpu_idle_since >= float(self.args.gpu_idle_timeout)
                ):
                    return self._finalize(
                        "stall",
                        "gpu_idle_timeout",
                        exit_code=1,
                        fatal_detail=(
                            f"GPU util below {self.args.gpu_idle_util}% for "
                            f"{round(now - self.gpu_idle_since, 1)}s >= gpu_idle_timeout={self.args.gpu_idle_timeout}s"
                        ),
                        terminate_child=True,
                    )
            # 4) periodic step/line-progress rsync
            if self.ready and self.progress >= int(self.args.sync_every_steps):
                bucket = int(self.progress) // int(self.args.sync_every_steps)
                if bucket > self.last_synced_bucket and now >= self.next_sync_retry_ts:
                    self._periodic_sync(bucket, now)
            time.sleep(float(self.args.poll_interval))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    wd = Watchdog(args)
    try:
        wd._write_manifest(extra={"phase": "init"})
    except Exception:  # noqa: BLE001
        pass

    def _handler(signum: int, _frame: Any) -> None:
        if signum not in wd.signals_received:
            wd.signals_received.append(signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handler)
        except Exception:  # noqa: BLE001
            pass
    return wd.run()


if __name__ == "__main__":
    raise SystemExit(main())
