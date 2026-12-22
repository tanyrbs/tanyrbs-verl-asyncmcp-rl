"""Runtime paths, model resolution, environment, and subprocess helpers for gate5b runner."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


MODEL_HF_ID = "Qwen/Qwen3-4B-Instruct-2507"


class RunnerError(RuntimeError):
    pass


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


def find_verl_dir(cli_value: str | None = None) -> Path | None:
    candidate = cli_value or os.environ.get("GATE5B_VERL_DIR") or os.environ.get("VERL_DIR")
    if not candidate:
        return None
    p = Path(candidate)
    return p.resolve() if p.exists() else None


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
