#!/usr/bin/env python3
"""Kaggle 2xT4 smoke test: build locked env, apply T4 FP16+SDPA patch, run 2-step 1.7B."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = Path("/root/AsyncMCP-RL-v2")
VERL_PATCHED = Path("/root/verl_t4")
OPENENV = Path("/root/OpenEnv")
VENV = Path("/root/.venvs/gate5b-verl")
OENV = Path("/root/.venvs/gate5b-openenv")
AWMDATA = Path("/root/awm_data")
MODEL_DIR = Path("/root/hf_models/Qwen3-1.7B")
ASSETS = Path("/kaggle/input/asyncmcp-t4-assets")
RUN_DIR = Path("/root/runs/t4_smoke")
REPORT = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": []}
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def rec(name, ok, detail=None, sec=None):
    REPORT["steps"].append({"name": name, "ok": bool(ok), "detail": detail, "sec": sec})
    log(f"STEP {name}: ok={ok} sec={sec} detail={str(detail)[:300]}")


def run_cmd(cmd, *, cwd=None, env=None, timeout=None, check=True, name=None):
    t = time.time()
    log(f"RUN {name or ''}: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))[:500]}")
    p = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        shell=isinstance(cmd, str),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    out = p.stdout or ""
    tail = out[-4000:]
    log(f"RC={p.returncode} sec={time.time()-t:.1f}\n{tail}")
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed rc={p.returncode}: {cmd if isinstance(cmd,str) else ' '.join(map(str,cmd))[:400]}\n{tail}")
    return p.returncode, out, time.time() - t


def pip_env():
    e = dict(os.environ)
    e["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    e["PIP_PROGRESS_BAR"] = "off"
    e.pop("HTTP_PROXY", None)
    e.pop("HTTPS_PROXY", None)
    return e


def copy_evidence():
    dst = WORK / "smoke_evidence"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if RUN_DIR.exists():
        for item in RUN_DIR.iterdir():
            if item.name == "checkpoints":
                continue
            if item.is_dir():
                shutil.copytree(item, dst / item.name, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dst / item.name)
    for extra in ("/root/awm_server.log", "/root/awm_data_download.log"):
        p = Path(extra)
        if p.exists():
            shutil.copy2(p, dst / p.name)
    (WORK / "smoke_report.json").write_text(json.dumps(REPORT, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    global ASSETS
    log("start smoke")
    log("nvidia: " + subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout)
    log("assets: " + str(list(ASSETS.glob("*"))))
    input_ls = subprocess.run("ls -la /kaggle/input; find /kaggle/input -maxdepth 3 -name 'pool_1p7b_mixed.jsonl'", shell=True, capture_output=True, text=True).stdout
    log("input_ls:\n" + input_ls)
    REPORT["input_ls"] = input_ls
    if not (ASSETS / "pool_1p7b_mixed.jsonl").is_file():
        found = list(Path("/kaggle/input").rglob("pool_1p7b_mixed.jsonl")) if Path("/kaggle/input").exists() else []
        if found:
            ASSETS = found[0].parent
            rec("assets_dir_resolved", True, str(ASSETS))

    # 1. apt python3.12-venv if needed
    rc, out, _ = run_cmd("python3.12 -m ensurepip --version", check=False)
    if rc != 0:
        run_cmd(
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12-venv",
            check=True,
            name="apt_python312_venv",
        )
    rec("apt_python312_venv", True)

    # 2. clone repo at main
    if REPO.exists():
        shutil.rmtree(REPO)
    run_cmd(
        ["git", "clone", "--depth", "1", "https://github.com/tanyrbs/tanyrbs-verl-asyncmcp-rl.git", str(REPO)],
        name="git_clone_repo",
    )
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    REPORT["repo_head"] = head
    status = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    assert status == "", f"repo dirty: {status}"
    rc, out, _ = run_cmd([sys.executable, str(REPO / "scripts/bootstrap_repro_env.py"), "--ensure-verl-readonly"], cwd=REPO)
    rec("repo_clone_and_lock", True, head)

    # 3. apply T4 patch to external copy
    if VERL_PATCHED.exists():
        shutil.rmtree(VERL_PATCHED)
    run_cmd(
        [
            sys.executable,
            str(REPO / "kaggle_t4/apply_t4_patch.py"),
            "--src-verl",
            str(REPO / "verl"),
            "--dest",
            str(VERL_PATCHED),
            "--verify-repo-lock",
        ],
        cwd=REPO,
        name="apply_t4_patch",
    )
    rec("apply_t4_patch", True)

    # 4. verl venv install
    VENV.mkdir(parents=True, exist_ok=True)
    run_cmd(["python3.12", "-m", "venv", str(VENV)], name="create_verl_venv")
    vpy = str(VENV / "bin/python")
    run_cmd([vpy, "-m", "pip", "install", "--upgrade", "pip"], env=pip_env(), name="verl_pip_upgrade")
    run_cmd(
        [vpy, "-m", "pip", "install", "--index-url", "https://download.pytorch.org/whl/cu130", "torch==2.14.0+cu130"],
        env=pip_env(),
        name="verl_torch",
    )
    run_cmd([vpy, "-m", "pip", "install", "vllm==0.35.0", "peft==0.19.1", "transformers==5.18.0", "ray==2.55.1"], env=pip_env(), name="verl_vllm_deps")
    run_cmd(
        [
            vpy, "-m", "pip", "install",
            "TransferQueue==0.2.0", "tensordict==0.14.3", "httpx==0.29.0", "aiohttp==3.14.5",
            "torchdata", "einops", "pyzmq", "codetiming", "hydra-core", "omegaconf", "pyyaml",
            "pandas", "pyarrow", "datasets", "accelerate", "sentencepiece", "protobuf", "scipy",
            "dill", "pybind11", "pylatexenc", "wandb", "tensorboard", "tilelang",
        ],
        env=pip_env(),
        name="verl_runtime_deps",
    )
    run_cmd(
        [
            vpy, "-m", "pip", "install", "--no-deps",
            "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.10.0/"
            "flash_attn-2.8.3%2Bcu130torch2.14-cp312-cp312-linux_x86_64.whl",
        ],
        env=pip_env(),
        name="verl_flash_attn",
    )
    run_cmd([vpy, "-m", "pip", "install", "--no-deps", "-e", str(VERL_PATCHED)], env=pip_env(), name="verl_editable_patched")
    run_cmd([vpy, "-m", "pip", "install", "--no-deps", "-e", str(REPO)], env=pip_env(), name="gate5b_editable")
    rc, out, _ = run_cmd(
        [vpy, "-c", "import torch,vllm,transformers,peft,ray,verl,gate5b; print('TORCH',torch.__version__,'VLLM',vllm.__version__,'TF',transformers.__version__); print('VERL_IMPORTS_OK')"],
        env=pip_env(),
        check=False,
        name="verify_imports",
    )
    rec("verl_env", rc == 0, out[-500:])

    # 5. OpenEnv venv
    run_cmd(
        [
            "git", "clone", "--filter=blob:none", "--no-checkout",
            "https://github.com/meta-pytorch/OpenEnv.git", str(OPENENV),
        ],
        name="openenv_clone",
    )
    run_cmd(["git", "-C", str(OPENENV), "fetch", "--depth", "1", "origin", "be4c71432b20570e2748c1c940ab942850a5ee60"], name="openenv_fetch")
    run_cmd(["git", "-C", str(OPENENV), "checkout", "--detach", "--force", "be4c71432b20570e2748c1c940ab942850a5ee60"], name="openenv_checkout")
    OENV.mkdir(parents=True, exist_ok=True)
    run_cmd(["python3.12", "-m", "venv", str(OENV)], name="create_openenv_venv")
    opy = str(OENV / "bin/python")
    run_cmd([opy, "-m", "pip", "install", "--upgrade", "pip"], env=pip_env(), name="openenv_pip_upgrade")
    run_cmd([opy, "-m", "pip", "install", "mcp==1.26.0", "fastmcp==2.12.2", "fastapi-mcp==0.4.0", "sqlalchemy==2.1.10"], env=pip_env(), name="openenv_pips")
    run_cmd(
        [opy, "-m", "pip", "install", "transformers==5.18.0", "jinja2", "openai", "websockets", "requests", "aiohttp", "fastapi", "uvicorn", "pydantic", "httpx", "pyyaml"],
        env=pip_env(),
        name="openenv_deps",
    )
    run_cmd([opy, "-m", "pip", "install", "--no-deps", "-e", str(OPENENV)], env=pip_env(), name="openenv_editable")
    run_cmd([opy, "-m", "pip", "install", "--no-deps", "-e", str(REPO)], env=pip_env(), name="openenv_gate5b_editable")
    rc, out, _ = run_cmd(
        [opy, "-c", "import sys; sys.path[:0]=['/root/OpenEnv/src','/root/OpenEnv/envs']; from agent_world_model_env.server.awm_environment import AWMEnvironment; import gate5b; print('OPENENV_IMPORTS_OK')"],
        env=pip_env(),
        check=False,
        name="verify_openenv_imports",
    )
    rec("openenv_env", rc == 0, out[-500:])

    # 6. download model
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    dl_code = (
        "from huggingface_hub import snapshot_download; "
        "p=snapshot_download('Qwen/Qwen3-1.7B', local_dir='/root/hf_models/Qwen3-1.7B'); "
        "print('MODEL_DOWNLOADED', p)"
    )
    run_cmd([opy, "-c", dl_code], env=pip_env(), timeout=1800, name="hf_model_download")
    model_files = sorted(p.name for p in MODEL_DIR.glob("*"))
    REPORT["model_files"] = model_files
    rec("model_download", any(n.endswith(".safetensors") for n in model_files), model_files[:20])

    # 7. pre-download AWM data then start server
    AWMDATA.mkdir(parents=True, exist_ok=True)
    awm_code = (
        "import sys; sys.path[:0]=['/root/OpenEnv/src','/root/OpenEnv/envs']; "
        "from agent_world_model_env.server.data_loader import AWMDataLoader; "
        "l=AWMDataLoader('/root/awm_data'); s=l.list_scenarios(); print('AWM_SCENARIOS', len(s))"
    )
    run_cmd([opy, "-c", awm_code], env=pip_env(), timeout=1800, name="awm_data_download")

    srv_log = open("/root/awm_server.log", "wb")
    srv = subprocess.Popen(
        [
            opy, str(REPO / "scripts/awm_env_server.py"),
            "--openenv-dir", str(OPENENV),
            "--awm-data-dir", str(AWMDATA),
            "--host", "127.0.0.1", "--port", "18900",
            "--shm-root", "/dev/shm", "--session-ttl-sec", "600",
        ],
        cwd=str(REPO),
        stdout=srv_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    REPORT["awm_server_pid"] = srv.pid
    health = None
    for i in range(120):
        if srv.poll() is not None:
            break
        try:
            with urllib.request.urlopen("http://127.0.0.1:18900/health", timeout=3) as r:
                health = r.read().decode()
            if health:
                break
        except Exception:
            time.sleep(2)
    log(f"awm health: {health} logtail={Path('/root/awm_server.log').read_text(errors='replace')[-1500:]}")
    if not health:
        rec("awm_server", False, Path("/root/awm_server.log").read_text(errors="replace")[-1000:])
        raise RuntimeError("awm server did not become healthy")
    rec("awm_server", True, health[:500])

    # 8. smoke training: 2 steps, sync, single T4, fp16+sdpa
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    env = dict(os.environ)
    # dual T4: keep both GPUs visible (fsdp_size=2, n_gpus_per_node=2)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["GATE5B_AWM_SERVER_URL"] = "http://127.0.0.1:18900"
    env["GATE5B_ENABLE_PLUGIN"] = "1"
    env.pop("HTTP_PROXY", None)
    env.pop("HTTPS_PROXY", None)
    cmd = [
        vpy, "scripts/train_verl.py",
        "--hardware", "colab_1x_l4",
        "--arm", "arm0_rl",
        "--verl-dir", str(VERL_PATCHED),
        "--model-path", str(MODEL_DIR),
        "--train-files", str(ASSETS / "pool_1p7b_mixed.jsonl"),
        "--val-files", str(ASSETS / "pool_1p7b_mixed.jsonl"),
        "--steps", "2",
        "--out-dir", str(RUN_DIR),
        "--timeout-seconds", "3000",
        "--override", "data.train_batch_size=4",
        "--override", "actor_rollout_ref.actor.ppo_mini_batch_size=4",
        "--override", "trainer.n_gpus_per_node=2",
        "--override", "actor_rollout_ref.actor.fsdp_config.fsdp_size=2",
        "--override", "trainer.v1.trainer_mode=sync",
        "--override", "trainer.default_local_dir=/root/runs/t4_smoke/checkpoints",
        "--override", "actor_rollout_ref.actor.fsdp_config.model_dtype=fp16",
        "--override", "actor_rollout_ref.actor.fsdp_config.dtype=float16",
        "--override", 'actor_rollout_ref.actor.fsdp_config.mixed_precision={"param_dtype": "fp16", "reduce_dtype": "fp32", "buffer_dtype": "fp32"}',
        "--override", "actor_rollout_ref.actor.fsdp_config.offload_policy=true",
        "--override", "actor_rollout_ref.actor.fsdp_config.param_offload=true",
        "--override", "actor_rollout_ref.actor.fsdp_config.optimizer_offload=true",
        "--override", "actor_rollout_ref.rollout.dtype=float16",
        "--override", "actor_rollout_ref.rollout.gpu_memory_utilization=0.55",
        "--override", "actor_rollout_ref.rollout.enforce_eager=true",
        "--override", "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "--override", "actor_rollout_ref.model.use_fused_kernels=false",
        "--override", "actor_rollout_ref.actor.use_fused_kernels=false",
        "--override", 'actor_rollout_ref.model.override_config={"attn_implementation": "sdpa"}',
        "--override", 'data.apply_chat_template_kwargs={"enable_thinking": false}',
    ]
    rc, out, sec = run_cmd(cmd, cwd=REPO, env=env, check=False, timeout=3600, name="smoke_train_2step")
    REPORT["smoke_rc"] = rc
    REPORT["smoke_sec"] = sec
    rec("smoke_train_2step", rc == 0, out[-2000:], sec)

    # summarize regardless
    if RUN_DIR.exists():
        rc2, out2, _ = run_cmd(
            [vpy, "scripts/summarize_run.py", "--run-dir", str(RUN_DIR), "--hardware", "colab_1x_l4"],
            cwd=REPO,
            env=env,
            check=False,
            name="summarize_run",
        )
        rec("summarize_run", rc2 == 0, out2[-1500:])

    # stop AWM
    try:
        os.killpg(srv.pid, signal.SIGTERM)
        srv.wait(timeout=30)
    except Exception:
        try:
            srv.kill()
        except Exception:
            pass
    srv_log.close()
    REPORT["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    REPORT["ok"] = bool(REPORT.get("smoke_rc") == 0)
    copy_evidence()
    log(f"DONE ok={REPORT['ok']} rc={REPORT.get('smoke_rc')}")
    return 0 if REPORT["ok"] else 1


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        REPORT["exception"] = traceback.format_exc()[-4000:]
        REPORT["ok"] = False
        try:
            copy_evidence()
        except Exception:
            pass
        rc = 1
    sys.exit(rc)
