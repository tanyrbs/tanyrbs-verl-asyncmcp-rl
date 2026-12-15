#!/usr/bin/env bash
# Gate 5b Colab 1xGPU bootstrap (idempotent, DEC-009 bundle apply + pinned verl/OpenEnv).
# Usage: bash scripts/colab_bootstrap_verl.sh [--openenv-preflight]
# Pre-flight env: GATE5B_RUN_OPENENV_PREFLIGHT=1 (same as --openenv-preflight),
#                 GATE5B_AWM_SERVER_URL or AWM_DATA_DIR (default /content/awm_data).
set -euo pipefail

VERL_COMMIT="9cd40aac10c2412ddb31fcc1728a14d0501e83a4"
OPENENV_COMMIT="be4c71432b20570e2748c1c940ab942850a5ee60"
VERL_DIR="${VERL_DIR:-/content/verl-9cd40aa}"
OPENENV_DIR="${OPENENV_DIR:-/content/OpenEnv}"
REPO_DIR="${REPO_DIR:-/content/AsyncMCP-RL-v2}"
BUNDLE_DIR="${BUNDLE_DIR:-/content/uploaded_bundle}"
MODEL_DIR="${GATE5B_MODEL_PATH:-/content/hf_models/Qwen3-4B-Instruct-2507}"
PYTHON_BIN="${PYTHON_BIN:-python}"
VERL_GIT_URL="${VERL_GIT_URL:-https://github.com/volcengine/verl.git}"
OPENENV_GIT_URL="${OPENENV_GIT_URL:-https://github.com/meta-pytorch/OpenEnv.git}"
AWM_DATA_DIR="${AWM_DATA_DIR:-/content/awm_data}"
OPENENV_PREFLIGHT_OUT="${OPENENV_PREFLIGHT_OUT:-$REPO_DIR/runs/openenv_live_preflight}"
RUN_OPENENV_PREFLIGHT="${GATE5B_RUN_OPENENV_PREFLIGHT:-0}"

for arg in "$@"; do
  case "$arg" in
    --openenv-preflight) RUN_OPENENV_PREFLIGHT=1 ;;
    *)
      echo "ERROR: unknown argument: $arg (supported: --openenv-preflight)" >&2
      exit 2
      ;;
  esac
done

echo "[1/6] Verify Python 3.12, vllm==0.35.0, ray, hydra, omegaconf and /dev/shm ..."
"$PYTHON_BIN" - <<'PY'
import sys
assert sys.version_info[:2] == (3, 12), f"Python 3.12 required, got {sys.version}"
for mod in ("hydra", "omegaconf"):
    __import__(mod)
import vllm
assert vllm.__version__ == "0.35.0", f"vllm==0.35.0 required, got {vllm.__version__}"
import ray
print(f"python={sys.version.split()[0]} vllm={vllm.__version__} ray={ray.__version__}")
PY
test -d /dev/shm || { echo "ERROR: /dev/shm is missing" >&2; exit 1; }
probe="/dev/shm/gate5b_bootstrap_probe_$$"
: > "$probe"
rm -f "$probe"

clone_pinned() {
  local dir="$1"
  local url="$2"
  local commit="$3"
  if [ ! -d "$dir/.git" ]; then
    mkdir -p "$(dirname "$dir")"
    git clone --filter=blob:none --no-checkout "$url" "$dir"
  fi
  git -C "$dir" remote set-url origin "$url"
  git -C "$dir" fetch --depth 1 origin "$commit"
  git -C "$dir" checkout --detach --force "$commit"
  local actual
  actual="$(git -C "$dir" rev-parse HEAD)"
  if [ "$actual" != "$commit" ]; then
    echo "ERROR: $dir HEAD=$actual != pinned $commit" >&2
    return 1
  fi
  echo "pinned $dir @ $actual"
}

echo "[2/6] Clone/update pinned verl@9cd40aa and OpenEnv@be4c714 ..."
clone_pinned "$VERL_DIR" "$VERL_GIT_URL" "$VERL_COMMIT"
clone_pinned "$OPENENV_DIR" "$OPENENV_GIT_URL" "$OPENENV_COMMIT"
VERL_HEAD="$(git -C "$VERL_DIR" rev-parse HEAD)"
OPENENV_HEAD="$(git -C "$OPENENV_DIR" rev-parse HEAD)"
if [ "$VERL_HEAD" != "$VERL_COMMIT" ]; then
  echo "ERROR: verl HEAD=$VERL_HEAD != pinned $VERL_COMMIT" >&2
  exit 1
fi
if [ "$OPENENV_HEAD" != "$OPENENV_COMMIT" ]; then
  echo "ERROR: OpenEnv HEAD=$OPENENV_HEAD != pinned $OPENENV_COMMIT" >&2
  exit 1
fi

echo "[3/6] Verify DEC-009 Drive bundle (sha256sum -c), copy to repo ..."
if [ ! -f "$BUNDLE_DIR/MANIFEST.sha256" ]; then
  echo "ERROR: DEC-009 bundle missing $BUNDLE_DIR/MANIFEST.sha256" >&2
  exit 1
fi
(
  cd "$BUNDLE_DIR"
  sha256sum -c MANIFEST.sha256
)
mkdir -p "$REPO_DIR"
for sub in configs src scripts patches tests docs; do
  if [ -d "$BUNDLE_DIR/$sub" ]; then
    mkdir -p "$REPO_DIR/$sub"
    cp -a "$BUNDLE_DIR/$sub/." "$REPO_DIR/$sub/"
  fi
done
for rootfile in pytest.ini pyproject.toml; do
  if [ -f "$BUNDLE_DIR/$rootfile" ]; then
    cp -a "$BUNDLE_DIR/$rootfile" "$REPO_DIR/$rootfile"
  fi
done

echo "[4/6] Verify locked env profile against docs/audit/environment.lock ..."
if [ -f "$REPO_DIR/scripts/bootstrap_repro_env.py" ]; then
  LOCK_ARGS=()
  if [ -f "$REPO_DIR/docs/audit/environment.lock" ]; then
    LOCK_ARGS+=(--lock-file "$REPO_DIR/docs/audit/environment.lock")
  fi
  "$PYTHON_BIN" "$REPO_DIR/scripts/bootstrap_repro_env.py" --check-env --profile verl "${LOCK_ARGS[@]}"
fi

echo "[5/6] Validate/apply verl patch against pinned verl@9cd40aa ..."
PATCH_PATH="$REPO_DIR/patches/verl_9cd40aa_gate5b.patch"
"$PYTHON_BIN" "$REPO_DIR/scripts/validate_verl_patch.py" --verl-dir "$VERL_DIR"
if git -C "$VERL_DIR" apply --reverse --check "$PATCH_PATH" >/dev/null 2>&1; then
  echo "verl patch already applied"
else
  git -C "$VERL_DIR" apply --whitespace=error "$PATCH_PATH"
  echo "applied verl patch: $PATCH_PATH"
fi

echo "[6/6] Check local model path and optional OpenEnv live pre-flight ..."
if [ ! -d "$MODEL_DIR" ]; then
  echo "ERROR: model path not found: $MODEL_DIR (set GATE5B_MODEL_PATH or place Qwen3-4B-Instruct-2507 there)" >&2
  exit 1
fi
export GATE5B_MODEL_PATH="$MODEL_DIR"
AWM_SERVER_URL_ENV="${GATE5B_AWM_SERVER_URL:-}"
echo "model_path_resolved=$MODEL_DIR"

# Stage A AWM server lifecycle: start the DEC-008 compatible server when no
# external URL is supplied and real awm_data is present.
if [ -z "$AWM_SERVER_URL_ENV" ] && [ -d "$AWM_DATA_DIR" ] && [ -f "$REPO_DIR/scripts/awm_env_server.py" ]; then
  mkdir -p "$REPO_DIR/runs/awm_server"
  AWM_SERVER_LOG="$REPO_DIR/runs/awm_server/server.log"
  AWM_SERVER_PID="$REPO_DIR/runs/awm_server/server.pid"
  echo "Starting DEC-008 AWM server on 127.0.0.1:18900 (openenv=$OPENENV_DIR awm_data=$AWM_DATA_DIR) ..."
  TMPDIR=/dev/shm TEMP=/dev/shm TMP=/dev/shm \
  "$PYTHON_BIN" "$REPO_DIR/scripts/awm_env_server.py" \
    --openenv-dir "$OPENENV_DIR" \
    --awm-data-dir "$AWM_DATA_DIR" \
    --host 127.0.0.1 \
    --port 18900 \
    --shm-root /dev/shm >"$AWM_SERVER_LOG" 2>&1 &
  echo $! > "$AWM_SERVER_PID"
  "$PYTHON_BIN" - <<'PY'
import json, time, urllib.request
last = None
for _ in range(60):
    try:
        with urllib.request.urlopen("http://127.0.0.1:18900/health", timeout=2) as r:
            data = json.loads(r.read().decode("utf-8"))
            if data.get("ok"):
                print("AWM server healthy:", json.dumps(data))
                raise SystemExit(0)
    except Exception as exc:  # noqa: BLE001
        last = exc
        time.sleep(1)
raise SystemExit(f"ERROR: AWM server failed health check: {last}")
PY
  AWM_SERVER_URL_ENV="http://127.0.0.1:18900"
  export GATE5B_AWM_SERVER_URL="$AWM_SERVER_URL_ENV"
  echo "AWM server pid=$(cat "$AWM_SERVER_PID" 2>/dev/null || echo unknown) log=$AWM_SERVER_LOG"
fi

if [ "$RUN_OPENENV_PREFLIGHT" = "1" ]; then
  echo "Running OpenEnv live pre-flight (verify_openenv_e2e_1task.py --mode live_openenv) ..."
  PREFLIGHT_ARGS=(--mode live_openenv --out-dir "$OPENENV_PREFLIGHT_OUT")
  if [ -n "$AWM_SERVER_URL_ENV" ]; then
    PREFLIGHT_ARGS+=(--server-url "$AWM_SERVER_URL_ENV")
  elif [ -d "$AWM_DATA_DIR" ]; then
    PREFLIGHT_ARGS+=(--openenv-dir "$OPENENV_DIR" --awm-data-dir "$AWM_DATA_DIR")
  else
    echo "ERROR: live pre-flight needs GATE5B_AWM_SERVER_URL or AWM_DATA_DIR=$AWM_DATA_DIR" >&2
    exit 1
  fi
  "$PYTHON_BIN" "$REPO_DIR/scripts/verify_openenv_e2e_1task.py" "${PREFLIGHT_ARGS[@]}"
else
  echo "OpenEnv live pre-flight skipped (pass --openenv-preflight or set GATE5B_RUN_OPENENV_PREFLIGHT=1)"
fi
export GATE5B_AWM_SERVER_URL="${AWM_SERVER_URL_ENV:-http://127.0.0.1:18900}"
echo "Next launch command:"
echo "cd \"$REPO_DIR\" && python scripts/verl_gate5b_1step.py --verl-dir \"$VERL_DIR\" --config configs/gate5b_colab.yaml --out-dir /content/runs/gate5b_1step"
