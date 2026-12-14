import json
import os
import subprocess
import hashlib
import sys
import time

ORCA = r"C:\Users\23899.THT\AppData\Local\Programs\orca\resources\bin\orca.exe"
ACCOUNT = "haotaotan5@gmail.com"
BASE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.join(BASE, "drive_mirror")
LOG = os.path.join(BASE, "drive_download_log.json")

ROOTS = [
    ("colab_validation", "1Iy_W2aHM7fz4idqR7H592BrhOjPC5MNs"),
    ("artifacts", "15q2Ypx1jyoj7IW3Hwt54eZvN1C8GMpU4"),
    ("audit_logs", "1yDFw5RuPDnUcbcK-4IfiD1eN6DGodr5S"),
    ("scripts", "1YptebOi_aP6d6qPlwqPp9FOkRS4-3uN3"),
]

SKIP_DIRS = {
    "hf_cache", "repos", "awm_data", "envs", "wheelhouse",
    "checkpoints", "weights", "model", "models",
}
SKIP_EXTS = {
    ".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".onnx", ".h5", ".pkl",
    ".tar", ".gz", ".tgz", ".zip", ".whl", ".so", ".dll", ".dylib",
    ".mp4", ".png", ".jpg", ".jpeg", ".gif", ".pdf",
}
MAX_BYTES = 2_800_000  # orca drive read limit is ~2.9 MB


def run(args):
    last = None
    for attempt in range(3):
        p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = (p.stdout or "").strip()
        if not out:
            last = f"empty stdout: {args}\nstderr={p.stderr[-500:]}"
            time.sleep(1)
            continue
        try:
            j = json.loads(out)
        except Exception as e:
            last = f"json error: {e}\nraw={out[:500]}"
            time.sleep(1)
            continue
        if j.get("ok") is False:
            last = f"orca error: {json.dumps(j, ensure_ascii=False)[:800]}"
            time.sleep(1)
            continue
        if "result" not in j:
            last = f"no result: {json.dumps(j, ensure_ascii=False)[:800]}"
            time.sleep(1)
            continue
        return j
    raise RuntimeError(last or "unknown orca failure")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(MIRROR, exist_ok=True)
    log = {"account": ACCOUNT, "roots": {}, "downloaded": [], "skipped": [], "failed": []}

    def walk(folder_id, rel):
        res = run([ORCA, "drive", "list", folder_id, "--account", ACCOUNT, "--limit", "50", "--json"])["result"]
        files = res.get("files", [])
        for f in files:
            name = f["name"]
            mime = f.get("mimeType", "")
            child_rel = os.path.join(rel, name)
            if mime == "application/vnd.google-apps.folder":
                if name in SKIP_DIRS:
                    log["skipped"].append({"path": child_rel, "reason": "skip_dir", "id": f["id"]})
                    continue
                walk(f["id"], child_rel)
                continue
            ext = os.path.splitext(name)[1].lower()
            size = f.get("size")
            if ext in SKIP_EXTS:
                log["skipped"].append({"path": child_rel, "reason": f"skip_ext:{ext}", "id": f["id"], "size": size})
                continue
            if name in {"optimizer.pt"} or name.endswith(".safetensors"):
                log["skipped"].append({"path": child_rel, "reason": "model_or_optimizer", "id": f["id"], "size": size})
                continue
            if size is not None and int(size) > MAX_BYTES:
                log["skipped"].append({"path": child_rel, "reason": f"too_large:{size}", "id": f["id"], "size": size})
                continue
            out_path = os.path.join(MIRROR, child_rel)
            if os.path.exists(out_path):
                log["downloaded"].append({"path": child_rel, "id": f["id"], "size": os.path.getsize(out_path), "sha256": sha256(out_path), "status": "exists"})
                continue
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            try:
                r = run([ORCA, "drive", "read", "--download", f["id"], "--out", out_path, "--account", ACCOUNT, "--json"])
                saved = r.get("result", {}).get("savedTo")
                if not saved or not os.path.exists(saved):
                    raise RuntimeError(f"not saved: {r}")
                log["downloaded"].append({"path": child_rel, "id": f["id"], "size": os.path.getsize(saved), "sha256": sha256(saved), "status": "downloaded"})
                print(f"OK {child_rel} ({os.path.getsize(saved)} bytes)")
            except Exception as e:
                log["failed"].append({"path": child_rel, "id": f["id"], "size": size, "error": str(e)[:500]})
                print(f"FAIL {child_rel}: {e}")

    for name, fid in ROOTS:
        log["roots"][name] = fid
        print(f"=== {name} ({fid}) ===")
        walk(fid, os.path.join(name))

    with open(LOG, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    total = sum(x.get("size") or 0 for x in log["downloaded"])
    print(json.dumps({
        "downloaded": len(log["downloaded"]),
        "skipped": len(log["skipped"]),
        "failed": len(log["failed"]),
        "bytes": total,
        "log": LOG,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
