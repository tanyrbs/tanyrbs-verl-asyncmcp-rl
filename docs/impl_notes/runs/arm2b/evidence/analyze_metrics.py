import json, os, statistics

BASE = os.path.dirname(os.path.abspath(__file__))

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def stats(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return (min(vals), statistics.mean(vals), max(vals))

def show(name, rows):
    print(f"\n=== {name} ===")
    print(f"rows={len(rows)} steps={rows[0].get('step')}..{rows[-1].get('step')}")
    for k in ["mode", "l_norm", "batch_policy_version", "staleness_age", "lr", "n_used_trajs", "skipped_degenerate"]:
        vals = [r.get(k) for r in rows]
        uniq = sorted(set(v for v in vals if v is not None))
        if len(uniq) <= 6:
            print(f"{k}: {uniq}")
        else:
            print(f"{k}: min={min(uniq)} max={max(uniq)}")
    for key in [
        "beh/r_task_mean", "adv/kept_groups", "beh/normal_pass_rate",
        "beh/boundary_pass_rate", "beh/hard_4xx_rate", "beh/dup_noop_rate",
        "k3_kl_raw", "k3_kl_adj", "loss/tis_clip_rate",
        "loss/sc_train_head_mass", "grad_norm", "loss/entropy_s",
    ]:
        s = stats(rows, key)
        if s:
            print(f"{key}: min={s[0]:.6g} mean={s[1]:.6g} max={s[2]:.6g}")
    last = rows[-1]
    print("last:", json.dumps({k: last.get(k) for k in [
        "step", "batch_policy_version", "staleness_age", "lr",
        "beh/r_task_mean", "adv/kept_groups", "k3_kl_raw", "k3_kl_adj",
        "loss/tis_clip_rate", "loss/sc_train_head_mass", "grad_norm",
        "loss/entropy_s",
    ]}, ensure_ascii=False))

v1 = load_jsonl(os.path.join(BASE, "arm2b_rsc_gvpo_l4_long", "metrics.jsonl"))
v2 = load_jsonl(os.path.join(BASE, "arm2b_rsc_gvpo_l4_v2", "metrics.jsonl"))
vc = load_jsonl(os.path.join(BASE, "arm2b_rsc_gvpo_v2_cont", "metrics.jsonl"))
show("v1 arm2b_rsc_gvpo_l4_long", v1)
show("v2 arm2b_rsc_gvpo_l4_v2", v2)
show("v2_cont arm2b_rsc_gvpo_v2_cont", vc)

print("\n=== v2_cont k3 detail ===")
print("k3_raw > kl_0:", [(r["step"], round(r["k3_kl_raw"] - r["kl_0"], 8)) for r in vc if r["k3_kl_raw"] > r["kl_0"]])
print("k3_adj > 0:", [(r["step"], round(r["k3_kl_adj"], 8)) for r in vc if r["k3_kl_adj"] > 0])
print("tis_clip > 0:", [(r["step"], round(r.get("loss", {}).get("tis_clip_rate", 0.0), 8)) for r in vc if r.get("loss", {}).get("tis_clip_rate", 0.0) > 0])
print("rows missing loss (skipped/degenerate):", [r["step"] for r in vc if "loss" not in r])

print("\n=== pool ===")
pool_path = os.path.join(BASE, "arm2b_rsc_gvpo_v2_cont", "screened_k4_pool_v2.json")
with open(pool_path, "r", encoding="utf-8") as f:
    pool = json.load(f)
print("type:", type(pool).__name__)
if isinstance(pool, dict):
    print("keys:", list(pool.keys())[:20])
    for k, v in pool.items():
        if isinstance(v, list):
            print(f"{k}: list len={len(v)}")
            if v:
                print("  first:", json.dumps(v[0], ensure_ascii=False)[:500])
elif isinstance(pool, list):
    print("len:", len(pool))
    print("first:", json.dumps(pool[0], ensure_ascii=False)[:500])

print("\n=== t0 k4 n640 ===")
with open(os.path.join(BASE, "arm2b_rsc_gvpo_v2_cont", "t0_audit_k4_n640.json"), "r", encoding="utf-8") as f:
    t0 = json.load(f)
print(json.dumps(t0, ensure_ascii=False, indent=2)[:3000])
