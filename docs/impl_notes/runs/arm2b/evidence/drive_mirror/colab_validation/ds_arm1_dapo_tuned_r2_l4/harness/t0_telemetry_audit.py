import os, sys, glob, json, math, argparse
import numpy as np
import torch

def point_biserial(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave_pts", nargs="+", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    trajs = []
    for pat in args.wave_pts:
        for p in sorted(glob.glob(pat)):
            d = torch.load(p, weights_only=False)
            trajs.extend(d.get("trajectories", []))
    valid = [t for t in trajs if not t.get("is_infra_5xx", False)]
    fail = [1.0 if float(t.get("r_task", 0.0)) < 0 else 0.0 for t in valid]

    events = {
        "hard_4xx_invalid_args": [],
        "http_500_app": [],
        "first_404": [],
        "repeat_404": [],
        "dup_noop": [],
        "halluc_tool": [],
        "boundary_mutated_db": [],
    }
    for t in valid:
        has_4xx = has_500_app = has_f404 = has_r404 = has_dup = has_hal = 0.0
        seen_404 = set()
        for sp in t.get("turns", []):
            for r in sp.get("tool_records", []):
                rt = r.get("reward_type", "ok")
                if rt in ("invalid_args", "http_4xx"):
                    has_4xx = 1.0
                elif rt == "http_500_app":
                    has_500_app = 1.0
                elif rt == "http_404":
                    k = (r.get("tool_name"), r.get("args_hash"))
                    if k in seen_404:
                        has_r404 = 1.0
                    else:
                        has_f404 = 1.0
                        seen_404.add(k)
                elif rt == "tool_not_found":
                    has_hal = 1.0
                if r.get("is_dup_noop"):
                    has_dup = 1.0
        events["hard_4xx_invalid_args"].append(has_4xx)
        events["http_500_app"].append(has_500_app)
        events["first_404"].append(has_f404)
        events["repeat_404"].append(has_r404)
        events["dup_noop"].append(has_dup)
        events["halluc_tool"].append(has_hal)
        events["boundary_mutated_db"].append(1.0 if (t.get("boundary_mode") != "normal" and t.get("ever_mutated_db")) else 0.0)

    summary = {"n_valid_trajs": len(valid), "overall_fail_rate": float(np.mean(fail)) if fail else 0.0, "events": {}}
    for name, vec in events.items():
        cnt = int(sum(vec))
        fail_given_ev = float(np.mean([f for v, f in zip(vec, fail) if v > 0])) if cnt > 0 else 0.0
        rho = point_biserial(vec, fail)
        summary["events"][name] = {
            "count": cnt,
            "rate": cnt / max(len(valid), 1),
            "fail_share_given_event": fail_given_ev,
            "point_biserial_rho": rho,
            "recommend_include_in_B_exec": bool(rho >= 0.15 and fail_given_ev > 0.75),
        }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    json.dump(summary, open(args.out_json, "w"), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
