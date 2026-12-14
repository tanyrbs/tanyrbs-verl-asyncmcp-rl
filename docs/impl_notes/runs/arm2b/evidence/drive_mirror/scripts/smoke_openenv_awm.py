import sys, os, time, sqlite3, hashlib, json
sys.path.insert(0, "/content/OpenEnv/src")
sys.path.insert(0, "/content/OpenEnv/envs")

from agent_world_model_env.server.awm_environment import AWMEnvironment
from agent_world_model_env.server.data_loader import AWMDataLoader
from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction

def compute_db_hash(db_path: str) -> str:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = [
            r[0] for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        h = hashlib.sha256()
        for tbl in tables:
            h.update(f"TABLE:{tbl}\n".encode("utf-8"))
            rows = cur.execute(f'SELECT * FROM "{tbl}"').fetchall()
            norm_rows = sorted(json.dumps(list(row), ensure_ascii=False, default=str) for row in rows)
            for nr in norm_rows:
                h.update(nr.encode("utf-8"))
                h.update(b"\n")
        return h.hexdigest()
    finally:
        conn.close()

loader = AWMDataLoader("/content/awm_data")
env = AWMEnvironment(data_loader=loader)
try:
    t0 = time.perf_counter()
    obs = env.reset(scenario="marketplace_1", task_idx=0)
    print(f"[1] Reset 'marketplace_1' in {(time.perf_counter()-t0):.2f}s | error={obs.error}")
    print(f"    AWMObservation fields: {list(type(obs).model_fields.keys())}")
    assert obs.error is None, f"Reset error: {obs.error}"
    assert str(env._db_path).startswith("/dev/shm"), f"Not in /dev/shm: {env._db_path}"

    times = []
    for _ in range(5):
        th = time.perf_counter()
        h0 = compute_db_hash(env._db_path)
        times.append((time.perf_counter() - th) * 1000)
    print(f"[2] init_db_hash={h0[:16]}... | avg_hash_ms={sum(times)/len(times):.2f}")

    tools = env.step(ListToolsAction()).tools
    print(f"[3] Total MCP tools={len(tools)}")

    # Read-only call
    tc = time.perf_counter()
    ro_obs = env.step(CallToolAction(tool_name="get_current_user_profile", arguments={}))
    h1 = compute_db_hash(env._db_path)
    ro_dump = ro_obs.model_dump(exclude_none=True)
    print(f"[4] RO call 'get_current_user_profile' in {(time.perf_counter()-tc)*1000:.2f} ms | unchanged={h1==h0} | keys={list(ro_dump.keys())} | preview={str(ro_dump)[:160]}")
    assert h1 == h0, "RO call unexpectedly mutated DB!"

    # Write call: inspect create_skill schema and call it
    create_tool = next((t for t in tools if t.name == "create_skill"), None)
    if create_tool:
        print(f"    create_skill schema: {create_tool.input_schema}")
        props = (create_tool.input_schema or {}).get("properties", {})
        req = (create_tool.input_schema or {}).get("required", [])
        args = {}
        for k in req:
            tpe = props.get(k, {}).get("type", "string")
            args[k] = "ProbeTestSkill_XYZ" if tpe == "string" else (1 if tpe == "integer" else True)
        if not args:
            args = {"name": "ProbeTestSkill_XYZ"}
        tw = time.perf_counter()
        w_obs = env.step(CallToolAction(tool_name="create_skill", arguments=args))
        h2 = compute_db_hash(env._db_path)
        w_dump = w_obs.model_dump(exclude_none=True)
        print(f"[5] Write call 'create_skill'({args}) in {(time.perf_counter()-tw)*1000:.2f} ms | mutated={h2!=h0} | h2={h2[:16]}... | preview={str(w_dump)[:180]}")
        assert h2 != h0, f"Write call did NOT mutate db_hash! resp={w_dump}"

    # Verify(code)
    tv = time.perf_counter()
    ver_obs = env.step(CallToolAction(tool_name="verify", arguments={"verifier_mode": "code", "final_answer": "done"}))
    v_dump = ver_obs.model_dump(exclude_none=True)
    print(f"[6] Verify(code) in {(time.perf_counter()-tv)*1000:.1f} ms | dump={str(v_dump)[:200]}")

    db_before = env._db_path
    done_obs = env.step(CallToolAction(tool_name="done", arguments={"keep_session": False}))
    print(f"[7] Done={done_obs.done} | db_cleaned={not os.path.exists(str(db_before))}")
    assert done_obs.done and not os.path.exists(str(db_before))
    print("\nALL OPENENV AWM + /dev/shm + READ/WRITE DB_HASH CHECKS PASSED!")
finally:
    env.close()
