"""Stdlib-only ToolEnv protocols and per-event-loop threaded async adapter."""
from __future__ import annotations

import asyncio
import importlib
import json
import random
import socket
import threading
import time
import urllib.request
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol, runtime_checkable

_OOB_TIMEOUT = 5.0
# Store ONLY the executor in the WeakKeyDictionary value (never the Semaphore,
# whose contended _loop ref would retain the key and block weakref.finalize).
_LOOP_POOLS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, ThreadPoolExecutor]" = weakref.WeakKeyDictionary()
_LOOP_LOCK = threading.Lock()

# P0-5 lazy OpenEnv ScenarioProcess port guard (bookkeeping lock only; never
# held across Popen/start/_wait_for_ready, which may block for seconds).
_PORT_LOCK = threading.Lock()
_IN_USE_PORTS: set[int] = set()
_PORT_GUARD_LOCK = threading.Lock()
_PORT_GUARD_INSTALLED = False


def install_openenv_port_guard() -> bool:
    """Idempotently harden OpenEnv ``ScenarioProcess`` against port TOCTOU races.

    Lazily imports OpenEnv (returns ``False`` when unavailable in this venv).
    ``_PORT_LOCK`` protects only microsecond port set bookkeeping; child
    process startup/readiness waits run outside the lock.
    """
    global _PORT_GUARD_INSTALLED
    with _PORT_GUARD_LOCK:
        if _PORT_GUARD_INSTALLED:
            return True
        scenario_cls = None
        for module_name in (
            "agent_world_model_env.server.scenario_manager",
            "openenv.agent_world_model_env.server.scenario_manager",
            "agent_world_model_env.scenario_manager",
        ):
            try:
                module = importlib.import_module(module_name)
            except Exception:  # noqa: BLE001
                continue
            candidate = getattr(module, "ScenarioProcess", None)
            if candidate is not None:
                scenario_cls = candidate
                break
        if scenario_cls is None:
            return False
        if getattr(scenario_cls, "_gate5b_port_guard_installed", False):
            _PORT_GUARD_INSTALLED = True
            return True

        orig_get_random_port = getattr(scenario_cls, "_get_random_port", None)
        orig_start = getattr(scenario_cls, "start", None)
        orig_stop = getattr(scenario_cls, "stop", None)
        orig_wait_for_ready = getattr(scenario_cls, "_wait_for_ready", None)

        def _pick_free_port() -> int:
            for attempt in range(64):
                sock = None
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    bind_port = 0 if attempt < 32 else random.randint(20000, 60999)
                    sock.bind(("127.0.0.1", bind_port))
                    port = int(sock.getsockname()[1])
                except OSError:
                    port = 0
                finally:
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
                if port <= 0:
                    continue
                with _PORT_LOCK:
                    if port in _IN_USE_PORTS:
                        continue
                    _IN_USE_PORTS.add(port)
                return port
            raise RuntimeError(
                "gate5b OpenEnv port guard: failed to allocate a unique free port after 64 tries"
            )

        def _release_instance_port(instance: Any) -> None:
            ports: set[int] = set()
            for attr in ("_gate5b_claimed_port", "port", "_port"):
                try:
                    raw = getattr(instance, attr, None)
                except Exception:  # noqa: BLE001
                    raw = None
                if raw is None or isinstance(raw, bool):
                    continue
                try:
                    ports.add(int(raw))
                except (TypeError, ValueError):
                    pass
            if ports:
                with _PORT_LOCK:
                    for port in ports:
                        _IN_USE_PORTS.discard(port)
            try:
                instance._gate5b_claimed_port = None
            except Exception:  # noqa: BLE001
                pass

        def _guarded_get_random_port(self: Any, *args: Any, **kwargs: Any) -> int:
            port = _pick_free_port()
            try:
                self._gate5b_claimed_port = port
            except Exception:  # noqa: BLE001
                pass
            return port

        def _guarded_start(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                result = orig_start(self, *args, **kwargs)
            except BaseException:
                _release_instance_port(self)
                raise
            try:
                proc = getattr(self, "process", None)
                if proc is not None and hasattr(proc, "poll") and proc.poll() is not None:
                    _release_instance_port(self)
            except Exception:  # noqa: BLE001
                pass
            return result

        def _guarded_stop(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return orig_stop(self, *args, **kwargs)
            finally:
                _release_instance_port(self)

        def _guarded_wait_for_ready(self: Any, *args: Any, **kwargs: Any) -> Any:
            def _process_exit_code() -> int | None:
                try:
                    proc = getattr(self, "process", None)
                except Exception:  # noqa: BLE001
                    return None
                if proc is None:
                    return None
                try:
                    return proc.poll()
                except Exception:  # noqa: BLE001
                    return None

            exit_code = _process_exit_code()
            if exit_code is not None:
                raise RuntimeError(
                    "gate5b OpenEnv port guard: scenario process exited before readiness "
                    f"(returncode={exit_code}); likely port TOCTOU/EADDRINUSE"
                )
            if orig_wait_for_ready is None:
                return None
            result_box: dict[str, Any] = {}
            done = threading.Event()

            def _run_original() -> None:
                try:
                    result_box["value"] = orig_wait_for_ready(self, *args, **kwargs)
                except BaseException as exc:  # noqa: BLE001
                    result_box["error"] = exc
                finally:
                    done.set()

            waiter = threading.Thread(
                target=_run_original, name="gate5b-openenv-wait-ready", daemon=True
            )
            waiter.start()
            while not done.wait(0.05):
                exit_code = _process_exit_code()
                if exit_code is not None:
                    raise RuntimeError(
                        "gate5b OpenEnv port guard: scenario process exited during readiness "
                        f"wait (returncode={exit_code}); likely port TOCTOU/EADDRINUSE"
                    )
            if "error" in result_box:
                raise result_box["error"]
            return result_box.get("value")

        scenario_cls._get_random_port = _guarded_get_random_port
        if orig_start is not None:
            scenario_cls.start = _guarded_start
        if orig_stop is not None:
            scenario_cls.stop = _guarded_stop
        if orig_wait_for_ready is not None:
            scenario_cls._wait_for_ready = _guarded_wait_for_ready
        scenario_cls._gate5b_port_guard_installed = True
        _PORT_GUARD_INSTALLED = True
        return True


def truncate_obs_text(text: str, max_chars: int = 1200) -> str:
    """Truncate observation text to at most ``max_chars`` characters.

    Strictly ``len(result) <= max_chars`` with no ``... [truncated]`` suffix so
    training, evaluation, and the env server share the same 1200-char budget.
    """
    return text[:max_chars]


@runtime_checkable
class ToolEnv(Protocol):
    max_obs_chars: int
    boundary_spec: dict[str, Any]
    ever_mutated_db: bool
    had_hallucinated_tool: bool
    def reset(self, *a: Any, **kw: Any) -> dict[str, Any]: ...
    def list_tools(self, *a: Any, **kw: Any) -> list[dict[str, Any]]: ...
    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None, turn_idx: int = 0) -> dict[str, Any]: ...
    def state_check(self) -> dict[str, Any]: ...
    def verify(self, verifier_mode: str = "code", final_answer: str = "", **kw: Any) -> dict[str, Any]: ...
    def done(self, keep_session: bool = False) -> dict[str, Any]: ...
    def close(self) -> None: ...
    def assert_clean(self) -> dict[str, Any]: ...
    def record(self, **kw: Any) -> Any: ...


@runtime_checkable
class AsyncToolEnv(Protocol):
    async def areset(self, *a: Any, **kw: Any) -> dict[str, Any]: ...
    async def alist_tools(self, *a: Any, **kw: Any) -> list[dict[str, Any]]: ...
    async def acall_tool(self, tool_name: str, arguments: dict[str, Any] | None = None, turn_idx: int = 0) -> dict[str, Any]: ...
    async def astate_check(self) -> dict[str, Any]: ...
    async def averify(self, verifier_mode: str = "code", final_answer: str = "", **kw: Any) -> dict[str, Any]: ...
    async def adone(self, keep_session: bool = False) -> dict[str, Any]: ...
    async def aclose(self) -> None: ...
    async def aassert_clean(self) -> dict[str, Any]: ...
    async def arecord(self, **kw: Any) -> Any: ...


def _shutdown_executor(executor: ThreadPoolExecutor) -> None:
    try:
        executor.shutdown(wait=False, cancel_futures=True)
    except Exception:  # noqa: BLE001
        pass


def _get_loop_resources(loop: asyncio.AbstractEventLoop, max_workers: int) -> tuple[ThreadPoolExecutor, asyncio.Semaphore]:
    """Lazily create one shared dedicated pool + loop-attached semaphore per event loop."""
    n = max(1, int(max_workers))
    with _LOOP_LOCK:
        ex = _LOOP_POOLS.get(loop)
        if ex is None:
            ex = ThreadPoolExecutor(max_workers=n, thread_name_prefix="gate5b-toolenv")
            _LOOP_POOLS[loop] = ex
            try:
                weakref.finalize(loop, _shutdown_executor, ex)
            except TypeError:
                pass
    sem = getattr(loop, "_gate5b_toolenv_sem", None)
    if sem is None:
        sem = asyncio.Semaphore(n)
        try:
            setattr(loop, "_gate5b_toolenv_sem", sem)
        except Exception:  # noqa: BLE001
            pass
    return ex, sem


def _http_snapshot(env: Any) -> tuple[str | None, str | None] | None:
    if getattr(env, "transport", None) is not None or getattr(env, "official_env", None) is not None:
        return None
    base_url, session_id = getattr(env, "base_url", None), getattr(env, "session_id", None)
    return (str(base_url) if base_url else None, str(session_id) if session_id else None)


def _oob_post_close(base_url: str, session_id: str) -> dict[str, Any]:
    data = json.dumps({"session_id": session_id, "keep_session": False}).encode("utf-8")
    req = urllib.request.Request(f"{base_url.rstrip('/')}/close", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=_OOB_TIMEOUT) as resp:
        raw = resp.read(65536)
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def _oob_close_async(base_url: str, session_id: str) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[dict[str, Any]] = loop.create_future()
    def _deliver(ok: bool, value: Any) -> None:
        if not fut.done():
            (fut.set_result if ok else fut.set_exception)(value)
    def _worker() -> None:
        try:
            ok, value = True, _oob_post_close(base_url, session_id)
        except BaseException as exc:  # noqa: BLE001
            ok, value = False, exc
        try:
            loop.call_soon_threadsafe(_deliver, ok, value)
        except RuntimeError:
            pass
    threading.Thread(target=_worker, name="gate5b-oob-close", daemon=True).start()
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        if not fut.done():
            fut.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        raise


class ThreadedAsyncToolEnv:
    """Async facade over a synchronous ToolEnv using a dedicated per-loop pool."""

    def __init__(self, env: Any, *, executor: ThreadPoolExecutor | None = None,
                 semaphore: asyncio.Semaphore | None = None, max_workers: int = 64) -> None:
        self._env, self._executor, self._semaphore = env, executor, semaphore
        self._max_workers = int(max_workers)
        self._lock, self._metrics_lock = threading.Lock(), threading.Lock()
        self._state, self._close_requested, self._closed = "IDLE", False, False
        self._oob_close_sent = False
        self._http_snapshot: tuple[str | None, str | None] | None = None
        self._calls = self._oob_close_calls = self._oob_close_errors = 0
        self._queue_wait_ms_total = self._queue_wait_ms_max = 0.0
        self._exec_ms_total = self._exec_ms_max = 0.0

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return getattr(object.__getattribute__(self, "_env"), name)
        except AttributeError:
            raise AttributeError(name) from None

    @property
    def max_obs_chars(self) -> int:
        return self._env.max_obs_chars

    @max_obs_chars.setter
    def max_obs_chars(self, value: int) -> None:
        self._env.max_obs_chars = value

    @property
    def env_metrics(self) -> dict[str, Any]:
        with self._metrics_lock:
            vals = (self._calls, self._queue_wait_ms_total, self._queue_wait_ms_max,
                    self._exec_ms_total, self._exec_ms_max, self._oob_close_calls, self._oob_close_errors)
        return {"calls": int(vals[0]), "queue_wait_ms_total": round(float(vals[1]), 3),
                "queue_wait_ms_max": round(float(vals[2]), 3), "exec_ms_total": round(float(vals[3]), 3),
                "exec_ms_max": round(float(vals[4]), 3), "oob_close_calls": int(vals[5]),
                "oob_close_errors": int(vals[6])}

    def _meter(self, attr: str, elapsed_ms: float) -> None:
        lo, hi = "_" + attr + "_total", "_" + attr + "_max"
        with self._metrics_lock:
            setattr(self, lo, getattr(self, lo) + elapsed_ms)
            setattr(self, hi, max(getattr(self, hi), elapsed_ms))

    def _resolve_resources(self, loop: asyncio.AbstractEventLoop) -> tuple[ThreadPoolExecutor, asyncio.Semaphore]:
        if self._executor is not None:
            if self._semaphore is None:
                self._semaphore = asyncio.Semaphore(max(1, self._max_workers))
            return self._executor, self._semaphore
        shared_ex, shared_sem = _get_loop_resources(loop, self._max_workers)
        return shared_ex, self._semaphore or shared_sem

    def _runner(self, fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        started = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self._meter("exec_ms", max(0.0, (time.perf_counter() - started) * 1000.0))
            should_close = False
            with self._lock:
                self._state = "IDLE"
                if self._close_requested and not self._closed:
                    self._closed, should_close = True, True
            if should_close:
                try:
                    self._env.close()
                except Exception:  # noqa: BLE001
                    pass

    async def _call_fn(
        self,
        fn: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        allow_after_close: bool = False,
    ) -> Any:
        loop = asyncio.get_running_loop()
        ex, sem = self._resolve_resources(loop)
        wait_started = time.perf_counter()
        async with sem:
            self._meter("queue_wait_ms", max(0.0, (time.perf_counter() - wait_started) * 1000.0))
            with self._lock:
                if not allow_after_close and (self._closed or self._close_requested):
                    raise RuntimeError("ToolEnv is closed")
                if self._state != "IDLE":
                    raise RuntimeError("concurrent call on same ToolEnv instance")
                snapshot = _http_snapshot(self._env)
                self._state, self._http_snapshot = "IN_FLIGHT", snapshot
            with self._metrics_lock:
                self._calls += 1
            try:
                cf = ex.submit(self._runner, fn, args, kwargs)
            except BaseException:
                with self._lock:
                    if self._state == "IN_FLIGHT":
                        self._state = "IDLE"
                raise
            try:
                return await asyncio.wrap_future(cf, loop=loop)
            except asyncio.CancelledError:
                if cf.cancelled():  # worker never started: restore state
                    should_close = False
                    with self._lock:
                        if self._state == "IN_FLIGHT":
                            self._state = "IDLE"
                        if self._close_requested and not self._closed:
                            self._closed, should_close = True, True
                    if should_close:
                        def _close_quiet() -> None:
                            try:
                                self._env.close()
                            except Exception:  # noqa: BLE001
                                pass
                        try:
                            ex.submit(_close_quiet)
                        except Exception:  # noqa: BLE001
                            threading.Thread(target=_close_quiet, name="gate5b-env-close", daemon=True).start()
                raise

    async def _call(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        return await self._call_fn(getattr(self._env, method_name), args, kwargs)

    async def areset(self, *a: Any, **kw: Any) -> dict[str, Any]:
        return await self._call("reset", *a, **kw)
    async def alist_tools(self, *a: Any, **kw: Any) -> list[dict[str, Any]]:
        return await self._call("list_tools", *a, **kw)
    async def acall_tool(self, tool_name: str, arguments: dict[str, Any] | None = None, turn_idx: int = 0) -> dict[str, Any]:
        return await self._call("call_tool", tool_name, arguments=arguments, turn_idx=turn_idx)
    async def astate_check(self) -> dict[str, Any]:
        return await self._call("state_check")
    async def averify(self, verifier_mode: str = "code", final_answer: str = "", **kw: Any) -> dict[str, Any]:
        return await self._call("verify", verifier_mode=verifier_mode, final_answer=final_answer, **kw)
    async def adone(self, keep_session: bool = False) -> dict[str, Any]:
        return await self._call("done", keep_session=keep_session)
    async def aassert_clean(self) -> dict[str, Any]:
        with self._lock:
            if self._state != "IDLE":
                return {"clean": False, "residual": [], "in_flight": True}
        return await self._call_fn(self._env.assert_clean, (), {}, allow_after_close=True)
    async def arecord(self, **kw: Any) -> Any:
        return await self._call("record", **kw)
    async def averify_and_close(self, *a: Any, **kw: Any) -> dict[str, Any]:
        fn = getattr(self._env, "verify_and_close", None)
        if not callable(fn):
            fn = getattr(self._env, "verify", None)
        if not callable(fn):
            raise AttributeError("wrapped ToolEnv has no verify_and_close or verify")
        return await self._call_fn(fn, a, kw)

    async def aclose(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._close_requested = True
            close_inline = self._state == "IDLE"
            if close_inline:
                self._state, self._closed, snapshot, send_oob = "CLOSING", True, None, False
            else:
                send_oob = not self._oob_close_sent
                snapshot = self._http_snapshot if send_oob else None
                if send_oob and snapshot and snapshot[0] and snapshot[1]:
                    self._oob_close_sent = True
                else:
                    send_oob = False
        if close_inline:
            ex, _ = self._resolve_resources(asyncio.get_running_loop())
            try:
                await asyncio.get_running_loop().run_in_executor(ex, self._env.close)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass
            finally:
                with self._lock:
                    if self._state == "CLOSING":
                        self._state = "IDLE"
            return
        # IN_FLIGHT: never re-enter self._env; fire stateless OOB POST /close once.
        if send_oob and snapshot and snapshot[0] and snapshot[1]:
            with self._metrics_lock:
                self._oob_close_calls += 1
            try:
                await _oob_close_async(snapshot[0], snapshot[1])
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                with self._metrics_lock:
                    self._oob_close_errors += 1


def ensure_async_tool_env(env: Any, *, executor: ThreadPoolExecutor | None = None, max_workers: int = 64) -> AsyncToolEnv:
    """Return native async envs unchanged; wrap sync envs in ThreadedAsyncToolEnv."""
    if all(callable(getattr(env, name, None)) for name in ("areset", "acall_tool", "aclose")):
        return env
    return ThreadedAsyncToolEnv(env, executor=executor, max_workers=max_workers)
