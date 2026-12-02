#!/usr/bin/env python3
"""Temporarily release GPU 0, run one bounded command, and restore services.

Only the two named user units are controlled. The owner explicitly authorized
their temporary suspension for this experiment. No unit is disabled or edited.
SIGINT/SIGTERM trigger restoration; SIGKILL, power loss, and host failure cannot
run Python cleanup. An unfinished journal blocks a new window until its original
service states have been recovered and documented by the operator.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import selectors
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request


UNITS = (
    os.environ.get("QWEN_WSP_SERVICE_A", "example-gpu-service-a.service"),
    os.environ.get("QWEN_WSP_SERVICE_B", "example-gpu-service-b.service"),
)
GPU_INDEX = "0"
MIN_GPU_FREE_MIB = 10_000
MAX_CHILD_SECONDS = 1_200  # Leaves setup, process cleanup, and restore below 1800 s.
GPU_WAIT_SECONDS = 90
RESTORE_SECONDS = 180
ROOT = Path(__file__).resolve().parent


class Interrupted(Exception):
    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(f"Received {signal.Signals(signum).name}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def notice(message: str) -> None:
    """An observer disconnect must never interrupt service recovery."""
    try:
        print(message, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    """Replace the journal only after its complete new contents are durable."""
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def systemctl(environment: dict[str, str], *arguments: str,
              timeout: float = 10) -> str:
    result = subprocess.run(
        ["systemctl", "--user", *arguments], env=environment,
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=timeout, check=False,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[:1500]
        raise RuntimeError(f"systemctl {' '.join(arguments)}: {detail}")
    return result.stdout


def unit_state(environment: dict[str, str], unit: str,
               timeout: float = 10) -> dict[str, str]:
    if unit not in UNITS:
        raise ValueError("Unit is outside the authorized allowlist")
    output = systemctl(
        environment, "show", "--property=LoadState,ActiveState,SubState", unit,
        timeout=timeout,
    )
    state = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    if state.get("LoadState") != "loaded" or not state.get("ActiveState"):
        raise RuntimeError(f"Cannot establish the state of {unit}: {state}")
    return state


def gpu_free_mib(timeout: float = 5) -> int:
    result = subprocess.run(
        ["nvidia-smi", f"--id={GPU_INDEX}", "--query-gpu=memory.free",
         "--format=csv,noheader,nounits"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=timeout, check=False,
    )
    lines = result.stdout.strip().splitlines()
    if result.returncode or len(lines) != 1 or not lines[0].strip().isdigit():
        raise RuntimeError(f"Cannot read GPU {GPU_INDEX} free memory: {result.stderr[:1000]}")
    return int(lines[0])


def health(unit: str, timeout: float = 2) -> dict[str, Any]:
    try:
        if unit == UNITS[0]:
            url = os.environ.get("QWEN_WSP_HEALTH_A", "http://127.0.0.1:18801/health")
            # Local service checks must not be routed through an inherited proxy.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url, timeout=timeout) as response:
                code = response.status
            return {"ok": code == 200, "endpoint": url, "http_status": code}
        if unit == UNITS[1]:
            address = ("127.0.0.1", 18979)
            with socket.create_connection(address, timeout=timeout):
                pass
            return {"ok": True, "endpoint": f"tcp://{address[0]}:{address[1]}"}
        raise ValueError("Unit is outside the authorized allowlist")
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}


def emit_output(log: Any, chunk: bytes) -> None:
    log.write(chunk)
    try:
        if hasattr(sys.stdout, "buffer"):
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        else:
            sys.stdout.write(chunk.decode("utf-8", errors="replace"))
            sys.stdout.flush()
    except (OSError, ValueError):
        pass


def drain_child(child: subprocess.Popen[bytes], log: Any) -> None:
    if child.stdout is None or log is None:
        return
    with selectors.DefaultSelector() as selector:
        selector.register(child.stdout, selectors.EVENT_READ)
        for _ in range(64):  # Bound each drain even if a descendant is verbose.
            if not selector.select(timeout=0):
                break
            chunk = os.read(child.stdout.fileno(), 65536)
            if not chunk:
                break
            emit_output(log, chunk)


def terminate_group(child: subprocess.Popen[bytes], log: Any = None) -> dict[str, Any]:
    """Terminate only our new child session, including surviving descendants."""
    result: dict[str, Any] = {"pgid": child.pid, "term_sent": False, "kill_sent": False}
    try:
        os.killpg(child.pid, signal.SIGTERM)
        result["term_sent"] = True
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            drain_child(child, log)
        except Exception as error:
            result["output_error"] = f"{type(error).__name__}: {error}"
        child.poll()  # Reap the leader if it has exited.
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(child.pid, signal.SIGKILL)
            result["kill_sent"] = True
        except ProcessLookupError:
            pass
    try:
        result["returncode"] = child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        result["error"] = "Child did not exit after process-group SIGKILL"
    try:
        drain_child(child, log)
    except Exception as error:
        result["output_error"] = f"{type(error).__name__}: {error}"
    return result


def relay_child(child: subprocess.Popen[bytes], log: Any, seconds: int) -> int:
    """Stream raw output without blocking on newlines or on a silent child."""
    deadline = time.monotonic() + seconds
    exit_seen: float | None = None
    assert child.stdout is not None
    with selectors.DefaultSelector() as selector:
        selector.register(child.stdout, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(child.args, seconds)
            events = selector.select(timeout=min(0.25, remaining))
            for key, _mask in events:
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                emit_output(log, chunk)
            returncode = child.poll()
            if returncode is not None:
                exit_seen = exit_seen or time.monotonic()
                if not selector.get_map() or time.monotonic() - exit_seen >= 1:
                    return returncode


def restore_units(environment: dict[str, str], original_active: dict[str, bool],
                  state: dict[str, Any], save: Any) -> bool:
    """Attempt every originally active unit, even after another restore fails."""
    results = state["restoration"] = {}
    for unit in UNITS:
        if not original_active.get(unit, False):
            reason = "Originally inactive" if unit in original_active else "No service mutation admitted"
            results[unit] = {"required": False, "reason": reason}
            continue
        results[unit] = {"required": True, "start_attempted": True}
        try:
            systemctl(environment, "start", "--no-block", unit, timeout=10)
            results[unit]["start_accepted"] = True
        except Exception as error:
            results[unit]["start_error"] = f"{type(error).__name__}: {error}"
        save(safe=True)
    pending = {unit for unit in UNITS if original_active.get(unit, False)}
    deadline = time.monotonic() + RESTORE_SECONDS
    while pending and time.monotonic() < deadline:
        for unit in tuple(pending):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                current = unit_state(environment, unit, timeout=min(5, remaining))
                results[unit]["state"] = current
                remaining = deadline - time.monotonic()
                checked = health(unit, timeout=min(2, max(0.05, remaining)))
                results[unit]["health"] = checked
                if current["ActiveState"] == "active" and checked["ok"]:
                    results[unit]["restored"] = True
                    pending.remove(unit)
            except Exception as error:
                results[unit]["last_error"] = f"{type(error).__name__}: {error}"
        save(safe=True)
        if pending:
            time.sleep(min(2, max(0, deadline - time.monotonic())))
    for unit in pending:
        results[unit]["restored"] = False
    return not pending


def run_window(seconds: int, command: list[str], root: Path = ROOT) -> int:
    if not 1 <= seconds <= MAX_CHILD_SECONDS or not command:
        raise ValueError(f"Require a command and 1 <= --seconds <= {MAX_CHILD_SECONDS}")
    runtime = Path("/run/user") / str(os.getuid())
    if not runtime.is_dir():
        raise RuntimeError(f"User runtime directory is absent: {runtime}")
    environment = os.environ.copy()
    environment.update(XDG_RUNTIME_DIR=str(runtime),
                       DBUS_SESSION_BUS_ADDRESS=f"unix:path={runtime}/bus")
    lock_path = runtime / "qwen35-plato-wsp-hybrid-services.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or info.st_mode & 0o077):
            raise RuntimeError("Unsafe service-window lease file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runs = root / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        journal = runs / "service_window.json"
        if journal.exists():
            prior = json.loads(journal.read_text())
            if prior.get("original_active") and not prior.get("restore_complete", False):
                raise RuntimeError(
                    f"Unfinished service window in {journal}; recover its originally active "
                    "services and document recovery before opening a new window."
                )
        state: dict[str, Any] = {
            "schema_version": 1, "started_at": utc_now(), "status": "preflight",
            "owner_pid": os.getpid(), "lease": str(lock_path), "command": command,
            "child_timeout_seconds": seconds, "gpu_index": GPU_INDEX,
            "required_gpu_free_mib": MIN_GPU_FREE_MIB,
            "original_states": {}, "original_active": {}, "restore_complete": False,
            "log": str(runs / "pipeline.log"), "signals": [],
        }
        started = time.monotonic()
        child: subprocess.Popen[bytes] | None = None
        original_active: dict[str, bool] = {}
        restoring = False
        spawning = False
        previous_handlers: dict[int, Any] = {}
        exit_code = 1

        def save(*, safe: bool = False) -> None:
            state["updated_at"] = utc_now()
            try:
                atomic_json(journal, state)
            except Exception as error:
                if not safe:
                    raise
                state.setdefault("journal_errors", []).append(f"{type(error).__name__}: {error}")
                notice(f"[service-window] Journal write failed: {error}")

        def interrupted(signum: int, _frame: Any) -> None:
            state["signals"].append({"signal": signum, "at": utc_now()})
            if not restoring and not spawning:
                raise Interrupted(signum)

        try:
            for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                previous_handlers[signum] = signal.signal(signum, interrupted)
            states = {unit: unit_state(environment, unit) for unit in UNITS}
            if any(s["ActiveState"] not in {"active", "inactive", "failed"} for s in states.values()):
                raise RuntimeError(f"Services are transitioning; refuse an ambiguous snapshot: {states}")
            original_active = {unit: states[unit]["ActiveState"] == "active" for unit in UNITS}
            state.update(original_states=states, original_active=original_active)
            save()  # Both originals must be durable before the first stop.
            with (runs / "pipeline.log").open("ab", buffering=0) as log:
                log.write(f"\n[service-window] {state['started_at']} begin\n".encode())
                state["status"] = "stopping_services"
                state["stop_attempts"] = []
                save()
                for unit in UNITS:
                    if original_active[unit]:
                        state["stop_attempts"].append(unit)
                        save()
                        systemctl(environment, "stop", unit, timeout=45)
                        current = unit_state(environment, unit)
                        if current["ActiveState"] not in {"inactive", "failed"}:
                            raise RuntimeError(f"{unit} did not stop: {current}")
                state["status"] = "waiting_for_gpu"
                save()
                deadline = time.monotonic() + GPU_WAIT_SECONDS
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"GPU {GPU_INDEX} did not reach {MIN_GPU_FREE_MIB} MiB free")
                    free = gpu_free_mib(timeout=min(5, remaining))
                    state["last_gpu_free_mib"] = free
                    save()
                    if free >= MIN_GPU_FREE_MIB:
                        break
                    time.sleep(min(2, max(0, deadline - time.monotonic())))
                child_environment = environment.copy()
                child_environment["CUDA_VISIBLE_DEVICES"] = GPU_INDEX
                # A signal during Popen must not escape before we own the child PID.
                spawning = True
                try:
                    child = subprocess.Popen(
                        command, cwd=root, env=child_environment, stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
                        start_new_session=True,
                    )
                    state.update(status="child_running", child_pid=child.pid, child_pgid=child.pid,
                                 child_started_at=utc_now())
                finally:
                    spawning = False
                if state["signals"]:
                    raise Interrupted(state["signals"][-1]["signal"])
                save()
                returncode = relay_child(child, log, seconds)
                state["child_returncode"] = returncode
                exit_code = returncode if returncode >= 0 else 128 - returncode
        except Interrupted as error:
            exit_code = 128 + error.signum
            state["error"] = str(error)
        except subprocess.TimeoutExpired as error:
            exit_code = 124
            state["timed_out"] = True
            state["error"] = str(error)
        except Exception as error:
            exit_code = 1
            state["error"] = f"{type(error).__name__}: {error}"
        finally:
            restoring = True  # Further termination signals must not interrupt restoration.
            state["status"] = "restoring"
            save(safe=True)
            if child is not None:
                cleanup_log = None
                try:
                    try:
                        cleanup_log = (runs / "pipeline.log").open("ab", buffering=0)
                    except Exception as error:
                        state["cleanup_log_error"] = f"{type(error).__name__}: {error}"
                        exit_code = exit_code or 1
                    state["child_cleanup"] = terminate_group(child, cleanup_log)
                    if "error" in state["child_cleanup"] or "output_error" in state["child_cleanup"]:
                        exit_code = exit_code or 1
                except Exception as error:
                    state["child_cleanup_error"] = f"{type(error).__name__}: {error}"
                    exit_code = exit_code or 1
                finally:
                    for stream in (child.stdout, cleanup_log):
                        if stream is not None:
                            try:
                                stream.close()
                            except Exception as error:
                                state["cleanup_close_error"] = f"{type(error).__name__}: {error}"
                                exit_code = exit_code or 1
            try:
                restored = restore_units(environment, original_active, state, save)
            except Exception as error:
                restored = False
                state["restore_error"] = f"{type(error).__name__}: {error}"
            state["restore_complete"] = restored
            if state.get("journal_errors"):
                exit_code = exit_code or 1
            state["status"] = ("completed" if exit_code == 0 else "failed_restored") if restored else "restore_failed"
            state.update(finished_at=utc_now(), elapsed_seconds=time.monotonic() - started,
                         exit_code=exit_code if restored else 125)
            save(safe=True)
            if state.get("journal_errors"):
                exit_code = exit_code or 1
            for signum, previous in previous_handlers.items():
                signal.signal(signum, previous)
            notice(f"[service-window] {state['status']}; journal: {journal}")
        return exit_code if state["restore_complete"] else 125
    finally:
        os.close(fd)  # Keep the exclusive lease until restoration is finished.


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=1200,
                        help="child deadline, 1–1200 seconds; reserve remains for restoration")
    parser.add_argument("--status", action="store_true", help="read the journal without controlling services")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.status:
        path = ROOT / "runs/service_window.json"
        print(path.read_text() if path.is_file() else json.dumps({"status": "no_journal"}))
        return 0
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not 1 <= args.seconds <= MAX_CHILD_SECONDS:
        parser.error("supply --seconds in 1..1200 and -- followed by a command")
    try:
        return run_window(args.seconds, command)
    except Exception as error:
        print(f"[service-window] {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
