"""Run untrusted code in disposable CPU-only containers, never on the host."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid


def extract_python(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S | re.I)
    if blocks:
        code = "\n\n".join(blocks).strip()
    else:
        code = (text or "").strip()
    ast.parse(code)
    return code + "\n"


class Sandbox:
    def __init__(self, config: dict):
        self.image = config["sandbox"]["image"]
        self.timeout = config["sandbox"].get("timeout_seconds", 20)

    def _inspect_state(self, name: str) -> dict:
        try:
            proc = subprocess.run(
                ["docker", "inspect", "--format", "{{json .State}}", name],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5,
            )
            if proc.returncode:
                return {"available": False, "inspect_error": proc.stderr[-500:]}
            state = json.loads(proc.stdout)
            if not isinstance(state, dict) or not isinstance(state.get("OOMKilled"), bool):
                return {"available": False, "inspect_error": "Invalid Docker state"}
            return {
                "available": True,
                "OOMKilled": state["OOMKilled"],
                "ExitCode": state.get("ExitCode"),
                "Status": state.get("Status"),
                "Error": state.get("Error", ""),
            }
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            return {"available": False, "inspect_error": type(exc).__name__ + ": " + str(exc)[:500]}

    def validate(self, files: dict[str, str], tests: list[str]) -> dict:
        if not tests:
            return {"passed": False, "error": "No tests"}
        name = "distill-check-" + uuid.uuid4().hex[:16]
        with tempfile.TemporaryDirectory(prefix="dsv41-check-") as temporary:
            root = Path(temporary)
            os.chmod(root, 0o755)
            for name_in_repo, content in files.items():
                target = (root / name_in_repo).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("Path escapes sandbox")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
                target.chmod(0o644)
                for parent in target.parents:
                    if parent == root:
                        break
                    parent.chmod(0o755)
            # Independent tests receive fresh namespaces. A generated solution
            # cannot alter the files of later containers or read hidden answers.
            runner = "import json,sys,traceback\nsys.path.insert(0,'/work')\n"
            runner += "tests=" + repr(tests) + "\nresults=[]\n"
            runner += "for test in tests:\n try:\n  namespace={}\n  exec(compile(open('/work/solution.py').read(), 'solution.py', 'exec'), namespace)\n  exec(compile(test, '<test>', 'exec'), namespace)\n  results.append({'passed':True})\n except BaseException as e:\n  results.append({'passed':False,'error':type(e).__name__+': '+str(e)[:600]})\n"
            runner += "print('DISTILL_RESULT='+json.dumps(results))\n"
            (root / "_verify.py").write_text(runner)
            (root / "_verify.py").chmod(0o644)
            command = ["docker", "run", "--name", name, "--network", "none", "--read-only",
                       "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "64",
                       "--memory", "512m", "--cpus", "1", "--ulimit", "fsize=1048576:1048576", "--user", "65534:65534",
                       "--mount", f"type=bind,src={root},dst=/work,readonly",
                       "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m", "--workdir", "/work", self.image,
                       "python", "-I", "-B", "/work/_verify.py"]
            receipt = {}
            metadata = {
                "container_image": self.image,
                "container_name": name,
                "isolation": "network-none/read-only/unprivileged",
                "limits": {"memory_bytes": 512 * 1024 * 1024, "cpus": 1, "pids": 64,
                           "timeout_seconds": self.timeout},
            }
            try:
                with tempfile.TemporaryFile() as log:
                    try:
                        result = subprocess.run(
                            command, stdout=log, stderr=subprocess.STDOUT, timeout=self.timeout
                        )
                    except subprocess.TimeoutExpired:
                        receipt.update(
                            passed=False, error="Execution timeout", resource_failure="timeout",
                            exit_code=None, container_state=self._inspect_state(name), **metadata
                        )
                        return receipt
                    except OSError as exc:
                        receipt.update(
                            passed=False, error="Sandbox launch failed", detail=str(exc)[:500],
                            exit_code=None, **metadata
                        )
                        return receipt
                    log.seek(0, 2)
                    log.seek(max(0, log.tell() - 12000))
                    output = log.read().decode(errors="replace")
                state = self._inspect_state(name)
                metadata.update(exit_code=result.returncode, container_state=state)
                # Exit status 137 alone is insufficient: only Docker's explicit
                # OOMKilled flag establishes an exhausted container memory limit.
                if state.get("available") and state.get("OOMKilled") is True:
                    receipt.update(
                        passed=False, error="Execution memory limit exceeded",
                        resource_failure="memory", output=output[-3000:], **metadata
                    )
                    return receipt
                marker = output.rfind("DISTILL_RESULT=")
                if result.returncode or marker < 0:
                    receipt.update(
                        passed=False, error="Sandbox execution failed", output=output[-3000:], **metadata
                    )
                    return receipt
                try:
                    results = json.loads(output[marker + len("DISTILL_RESULT="):].splitlines()[0])
                except (ValueError, IndexError):
                    receipt.update(passed=False, error="Invalid execution receipt", **metadata)
                    return receipt
                if (not isinstance(results, list) or len(results) != len(tests)
                        or any(not isinstance(r, dict) or not isinstance(r.get("passed"), bool)
                               for r in results)):
                    receipt.update(passed=False, error="Invalid execution receipt", **metadata)
                    return receipt
                receipt.update(
                    passed=all(r["passed"] for r in results),
                    tests=len(tests), results=results, **metadata
                )
                return receipt
            finally:
                # The container is retained only long enough to inspect its
                # terminal state; remove it on success, OOM, timeout, or errors.
                try:
                    cleanup = subprocess.run(
                        ["docker", "rm", "-f", name],
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=10
                    )
                    if cleanup.returncode and "no such container" not in (cleanup.stderr or "").lower():
                        receipt.update(
                            passed=False, error="Sandbox cleanup failed",
                            cleanup_error=(cleanup.stderr or "")[-500:],
                        )
                        receipt.pop("resource_failure", None)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    receipt.update(
                        passed=False, error="Sandbox cleanup failed",
                        cleanup_error=type(exc).__name__ + ": " + str(exc)[:500],
                    )
                    receipt.pop("resource_failure", None)


class RepoTools:
    def __init__(self, task: dict, sandbox: Sandbox):
        self.files = dict(task["files"])
        self.tests = task["visible_tests"]
        self.sandbox = sandbox
        self.actions = []

    def execute(self, name: str, arguments: dict) -> str:
        if name == "list_files":
            value = sorted(self.files)
        elif name == "read_file":
            value = self.files[arguments["path"]]
        elif name == "write_file":
            path = arguments["path"]
            if not re.fullmatch(r"(?:[a-zA-Z_][\w-]*/)*[a-zA-Z_][\w-]*\.py", path) or path.startswith("test") or "/test" in path:
                raise ValueError("Only source Python files may be edited")
            content = arguments["content"]
            if not isinstance(content, str) or len(content) > 100000:
                raise ValueError("Invalid file content")
            ast.parse(content)
            self.files[path] = content
            value = {"written": path, "bytes": len(content.encode())}
        elif name == "run_tests":
            value = self.sandbox.validate(self.files, self.tests)
        else:
            raise ValueError("Unknown tool: " + name)
        self.actions.append(name)
        return json.dumps(value, ensure_ascii=False)


TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "List repository files.",
       "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a repository file.",
       "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write the complete contents of a Python source file. Test files are immutable.",
       "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Execute the visible tests against the current repository in an isolated container.",
       "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
]
