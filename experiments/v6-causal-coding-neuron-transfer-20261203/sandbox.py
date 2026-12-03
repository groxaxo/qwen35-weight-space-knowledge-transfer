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
            command = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only",
                       "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "64",
                       "--memory", "512m", "--cpus", "1", "--ulimit", "fsize=1048576:1048576", "--user", "65534:65534",
                       "--mount", f"type=bind,src={root},dst=/work,readonly",
                       "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m", "--workdir", "/work", self.image,
                       "python", "-I", "-B", "/work/_verify.py"]
            with tempfile.TemporaryFile() as log:
                try:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return {"passed": False, "error": "Execution timeout"}
                log.seek(0, 2)
                log.seek(max(0, log.tell() - 12000))
                output = log.read().decode(errors="replace")
            marker = output.rfind("DISTILL_RESULT=")
            if result.returncode or marker < 0:
                return {"passed": False, "error": "Sandbox execution failed", "output": output[-3000:]}
            try:
                results = json.loads(output[marker + len("DISTILL_RESULT="):].splitlines()[0])
            except (ValueError, IndexError):
                return {"passed": False, "error": "Invalid execution receipt"}
            return {"passed": len(results) == len(tests) and all(r["passed"] for r in results),
                    "tests": len(tests), "results": results,
                    "container_image": self.image, "isolation": "network-none/read-only/unprivileged"}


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
