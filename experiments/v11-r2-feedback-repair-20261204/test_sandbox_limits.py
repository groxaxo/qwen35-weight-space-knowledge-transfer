"""Resource-receipt tests; integration regrades one saved candidate in Docker."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from sandbox import Sandbox


class FakeDocker:
    def __init__(self, mode="success", oom=False, inspect_available=True, cleanup_failure=False):
        self.mode = mode
        self.oom = oom
        self.inspect_available = inspect_available
        self.cleanup_failure = cleanup_failure
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append(list(command))
        kind = command[1]
        if kind == "run":
            if self.mode == "timeout":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            if self.mode == "launch":
                raise OSError("Docker unavailable")
            if self.mode == "success":
                kwargs["stdout"].write(b'DISTILL_RESULT=[{"passed": true}]\n')
            elif self.mode == "bad_receipt":
                kwargs["stdout"].write(b'DISTILL_RESULT=not_json\n')
            return subprocess.CompletedProcess(command, 137 if self.mode == "exit137" else 0)
        if kind == "inspect":
            if not self.inspect_available:
                return subprocess.CompletedProcess(command, 1, stdout="", stderr="inspect unavailable")
            return subprocess.CompletedProcess(
                command, 0,
                stdout=json.dumps({"OOMKilled": self.oom, "ExitCode": 137 if self.mode == "exit137" else 0,
                                   "Status": "exited" if self.mode != "timeout" else "running", "Error": ""}),
                stderr="",
            )
        if kind == "rm":
            return subprocess.CompletedProcess(
                command, 1 if self.cleanup_failure else 0, stdout="",
                stderr="daemon failure" if self.cleanup_failure else ""
            )
        raise AssertionError("Unexpected Docker operation")


class ResourceReceiptTests(unittest.TestCase):
    def run_case(self, fake):
        box = Sandbox({"sandbox": {"image": "pinned-test-image", "timeout_seconds": 20}})
        with patch("sandbox.subprocess.run", fake):
            receipt = box.validate({"solution.py": "def f():\n    return 1\n"}, ["assert f() == 1"])
        run = next(c for c in fake.calls if c[1] == "run")
        name = run[run.index("--name") + 1]
        self.assertEqual(fake.calls[-1], ["docker", "rm", "-f", name])
        self.assertNotIn("--rm", run)
        for option, expected in [
            ("--network", "none"), ("--memory", "512m"), ("--cpus", "1"),
            ("--pids-limit", "64"), ("--user", "65534:65534"),
            ("--cap-drop", "ALL"), ("--security-opt", "no-new-privileges"),
        ]:
            self.assertEqual(run[run.index(option) + 1], expected)
        self.assertIn("--read-only", run)
        self.assertTrue(run[run.index("--mount") + 1].endswith(",readonly"))
        return receipt

    def test_confirmed_oom(self):
        receipt = self.run_case(FakeDocker(mode="exit137", oom=True))
        self.assertEqual(receipt["resource_failure"], "memory")
        self.assertEqual(receipt["exit_code"], 137)
        self.assertIs(receipt["container_state"]["OOMKilled"], True)

    def test_exit137_is_not_enough(self):
        receipt = self.run_case(FakeDocker(mode="exit137", oom=False))
        self.assertNotIn("resource_failure", receipt)
        self.assertEqual(receipt["error"], "Sandbox execution failed")

    def test_failed_inspection_does_not_claim_oom(self):
        receipt = self.run_case(FakeDocker(mode="exit137", inspect_available=False))
        self.assertNotIn("resource_failure", receipt)
        self.assertFalse(receipt["container_state"]["available"])

    def test_timeout_is_resource_failure_and_cleans_up(self):
        receipt = self.run_case(FakeDocker(mode="timeout"))
        self.assertEqual(receipt["resource_failure"], "timeout")
        self.assertEqual(receipt["error"], "Execution timeout")

    def test_success_cleans_up(self):
        receipt = self.run_case(FakeDocker())
        self.assertTrue(receipt["passed"])
        self.assertEqual(receipt["exit_code"], 0)

    def test_invalid_receipt_cleans_up(self):
        receipt = self.run_case(FakeDocker(mode="bad_receipt"))
        self.assertEqual(receipt["error"], "Invalid execution receipt")

    def test_launch_failure_cleans_up(self):
        receipt = self.run_case(FakeDocker(mode="launch"))
        self.assertEqual(receipt["error"], "Sandbox launch failed")

    def test_cleanup_failure_cannot_be_a_pass(self):
        receipt = self.run_case(FakeDocker(cleanup_failure=True))
        self.assertFalse(receipt["passed"])
        self.assertEqual(receipt["error"], "Sandbox cleanup failed")


def integration():
    # This is the sole real execution test: two bounded containers for the same
    # saved candidate, covering its fixed visible and hidden assertion subsets.
    import feedback_tools as fb
    from pilot_common import checked
    root = Path(__file__).resolve().parent
    source = root / "runs/v5_resynthesis_feedback.json"
    cohort = root / "runs/frozen_dev_cohort.json"
    task_id = "oci-07aea088f7ebd124b7a8"
    generated = json.loads(source.read_text())
    prediction = next(x for x in generated["predictions"] if x["id"] == task_id)
    row = next(x for x in json.loads(cohort.read_text()) if x["id"] == task_id)
    protocol = json.loads((root / "protocol.json").read_text())
    box = Sandbox({"sandbox": {"image": protocol["docker_image"], "timeout_seconds": 20}})
    result = fb.assess_candidate(row, prediction["raw"], box, checked, include_hidden=True)
    cleanup = {}
    for subset in ("visible_receipt", "hidden_receipt"):
        receipt = result[subset]
        name = receipt["container_name"]
        verify = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Status}}", name],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5,
        )
        cleanup[subset] = bool(verify.returncode and "no such object" in verify.stderr.lower())
    evidence = {
        "task_id": task_id,
        "saved_generation_sha256": hashlib.sha256(prediction["raw"].encode()).hexdigest(),
        "source_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "assessment": result,
        "containers_removed": cleanup,
        "gpu_used": False,
    }
    evidence_path = root / "runs/resource_limit_regrade_receipt.json"
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({
        "path": str(evidence_path), "task_id": task_id, "passed": result["passed"],
        "infrastructure_failure": result["infrastructure_failure"],
        "visible_receipt": result["visible_receipt"], "hidden_receipt": result["hidden_receipt"],
        "containers_removed": cleanup,
    }), flush=True)
    assert result["resource_failure"] == "memory", "Expected confirmed visible OOM for the exact saved candidate"
    assert result["hidden_resource_failure"] == "memory", "Expected confirmed hidden OOM for the exact saved candidate"
    assert not result["infrastructure_failure"]
    assert all(cleanup.values())


if __name__ == "__main__":
    if sys.argv[1:] == ["--integration"]:
        integration()
    else:
        unittest.main()
