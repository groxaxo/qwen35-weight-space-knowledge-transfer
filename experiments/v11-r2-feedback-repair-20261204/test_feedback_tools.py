"""Tests of evidence boundaries and repair-cohort semantics; no model or GPU."""
import ast
import unittest

from feedback_tools import (
    assess_candidate,
    initial_prompt,
    regeneration_prompt,
    render_feedback,
    repair_prompt,
    split_tests,
)


class FakeBox:
    def __init__(self, receipts=None):
        self.receipts = list(receipts or [])
        self.calls = []

    def validate(self, files, tests):
        self.calls.append((files, list(tests)))
        if self.receipts:
            return self.receipts.pop(0)
        return {"passed": True, "results": [{"passed": True} for _ in tests]}


def syntax_checker(raw, signature):
    ast.parse(raw)
    return raw


class FeedbackEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": "controlled-1",
            "spec": "Return x plus one.",
            "signature": "def increment(x)",
            "tests": ["assert increment(" + str(i) + ") == " + str(i + 1) for i in range(10)],
            "good": "REFERENCE_IMPLEMENTATION_MUST_NOT_APPEAR",
            "prompt": "OLD_PROMPT_INCLUDES_HIDDEN_ASSERTION: assert increment(9) == 10",
        }
        self.candidate = "def increment(x):\n    return x\n"
        self.receipt = {
            "passed": False,
            "results": [
                {"passed": False, "error": "AssertionError: visible failure"},
                {"passed": False, "error": "AssertionError"},
                {"passed": True},
            ],
        }

    def test_fixed_split_is_disjoint_complete_and_never_failure_selected(self):
        split = split_tests(self.row)
        self.assertEqual(split, split_tests(dict(self.row, id="different-id")))
        self.assertEqual(split["visible_indices"], [0, 1, 2])
        self.assertEqual(split["hidden_indices"], list(range(3, 10)))
        self.assertEqual(split["visible"] + split["hidden"], self.row["tests"])
        self.assertFalse(set(split["visible_indices"]) & set(split["hidden_indices"]))

    def test_prompt_and_feedback_exclude_hidden_evidence_and_reference(self):
        box = FakeBox([self.receipt, {
            "passed": False,
            "results": [{"passed": False, "error": "SECRET_HIDDEN_ERROR"} for _ in range(7)],
        }])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker, include_hidden=True)
        feedback = render_feedback(self.row, assessment)
        prompt = repair_prompt(self.row, self.candidate, feedback)
        self.assertIn("visible failure", prompt)
        for text in [feedback, prompt, initial_prompt(self.row)]:
            self.assertNotIn(self.row["good"], text)
            self.assertNotIn("SECRET_HIDDEN_ERROR", text)
            self.assertNotIn("OLD_PROMPT_INCLUDES_HIDDEN_ASSERTION", text)
            for hidden in self.row["tests"][3:]:
                self.assertNotIn(hidden, text)
        self.assertIn(self.candidate, prompt)
        self.assertIn(self.candidate, repair_prompt(self.row, self.candidate))
        self.assertNotIn("already satisfies", prompt)
        self.assertLess(prompt.index("visible failure"), prompt.index(self.candidate))

    def test_visible_only_assessment_does_not_execute_hidden_tests(self):
        box = FakeBox([self.receipt])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker)
        self.assertEqual(len(box.calls), 1)
        self.assertEqual(box.calls[0][1], self.row["tests"][:3])
        self.assertTrue(assessment["eligible_for_repair"])
        self.assertIsNone(assessment["passed"])
        self.assertIsNone(assessment["hidden_passed"])
        self.assertIsNone(assessment["hidden_receipt"])

    def test_hidden_failure_cannot_select_repair_cohort(self):
        good_visible = {"passed": True, "results": [{"passed": True} for _ in range(3)]}
        bad_hidden = {"passed": False, "results": [{"passed": False} for _ in range(7)]}
        box = FakeBox([good_visible, bad_hidden])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker, include_hidden=True)
        self.assertTrue(assessment["visible_passed"])
        self.assertFalse(assessment["passed"])
        self.assertFalse(assessment["eligible_for_repair"])

    def test_syntax_failure_is_reported_and_never_executed(self):
        box = FakeBox()
        assessment = assess_candidate(self.row, "def increment(:", box, syntax_checker, include_hidden=True)
        self.assertEqual(box.calls, [])
        self.assertEqual(assessment["error_stage"], "parse_or_policy")
        self.assertTrue(assessment["eligible_for_repair"])
        self.assertFalse(assessment["passed"])
        self.assertIn("SyntaxError", render_feedback(self.row, assessment))

    def test_policy_failure_is_reported_and_never_executed(self):
        def reject(raw, signature):
            raise ValueError("restricted name")
        box = FakeBox()
        assessment = assess_candidate(self.row, self.candidate, box, reject)
        self.assertEqual(box.calls, [])
        self.assertTrue(assessment["eligible_for_repair"])
        self.assertIn("restricted name", render_feedback(self.row, assessment))

    def test_infrastructure_failure_is_not_a_model_failure(self):
        box = FakeBox([{"passed": False, "error": "Sandbox execution failed"}])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker)
        self.assertFalse(assessment["eligible_for_repair"])
        self.assertEqual(assessment["error_stage"], "infrastructure")
        self.assertTrue(assessment["infrastructure_failure"])

    def test_program_timeout_remains_repairable(self):
        box = FakeBox([{"passed": False, "error": "Execution timeout"}])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker)
        self.assertTrue(assessment["eligible_for_repair"])
        self.assertEqual(assessment["error_stage"], "execution_timeout")

    def test_resynthesis_omits_candidate_and_reference(self):
        text = regeneration_prompt(self.row, "AssertionError: visible failure")
        self.assertNotIn(self.candidate, text)
        self.assertNotIn(self.row["good"], text)
        self.assertEqual(text, repair_prompt(self.row, None, "AssertionError: visible failure"))

    def test_malformed_fenced_candidate_is_preserved_verbatim(self):
        candidate = chr(96) * 3 + "python\ndef increment(:"
        self.assertIn(candidate, repair_prompt(self.row, candidate, "SyntaxError"))

    def test_malformed_receipts_are_rejected(self):
        with self.assertRaises(ValueError):
            render_feedback(self.row, {"visible_receipt": {"results": []}})
        with self.assertRaises(ValueError):
            split_tests(dict(self.row, tests=self.row["tests"][:3]))


    def test_hidden_infrastructure_is_flagged_without_leaking_feedback(self):
        box = FakeBox([self.receipt, {"passed": False, "error": "Sandbox execution failed", "output": "HIDDEN_DEBUG_SECRET"}])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker, include_hidden=True)
        self.assertTrue(assessment["infrastructure_failure"])
        self.assertEqual(assessment["hidden_error_stage"], "infrastructure")
        self.assertEqual(assessment["hidden_error"], "Sandbox execution failed")
        self.assertIsNone(assessment["error_stage"])
        self.assertTrue(assessment["eligible_for_repair"])
        self.assertNotIn("Sandbox execution failed", render_feedback(self.row, assessment))
        self.assertNotIn("HIDDEN_DEBUG_SECRET", render_feedback(self.row, assessment))

    def test_hidden_program_timeout_is_not_infrastructure(self):
        box = FakeBox([self.receipt, {"passed": False, "error": "Execution timeout"}])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker, include_hidden=True)
        self.assertFalse(assessment["infrastructure_failure"])
        self.assertEqual(assessment["hidden_error_stage"], "execution_timeout")
        self.assertFalse(assessment["hidden_passed"])
        self.assertFalse(assessment["passed"])

    def test_both_execution_errors_preserve_separate_causes(self):
        box = FakeBox([
            {"passed": False, "error": "Execution timeout"},
            {"passed": False, "error": "Sandbox execution failed"},
        ])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker, include_hidden=True)
        self.assertTrue(assessment["infrastructure_failure"])
        self.assertEqual(assessment["error_stage"], "execution_timeout")
        self.assertEqual(assessment["error"], "Execution timeout")
        self.assertEqual(assessment["hidden_error_stage"], "infrastructure")
        self.assertEqual(assessment["hidden_error"], "Sandbox execution failed")

    def test_malformed_hidden_receipt_is_infrastructure(self):
        box = FakeBox([self.receipt, {"passed": True, "results": [{"passed": True}]}])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker, include_hidden=True)
        self.assertTrue(assessment["infrastructure_failure"])
        self.assertEqual(assessment["hidden_error_stage"], "infrastructure")
        self.assertFalse(assessment["passed"])


    def test_confirmed_memory_limit_is_repairable_model_failure(self):
        memory = {
            "passed": False, "error": "Execution memory limit exceeded",
            "resource_failure": "memory", "exit_code": 137,
            "container_state": {"available": True, "OOMKilled": True, "ExitCode": 137},
        }
        box = FakeBox([memory, memory])
        assessment = assess_candidate(self.row, self.candidate, box, syntax_checker, include_hidden=True)
        self.assertTrue(assessment["eligible_for_repair"])
        self.assertFalse(assessment["infrastructure_failure"])
        self.assertEqual(assessment["error_stage"], "execution_memory_limit")
        self.assertEqual(assessment["hidden_error_stage"], "execution_memory_limit")
        self.assertEqual(assessment["resource_failure"], "memory")
        self.assertEqual(assessment["hidden_resource_failure"], "memory")
        self.assertFalse(assessment["passed"])

    def test_hidden_memory_limit_does_not_select_visible_success(self):
        good_visible = {"passed": True, "results": [{"passed": True} for _ in range(3)]}
        memory = {
            "passed": False, "error": "Execution memory limit exceeded",
            "resource_failure": "memory", "exit_code": 137,
            "container_state": {"available": True, "OOMKilled": True},
        }
        assessment = assess_candidate(
            self.row, self.candidate, FakeBox([good_visible, memory]), syntax_checker, include_hidden=True
        )
        self.assertFalse(assessment["eligible_for_repair"])
        self.assertFalse(assessment["infrastructure_failure"])
        self.assertEqual(assessment["hidden_error_stage"], "execution_memory_limit")
        self.assertNotIn("memory", render_feedback(self.row, assessment))

    def test_exit137_without_confirmed_oom_is_infrastructure(self):
        receipt = {
            "passed": False, "error": "Sandbox execution failed", "exit_code": 137,
            "container_state": {"available": True, "OOMKilled": False},
        }
        assessment = assess_candidate(self.row, self.candidate, FakeBox([receipt]), syntax_checker)
        self.assertTrue(assessment["infrastructure_failure"])
        self.assertFalse(assessment["eligible_for_repair"])

    def test_unverified_memory_tag_is_infrastructure(self):
        receipt = {
            "passed": False, "error": "Execution memory limit exceeded", "resource_failure": "memory",
            "container_state": {"available": False},
        }
        assessment = assess_candidate(self.row, self.candidate, FakeBox([receipt]), syntax_checker)
        self.assertTrue(assessment["infrastructure_failure"])
        self.assertFalse(assessment["eligible_for_repair"])

    def test_cleanup_error_invalidates_otherwise_passing_receipt(self):
        receipt = {
            "passed": False, "error": "Sandbox cleanup failed",
            "results": [{"passed": True} for _ in range(3)],
        }
        assessment = assess_candidate(self.row, self.candidate, FakeBox([receipt]), syntax_checker)
        self.assertTrue(assessment["infrastructure_failure"])
        self.assertFalse(assessment["visible_passed"])


if __name__ == "__main__":
    unittest.main()
