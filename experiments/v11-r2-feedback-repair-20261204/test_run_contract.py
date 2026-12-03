"""CPU-only integration checks for the experiment's scoring contract."""
import unittest
import run_v11_r2 as run

class RunContractTests(unittest.TestCase):
    def test_valid_json_import_is_accepted(self):
        code="import json\ndef generate_json_response(data):\n    return json.dumps(data)\n"
        self.assertIn("import json",run.checked(code,"def generate_json_response(data)"))
    def test_host_file_access_remains_rejected(self):
        with self.assertRaises(ValueError):
            run.checked("def f():\n    return open('/etc/passwd').read()\n","def f()")
    def test_prediction_count_mismatch_is_rejected(self):
        with self.assertRaises(AssertionError):
            run.assess_many([{"id":"one"}],[])
    def test_malformed_copy_is_counted(self):
        raw="def f(:"
        pred={"passed":False,"visible_passed":False,"hidden_passed":False,
              "code":None,"raw":raw,"error_stage":"parse_or_policy"}
        row={"candidate":raw,"initial_error_stage":"parse_or_policy"}
        self.assertEqual(run.stats([pred],[row])["unchanged_candidates"],1)
    def test_static_exclusions_exist_and_are_not_calibration_tasks(self):
        dev={x["id"] for x in run.split("validation")}
        cal={x["id"] for part in ("fit","causal_holdout") for x in run.split(part)}
        exc=set(run.P["excluded_task_ids"])
        self.assertEqual(len(exc),3)
        self.assertTrue(exc <= dev)
        self.assertFalse(exc & cal)

if __name__=="__main__":unittest.main()
