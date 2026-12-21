import importlib.util
from pathlib import Path
import sys
import unittest

path = Path(__file__).resolve().parents[1] / "analysis" / "parallel_checks.py"
spec = importlib.util.spec_from_file_location("parallel_checks", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class ParallelCheckTests(unittest.TestCase):
    def test_threshold_and_decision_combinations(self):
        for amount, receipt, expected in ((100000, True, "approved"), (100001, True, "review"), (1, False, "review")):
            checks = module.Checks(module.check_limit(amount), module.check_receipt(receipt))
            self.assertEqual(module.merge_checks(checks), expected)

    def test_invalid_and_incomplete_inputs(self):
        with self.assertRaises(ValueError):
            module.check_limit(-1)
        with self.assertRaises(TypeError):
            module.check_receipt(1)
        with self.assertRaises(TypeError):
            module.merge_checks(module.Checks(True, None))


if __name__ == "__main__":
    unittest.main()
