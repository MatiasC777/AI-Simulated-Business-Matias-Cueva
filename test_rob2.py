import unittest
from decimal import Decimal
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app import run_all_acceptance_tests


class TestROB2Stage1(unittest.TestCase):
    def test_all_stage1_checks(self):
        results = run_all_acceptance_tests("TEAM-ROB-01")
        for row in results:
            self.assertEqual(row["Status"], "PASS", f"Failed check: {row['Test']} -> {row['Evidence']}")


if __name__ == "__main__":
    unittest.main()
