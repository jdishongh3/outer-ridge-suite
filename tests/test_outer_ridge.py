import unittest
from outer_ridge_suite.cli import run_self_test


class TestOuterRidgeSuite(unittest.TestCase):
    def test_all_workflows(self) -> None:
        res = run_self_test()
        self.assertEqual(res["negative_space_q90"]["survivors"], 1)
        self.assertEqual(res["negative_space_q90"]["shadow_1d_mirages"], 1296)
        self.assertIn("metaphor_stretching", res["context_cage_tells"])


if __name__ == "__main__":
    unittest.main()
