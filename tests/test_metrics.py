import math
import unittest

from evalkit import metrics
from evalkit.schema import validate


class TestClassification(unittest.TestCase):
    def test_accuracy(self):
        self.assertAlmostEqual(metrics.accuracy([1, 1, 2, 2], [1, 1, 2, 2]), 1.0)
        self.assertAlmostEqual(metrics.accuracy([1, 1, 2, 2], [1, 2, 2, 2]), 0.75)
        self.assertTrue(math.isnan(metrics.accuracy([], [])))

    def test_cohen_kappa_known(self):
        # po=0.75, pe=0.5 -> kappa=0.5
        k = metrics.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "b", "b"])
        self.assertAlmostEqual(k, 0.5, places=6)

    def test_kappa_perfect_and_degenerate(self):
        self.assertAlmostEqual(metrics.cohen_kappa(["x", "y", "x"], ["x", "y", "x"]), 1.0)
        self.assertEqual(metrics.cohen_kappa(["x", "x"], ["x", "x"]), 1.0)

    def test_qwk_penalizes_far_errors_more(self):
        order = ["a", "b", "c"]
        near = metrics.quadratic_weighted_kappa(["a", "b", "c"], ["a", "c", "c"], order)
        far = metrics.quadratic_weighted_kappa(["a", "b", "c"], ["c", "b", "c"], order)
        self.assertLess(far, near)

    def test_wilson_ci(self):
        lo, hi = metrics.wilson_ci(47, 47)
        self.assertGreater(lo, 0.9)
        self.assertEqual(hi, 1.0)
        # 标准算例：8/10 → 约 [0.49, 0.943]
        lo, hi = metrics.wilson_ci(8, 10)
        self.assertAlmostEqual(lo, 0.4901, places=3)
        self.assertAlmostEqual(hi, 0.9433, places=3)


class TestContinuous(unittest.TestCase):
    def test_mae_and_exact(self):
        self.assertAlmostEqual(metrics.mae([1, 2, None], [1, 3, 5]), 0.5)
        self.assertAlmostEqual(metrics.exact_match([1, 2, 3], [1, 3, 3]), 2 / 3)
        self.assertAlmostEqual(metrics.exact_match([1, 2, 3], [1, 3, 3], scale=1.0), 1.0)

    def test_icc_matches_shrout_fleiss(self):
        # Shrout & Fleiss (1979) Table 2：6 目标 × 4 评分者
        m = [
            [9, 2, 5, 8],
            [6, 1, 3, 2],
            [8, 4, 6, 8],
            [7, 1, 2, 6],
            [10, 5, 6, 9],
            [6, 2, 4, 7],
        ]
        self.assertAlmostEqual(metrics.icc_2_1(m), 0.29, places=2)
        self.assertAlmostEqual(metrics.icc_2_k(m), 0.62, places=2)

    def test_icc_identical_raters_is_one(self):
        m = [[1, 1], [2, 2], [3, 3], [4, 4]]
        self.assertAlmostEqual(metrics.icc_2_1(m), 1.0, places=6)


class TestSchema(unittest.TestCase):
    def valid(self):
        return {
            "role_family": "ai_pm",
            "salary_min_k": 30,
            "salary_max_k": 50,
            "exp_min_years": 0,
            "edu_req": "本科",
            "entry_zero_to_one": False,
        }

    def test_valid_record(self):
        self.assertEqual(validate(self.valid()), [])

    def test_enum_and_bool_and_null(self):
        r = self.valid()
        r["role_family"] = "sales_manager"
        r["entry_zero_to_one"] = 1
        r["edu_req"] = None
        errs = validate(r)
        self.assertEqual(len(errs), 2)

    def test_missing_field(self):
        r = self.valid()
        del r["salary_min_k"]
        self.assertTrue(any("missing field" in e for e in validate(r)))


if __name__ == "__main__":
    unittest.main()
