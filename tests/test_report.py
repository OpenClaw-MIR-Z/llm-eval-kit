import unittest

from evalkit.__main__ import build_report


def row(gold, pred, source):
    return {"gold": gold, "pred": pred, "source": source}


G1 = {"role_family": "ai_pm", "salary_min_k": 20, "salary_max_k": 30,
      "exp_min_years": 1, "edu_req": "本科", "entry_zero_to_one": False}
G2 = {"role_family": "sales", "salary_min_k": 10, "salary_max_k": 15,
      "exp_min_years": 0, "edu_req": "大专", "entry_zero_to_one": False}


class TestGroupReport(unittest.TestCase):
    def test_group_table_splits_by_source(self):
        rows = [
            row(G1, dict(G1), "real-jd"),
            row(G2, dict(G1, role_family="sales"), "synthetic"),
            row(G2, dict(G1), "synthetic"),
        ]
        out = build_report(rows, group="source")
        self.assertIn("## 分组：source", out)
        self.assertIn("| real-jd | 1 |", out)
        self.assertIn("| synthetic | 2 | 0.50 (1/2)", out)

    def test_no_group_section_without_flag(self):
        self.assertNotIn("分组", build_report([row(G1, dict(G1), "x")]))

    def test_group_falls_back_to_unknown(self):
        out = build_report([row(G1, dict(G1), "")], group="source")
        self.assertIn("| ? | 1 |", out)


if __name__ == "__main__":
    unittest.main()


class TestErrors(unittest.TestCase):
    def test_error_row_excluded_and_listed(self):
        rows = [
            row(G1, dict(G1), "x"),
            dict(row(G2, {}, "x"), id="bad1", error="JSONDecodeError: empty"),
        ]
        out = build_report(rows)
        self.assertIn("n = 1", out)
        self.assertIn("调用失败 1 条（未计入指标）：bad1", out)
        self.assertIn("| role_family | enum | accuracy | 1.000 (1/1", out)

    def test_main_exit_code_ok_with_error_rows(self):
        import json
        import tempfile
        import os
        from evalkit.__main__ import main

        rows = [
            row(G1, dict(G1), "x"),
            dict(row(G2, {}, "x"), id="bad1", error="boom"),
        ]
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        buf = []
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = main(["evalkit", path])
        os.unlink(path)
        self.assertEqual(rc, 0)
        self.assertIn("调用失败 1 条", out.getvalue())
