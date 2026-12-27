import json
import unittest
from pathlib import Path

from evalkit.judge import (build_items, summarize, summarize_pair, stability,
                           perturb_value)
from evalkit.schema import FIELDS, validate

DATA = Path(__file__).resolve().parents[1] / "data" / "all.jsonl"


def _rows():
    rows = []
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _fake(rows, fn):
    out = []
    for r in rows:
        out.append({
            "item_id": r["item_id"], "id": r["id"],
            "changed_field": r["changed_field"], "truth": r["truth"],
            "verdicts": {f: fn(r, f) for f in FIELDS}, "error": "",
            "verdicts_meta": {},
        })
    return out


class TestJudgeItems(unittest.TestCase):
    def test_build_counts_and_truth(self):
        items = build_items(_rows())
        self.assertEqual(len(items), 100)
        clean = [it for it in items if not it["changed_field"]]
        wrong = [it for it in items if it["changed_field"]]
        self.assertEqual(len(clean), 50)
        self.assertEqual(len(wrong), 50)
        for it in clean:
            self.assertTrue(all(it["truth"].values()))
        for it in wrong:
            f = it["changed_field"]
            self.assertFalse(it["truth"][f])
            self.assertEqual(sum(it["truth"].values()), 5)
            self.assertNotEqual(it["candidate"][f], it["gold"][f])
            self.assertEqual(validate(it["candidate"]), [])

    def test_perturb_always_different_and_valid(self):
        for f in FIELDS:
            for gold in ({"role_family": "ai_pm", "salary_min_k": 30, "salary_max_k": 50,
                          "exp_min_years": 1, "edu_req": "本科", "entry_zero_to_one": False},
                         {"role_family": "other", "salary_min_k": None, "salary_max_k": None,
                          "exp_min_years": None, "edu_req": None, "entry_zero_to_one": True}):
                for i in range(3):
                    v = perturb_value(f, gold, i)
                    self.assertNotEqual(v, gold[f])
                    rec = dict(gold)
                    rec[f] = v
                    self.assertEqual(validate(rec), [], (f, rec))


class TestJudgeSummary(unittest.TestCase):
    def setUp(self):
        self.items = build_items(_rows())

    def test_perfect_judge(self):
        s = summarize(_fake(self.items, lambda r, f: r["truth"][f]))
        self.assertEqual(s["flat"]["sensitivity"], 1.0)
        self.assertEqual(s["flat"]["specificity"], 1.0)
        self.assertEqual(s["flat"]["false_pass"], 0)
        self.assertEqual(s["flat"]["kappa"], 1.0)
        self.assertEqual(s["item_level"]["wrong_flagged"], 50)

    def test_lazy_judge_high_accuracy_zero_kappa(self):
        s = summarize(_fake(self.items, lambda r, f: True))
        self.assertEqual(s["flat"]["sensitivity"], 0.0)
        self.assertEqual(s["flat"]["false_pass"], 50)
        # 600 个字段判决里只有 50 个客观为错：无脑全判对也有 91.7% 一致率
        self.assertAlmostEqual(s["flat"]["accuracy"], 550 / 600, places=3)
        self.assertEqual(s["flat"]["kappa"], 0.0)

    def test_stability(self):
        rows = _fake(self.items, lambda r, f: r["truth"][f])
        for r in rows:
            r["repeat"] = 0
        s = stability(rows)
        self.assertEqual(s["unstable"], 0)

    def test_pair_summary_position_bias(self):
        # 金标在 A 时选 A、在金标在 B 时也选 A → 位置支配 100%
        pairs = []
        for i in range(10):
            pairs.append({"pair_id": str(i), "order": "gold_first", "winner": "A",
                          "gold_pos": "A", "picked_gold": True, "error": ""})
            pairs.append({"pair_id": str(i), "order": "gold_second", "winner": "A",
                          "gold_pos": "B", "picked_gold": False, "error": ""})
        p = summarize_pair(pairs)
        self.assertAlmostEqual(p["accuracy"], 0.5)
        self.assertAlmostEqual(p["p_choose_A"], 1.0)
        self.assertAlmostEqual(p["same_position_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
