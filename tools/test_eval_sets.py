#!/usr/bin/env python3
"""Unit tests for tools/eval_sets.py's graders and set files (run: python3 \
tools/test_eval_sets.py)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_sets  # noqa: E402


class MmluGrade(unittest.TestCase):
    item = {"answer": 2}   # C

    def grade(self, text):
        return eval_sets.grade("mmlu", self.item, text)

    def test_first_line_forms(self):
        for text in ("Answer: C", "C", "C. Paris", "**Answer: C**", "(C)", "answer - c",
                     "C\nbecause"):
            self.assertEqual(self.grade(text), ("C", True), text)

    def test_answer_is_anywhere(self):
        self.assertEqual(self.grade("Let me think.\nThe correct answer is (C)."), ("C", True))

    def test_wrong_and_unparsed(self):
        self.assertEqual(self.grade("A. something"), ("A", False))
        self.assertEqual(self.grade("I am not sure."), (None, False))
        # A word starting with a choice letter is not a choice, and neither is
        # the article "A" opening a sentence.
        self.assertEqual(self.grade("Correct is unknown"), (None, False))
        self.assertEqual(self.grade("A good answer would be C"), (None, False))


class Gsm8kGrade(unittest.TestCase):
    item = {"answer": "70000"}

    def grade(self, text):
        return eval_sets.grade("gsm8k", self.item, text)

    def test_marked_answer_wins(self):
        self.assertEqual(self.grade("70000 is wrong, 5\n#### $70,000"), ("70000", True))
        self.assertEqual(self.grade("so 70000\n#### 7"), ("7", False))
        # A currency sign after the marker, and a number after the answer.
        self.assertEqual(self.grade("#### $70,000 (that is 5 houses)"), ("70000", True))

    def test_last_number_without_marker(self):
        self.assertEqual(self.grade("first 12, then 70,000."), ("70000", True))
        self.assertEqual(self.grade("#### 70000.0"), ("70000.0", True))

    def test_no_number(self):
        self.assertEqual(self.grade("no idea"), (None, False))


class Compare(unittest.TestCase):
    def test_mcnemar_exact(self):
        # The report's four comparisons (docs/reports/eval-2026-11-29.md).
        self.assertAlmostEqual(eval_sets.mcnemar_p(9, 5), 0.424, places=3)
        self.assertAlmostEqual(eval_sets.mcnemar_p(4, 1), 0.375, places=3)
        self.assertEqual(eval_sets.mcnemar_p(1, 0), 1.0)
        self.assertEqual(eval_sets.mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(eval_sets.mcnemar_p(10, 0), 2 / 1024, places=6)


class SetFiles(unittest.TestCase):
    def test_sets_load_and_are_well_formed(self):
        kind, items = eval_sets.load_set("mmlu-100")
        self.assertEqual((kind, len(items)), ("mmlu", 100))
        self.assertEqual(len({it["id"] for it in items}), 100)
        self.assertEqual(len({it["subject"] for it in items}), 57)
        for it in items:
            self.assertEqual(len(it["choices"]), 4)
            self.assertIn(it["answer"], range(4))
        kind, items = eval_sets.load_set("gsm8k-100")
        self.assertEqual((kind, len(items)), ("gsm8k", 100))
        for it in items:
            float(it["answer"])

    def test_prompts_are_fixed(self):
        # The prompts are part of a result: a change here changes every score.
        _, items = eval_sets.load_set("mmlu-100")
        m = eval_sets.messages_for("mmlu", items[0])
        self.assertEqual(m[0]["role"], "system")
        self.assertTrue(m[1]["content"].endswith('as "Answer: X".'))
        self.assertIn("\nA. 8\nB. 120\nC. 240\nD. 24\n", m[1]["content"])


if __name__ == "__main__":
    unittest.main()
