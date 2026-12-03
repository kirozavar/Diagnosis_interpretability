from collections import Counter, defaultdict
import unittest

from generate import make_notes


class SyntheticData(unittest.TestCase):
    def setUp(self):
        self.rows = make_notes()

    def test_exact_evidence(self):
        for row in self.rows:
            for field in ("drug", "dose", "duration"):
                evidence = row["evidence"][field]
                if row[field] is None:
                    self.assertIsNone(evidence)
                else:
                    self.assertEqual(row["text"][evidence["start"]:evidence["end"]], row[field])
            self.assertEqual(row["dose"] is not None, row["condition"] in ("dose", "both"))
            self.assertEqual(row["duration"] is not None, row["condition"] in ("duration", "both"))

    def test_completed_matched_cases_and_splits(self):
        cases = defaultdict(list)
        groups = defaultdict(set)
        for row in self.rows:
            cases[row["case_id"]].append(row)
            groups[row["group"]].add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
        self.assertEqual(len(groups), 12)
        for rows in cases.values():
            self.assertEqual({row["condition"] for row in rows}, {"none", "dose", "duration", "both"})
            for field in ("drug", "group", "split"):
                self.assertEqual(len({row[field] for row in rows}), 1)
        self.assertEqual(Counter(row["split"] for row in self.rows), {"train": 256, "holdout": 128})

    def test_deterministic_unique_and_with_hard_negatives(self):
        self.assertEqual(self.rows, make_notes())
        self.assertEqual(len(self.rows), len({row["text"] for row in self.rows}))
        negs = [row for row in self.rows if row["condition"] == "none"]
        self.assertTrue(all(any(c.isdigit() for c in row["text"]) for row in negs))
        self.assertTrue(any("200 mg за 14 дни" in row["text"] for row in negs))


if __name__ == "__main__":
    unittest.main()
