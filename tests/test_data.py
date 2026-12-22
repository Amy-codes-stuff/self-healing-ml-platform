import unittest

from training.data import clean, split


class DataTests(unittest.TestCase):
    def test_clean_removes_repeats_conflicts_and_test_overlap(self):
        rows = [("Lost card", "a"), ("lost card", "a"), ("Help", "a"), ("help", "b"),
                ("In test", "b"), ("", "a"), ("Refund", "b")]
        self.assertEqual(clean(rows, exclude=[("in TEST", "b")]),
                         [("Lost card", "a"), ("Refund", "b")])

    def test_split_keeps_every_row_once_and_every_intent(self):
        rows = [(f"{label} {i}", label) for label in "abc" for i in range(30)]
        parts = split(rows)
        combined = [row for part in parts.values() for row in part]
        self.assertEqual(sorted(combined), sorted(rows))
        for part in parts.values():
            self.assertEqual({label for _, label in part}, set("abc"))
        self.assertEqual(parts, split(rows))

    def test_split_rejects_tiny_intents(self):
        with self.assertRaises(ValueError):
            split([("one", "a"), ("two", "a")])


if __name__ == "__main__":
    unittest.main()
