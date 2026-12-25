import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_transfer import row_plan


class TransferTest(unittest.TestCase):
    def test_reordered_rows_and_new_channels(self):
        self.assertEqual(row_plan(["a", "b"], ["b", "c", "a"]), [1, None, 0])

    def test_missing_and_ambiguous_rows(self):
        for old, new in [(["a"], ["b"]), (["a", "a"], ["a"]),
                         (["a"], ["a", "a"]), (["a"], ["a", ""])]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                row_plan(old, new)
