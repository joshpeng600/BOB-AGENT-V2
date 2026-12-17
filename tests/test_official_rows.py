import csv
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from tests.helpers import make_dataset
from tools.official_rows import load_development_rows, load_splits
from tools.bpr_infonce_mechanism_study import run_bpr_infonce_mechanism_study
from tools.preflight import inspect_data


class OfficialRowsTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tempdir.name)

    def tearDown(self):
        self.tempdir.cleanup()

    def write_log(self, filename, records):
        with (self.data_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["date", "user_id", "video_id", "long_view"],
            )
            writer.writeheader()
            writer.writerows(records)

    def test_preserves_file_order_and_official_date_boundaries(self):
        self.write_log(
            "log_standard_4_08_to_4_21_pure.csv",
            [{"date": 20220421, "user_id": "train", "video_id": "v0", "long_view": "0"}],
        )
        self.write_log(
            "log_standard_4_22_to_5_08_pure.csv",
            [
                {"date": 20220422, "user_id": "valid1", "video_id": "v1", "long_view": "0"},
                {"date": 20220428, "user_id": "valid2", "video_id": "v2", "long_view": "1"},
                {"date": 20220429, "user_id": "test", "video_id": "v3", "long_view": "1"},
            ],
        )
        splits = load_splits(self.data_dir)
        self.assertEqual([row[1] for row in splits["valid"]], ["valid1", "valid2"])
        self.assertEqual([row[6] for row in splits["valid"]], [0, 1])
        self.assertEqual([row[1] for row in splits["test"]], ["test"])
        self.assertIsNone(splits["test"][0][6])

    def test_held_out_date_is_checked_before_label_access(self):
        data = make_dataset(self.data_dir, include_test=True)
        original_reader = csv.DictReader

        class GuardedRow(dict):
            def __getitem__(self, key):
                if key == "long_view" and int(self["date"]) > 20220428:
                    raise AssertionError("held-out label was accessed")
                return super().__getitem__(key)

            def get(self, key, default=None):
                return self[key] if key in self else default

        class GuardedReader(original_reader):
            def __next__(self):
                return GuardedRow(super().__next__())

        with patch("csv.DictReader", GuardedReader):
            rows = load_splits(data, splits=("valid",))
            self.assertEqual(list(rows), ["valid"])
            self.assertEqual([r[6] for r in rows["valid"]], [1, 0])
            self.assertIsNone(load_splits(data, splits=("test",))["test"][0][6])
            with self.assertRaisesRegex(ValueError, "after cutoff"):
                inspect_data(data)
            with self.assertRaisesRegex(ValueError, "outside development range"):
                run_bpr_infonce_mechanism_study(self.data_dir, data_dir=data, persist_outputs=False)

    def test_development_rows_preserve_starter_order_features_and_labels(self):
        from starter.data import load
        data = make_dataset(self.data_dir)
        reference = load(str(data))
        self.assertEqual(load_development_rows(data), {k: reference[k] for k in ("train", "valid")})


if __name__ == "__main__":
    unittest.main()
