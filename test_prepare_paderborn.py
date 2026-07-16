import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from prepare_paderborn import (
    CLASS_BEARINGS,
    SPLIT_NAMES,
    build_cv_folds,
    save_bearing_cache,
    validate_source_folders,
)


class PaderbornCrossValidationTest(unittest.TestCase):
    def make_raw_tree(self, root, missing=None, empty=None, bad_filename=None, bad_variable=None):
        for config in CLASS_BEARINGS.values():
            for bearing in config["bearings"]:
                if bearing == missing:
                    continue
                folder = root / bearing
                folder.mkdir(parents=True)
                if bearing == empty:
                    continue
                filename_bearing = "WRONG" if bearing == bad_filename else bearing
                path = folder / f"N15_M07_F10_{filename_bearing}_1.mat"
                variable_name = "wrong_variable" if bearing == bad_variable else path.stem
                savemat(path, {variable_name: np.zeros((1,), dtype=np.float32)})

    def test_exact_cyclic_fold_assignments(self):
        folds = build_cv_folds()

        expected_test = [
            ("K001", "KA04", "KI04"),
            ("K002", "KA15", "KI14"),
            ("K003", "KA16", "KI16"),
            ("K004", "KA22", "KI18"),
            ("K005", "KA30", "KI21"),
        ]
        expected_val = expected_test[1:] + expected_test[:1]
        class_names = tuple(CLASS_BEARINGS)
        for fold_index, fold in enumerate(folds):
            actual_test = tuple(fold["splits"]["test"][name][0] for name in class_names)
            actual_val = tuple(fold["splits"]["val"][name][0] for name in class_names)
            self.assertEqual(actual_test, expected_test[fold_index])
            self.assertEqual(actual_val, expected_val[fold_index])

    def test_each_bearing_is_train_three_val_once_test_once(self):
        assignments = {
            bearing: {split_name: 0 for split_name in SPLIT_NAMES}
            for config in CLASS_BEARINGS.values()
            for bearing in config["bearings"]
        }
        for fold in build_cv_folds():
            for class_name, config in CLASS_BEARINGS.items():
                split_sets = {
                    split_name: set(fold["splits"][split_name][class_name])
                    for split_name in SPLIT_NAMES
                }
                self.assertEqual(len(split_sets["train"]), 3)
                self.assertEqual(len(split_sets["val"]), 1)
                self.assertEqual(len(split_sets["test"]), 1)
                self.assertFalse(split_sets["train"] & split_sets["val"])
                self.assertFalse(split_sets["train"] & split_sets["test"])
                self.assertFalse(split_sets["val"] & split_sets["test"])
                self.assertEqual(set.union(*split_sets.values()), set(config["bearings"]))
                for split_name, bearings in split_sets.items():
                    for bearing in bearings:
                        assignments[bearing][split_name] += 1

        for counts in assignments.values():
            self.assertEqual(counts, {"train": 3, "val": 1, "test": 1})

    def test_only_requested_fifteen_bearings_are_validated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_dir = Path(temp_dir)
            self.make_raw_tree(raw_dir)
            extra = raw_dir / "K006"
            extra.mkdir()
            savemat(extra / "N15_M07_F10_K006_1.mat", {"N15_M07_F10_K006_1": [0]})

            sources = validate_source_folders(raw_dir)

            expected = {
                bearing
                for config in CLASS_BEARINGS.values()
                for bearing in config["bearings"]
            }
            self.assertEqual(set(sources), expected)
            self.assertNotIn("K006", sources)
            self.assertNotIn("KI17", sources)

    def test_missing_and_empty_source_folders_fail(self):
        for problem, value, pattern in (
            ("missing", "KA04", "Missing source folder.*KA04"),
            ("empty", "KI14", "No MAT files.*KI14"),
        ):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as temp_dir:
                raw_dir = Path(temp_dir)
                self.make_raw_tree(raw_dir, **{problem: value})
                with self.assertRaisesRegex(FileNotFoundError, pattern):
                    validate_source_folders(raw_dir)

    def test_filename_bearing_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_dir = Path(temp_dir)
            self.make_raw_tree(raw_dir, bad_filename="KA15")

            with self.assertRaisesRegex(ValueError, "filename does not match.*KA15"):
                validate_source_folders(raw_dir)

    def test_top_level_variable_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_dir = Path(temp_dir)
            self.make_raw_tree(raw_dir, bad_variable="KI18")

            with self.assertRaisesRegex(ValueError, "top-level variable.*KI18"):
                validate_source_folders(raw_dir)

    def test_bearing_cache_is_saved_atomically(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            windows = np.ones((2, 7, 16), dtype=np.float32)

            output_path = save_bearing_cache(output_dir, "K001", windows)

            np.testing.assert_array_equal(np.load(output_path), windows)
            self.assertFalse((output_dir / "K001.tmp.npy").exists())


if __name__ == "__main__":
    unittest.main()
