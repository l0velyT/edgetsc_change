import tempfile
import unittest
from pathlib import Path

from prepare_paderborn import CLASS_SPLITS, SPLIT_FOLDER_COUNTS, split_source_folders


class SplitSourceFoldersTest(unittest.TestCase):
    def make_raw_tree(self, root, missing=None, empty=None):
        for class_config in CLASS_SPLITS.values():
            for split_name in SPLIT_FOLDER_COUNTS:
                for folder_name in class_config[split_name]:
                    if folder_name == missing:
                        continue
                    folder = root / folder_name
                    folder.mkdir(parents=True)
                    if folder_name != empty:
                        (folder / f"{folder_name}_1.mat").touch()
                        (folder / f"{folder_name}_2.mat").touch()

    @staticmethod
    def folder_names(source_splits):
        return {
            class_name: {
                split_name: [folder.name for folder in folders]
                for split_name, folders in class_splits.items()
            }
            for class_name, class_splits in source_splits.items()
        }

    def test_each_class_uses_four_disjoint_folders_in_two_one_one_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_dir = Path(temp_dir)
            self.make_raw_tree(raw_dir)

            source_splits = split_source_folders(raw_dir)

            self.assertEqual(set(source_splits), set(CLASS_SPLITS))
            for class_name, class_splits in source_splits.items():
                self.assertEqual(len(class_splits["train"]), 2)
                self.assertEqual(len(class_splits["val"]), 1)
                self.assertEqual(len(class_splits["test"]), 1)
                assigned = [folder.name for folders in class_splits.values() for folder in folders]
                self.assertEqual(len(assigned), len(set(assigned)))
                expected = {
                    folder_name
                    for split_name in SPLIT_FOLDER_COUNTS
                    for folder_name in CLASS_SPLITS[class_name][split_name]
                }
                self.assertEqual(set(assigned), expected)

    def test_fixed_attribute_matched_assignment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_dir = Path(temp_dir)
            self.make_raw_tree(raw_dir)

            actual = self.folder_names(split_source_folders(raw_dir))

            self.assertEqual(actual['healthy'], {
                'train': ['K001', 'K003'], 'val': ['K004'], 'test': ['K002']
            })
            self.assertEqual(actual['outer_ring_fault'], {
                'train': ['KA01', 'KA03'], 'val': ['KA05'], 'test': ['KA06']
            })
            self.assertEqual(actual['inner_ring_fault'], {
                'train': ['KI01', 'KI07'], 'val': ['KI05'], 'test': ['KI08']
            })

    def test_missing_source_folder_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_dir = Path(temp_dir)
            self.make_raw_tree(raw_dir, missing="KA01")

            with self.assertRaisesRegex(FileNotFoundError, "Missing source folder.*KA01"):
                split_source_folders(raw_dir)

    def test_empty_source_folder_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_dir = Path(temp_dir)
            self.make_raw_tree(raw_dir, empty="KA01")

            with self.assertRaisesRegex(FileNotFoundError, "No MAT files.*KA01"):
                split_source_folders(raw_dir)


if __name__ == "__main__":
    unittest.main()
