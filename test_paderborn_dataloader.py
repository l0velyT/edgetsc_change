import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from torch.utils.data import RandomSampler, SequentialSampler

from dataloaders import PaderbornBearingDataset, load_paderborn_fold
from main import load_multivariate_dataloaders
from prepare_paderborn import CLASS_BEARINGS, Y_CHANNELS, build_cv_folds


class PaderbornMmapLoaderTest(unittest.TestCase):
    def make_cache(self, root, windows_per_bearing=2):
        bearings = {}
        for class_name, config in CLASS_BEARINGS.items():
            for bearing in config["bearings"]:
                data = np.full(
                    (windows_per_bearing, len(Y_CHANNELS), 16),
                    fill_value=config["label"],
                    dtype=np.float32,
                )
                np.save(root / f"{bearing}.npy", data, allow_pickle=False)
                bearings[bearing] = {
                    "class_name": class_name,
                    "label": config["label"],
                    "cache_file": f"{bearing}.npy",
                    "window_count": windows_per_bearing,
                    "mat_files": [f"{bearing}/record.mat"],
                }
        manifest = {
            "format_version": 1,
            "window_size": 16,
            "channels": list(Y_CHANNELS),
            "classes": CLASS_BEARINGS,
            "bearings": bearings,
            "folds": build_cv_folds(),
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def test_fold_loads_shared_arrays_as_memmaps(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            self.make_cache(cache_dir)

            datasets, metadata = load_paderborn_fold(cache_dir, 0)

            self.assertEqual(len(datasets["train"]), 18)
            self.assertEqual(len(datasets["val"]), 6)
            self.assertEqual(len(datasets["test"]), 6)
            self.assertIsInstance(datasets["train"], PaderbornBearingDataset)
            self.assertTrue(all(isinstance(array, np.memmap) for array in datasets["train"].arrays))
            self.assertEqual(metadata["split_bearings"]["test"], ["K001", "KA04", "KI04"])
            self.assertEqual(metadata["split_bearings"]["val"], ["K002", "KA15", "KI14"])
            self.assertEqual(datasets["train"][0]["y"].item(), 0)
            self.assertEqual(datasets["train"][6]["y"].item(), 1)
            self.assertEqual(datasets["train"][12]["y"].item(), 2)
            for dataset in datasets.values():
                dataset.close()

    def test_dataloader_shuffles_only_training_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            self.make_cache(cache_dir)
            args = SimpleNamespace(
                dataset="Paderborn", fold=0, paderborn_cv_dir=str(cache_dir),
                batch_size=4, num_workers=0, if_valid=1,
            )

            train_loader, val_loader, test_loader, config = load_multivariate_dataloaders(args)

            self.assertIsInstance(train_loader.sampler, RandomSampler)
            self.assertIsInstance(val_loader.sampler, SequentialSampler)
            self.assertIsInstance(test_loader.sampler, SequentialSampler)
            self.assertEqual(config["train_size"], 18)
            self.assertEqual(config["valid_size"], 6)
            self.assertEqual(config["test_size"], 6)
            train_loader.dataset.close()
            val_loader.dataset.close()
            test_loader.dataset.close()

    def test_missing_cache_and_cross_split_leakage_fail(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            manifest = self.make_cache(cache_dir)
            (cache_dir / "K001.npy").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "K001.npy"):
                load_paderborn_fold(cache_dir, 0)

            self.make_cache(cache_dir)
            manifest["folds"][0]["splits"]["val"]["healthy"] = ["K003"]
            (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "leakage"):
                load_paderborn_fold(cache_dir, 0)


if __name__ == "__main__":
    unittest.main()
