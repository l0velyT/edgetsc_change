# @author: Hokyee Jau
# @date: 2025/11/16

import os.path as osp
import random
import json
from bisect import bisect_right
from functools import partial
from pathlib import Path

import numpy as np
from sklearn import model_selection
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
from torch.utils.data import Dataset

from conf import UCR_UEA_MULTIVARIATE_DATA_ROOT as MULTIVARIATE_ROOT


def mean_std(train_data):
    m_len = np.mean(train_data, axis=2)
    mean = np.mean(m_len, axis=0)

    s_len = np.std(train_data, axis=2)
    std = np.max(s_len, axis=0)

    return mean, std


def ucr_uea_multivariate_npy_loader(dataset_name: str, norm: bool = True, valid_ratio: float = 0.2):
    # Build data
    data = {}

    path_generator = partial(osp.join, MULTIVARIATE_ROOT, dataset_name)
    npy_path = path_generator(f'{dataset_name}_{valid_ratio}.npy')

    if osp.exists(npy_path):
        data_npy = np.load(npy_path, allow_pickle=True)

        data['max_len'] = data_npy.item().get('max_len')
        data['All_train_data'] = data_npy.item().get('All_train_data')
        data['All_train_label'] = data_npy.item().get('All_train_label')
        data['train_data'] = data_npy.item().get('train_data')
        data['train_label'] = data_npy.item().get('train_label')
        data['val_data'] = data_npy.item().get('val_data')
        data['val_label'] = data_npy.item().get('val_label')
        data['test_data'] = data_npy.item().get('test_data')
        data['test_label'] = data_npy.item().get('test_label')

    else:
        # Paderborn and other preprocessed datasets load directly from NPY and
        # should not require sktime.  It is only needed for raw UEA .ts files.
        from sktime.datasets import load_from_tsfile_to_dataframe

        train_file = path_generator(f"{dataset_name}_TRAIN.ts")
        test_file = path_generator(f"{dataset_name}_TEST.ts")
        print(train_file)
        train_df, y_train = load_from_tsfile_to_dataframe(train_file)
        test_df, y_test = load_from_tsfile_to_dataframe(test_file)

        y_train = LabelEncoder().fit_transform(y_train)
        y_test = LabelEncoder().fit_transform(y_test)

        train_lengths = train_df.applymap(lambda x: len(x)).values
        test_lengths = test_df.applymap(lambda x: len(x)).values
        train_max_seq_len = int(np.max(train_lengths[:, 0]))
        test_max_seq_len = int(np.max(test_lengths[:, 0]))
        max_seq_len = np.max([train_max_seq_len, test_max_seq_len])

        X_train = process_ts_data(train_df, max_seq_len, normalise=False)
        X_test = process_ts_data(test_df, max_seq_len, normalise=False)

        if norm:
            mean, std = mean_std(X_train)
            mean = np.repeat(mean, max_seq_len).reshape(X_train.shape[1], max_seq_len)
            std = np.repeat(std, max_seq_len).reshape(X_train.shape[1], max_seq_len)
            X_train = mean_std_transform(X_train, mean, std)
            X_test = mean_std_transform(X_test, mean, std)

        data['max_len'] = max_seq_len
        data['All_train_data'] = X_train
        data['All_train_label'] = y_train

        if valid_ratio > 0:
            train_data, train_label, val_data, val_label = split_dataset(X_train, y_train, valid_ratio)
        else:
            val_data = None
            val_label = None
            # val_data, val_label = [None, None]
            train_data = X_train
            train_label = y_train

        data['train_data'] = train_data
        data['train_label'] = train_label
        data['val_data'] = val_data
        data['val_label'] = val_label
        data['test_data'] = X_test
        data['test_label'] = y_test

        np.save(npy_path, data, allow_pickle=True)

    return data


def split_dataset(data, label, validation_ratio):
    splitter = model_selection.StratifiedShuffleSplit(n_splits=1, test_size=validation_ratio, random_state=1234)
    train_indices, val_indices = zip(*splitter.split(X=np.zeros(len(label)), y=label))
    train_data = data[train_indices]
    train_label = label[train_indices]
    val_data = data[val_indices]
    val_label = label[val_indices]
    return train_data, train_label, val_data, val_label


def fill_missing(x: np.array, max_len: int, vary_len: str = "suffix-noise", normalise: bool = True):
    if vary_len == "zero":
        if normalise:
            x = StandardScaler().fit_transform(x)
        x = np.nan_to_num(x)
    elif vary_len == 'prefix-suffix-noise':
        for i in range(len(x)):
            series = list()
            for a in x[i, :]:
                if np.isnan(a):
                    break
                series.append(a)
            series = np.array(series)
            seq_len = len(series)
            diff_len = int(0.5 * (max_len - seq_len))

            for j in range(diff_len):
                x[i, j] = random.random() / 1000

            for j in range(diff_len, seq_len):
                x[i, j] = series[j - seq_len]

            for j in range(seq_len, max_len):
                x[i, j] = random.random() / 1000

            if normalise:
                tmp = StandardScaler().fit_transform(x[i].reshape(-1, 1))
                x[i] = tmp[:, 0]
    elif vary_len == 'uniform-scaling':
        for i in range(len(x)):
            series = list()
            for a in x[i, :]:
                if np.isnan(a):
                    break
                series.append(a)
            series = np.array(series)
            seq_len = len(series)

            for j in range(max_len):
                scaling_factor = int(j * seq_len / max_len)
                x[i, j] = series[scaling_factor]
            if normalise:
                tmp = StandardScaler().fit_transform(x[i].reshape(-1, 1))
                x[i] = tmp[:, 0]
    else:
        for i in range(len(x)):
            for j in range(len(x[i])):
                if np.isnan(x[i, j]):
                    x[i, j] = random.random() / 1000

            if normalise:
                tmp = StandardScaler().fit_transform(x[i].reshape(-1, 1))
                x[i] = tmp[:, 0]

    return x


def process_ts_data(x, max_len, vary_len: str = "suffix-noise", normalise: bool = False):
    """
    This is a function to process the data, i.e. convert dataframe to numpy array
    :param X:
    :param normalise:
    :return:
    """
    num_instances, num_dim = x.shape
    columns = x.columns
    # max_len = np.max([len(X[columns[0]][i]) for i in range(num_instances)])
    output = np.zeros((num_instances, num_dim, max_len), dtype=np.float64)
    for i in range(num_dim):
        for j in range(num_instances):
            lengths = len(x[columns[i]][j].values)
            end = min(lengths, max_len)
            output[j, i, :end] = x[columns[i]][j].values
        output[:, i, :] = fill_missing(output[:, i, :], max_len, vary_len, normalise)
    return output


def mean_std_transform(train_data, mean, std):
    return (train_data - mean) / std


class UCRUEAMultivariateDataset(Dataset):

    def __init__(self, data, label):
        super().__init__()

        self.data = data
        self.label = label.astype(np.int32)

    def __getitem__(self, index):
        return dict(
            X=torch.tensor(self.data[index].astype(np.float32)),
            y=torch.tensor(self.label[index])
        )

    def __len__(self):
        return len(self.label)


class PaderbornBearingDataset(Dataset):
    """A logical split backed by per-bearing read-only mmap arrays."""

    def __init__(self, cache_dir, manifest, bearing_names):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.bearing_names = tuple(bearing_names)
        self.arrays = []
        self.labels = []
        self.cumulative_sizes = []
        total = 0

        try:
            for bearing in self.bearing_names:
                if bearing not in manifest["bearings"]:
                    raise ValueError(f"Bearing {bearing} is missing from the manifest")
                entry = manifest["bearings"][bearing]
                class_name = entry.get("class_name")
                class_config = manifest["classes"].get(class_name, {})
                if (
                    bearing not in class_config.get("bearings", [])
                    or int(entry["label"]) != int(class_config.get("label", -1))
                ):
                    raise ValueError(f"Manifest class/label mismatch for bearing {bearing}")
                cache_path = self.cache_dir / entry["cache_file"]
                if not cache_path.is_file():
                    raise FileNotFoundError(f"Missing bearing cache: {cache_path}")
                array = np.load(cache_path, mmap_mode="r", allow_pickle=False)
                expected_shape = (
                    entry["window_count"], len(manifest["channels"]), manifest["window_size"]
                )
                if array.shape != expected_shape or array.dtype != np.float32:
                    raise ValueError(
                        f"Invalid cache for {bearing}: expected {expected_shape} float32, "
                        f"got {array.shape} {array.dtype}"
                    )
                self.arrays.append(array)
                self.labels.append(int(entry["label"]))
                total += len(array)
                self.cumulative_sizes.append(total)
        except Exception:
            self.close()
            raise

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        bearing_index = bisect_right(self.cumulative_sizes, index)
        previous_size = 0 if bearing_index == 0 else self.cumulative_sizes[bearing_index - 1]
        local_index = index - previous_size
        return {
            "X": torch.tensor(self.arrays[bearing_index][local_index], dtype=torch.float32),
            "y": torch.tensor(self.labels[bearing_index], dtype=torch.int64),
        }

    def __len__(self):
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def close(self):
        for array in self.arrays:
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
        self.arrays.clear()

    def __del__(self):
        self.close()


def load_paderborn_fold(cache_dir, fold):
    """Load one manifest-defined Paderborn fold without copying cached windows."""
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Paderborn CV manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError(f"Unsupported Paderborn manifest format: {manifest.get('format_version')}")
    if fold not in range(5):
        raise ValueError(f"Paderborn fold must be in 0..4, got {fold}")

    fold_records = [record for record in manifest.get("folds", []) if record.get("fold") == fold]
    if len(fold_records) != 1:
        raise ValueError(f"Manifest must define fold {fold} exactly once")
    split_config = fold_records[0]["splits"]
    class_names = list(manifest["classes"])
    split_bearings = {}
    for split_name, expected_count in (("train", 3), ("val", 1), ("test", 1)):
        class_splits = split_config.get(split_name, {})
        bearing_names = []
        for class_name in class_names:
            class_bearings = class_splits.get(class_name, [])
            if len(class_bearings) != expected_count or len(set(class_bearings)) != expected_count:
                raise ValueError(
                    f"Fold {fold} {split_name}/{class_name} must contain "
                    f"{expected_count} unique bearings"
                )
            bearing_names.extend(class_bearings)
        split_bearings[split_name] = bearing_names

    split_sets = {name: set(values) for name, values in split_bearings.items()}
    if any(
        split_sets[left] & split_sets[right]
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError(f"Fold {fold} contains bearing leakage across splits")

    for class_name in class_names:
        expected_bearings = set(manifest["classes"][class_name]["bearings"])
        assigned_bearings = {
            bearing
            for split_name in ("train", "val", "test")
            for bearing in split_config[split_name][class_name]
        }
        if assigned_bearings != expected_bearings:
            raise ValueError(
                f"Fold {fold}/{class_name} does not assign exactly the configured bearings"
            )

    datasets = {
        split_name: PaderbornBearingDataset(cache_dir, manifest, bearing_names)
        for split_name, bearing_names in split_bearings.items()
    }
    metadata = {
        "fold": fold,
        "split_bearings": split_bearings,
        "input_size": len(manifest["channels"]),
        "seq_length": manifest["window_size"],
        "num_classes": [len(manifest["classes"])],
    }
    return datasets, metadata
