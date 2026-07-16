"""Convert local Paderborn MAT recordings into EdgeMTSC training data.

Classes: healthy (0), artificial outer-ring fault (1), and artificial
inner-ring fault (2). Each class uses a fixed, attribute-matched bearing split
before windowing to prevent recording leakage and damage-domain confounding.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


CLASS_SPLITS = {
    "healthy": {
        "label": 0,
        "train": ("K001", "K003"),
        "val": ("K004",),
        "test": ("K002",),
    },
    "outer_ring_fault": {
        "label": 1,
        "train": ("KA01", "KA03"),
        "val": ("KA05",),
        "test": ("KA06",),
    },
    "inner_ring_fault": {
        "label": 2,
        "train": ("KI01", "KI07"),
        "val": ("KI05",),
        "test": ("KI08",),
    },
}
SPLIT_FOLDER_COUNTS = {"train": 2, "val": 1, "test": 1}
Y_CHANNELS = (
    "force", "phase_current_1", "phase_current_2", "speed",
    "temp_2_bearing_module", "torque", "vibration_1",
)


def read_y_channels(path):
    """Return all Y signals, indexed by their recorded channel names."""
    record = loadmat(path, simplify_cells=True)[path.stem]
    channels = {
        channel["Name"]: np.asarray(channel["Data"], dtype=np.float32).reshape(-1)
        for channel in record["Y"]
    }
    missing = set(Y_CHANNELS) - channels.keys()
    if missing:
        raise ValueError(f"Missing Y channels {sorted(missing)}: {path}")
    return channels


def file_windows(path, window_size, count):
    channels = read_y_channels(path)
    reference_length = len(channels["vibration_1"])
    if reference_length < window_size:
        raise ValueError(f"Recording is shorter than one window: {path}")
    if count == 0:
        # Cover the complete recording with consecutive windows.  Add a final
        # tail-aligned window when the length is not a multiple of window_size.
        starts = np.arange(0, reference_length - window_size + 1, window_size, dtype=np.int64)
        tail_start = reference_length - window_size
        if starts[-1] != tail_start:
            starts = np.append(starts, tail_start)
    else:
        starts = np.linspace(0, reference_length - window_size, count, dtype=np.int64)
    # Every channel is resampled onto vibration_1's high-rate time axis.  This
    # aligns the 4 kHz mechanical signals and 1 Hz temperature with the
    # 64 kHz electrical/vibration signals before forming a multivariate window.
    windows = np.empty((len(starts), len(Y_CHANNELS), window_size), dtype=np.float32)
    for channel_index, channel_name in enumerate(Y_CHANNELS):
        signal = channels[channel_name]
        # Normalize once per recording and channel.  Normalizing each short
        # 64 ms window would turn the slowly sampled temperature channel into
        # all zeros and discard its information.
        signal = (signal - signal.mean()) / max(float(signal.std()), 1e-6)
        source_axis = np.arange(len(signal), dtype=np.float64)
        scale = (len(signal) - 1) / (reference_length - 1)
        for window_index, start in enumerate(starts):
            target_axis = (start + np.arange(window_size)) * scale
            windows[window_index, channel_index] = np.interp(target_axis, source_axis, signal)
    return windows


def make_split(groups, window_size, windows_per_file, rng):
    data, labels = [], []
    for files, label in groups:
        data.append(np.concatenate([file_windows(path, window_size, windows_per_file) for path in files]))
        labels.append(np.full(len(data[-1]), label, dtype=np.int64))
    data, labels = np.concatenate(data), np.concatenate(labels)
    order = rng.permutation(len(labels))
    return data[order], labels[order]


def split_source_folders(raw_dir):
    """Validate and return the fixed, attribute-matched source-folder split."""
    source_splits = {}
    total_required = sum(SPLIT_FOLDER_COUNTS.values())

    for class_name, class_config in CLASS_SPLITS.items():
        folder_names = [
            folder_name
            for split_name in SPLIT_FOLDER_COUNTS
            for folder_name in class_config[split_name]
        ]
        if len(folder_names) != total_required or len(set(folder_names)) != total_required:
            raise ValueError(
                f"Class {class_name} must define exactly {total_required} unique source folders"
            )

        class_splits = {}
        for split_name, count in SPLIT_FOLDER_COUNTS.items():
            split_folders = []
            if len(class_config[split_name]) != count:
                raise ValueError(f"Class {class_name} must define {count} {split_name} folders")
            for folder_name in class_config[split_name]:
                folder = raw_dir / folder_name
                if not folder.is_dir():
                    raise FileNotFoundError(f"Missing source folder for {class_name}: {folder}")
                if not any(folder.glob("*.mat")):
                    raise FileNotFoundError(f"No MAT files in source folder for {class_name}: {folder}")
                split_folders.append(folder)
            class_splits[split_name] = split_folders
        source_splits[class_name] = class_splits

    return source_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/Paderborn/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/Paderborn/Paderborn_0.25.npy"))
    parser.add_argument("--window-size", type=int, default=4096)
    parser.add_argument("--windows-per-file", type=int, default=0,
                        help="Windows per recording; use 0 to cover every point (default).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.window_size <= 0 or args.windows_per_file < 0:
        raise ValueError("window-size must be positive and windows-per-file cannot be negative")

    rng = np.random.default_rng(args.seed)
    groups = {name: [] for name in ("train", "val", "test")}
    source_splits = split_source_folders(args.raw_dir)
    manifest = {
        "seed": args.seed,
        "split_strategy": "fixed_attribute_matched_artificial_damage",
        "classes": {
            class_name: {
                "label": class_config["label"],
                "folders": [
                    folder_name
                    for split_name in SPLIT_FOLDER_COUNTS
                    for folder_name in class_config[split_name]
                ],
            }
            for class_name, class_config in CLASS_SPLITS.items()
        },
        "channels": list(Y_CHANNELS),
        "splits": {},
    }
    for class_name, class_splits in source_splits.items():
        label = CLASS_SPLITS[class_name]["label"]
        manifest["splits"][class_name] = {}
        for split_name, folders in class_splits.items():
            files = [path for folder in folders for path in sorted(folder.glob("*.mat"))]
            groups[split_name].append((files, label))
            manifest["splits"][class_name][split_name] = {
                "folders": [str(folder.relative_to(args.raw_dir)) for folder in folders],
                "files": [str(path.relative_to(args.raw_dir)) for path in files],
            }

    result = {}
    for name in ("train", "val", "test"):
        result[f"{name}_data"], result[f"{name}_label"] = make_split(groups[name], args.window_size, args.windows_per_file, rng)
        data = result[f"{name}_data"]
        labels = result[f"{name}_label"]
        print(f"{name}: {data.shape}, class counts={np.bincount(labels).tolist()}")
    result["All_train_data"] = np.concatenate((result["train_data"], result["val_data"]))
    result["All_train_label"] = np.concatenate((result["train_label"], result["val_label"]))
    result["max_len"] = args.window_size
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_name(f"{args.output.stem}.tmp.npy")
    np.save(temporary_output, result, allow_pickle=True)
    temporary_output.replace(args.output)
    manifest_path = args.output.with_suffix(".split.json")
    temporary_manifest = manifest_path.with_name(f"{manifest_path.stem}.tmp.json")
    temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
