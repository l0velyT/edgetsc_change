"""Build a shared, bearing-level cache for Paderborn five-fold CV.

Classes: healthy (0), real outer-ring fault (1), and real inner-ring fault
(2). Windows from one physical bearing are cached once and assigned as a unit
to train, validation, or test in each fold.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat


CLASS_BEARINGS = {
    "healthy": {
        "label": 0,
        "bearings": ("K001", "K002", "K003", "K004", "K005"),
    },
    "outer_ring_fault": {
        "label": 1,
        "bearings": ("KA04", "KA15", "KA16", "KA22", "KA30"),
    },
    "inner_ring_fault": {
        "label": 2,
        "bearings": ("KI04", "KI14", "KI16", "KI18", "KI21"),
    },
}
SPLIT_NAMES = ("train", "val", "test")
Y_CHANNELS = (
    "force", "phase_current_1", "phase_current_2", "speed",
    "temp_2_bearing_module", "torque", "vibration_1",
)


def build_cv_folds():
    """Return five deterministic 3/1/1 bearing-level folds."""
    folds = []
    for fold_index in range(5):
        splits = {split_name: {} for split_name in SPLIT_NAMES}
        for class_name, config in CLASS_BEARINGS.items():
            bearings = config["bearings"]
            test_bearing = bearings[fold_index]
            val_bearing = bearings[(fold_index + 1) % len(bearings)]
            splits["test"][class_name] = [test_bearing]
            splits["val"][class_name] = [val_bearing]
            splits["train"][class_name] = [
                bearing for bearing in bearings
                if bearing not in {test_bearing, val_bearing}
            ]
        folds.append({"fold": fold_index, "splits": splits})
    return folds


def _validate_mat_identity(path, bearing):
    parts = path.stem.split("_")
    if len(parts) < 5 or parts[-2] != bearing:
        raise ValueError(f"MAT filename does not match bearing {bearing}: {path}")
    variables = [name for name, _shape, _dtype in whosmat(path)]
    if variables != [path.stem]:
        raise ValueError(
            f"MAT top-level variable must be {path.stem!r}, got {variables}: {path}"
        )


def validate_source_folders(raw_dir):
    """Validate the exact 15 requested source folders and their MAT identity."""
    sources = {}
    for class_name, config in CLASS_BEARINGS.items():
        for bearing in config["bearings"]:
            folder = raw_dir / bearing
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing source folder for {class_name}: {folder}")
            files = sorted(folder.glob("*.mat"))
            if not files:
                raise FileNotFoundError(f"No MAT files in source folder for {class_name}: {folder}")
            for path in files:
                _validate_mat_identity(path, bearing)
            sources[bearing] = {
                "class_name": class_name,
                "label": config["label"],
                "folder": folder,
                "files": files,
            }
    return sources


def read_y_channels(path):
    """Return all Y signals, indexed by their recorded channel names."""
    record_data = loadmat(path, simplify_cells=True)
    variables = [name for name in record_data if not name.startswith("__")]
    if variables != [path.stem]:
        raise ValueError(
            f"MAT top-level variable must be {path.stem!r}, got {variables}: {path}"
        )
    record = record_data[path.stem]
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
        starts = np.arange(0, reference_length - window_size + 1, window_size, dtype=np.int64)
        tail_start = reference_length - window_size
        if starts[-1] != tail_start:
            starts = np.append(starts, tail_start)
    else:
        starts = np.linspace(0, reference_length - window_size, count, dtype=np.int64)

    windows = np.empty((len(starts), len(Y_CHANNELS), window_size), dtype=np.float32)
    for channel_index, channel_name in enumerate(Y_CHANNELS):
        signal = channels[channel_name]
        signal = (signal - signal.mean()) / max(float(signal.std()), 1e-6)
        source_axis = np.arange(len(signal), dtype=np.float64)
        scale = (len(signal) - 1) / (reference_length - 1)
        for window_index, start in enumerate(starts):
            target_axis = (start + np.arange(window_size)) * scale
            windows[window_index, channel_index] = np.interp(target_axis, source_axis, signal)
    return windows


def bearing_windows(files, window_size, windows_per_file):
    return np.concatenate([
        file_windows(path, window_size, windows_per_file) for path in files
    ])


def save_bearing_cache(output_dir, bearing, windows):
    """Atomically save one bearing cache and return its final path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{bearing}.npy"
    temporary_path = output_dir / f"{bearing}.tmp.npy"
    np.save(temporary_path, windows, allow_pickle=False)
    temporary_path.replace(output_path)
    return output_path


def write_manifest(output_dir, manifest):
    manifest_path = output_dir / "manifest.json"
    temporary_path = output_dir / "manifest.tmp.json"
    temporary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_path.replace(manifest_path)
    return manifest_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/Paderborn/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/Paderborn/real_cv"))
    parser.add_argument("--window-size", type=int, default=4096)
    parser.add_argument(
        "--windows-per-file", type=int, default=0,
        help="Windows per recording; use 0 to cover every point (default).",
    )
    args = parser.parse_args()
    if args.window_size <= 0 or args.windows_per_file < 0:
        raise ValueError("window-size must be positive and windows-per-file cannot be negative")

    sources = validate_source_folders(args.raw_dir)
    manifest = {
        "format_version": 1,
        "split_strategy": "five_fold_cyclic_bearing_level_real_damage",
        "window_size": args.window_size,
        "windows_per_file": args.windows_per_file,
        "channels": list(Y_CHANNELS),
        "normalization": "per_recording_per_channel_zscore",
        "reference_channel": "vibration_1",
        "classes": CLASS_BEARINGS,
        "excluded_bearings": [
            "K006",
            "KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09",
            "KI01", "KI03", "KI05", "KI07", "KI08", "KI17",
            "KB23", "KB24", "KB27",
        ],
        "bearings": {},
        "folds": build_cv_folds(),
    }

    for bearing, source in sources.items():
        windows = bearing_windows(source["files"], args.window_size, args.windows_per_file)
        cache_path = save_bearing_cache(args.output_dir, bearing, windows)
        manifest["bearings"][bearing] = {
            "class_name": source["class_name"],
            "label": source["label"],
            "cache_file": cache_path.name,
            "window_count": len(windows),
            "mat_files": [str(path.relative_to(args.raw_dir)) for path in source["files"]],
        }
        print(f"{bearing}: {windows.shape}, label={source['label']}")

    manifest_path = write_manifest(args.output_dir, manifest)
    print(f"Saved: {manifest_path}")


if __name__ == "__main__":
    main()
