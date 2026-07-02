from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import h5py
import numpy as np
from tqdm import tqdm

KNOWN_CHANNEL_COUNTS = {28, 45, 60, 62}


def as_channel_first_batch(array: np.ndarray) -> np.ndarray:
    """Return array as [N,C,D,H,W].

    Accepted input shapes:
    - [C,D,H,W]
    - [D,H,W,C]
    - [N,C,D,H,W]
    - [N,D,H,W,C]
    """
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 4:
        if array.shape[0] in KNOWN_CHANNEL_COUNTS:
            return array[None, ...]
        if array.shape[-1] in KNOWN_CHANNEL_COUNTS:
            return np.transpose(array, (3, 0, 1, 2))[None, ...]
    if array.ndim == 5:
        if array.shape[1] in KNOWN_CHANNEL_COUNTS:
            return array
        if array.shape[-1] in KNOWN_CHANNEL_COUNTS:
            return np.transpose(array, (0, 4, 1, 2, 3))
    raise ValueError(
        "Unsupported npy shape. Expected [C,D,H,W], [D,H,W,C], [N,C,D,H,W], or [N,D,H,W,C]; "
        f"got {array.shape}."
    )


def pair_files(input_dir: str | Path, target_dir: str | Path) -> List[Tuple[Path, Path]]:
    input_dir = Path(input_dir)
    target_dir = Path(target_dir)
    input_files = {p.name: p for p in input_dir.glob("*.npy")}
    target_files = {p.name: p for p in target_dir.glob("*.npy")}
    names = sorted(set(input_files) & set(target_files))
    if not names:
        raise FileNotFoundError("No paired .npy files with identical names were found.")
    return [(input_files[name], target_files[name]) for name in names]


def append_to_hdf5(dataset: h5py.Dataset, start: int, values: np.ndarray) -> None:
    end = start + values.shape[0]
    dataset.resize(end, axis=0)
    dataset[start:end] = values


def create_hdf5(
    pairs: Sequence[Tuple[Path, Path]],
    output_h5: str | Path,
    compression: str | None = "gzip",
    compression_level: int = 4,
) -> None:
    output_h5 = Path(output_h5)
    output_h5.parent.mkdir(parents=True, exist_ok=True)

    first_x = as_channel_first_batch(np.load(pairs[0][0], allow_pickle=False))
    first_y = as_channel_first_batch(np.load(pairs[0][1], allow_pickle=False))
    if first_x.shape[1:] != first_y.shape[1:]:
        raise ValueError(f"First pair shape mismatch: {first_x.shape} vs {first_y.shape}")
    sample_shape = first_x.shape[1:]
    chunks = (min(1024, max(1, first_x.shape[0])), *sample_shape)

    kwargs = {}
    if compression:
        kwargs.update(compression=compression, compression_opts=compression_level)

    total = 0
    failed = 0
    with h5py.File(output_h5, "w") as f:
        inputs_ds = f.create_dataset(
            "inputs",
            shape=(0, *sample_shape),
            maxshape=(None, *sample_shape),
            dtype="float32",
            chunks=chunks,
            **kwargs,
        )
        targets_ds = f.create_dataset(
            "targets",
            shape=(0, *sample_shape),
            maxshape=(None, *sample_shape),
            dtype="float32",
            chunks=chunks,
            **kwargs,
        )

        for input_path, target_path in tqdm(pairs, desc="Writing HDF5", unit="file"):
            try:
                x = as_channel_first_batch(np.load(input_path, allow_pickle=False))
                y = as_channel_first_batch(np.load(target_path, allow_pickle=False))
                if x.shape != y.shape:
                    raise ValueError(f"shape mismatch {x.shape} vs {y.shape}")
                if x.shape[1:] != sample_shape:
                    raise ValueError(f"sample shape {x.shape[1:]} differs from expected {sample_shape}")
                append_to_hdf5(inputs_ds, total, x)
                append_to_hdf5(targets_ds, total, y)
                total += x.shape[0]
            except Exception as exc:
                failed += 1
                print(f"Skip pair {input_path.name}: {exc}")

        f.attrs["layout"] = "N,C,D,H,W"
        f.attrs["num_coeffs"] = sample_shape[0]
        f.attrs["patch_size"] = sample_shape[1:]
        f.attrs["total_samples"] = total
        f.attrs["failed_files"] = failed
        f.attrs["description"] = "AdaSH-Net paired FOD/TOD patch dataset"

    print(f"Saved {total:,} samples to {output_h5}. Failed files: {failed}")


def verify_hdf5(h5_path: str | Path, samples: int = 5) -> None:
    with h5py.File(h5_path, "r") as f:
        print("inputs :", f["inputs"].shape, f["inputs"].dtype)
        print("targets:", f["targets"].shape, f["targets"].dtype)
        print("attrs  :", dict(f.attrs))
        n = min(samples, f["inputs"].shape[0])
        for idx in range(n):
            x = f["inputs"][idx]
            y = f["targets"][idx]
            print(
                f"sample {idx}: input min/max=({x.min():.4g},{x.max():.4g}), "
                f"target min/max=({y.min():.4g},{y.max():.4g})"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert MATLAB/Python .npy patches to HDF5.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input_npy", help="Single input .npy file; requires --target_npy")
    mode.add_argument("--input_patch_dir", help="Directory of input .npy patches; requires --target_patch_dir")
    parser.add_argument("--target_npy", help="Single target .npy file")
    parser.add_argument("--target_patch_dir", help="Directory of target .npy patches")
    parser.add_argument("--output_h5", required=True)
    parser.add_argument("--compression", default="gzip", choices=["gzip", "none"])
    parser.add_argument("--compression_level", type=int, default=4)
    parser.add_argument("--no_verify", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_npy:
        if not args.target_npy:
            raise ValueError("--target_npy is required when --input_npy is used.")
        pairs = [(Path(args.input_npy), Path(args.target_npy))]
    else:
        if not args.target_patch_dir:
            raise ValueError("--target_patch_dir is required when --input_patch_dir is used.")
        pairs = pair_files(args.input_patch_dir, args.target_patch_dir)

    compression = None if args.compression == "none" else args.compression
    create_hdf5(pairs, args.output_h5, compression=compression, compression_level=args.compression_level)
    if not args.no_verify:
        verify_hdf5(args.output_h5)


if __name__ == "__main__":
    main()
