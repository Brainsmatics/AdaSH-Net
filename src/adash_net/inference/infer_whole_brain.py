from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm

from adash_net.models import AdaSHNet, SH_ORDER_SPLITS


def torch_load_checkpoint(path: str | Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return torch.load(path, map_location=device)


def load_model(checkpoint_path: str | Path, device: torch.device) -> AdaSHNet:
    checkpoint = torch_load_checkpoint(checkpoint_path, device)
    cfg = checkpoint.get("cfg", {})
    model = AdaSHNet(
        in_channels=int(cfg.get("in_channels", 28)),
        out_channels=int(cfg.get("in_channels", 28)),
        base_channels=int(cfg.get("base_channels", 64)),
        sh_order_splits=tuple(cfg.get("sh_order_splits", SH_ORDER_SPLITS)),
    ).to(device)
    missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if missing:
        print(f"Missing checkpoint keys: {missing}")
    if unexpected:
        print(f"Unexpected checkpoint keys ignored: {unexpected}")
    model.eval()
    return model


def compute_padding(volume_shape: Tuple[int, int, int], patch_size: int, crop_size: int, stride: int):
    offset = (patch_size - crop_size) // 2
    pad_width = []
    for dim in volume_shape:
        core = dim + 2 * offset
        extra = (stride - ((core - patch_size) % stride)) % stride
        pad_width.append((offset, offset + extra))
    return pad_width, offset


@torch.no_grad()
def sliding_window_predict(
    model: AdaSHNet,
    data: np.ndarray,
    device: torch.device,
    mask: Optional[np.ndarray] = None,
    patch_size: int = 7,
    crop_size: int = 3,
    stride: int = 1,
    batch_size: int = 512,
) -> np.ndarray:
    if data.ndim != 4:
        raise ValueError(f"Expected data shape [X,Y,Z,C], got {data.shape}")
    x_size, y_size, z_size, channels = data.shape
    if channels != model.in_channels:
        raise ValueError(f"Input channels {channels} do not match model.in_channels {model.in_channels}")
    if crop_size > patch_size or (patch_size - crop_size) % 2 != 0:
        raise ValueError("crop_size must be <= patch_size and centered in the patch.")

    pad_xyz, offset = compute_padding((x_size, y_size, z_size), patch_size, crop_size, stride)
    padded = np.pad(data, [*pad_xyz, (0, 0)], mode="constant")
    mask_padded = None if mask is None else np.pad(mask.astype(bool), pad_xyz, mode="constant")

    xp, yp, zp, _ = padded.shape
    out = np.zeros_like(padded, dtype=np.float32)
    weight = np.zeros((xp, yp, zp), dtype=np.float32)

    batch_patches = []
    batch_coords = []
    crop_start = offset
    crop_end = offset + crop_size

    def flush() -> None:
        nonlocal batch_patches, batch_coords
        if not batch_patches:
            return
        batch = np.stack(batch_patches, axis=0).astype(np.float32)  # [B,C,D,H,W]
        tensor = torch.from_numpy(batch).to(device)
        prediction = model(tensor).detach().cpu().numpy()  # [B,C,D,H,W]
        prediction = np.transpose(prediction, (0, 2, 3, 4, 1))  # [B,D,H,W,C]

        for idx, (xi, yi, zi) in enumerate(batch_coords):
            if crop_size == patch_size:
                out[xi:xi + patch_size, yi:yi + patch_size, zi:zi + patch_size] += prediction[idx]
                weight[xi:xi + patch_size, yi:yi + patch_size, zi:zi + patch_size] += 1.0
            else:
                pred_crop = prediction[idx, crop_start:crop_end, crop_start:crop_end, crop_start:crop_end]
                out[
                    xi + crop_start:xi + crop_end,
                    yi + crop_start:yi + crop_end,
                    zi + crop_start:zi + crop_end,
                ] += pred_crop
                weight[
                    xi + crop_start:xi + crop_end,
                    yi + crop_start:yi + crop_end,
                    zi + crop_start:zi + crop_end,
                ] += 1.0
        batch_patches = []
        batch_coords = []

    total = ((xp - patch_size) // stride + 1) * ((yp - patch_size) // stride + 1) * ((zp - patch_size) // stride + 1)
    with tqdm(total=total, desc="Sliding-window inference", unit="patch") as pbar:
        for xi in range(0, xp - patch_size + 1, stride):
            for yi in range(0, yp - patch_size + 1, stride):
                for zi in range(0, zp - patch_size + 1, stride):
                    if mask_padded is not None and not mask_padded[xi:xi + patch_size, yi:yi + patch_size, zi:zi + patch_size].any():
                        pbar.update(1)
                        continue
                    patch = padded[xi:xi + patch_size, yi:yi + patch_size, zi:zi + patch_size]
                    batch_patches.append(np.transpose(patch, (3, 0, 1, 2)))
                    batch_coords.append((xi, yi, zi))
                    if len(batch_patches) >= batch_size:
                        flush()
                    pbar.update(1)
        flush()

    weight[weight == 0] = 1.0
    out = out / weight[..., None]
    px, py, pz = [p[0] for p in pad_xyz]
    result = out[px:px + x_size, py:py + y_size, pz:pz + z_size]
    if mask is not None:
        result[~mask.astype(bool)] = 0.0
    return result.astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whole-brain AdaSH-Net inference with overlapping center crop.")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path, e.g. adashnet_best.pth")
    parser.add_argument("--input_nii", required=True, help="Input CSD-FOD NIfTI, shape [X,Y,Z,28]")
    parser.add_argument("--output_nii", required=True, help="Output optimized FOD NIfTI")
    parser.add_argument("--mask_nii", default=None, help="Optional brain mask NIfTI")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--patch_size", type=int, default=7)
    parser.add_argument("--crop_size", type=int, default=3)
    parser.add_argument("--stride", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)

    image = nib.load(args.input_nii)
    data = image.get_fdata(dtype=np.float32)
    mask = None
    if args.mask_nii:
        mask_data = nib.load(args.mask_nii).get_fdata(dtype=np.float32)
        if mask_data.ndim == 4:
            mask_data = mask_data[..., 0]
        mask = mask_data > 0.5
        data[~mask] = 0.0

    prediction = sliding_window_predict(
        model=model,
        data=data,
        device=device,
        mask=mask,
        patch_size=args.patch_size,
        crop_size=args.crop_size,
        stride=args.stride,
        batch_size=args.batch_size,
    )
    output_path = Path(args.output_nii)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(prediction, image.affine, image.header), output_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
