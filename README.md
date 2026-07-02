# AdaSH-Net

AdaSH-Net is a spherical-harmonic-order-aware network for optimizing mouse-brain CSD-FODs using mesoscopic tracing-orientation references. The repository is organized around the actual processing pipeline:

1. MATLAB preprocessing converts tracing files and extracts paired 7x7x7 FOD/TOD patches.
2. Python converts the paired `.npy` patch arrays into HDF5.
3. PyTorch trains AdaSH-Net with ordinary MSE loss.
4. Sliding-window inference writes an optimized whole-brain FOD NIfTI using overlapping center-crop averaging.

## Repository layout

```text
src/adash_net/
  models/adash_net.py              # SH-order-aware AdaSH-Net model
  data/npy_patches_to_hdf5.py      # .npy patch arrays/directories -> HDF5
  training/train_adashnet.py       # PyTorch training, ordinary MSE
  training/losses.py               # MSE loss wrapper
  inference/infer_whole_brain.py   # whole-brain overlapping center-crop inference
matlab/
  patch_generation/                # CSD-FOD / TOD patch extraction
  preprocessing/tracing/           # JSON/SWC -> TCK utilities
  utils/mrtrix/                    # MRtrix TCK read/write helpers
  legacy/                          # older utilities kept for reference
paper/AdaSH-Net_preprint.pdf
```

## Installation

```bash
conda create -n adashnet python=3.10 -y
conda activate adashnet
pip install -r requirements.txt
pip install -e .
```

MATLAB preprocessing additionally requires:

- NIfTI toolbox (`load_untouch_nii`)
- npy-matlab (`writeNPY`)
- MATLAB Parallel Computing Toolbox only if you enable parallel loops
- MRtrix3/ANTs for external tractography and registration steps outside this codebase

## Data preparation

### 1. Extract 7x7x7 training patches in MATLAB

Edit the user configuration block in:

```text
matlab/patch_generation/extract_training_patches_7x7x7.m
```

Expected output layout is channel-first PyTorch format:

```text
input_patches_7x7x7.npy   # [N, 28, 7, 7, 7]
target_patches_7x7x7.npy  # [N, 28, 7, 7, 7]
```

### 2. Convert `.npy` patches to HDF5

Single input/target arrays:

```bash
python -m adash_net.data.npy_patches_to_hdf5 \
  --input_npy input_patches_7x7x7.npy \
  --target_npy target_patches_7x7x7.npy \
  --output_h5 data/adash_train_7x7x7.h5
```

Directories of paired patch files with identical filenames:

```bash
python -m adash_net.data.npy_patches_to_hdf5 \
  --input_patch_dir patches/csd \
  --target_patch_dir patches/tod \
  --output_h5 data/adash_train_7x7x7.h5
```

The HDF5 file contains:

```text
inputs   # [N, 28, 7, 7, 7]
targets  # [N, 28, 7, 7, 7]
```

## Training

```bash
python -m adash_net.training.train_adashnet \
  --h5_path data/adash_train_7x7x7.h5 \
  --save_dir checkpoints/adashnet \
  --batch_size 1024 \
  --epochs 150 \
  --lr 1e-4 \
  --min_lr 1e-6 \
  --val_ratio 0.1 \
  --patience 10
```

The training objective is ordinary mean squared error over all 28 SH coefficients and all voxels in the predicted patch.

## Whole-brain inference

```bash
python -m adash_net.inference.infer_whole_brain \
  --ckpt checkpoints/adashnet/adashnet_best.pth \
  --input_nii path/to/wm_fod_norm.nii.gz \
  --mask_nii path/to/dwi_mask1.nii.gz \
  --output_nii outputs/adashnet_optimized_fod.nii.gz \
  --patch_size 7 \
  --crop_size 3 \
  --stride 1 \
  --batch_size 512
```

Default inference uses 7x7x7 patches, keeps only the central 3x3x3 prediction, and averages overlapping predictions.

## File-name mapping

See `docs/file_mapping.md` for the mapping from the original uploaded files to the cleaned repository names.

## Notes

- Raw data, checkpoints, generated HDF5 files and NIfTI outputs are intentionally ignored by Git.
- The SWC-to-TCK converter provided here is a generic edge-based converter. Verify coordinate transforms before anatomical analysis.
- The included MRtrix TCK helper functions retain their original MRtrix MPL-2.0 headers.
