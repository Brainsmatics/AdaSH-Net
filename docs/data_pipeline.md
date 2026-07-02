# Pipeline summary

## Functional grouping

### Preprocessing and patch construction

- `matlab/preprocessing/tracing/`: tracing-format conversion utilities.
- `matlab/patch_generation/`: paired CSD-FOD / reference-TOD patch generation.
- `src/adash_net/data/`: Python-side HDF5 construction.

### Model and training

- `src/adash_net/models/adash_net.py`: SH-order-aware encoder, residual U-Net backbone and order-specific decoder.
- `src/adash_net/training/train_adashnet.py`: training loop, validation split, AdamW, cosine annealing and early stopping.
- `src/adash_net/training/losses.py`: ordinary MSE patch loss.

### Inference

- `src/adash_net/inference/infer_whole_brain.py`: whole-brain sliding-window prediction, central crop and overlap averaging.

## Expected tensor conventions

- NIfTI input: `[X, Y, Z, C]`, where `C=28` for lmax=6 even SH coefficients.
- Training HDF5: `[N, C, D, H, W]`.
- Default patch size: `D=H=W=7`.
- Default inference crop: `3x3x3`, stride `1`.

## Loss convention

The cleaned code uses ordinary MSE:

```python
loss = F.mse_loss(model(inputs), targets, reduction="mean")
```

No ACC loss, SH-order weighting loss or flow-matching ODE loss is used in the default training path.
