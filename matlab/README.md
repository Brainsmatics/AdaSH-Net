# MATLAB utilities

## Patch generation

Use `patch_generation/extract_training_patches_7x7x7.m` to create paired CSD-FOD and TOD patch arrays.

Required external MATLAB functions:

- `load_untouch_nii` from the NIfTI toolbox
- `writeNPY` from npy-matlab

## Tracing preprocessing

- `preprocessing/tracing/batch_json_to_tck.m`: batch wrapper for Allen/AMBCA JSON streamlines.
- `preprocessing/tracing/parse_json_to_streamlines.m`: JSON parser and coordinate conversion used by the wrapper.
- `preprocessing/tracing/batch_swc_to_tck.m`: batch wrapper for SWC reconstructions.
- `preprocessing/tracing/swc_to_tck.m`: generic edge-based SWC-to-TCK converter.

Before running conversion scripts, add helper paths:

```matlab
addpath(genpath('matlab/utils/mrtrix'));
addpath(genpath('matlab/preprocessing/tracing'));
```

Coordinate transforms are project-specific. Verify axis order, scale and origin before using converted TCK files for atlas/MRI-space analysis.
