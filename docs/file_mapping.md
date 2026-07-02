# File-name mapping

| Original file | New location/name | Purpose |
|---|---|---|
| `flownet.py` | `src/adash_net/models/adash_net.py` | Final AdaSH-Net model. The old `FlowNet` name is kept as an alias for checkpoint compatibility. |
| `loss.py` / weighted `flownet_loss` | `src/adash_net/training/losses.py` | Replaced by ordinary MSE loss. |
| `train.py` | `src/adash_net/training/train_adashnet.py` | Clean training entry point; removes weighted SH loss logging and uses MSE. |
| `inference.py` | `src/adash_net/inference/infer_whole_brain.py` | Clean whole-brain inference; direct model prediction with overlapping center crop. |
| `shu.py` | `src/adash_net/data/npy_patches_to_hdf5.py` | Renamed and generalized `.npy` -> HDF5 converter. |
| `generate_xin7_7_7.m` | `matlab/patch_generation/extract_training_patches_7x7x7.m` | Training patch extraction. |
| `parse_json_to_streamlines.m` | `matlab/preprocessing/tracing/parse_json_to_streamlines.m` | JSON streamline parsing and TCK writing. |
| `json2tck_each.m` | `matlab/preprocessing/tracing/batch_json_to_tck.m` | Batch JSON-to-TCK wrapper. |
| `swc2tck_each.m` | `matlab/preprocessing/tracing/batch_swc_to_tck.m` | Batch SWC-to-TCK wrapper. |
| `read_swc.m` | `matlab/preprocessing/tracing/read_swc.m` | SWC reader. |
| `read_mrtrix_tracks.m` | `matlab/utils/mrtrix/read_mrtrix_tracks.m` | MRtrix TCK reader. |
| `write_mrtrix_tracks.m` | `matlab/utils/mrtrix/write_mrtrix_tracks.m` | MRtrix TCK writer. |
| `add_field.m` | `matlab/utils/mrtrix/add_field.m` | MRtrix header helper. |
| `generate_test.m` | `matlab/legacy/extract_raw_dwi_test_patches_legacy.m` | Older raw-DWI patch-generation utility; not required by current FOD-to-FOD inference. |
| `net.py` | `docs/network_with_spatial_attention_legacy.py` | Older network variant kept for reference, not used by the default pipeline. |
| `.idea/`, `.DS_Store`, `__MACOSX/` | removed | IDE/OS metadata removed. |
