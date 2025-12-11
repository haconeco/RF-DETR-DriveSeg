# Modification History

This document records the changes made to the `rf-detr` codebase to enable training on the DriveSeg (RLMD) dataset with DINOv2.

## Codebase Fixes

### 1. `rfdetr/main.py`
- **Execution Flow**: Moved the `if __name__ == '__main__':` block to the end of the file and encapsulated logic in a `main()` function to prevent `NameError` and potential scope issues.
- **Missing Arguments**: Injected several arguments required by `lwdetr.py` but missing from the `argparse` definition:
    - `patch_size` (Default: 14)
    - `num_windows` (Default: 4)
    - `positional_encoding_size` (Default: 37)
    - `mask_downsample_ratio` (Default: 1)
    - `mask_ce_loss_coef` (Default: 1.0)
    - `mask_dice_loss_coef` (Default: 1.0)
    - `mask_point_sample_ratio` (Default: 16)
    - `segmentation_head` (Action: `store_true`)
    - `class_names` (Default: `None`)
    - `square_resize_div_64` (Action: `store_true`)
- **DINOv2 Configuration Update**: Updated default values to match DINOv2 Small requirements:
    - `encoder`: Changed from invalid `vit_tiny` to `dinov2_small`.
    - `out_feature_indexes`: Changed from `[-1]` to `[11]` (valid layer index).
    - `projector_scale`: Changed from string `'P4'` to list `['P4']` to fix assertion error in `backbone.py`.
    - `resolution`: Changed from `640` to `672` to satisfy divisibility by 56 (Patch Size 14 * Window Size 4).
- **Help Text Fix**: Corrected the help string for `group_detr`.

### 2. `rfdetr/datasets/coco.py`
- **Test Split Support**: Added a `test` case to `make_coco_transforms` (mirroring `val` logic) to prevent `ValueError: unknown test` when loading the dataset.

## Script Updates

### `run_training.ps1`
- **Memory Management**: Set `batch_size` to `1` and added environment variable `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512` to mitigate CUDA Out-Of-Memory (OOM) errors and fragmentation.
- **Flags**: Added `--segmentation_head` to enable the segmentation branch and `--square_resize_div_64` to enforce input dimensions compatible with Windowed Attention.
