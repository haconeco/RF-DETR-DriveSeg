# Limitations and Constraints

## 1. Hardware & Memory
- **Batch Size**: Due to the high memory footprint of the DINOv2 backbone combined with the Deformable DETR decoder and Segmentation Head, the **Batch Size must be set to 1** on consumer-grade GPUs (e.g., NVIDIA RTX 3090/4090 with 24GB VRAM). Increasing this may lead to CUDA Out-Of-Memory (OOM) errors.
- **Fragmentation**: Large memory allocations can cause fragmentation. It is recommended to use `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512` (automatically handled in `run_training.ps1`) to alleviate this.

## 2. Model Configuration
- **Resolution**: The DINOv2 implementation with Windowed Attention requires the input image resolution to be divisible by `patch_size * num_windows`.
    - With `patch_size=14` and `num_windows=4`, the resolution must be divisible by **56**.
    - The default resolution is set to **672** (672 % 56 == 0).
    - Setting strict 640x640 will cause runtime assertion errors unless padding logic (`square_resize_div_64`) is forcefully enabled and correctly aligned.
- **Backbone**: The codebase is configured for `dinov2_small`. Changing to larger backbones (`base`, `large`) will significantly increase memory usage and likely require multi-GPU setups.

## 3. Dataset Structure
- **Splits**: When using `--dataset_file roboflow`, the code expects physically existing directories for `train`, `valid`, and `test` inside `data/images/`.
    - Even if you only intend to validate, a `test` folder (containing an `_annotations.coco.json`) must exist.
    - If your dataset export lacks a test split, you must duplicate the `valid` folder to `test` to satisfy the data loader.
