#!/bin/bash

# Check if patches directory exists
if [ ! -d "patches" ]; then
    echo "Error: patches directory not found. Please ensure patches/rfdetr/main.py and patches/rfdetr/datasets/coco.py exist."
    exit 1
fi

# Run RF-DETR training in Docker container
# Assumes current directory is project root and image 'rf-detr-driveseg' is built
# Mounts patches over the submodule files
docker run --gpus all \
    --dns 8.8.8.8 \
    --ipc=host \
    --env PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512 \
    -v $(pwd):/app \
    -v $(pwd)/patches/rfdetr/main.py:/app/rf-detr/rfdetr/main.py \
    -v $(pwd)/patches/rfdetr/datasets/coco.py:/app/rf-detr/rfdetr/datasets/coco.py \
    -w /app \
    rf-detr-driveseg \
    bash entrypoint.sh python -m rfdetr.main \
    --dataset_file roboflow \
    --dataset_dir /app/data/images \
    --output_dir output/train_run \
    --epochs 25 \
    --batch_size 1 \
    --segmentation_head \
    --square_resize_div_64
