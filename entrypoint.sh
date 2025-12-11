#!/bin/bash
set -e

echo "Installing/Verifying dependencies..."
export PYTHONPATH=$PYTHONPATH:/app/rf-detr
uv pip install --system \
    gdown \
    opencv-python \
    scipy \
    timm \
    einops \
    pycocotools \
    ultralytics \
    fairscale \
    tqdm \
    "numpy<2" \
    accelerate \
    "transformers==4.37.2" \
    "peft==0.10.0" \
    ninja \
    pandas \
    pylabel \
    polygraphy \
    open_clip_torch \
    rf100vl \
    pydantic \
    supervision \
    matplotlib \
    roboflow

echo "Dependencies ready."
exec "$@"
