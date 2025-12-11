# RF-DETR-DriveSeg

This project applies [RF-DETR](https://github.com/roboflow/rf-detr) for semantic segmentation on driving data using the [RLMD dataset](https://github.com/stu9113611/RLMD).

## Prerequisites

- Docker with NVIDIA Container Toolkit support
- NVIDIA GPU
- [uv](https://github.com/astral-sh/uv) (for local dependency management)

## Setup

1.  **Clone the RF-DETR repository**
    The project expects the `rf-detr` repository to be present.
    ```bash
    git clone https://github.com/roboflow/rf-detr
    ```

2.  **Initialize Environment**
    This project uses `uv` for dependency management.
    ```bash
    uv sync
    ```

3.  **Build the Docker image**
    This ensures all dependencies and local changes are included.
    ```bash
    docker build -t rf-detr-driveseg .
    ```

4.  **Download the Dataset**
    We use `gdown` to download the RLMD dataset from Google Drive.
    ```bash
    # Run locally with uv
    uv run download_data.py
    
    # OR with Docker
    docker run --rm -v $(pwd):/app rf-detr-driveseg uv run download_data.py
    ```

## Training

To start training RF-DETR on the RLMD dataset, use the provided PowerShell script. This script handles the Docker container launch, GPU access, and memory configuration.

```powershell
./run_training.ps1
```

**What this script does:**
1.  Mounts the current directory to `/app` in the container.
2.  Sets `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512` to prevent memory fragmentation.
3.  Runs `python -m rfdetr.main` with the following key arguments:
    - `--dataset_file roboflow`: Loads dataset from `data/images/{train,valid,test}`.
    - `--batch_size 1`: Prevents OOM on consumer GPUs.
    - `--segmentation_head`: Enables instance segmentation.
    - `--square_resize_div_64`: Resizes input to 672x672 (compatible with DINOv2 Windowed Attention).

For a detailed log of changes made to the codebase, see [HISTORY.md](HISTORY.md).
For known limitations and constraints, see [LIMITATION.md](LIMITATION.md).

## Directory Structure

- `rf-detr/`: The RF-DETR codebase (modified).
- `data/`: Contains the RLMD dataset in Roboflow/COCO format.
- `output/`: Directory where training logs and weights are saved.
- `download_data.py`: Script to download and prepare the dataset.
- `Dockerfile`: Environment definition.
- `HISTORY.md`: Record of code modifications.
- `LIMITATION.md`: Operational constraints.
