# VGN: Value-Guided Navigation from RGB for Generalizable Robot Planning

## Overview

> Coming soon.

---

## Installation (Training)

### Clone Repository

```bash
git clone --recursive https://github.com/Masrur02/VGN.git

cd VGN
```

### Create Environment

```bash
conda create -n vgn python=3.10 -y

conda activate vgn
```

### Install PyTorch

```bash
pip install \
torch==2.5.1 \
torchvision==0.20.1 \
torchaudio==2.5.1 \
--index-url https://download.pytorch.org/whl/cu121
```

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Install Segment Anything

```bash
cd third_party/Grounded-Segment-Anything/segment_anything

pip install -e .
```

### Install GroundingDINO

GroundingDINO requires compiling custom CUDA operators. The repository has been tested with **PyTorch 2.5.1 + CUDA 12.1**.

```bash
cd ../GroundingDINO

pip install -e . --no-build-isolation -v
```

> **Note:** If the build process installs a different PyTorch version or the CUDA extension fails to compile, edit `pyproject.toml` and set:
>
> ```toml
> [build-system]
> requires = [
>   "setuptools",
>   "wheel",
>   "torch==2.5.1"
> ]
> ```
>
> Then rerun:
>
> ```bash
> pip install -e . --no-build-isolation -v
> ```



## Foundation Model Checkpoints


Download the following checkpoints:

| Checkpoint | Description | Download |
|------------|-------------|----------|
| `groundingdino_swint_ogc.pth` | GroundingDINO Swin-T OGC | [Download](https://drive.google.com/file/d/1IRDykVmLKEBvlOgFhzsOPUkIch81vVnJ/view?usp=drive_link) |
| `sam_vit_h_4b8939.pth` | Segment Anything ViT-H | [Download](https://drive.google.com/file/d/1E4Dc4i4URwtQ_OWZoUUZrIJQH3luywr1/view?usp=drive_link) |
| `loftup_dinov2s.bin` | LoftUp DINOv2-S Weights | [Download](https://drive.google.com/file/d/1fv7MehHHU9smrxpcdz-hCfF0ffI8gp7G/view?usp=drive_link) |
| `vgn_latest_rugd.pth` | Trained VGN Model on RUGD  | [Download](https://drive.google.com/file/d/1ynbV_mK-FwXh240HoddhOyMPT9tpJAxM/view?usp=drive_link) |
| `vgn_latest_rellis.pth` | Trained VGN Model on Rellis  | [Download](https://drive.google.com/file/d/1-cBhbHXvgCpaD7Ms1ONYHV-qfNeJkK-a/view?usp=sharing) |
| `vgn_latest_cityscapes.pth` | Trained VGN Model on Rellis  | [Download](https://drive.google.com/file/d/1yDeYNHgMQymFz3F_5Pu79jmwe3RuRtAq/view?usp=drive_link) |


Place the downloaded files inside:

```text
checkpoints/
├── groundingdino_swint_ogc.pth
├── sam_vit_h_4b8939.pth
├── loftup_dinov2s.bin
└── vgn_latest_rugd.pth
└── vgn_latest_rellis.pth
└── vgn_latest_cityscapes.pth
```

### Usage

| File | Required For |
|--------|--------------|
| `groundingdino_swint_ogc.pth` | Teacher generation |
| `sam_vit_h_4b8939.pth` | Teacher generation |
| `loftup_dinov2s.bin` | Student training |
| `vgn_latest_rugd.pth` | ROS deployment / inference |
| `vgn_latest_rellis.pth` | ROS deployment / inference |
| `vgn_latest_cityscapes.pth` | ROS deployment / inference |

## Training

### Setup Environment Variables

From the repository root:

```bash
source setup_vgn.sh
```

### Train VGN

Experiments are configured using YAML files in `training/VGN/config/exp/`.

```bash
cd training/VGN

python3 train.py \
--exp <experiment_name>
```

For example:

```bash
python3 train.py \
--exp rugd2rellis
```

The experiment name follows the `<train_dataset>2<validation_dataset>` convention (e.g., `rugd2rugd`, `rugd2rellis`, `rellis2goose`). To use a different train/validation pair, select the corresponding YAML configuration from `config/exp/`.

---

## Cross-Dataset Evaluation

Use `evaluation.py` to evaluate a trained checkpoint on a target dataset.

```bash
cd training

python3 -m VGN.evaluation \
--exp <experiment_name> \
--ckpt <checkpoint_path> \
--val-dir <validation_dataset_path>
```

For example:

```bash
python3 -m VGN.evaluation \
--exp rellis2cityscapes \
--ckpt ../checkpoints/vgn_latest_rellis.pth \
--val-dir VGN/Dataset/cityscapes/val
```

The evaluation results and metrics are automatically saved to the corresponding experiment output directory.

## ROS1 Close-Loop Simulation Experiments

For performing the close loop experiments and evaluation see:

➡️ **[ROS1 Simulation Guide](ROS1_Simulation.md)**


## ROS2 Deployment

For Unitree Go2 deployment, see:

➡️ **[ROS2 Deployment Guide](ROS2_DEPLOYMENT.md)**


