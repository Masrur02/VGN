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

### Setup Environment Variables

From the repository root:

```bash
source setup_vgn.sh
```

---

## Foundation Model Checkpoints


Download the following checkpoints:

| Checkpoint | Description | Download |
|------------|-------------|----------|
| `groundingdino_swint_ogc.pth` | GroundingDINO Swin-T OGC | [Download](https://drive.google.com/file/d/1IRDykVmLKEBvlOgFhzsOPUkIch81vVnJ/view?usp=drive_link) |
| `sam_vit_h_4b8939.pth` | Segment Anything ViT-H | [Download](https://drive.google.com/file/d/1E4Dc4i4URwtQ_OWZoUUZrIJQH3luywr1/view?usp=drive_link) |
| `loftup_dinov2s.bin` | LoftUp DINOv2-S Weights | [Download](https://drive.google.com/file/d/1fv7MehHHU9smrxpcdz-hCfF0ffI8gp7G/view?usp=drive_link) |
| `vgn_latest.pth` | Trained VGN Model (ROS2 Deployment) | [Download](https://drive.google.com/file/d/1ynbV_mK-FwXh240HoddhOyMPT9tpJAxM/view?usp=drive_link) |

Place the downloaded files inside:

```text
checkpoints/
├── groundingdino_swint_ogc.pth
├── sam_vit_h_4b8939.pth
├── loftup_dinov2s.bin
└── vgn_latest.pth
```

### Usage

| File | Required For |
|--------|--------------|
| `groundingdino_swint_ogc.pth` | Teacher generation |
| `sam_vit_h_4b8939.pth` | Teacher generation |
| `loftup_dinov2s.bin` | Student training |
| `vgn_latest.pth` | ROS2 deployment / inference |

## Training

### Train on RUGD

```bash
cd training/VGN

python3 train.py \
--exp rugd2rugd
```

### Train on RELLIS

```bash
python3 train.py \
--exp rugd2rellis
```

### Train on GOOSE

```bash
python3 train.py \
--exp rugd2goose
```

Training outputs and checkpoints will be saved to:

```text
work_dirs/
```

---



## ROS2 Deployment

For deployment on the Unitree Go2 robot (ROS2 Foxy + Jetson Orin), please refer to:

```text
docs/ROS2_DEPLOYMENT.md
```

This document contains:

- Jetson environment setup
- PyTorch installation for JetPack 5.1.1
- ROS2 workspace setup
- VGN planner launch
- Controller launch
- Localization reset
- Goal publishing
- Troubleshooting

## Citation

```bibtex
Coming soon.
```
