# ROS2 Deployment on Unitree Go2

Tested on:

- Unitree Go2
- ROS2 Foxy
- Jetson Orin AGX
- JetPack 5.1.1
- CUDA 11.4
- Python 3.8

---

## Create Environment

```bash
conda create -n vgn python=3.8 -y
conda activate vgn
```

## Install Dependencies

```bash
pip install \
colcon-common-extensions \
catkin_pkg \
empy \
lark \
setuptools==69.5.1

pip install \
numpy==1.23.5 \
opencv-python==4.13.0.92 \
pillow==10.4.0 \
matplotlib==3.7.5 \
pyyaml==6.0.3 \
requests==2.32.4 \
scipy==1.10.1 \
scikit-learn==1.3.2 \
einops==0.8.1 \
timm==1.0.26 \
transforms3d \
pytorch-lightning==2.0.0 \
transformers==4.46.3


```

## Install PyTorch for Jetson

```bash
wget https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl

pip install torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl

pip install torchvision==0.15.1 --no-deps
```



## Build ROS2 Workspace

```bash
cd ~/Masrur/VGN/ros2_ws

colcon build --symlink-install

source install/setup.bash
```

---

## Setup VGN

```bash
cd ~/Masrur/VGN

source setup_vgn.sh
```

---

## Run on Unitree Go2

Use separate terminals.

### Terminal 1: Robot Bringup

```bash
cd ~/Masrur/VGN/ros2_ws

source install/setup.bash

ros2 launch dog_bringup final_launch.py
```

### Terminal 2: Localization Reset

```bash
cd ~/Masrur/VGN/ros2_ws

source install/setup.bash

ros2 run vgn_nav reset_localization
```

Press **ENTER** in this terminal whenever localization reset is needed.

### Terminal 3: VGN Planner

```bash
conda activate vgn

cd ~/Masrur/VGN

source setup_vgn.sh

cd ros2_ws

source install/setup.bash

export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1

ros2 launch vgn_nav planning.launch.py
```

### Terminal 4: Publish Goal

Example goal:

```bash
cd ~/Masrur/VGN/ros2_ws

source install/setup.bash

ros2 topic pub /goal_pose geometry_msgs/PoseStamped "{
header: {frame_id: 'map'},
pose: {
  position: {x: 3.0, y: 0.0, z: 0.0},
  orientation: {w: 1.0}
}
}"
```

### Terminal 5: Controller

```bash
cd ~/Masrur/VGN/ros2_ws

source install/setup.bash

ros2 launch vgn_nav control.launch.py
```

---


