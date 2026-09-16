# VGN ROS1 Simulation

This directory contains the ROS1 simulation, navigation, and evaluation pipeline used for closed-loop VGN experiments.

The full simulator is not included in this repository. The provided setup script downloads the upstream simulator and applies the required simulation modifications.

---

## 1. Simulator Setup

From the root of the VGN repository:

```bash
bash simulation_ros1/simulator_overrides/setup_simulator.sh
```

The setup script:

* downloads the ROS1 simulator
* downloads the Gazebo Small City assets
* adds the collision sensor used during evaluation
* installs the dense forest environment
* installs the Small City environment
* links the required simulator packages into the ROS1 workspace

For the Small City environment, also configure the Gazebo model paths:

```bash
source simulation_ros1/simulator_overrides/setup_gazebo_env.sh
```

---

## 2. Build the ROS1 Workspace

```bash
source /opt/ros/noetic/setup.bash

cd simulation_ros1
catkin build
source devel/setup.bash
```

Return to the VGN repository root:

```bash
cd ..
```

---

## 3. Run the Simulator

Source ROS1 and the simulation workspace:

```bash
source /opt/ros/noetic/setup.bash
source simulation_ros1/devel/setup.bash
```

### Dense Forest

```bash
roslaunch vehicle_simulator system_forest.launch \
  world_name:=forest_dense \
  use_local_planner:=false \
  gazebo_gui:=true
```

### Small City

First configure the Gazebo model paths:

```bash
source simulation_ros1/simulator_overrides/setup_gazebo_env.sh
```

Then launch:

```bash
roslaunch vehicle_simulator system_small_city.launch \
  use_local_planner:=false
```

---

## 4. Run VGN

Open a separate terminal and activate the VGN Conda environment:

```bash
conda activate vgn
```

From the VGN repository root:

```bash
source setup_vgn.sh
source /opt/ros/noetic/setup.bash
source simulation_ros1/devel/setup.bash
```

Launch the VGN planner and controller:

```bash
roslaunch vgn_navigation vgn_navigation.launch
```

The current ROS1 configuration uses:

```text
checkpoints/vgn_latest_cityscapes.pth
```

---

## 5. Run Evaluation

Open another terminal.

From the VGN repository root:

```bash
source /opt/ros/noetic/setup.bash
source simulation_ros1/devel/setup.bash

export VGN_ROOT=$(pwd)
```

### Dense Forest

```bash
roslaunch vgn_evaluation evaluation.launch \
  pairs_csv:=$VGN_ROOT/simulation_ros1/data/forest_start_goal_100.csv \
  output_csv:=$VGN_ROOT/simulation_ros1/results/forest_vgn_100.csv \
  num_episodes:=100
```

### Small City

```bash
roslaunch vgn_evaluation evaluation.launch \
  pairs_csv:=$VGN_ROOT/simulation_ros1/data/small_city_start_goal_100.csv \
  output_csv:=$VGN_ROOT/simulation_ros1/results/small_city_vgn_100.csv \
  num_episodes:=100
```

For a quick smoke test, set:

```bash
num_episodes:=1
```

Evaluation results are saved under:

```text
simulation_ros1/results/
```

---

## 6. Common Traversability Controller

For traversability-only evaluation, run the traversability predictor and the common controller separately.

### Traversability Predictor

```bash
conda activate vgn

source setup_vgn.sh
source /opt/ros/noetic/setup.bash
source simulation_ros1/devel/setup.bash

rosrun vgn_navigation vgn_planner.py
```

### Common Controller

In a separate terminal:

```bash
source /opt/ros/noetic/setup.bash
source simulation_ros1/devel/setup.bash

roslaunch common_navigation common_navigation.launch
```

The common controller expects a continuous traversability map in `[0, 1]` on:

```text
/visual_traversability
```

Do not run `common_navigation` together with `vgn_controller`, since both publish velocity commands to:

```text
/cmd_vel
```
