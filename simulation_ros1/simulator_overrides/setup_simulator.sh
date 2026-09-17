#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Paths
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SRC_DIR="${SIM_ROOT}/src"
UPSTREAM_DIR="${SIM_ROOT}/upstream_simulator"
EXTERNAL_DIR="${SIM_ROOT}/external"

CITY_REPO="${EXTERNAL_DIR}/gazebo_models_worlds_collection"

UPSTREAM_URL="https://github.com/HongbiaoZ/autonomous_exploration_development_environment.git"
CITY_URL="https://github.com/leonhartyao/gazebo_models_worlds_collection.git"

mkdir -p "${SRC_DIR}"
mkdir -p "${EXTERNAL_DIR}"


# ============================================================
# Helper: safely apply a patch
# ============================================================

apply_patch_safe()
{
    local patch_file="$1"
    local repo_dir="$2"

    if [ ! -f "${patch_file}" ]; then
        echo "[ERROR] Patch not found:"
        echo "        ${patch_file}"
        exit 1
    fi

    if git -C "${repo_dir}" apply --check "${patch_file}" >/dev/null 2>&1; then

        echo "Applying $(basename "${patch_file}")..."
        git -C "${repo_dir}" apply "${patch_file}"

    elif git -C "${repo_dir}" apply --reverse --check "${patch_file}" >/dev/null 2>&1; then

        echo "$(basename "${patch_file}") already applied. Skipping."

    else

        echo "[ERROR] Cannot apply patch:"
        echo "        ${patch_file}"
        echo
        git -C "${repo_dir}" apply --check "${patch_file}" || true
        exit 1
    fi
}


# ============================================================
# 1. System dependencies
# ============================================================

echo
echo "[1/11] Checking system dependencies..."

REQUIRED_PACKAGES=(
    git
    curl
    unzip
    pkg-config
    build-essential
    libusb-dev
    python3-tk
    python3-catkin-tools
    ros-noetic-gazebo-plugins
)

MISSING_PACKAGES=()

for pkg in "${REQUIRED_PACKAGES[@]}"; do

    if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
        MISSING_PACKAGES+=("${pkg}")
    fi

done

if [ "${#MISSING_PACKAGES[@]}" -gt 0 ]; then

    echo "Installing missing packages:"
    printf '  %s\n' "${MISSING_PACKAGES[@]}"

    if [ "$(id -u)" -eq 0 ]; then
        apt-get update
        apt-get install -y "${MISSING_PACKAGES[@]}"
    else
        sudo apt-get update
        sudo apt-get install -y "${MISSING_PACKAGES[@]}"
    fi

else

    echo "All required system dependencies are already installed."

fi


# ============================================================
# 2. Clone upstream simulator
# ============================================================

echo
echo "[2/11] Setting up upstream simulator..."

if [ -d "${UPSTREAM_DIR}/.git" ]; then

    echo "Upstream simulator already exists. Skipping clone."

elif [ -e "${UPSTREAM_DIR}" ]; then

    echo "[ERROR] ${UPSTREAM_DIR} exists but is not a Git repository."
    exit 1

else

    git clone \
        --branch noetic \
        "${UPSTREAM_URL}" \
        "${UPSTREAM_DIR}"

fi


# ============================================================
# 3. Download upstream simulation environments
# ============================================================

echo
echo "[3/11] Checking simulation environments..."

MESH_DIR="${UPSTREAM_DIR}/src/vehicle_simulator/mesh"
FOREST_POINTCLOUD="${MESH_DIR}/forest/preview/pointcloud.ply"

if [ -f "${FOREST_POINTCLOUD}" ]; then

    echo "Simulation environments already installed."

else

    echo "Downloading upstream simulation environments..."

    if [ ! -f "${MESH_DIR}/download_environments.sh" ]; then
        echo "[ERROR] Environment download script not found:"
        echo "        ${MESH_DIR}/download_environments.sh"
        exit 1
    fi

    (
        cd "${MESH_DIR}"
        bash ./download_environments.sh
    )

fi

if [ ! -f "${FOREST_POINTCLOUD}" ]; then

    echo "[ERROR] Forest point cloud was not installed correctly:"
    echo "        ${FOREST_POINTCLOUD}"
    exit 1

fi


# ============================================================
# 4. Clone Small City assets
# ============================================================

echo
echo "[4/11] Setting up Small City assets..."

if [ -d "${CITY_REPO}/.git" ]; then

    echo "Small City repository already exists. Skipping clone."

elif [ -e "${CITY_REPO}" ]; then

    echo "[ERROR] ${CITY_REPO} exists but is not a Git repository."
    exit 1

else

    git clone \
        "${CITY_URL}" \
        "${CITY_REPO}"

fi


# ============================================================
# 5. Robot collision patch
# ============================================================

echo
echo "[5/11] Applying robot collision patch..."

apply_patch_safe \
    "${SCRIPT_DIR}/robot_collision.patch" \
    "${UPSTREAM_DIR}"


# ============================================================
# 6. RGB-D camera + TF patch
# ============================================================

echo
echo "[6/11] Applying RGB-D camera patch..."

apply_patch_safe \
    "${SCRIPT_DIR}/rgbd_camera.patch" \
    "${UPSTREAM_DIR}"


# ============================================================
# 7. Vehicle pose-reset patch
# ============================================================

echo
echo "[7/11] Applying vehicle pose reset patch..."

apply_patch_safe \
    "${SCRIPT_DIR}/vehicle_reset.patch" \
    "${UPSTREAM_DIR}"


# ============================================================
# 8. Install custom worlds / launch files
# ============================================================

echo
echo "[8/11] Installing custom worlds and launch files..."

VEHICLE_SIM_DIR="${UPSTREAM_DIR}/src/vehicle_simulator"

mkdir -p "${VEHICLE_SIM_DIR}/world"
mkdir -p "${VEHICLE_SIM_DIR}/launch"


# Forest Dense world
cp -f \
    "${SCRIPT_DIR}/forest_dense.world" \
    "${VEHICLE_SIM_DIR}/world/forest_dense.world"


# Forest launch override
cp -f \
    "${SCRIPT_DIR}/system_forest.launch" \
    "${VEHICLE_SIM_DIR}/launch/system_forest.launch"


# Small City world
if [ ! -f "${CITY_REPO}/worlds/small_city.world" ]; then

    echo "[ERROR] Small City world not found:"
    echo "        ${CITY_REPO}/worlds/small_city.world"
    exit 1

fi

cp -f \
    "${CITY_REPO}/worlds/small_city.world" \
    "${VEHICLE_SIM_DIR}/world/small_city.world"


# Small City launch override
cp -f \
    "${SCRIPT_DIR}/system_small_city.launch" \
    "${VEHICLE_SIM_DIR}/launch/system_small_city.launch"


# ============================================================
# 9. Forest Dense preview point cloud
# ============================================================

echo
echo "[9/11] Setting up forest_dense preview point cloud..."

FOREST_DENSE_MESH="${VEHICLE_SIM_DIR}/mesh/forest_dense"

mkdir -p "${FOREST_DENSE_MESH}"

rm -rf "${FOREST_DENSE_MESH}/preview"

ln -s \
    ../forest/preview \
    "${FOREST_DENSE_MESH}/preview"


if [ ! -f "${FOREST_DENSE_MESH}/preview/pointcloud.ply" ]; then

    echo "[ERROR] forest_dense preview point cloud link failed."
    exit 1

fi

echo "forest_dense preview point cloud ready."


# ============================================================
# 10. Link upstream ROS packages into this catkin workspace
# ============================================================

echo
echo "[10/11] Creating ROS package links..."

PACKAGES=(
    joystick_drivers
    loam_interface
    local_planner
    sensor_scan_generation
    terrain_analysis
    terrain_analysis_ext
    vehicle_simulator
    velodyne_simulator
    visualization_tools
    waypoint_example
    waypoint_rviz_plugin
)

for pkg in "${PACKAGES[@]}"; do

    SOURCE_PATH="${UPSTREAM_DIR}/src/${pkg}"
    DEST_PATH="${SRC_DIR}/${pkg}"

    if [ ! -e "${SOURCE_PATH}" ]; then
        echo "[ERROR] Upstream package not found:"
        echo "        ${SOURCE_PATH}"
        exit 1
    fi

    if [ -L "${DEST_PATH}" ]; then
        rm -f "${DEST_PATH}"
    elif [ -e "${DEST_PATH}" ]; then
        echo "[ERROR] Destination already exists and is not a symlink:"
        echo "        ${DEST_PATH}"
        exit 1
    fi

    ln -s \
        "${SOURCE_PATH}" \
        "${DEST_PATH}"

done


# ============================================================
# 11. Done
# ============================================================

echo
echo "[11/11] Setup complete."
echo
echo "Simulator workspace:"
echo "  ${SIM_ROOT}"
echo
echo "Next:"
echo "  cd ${SIM_ROOT}"
echo "  source /opt/ros/noetic/setup.bash"
echo "  catkin build"
echo "  source devel/setup.bash"
echo
