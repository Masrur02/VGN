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


echo "============================================================"
echo " VGN ROS1 Simulator Setup"
echo "============================================================"
echo "Simulation root: ${SIM_ROOT}"
echo


# ============================================================
# 1. Clone upstream simulator
# ============================================================

mkdir -p "${EXTERNAL_DIR}"
mkdir -p "${SRC_DIR}"

if [ ! -d "${UPSTREAM_DIR}" ]; then
    echo "[1/6] Cloning upstream simulator..."

    git clone \
        --branch noetic \
        "${UPSTREAM_URL}" \
        "${UPSTREAM_DIR}"
else
    echo "[1/6] Upstream simulator already exists. Skipping clone."
fi


# ============================================================
# 2. Clone Small City / Gazebo model collection
# ============================================================

if [ ! -d "${CITY_REPO}" ]; then
    echo "[2/6] Cloning Gazebo models/worlds collection..."

    git clone \
        "${CITY_URL}" \
        "${CITY_REPO}"
else
    echo "[2/6] Gazebo models/worlds collection already exists."
fi


# ============================================================
# 3. Apply collision-sensor modification
# ============================================================

PATCH_FILE="${SCRIPT_DIR}/robot_collision.patch"

echo "[3/6] Checking collision patch..."

if git -C "${UPSTREAM_DIR}" apply --check "${PATCH_FILE}" 2>/dev/null; then

    git -C "${UPSTREAM_DIR}" apply "${PATCH_FILE}"
    echo "      Collision patch applied."

elif git -C "${UPSTREAM_DIR}" apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then

    echo "      Collision patch already applied."

else

    echo "ERROR: Collision patch cannot be applied cleanly."
    echo "The upstream simulator version may have changed."
    exit 1

fi


# ============================================================
# 4. Install custom worlds and launch files
# ============================================================

echo "[4/6] Installing simulation additions..."

cp \
    "${SCRIPT_DIR}/forest_dense.world" \
    "${UPSTREAM_DIR}/src/vehicle_simulator/world/forest_dense.world"

cp \
    "${CITY_REPO}/worlds/small_city.world" \
    "${UPSTREAM_DIR}/src/vehicle_simulator/world/small_city.world"

cp \
    "${SCRIPT_DIR}/system_small_city.launch" \
    "${UPSTREAM_DIR}/src/vehicle_simulator/launch/system_small_city.launch"


# ============================================================
# 5. Link upstream ROS packages into this catkin workspace
# ============================================================

echo "[5/6] Creating simulator package links..."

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

    SOURCE="${UPSTREAM_DIR}/src/${pkg}"
    TARGET="${SRC_DIR}/${pkg}"

    if [ ! -e "${SOURCE}" ]; then
        echo "ERROR: Missing upstream package: ${SOURCE}"
        exit 1
    fi

    # Do not overwrite the VGN-owned packages.
    if [ -L "${TARGET}" ]; then
        rm "${TARGET}"
    elif [ -e "${TARGET}" ]; then
        echo "ERROR: ${TARGET} already exists and is not a symlink."
        exit 1
    fi

    ln -s "../upstream_simulator/src/${pkg}" "${TARGET}"

done


# ============================================================
# 6. Finish
# ============================================================

echo "[6/6] Setup complete."
echo
echo "Gazebo Small City models are located at:"
echo "  ${CITY_REPO}/models"
echo
echo "Before running Small City, source:"
echo
echo "  source ${SCRIPT_DIR}/setup_gazebo_env.sh"
echo
echo "Then build the ROS1 workspace with:"
echo
echo "  cd ${SIM_ROOT}"
echo "  catkin build"
echo
echo "============================================================"
