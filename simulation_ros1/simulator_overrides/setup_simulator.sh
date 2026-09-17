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
# 1. Check / install system dependencies
# ============================================================

echo "[1/9] Checking system dependencies..."

REQUIRED_PACKAGES=(
    git
    curl
    unzip
    pkg-config
    libusb-dev
    python3-tk
)

MISSING_PACKAGES=()

for pkg in "${REQUIRED_PACKAGES[@]}"; do
    if ! dpkg -s "${pkg}" >/dev/null 2>&1; then
        MISSING_PACKAGES+=("${pkg}")
    fi
done

if [ ${#MISSING_PACKAGES[@]} -gt 0 ]; then

    echo "      Missing packages:"
    printf '        - %s\n' "${MISSING_PACKAGES[@]}"

    echo "      Installing missing packages..."

    if [ "$(id -u)" -eq 0 ]; then

        apt-get update
        apt-get install -y "${MISSING_PACKAGES[@]}"

    elif command -v sudo >/dev/null 2>&1; then

        sudo apt-get update
        sudo apt-get install -y "${MISSING_PACKAGES[@]}"

    else

        echo "ERROR: Root or sudo privileges are required."
        echo "Please install the following packages manually:"
        printf '  %s\n' "${MISSING_PACKAGES[@]}"
        exit 1

    fi

else
    echo "      All required system dependencies are installed."
fi

echo


# ============================================================
# 2. Clone upstream simulator
# ============================================================

mkdir -p "${EXTERNAL_DIR}"
mkdir -p "${SRC_DIR}"

if [ ! -d "${UPSTREAM_DIR}/.git" ]; then

    echo "[2/9] Cloning upstream simulator..."

    rm -rf "${UPSTREAM_DIR}"

    git clone \
        --branch noetic \
        "${UPSTREAM_URL}" \
        "${UPSTREAM_DIR}"

else
    echo "[2/9] Upstream simulator already exists. Skipping clone."
fi


# ============================================================
# 3. Download upstream simulation environments
# ============================================================

echo "[3/9] Checking simulation environments..."

MESH_DIR="${UPSTREAM_DIR}/src/vehicle_simulator/mesh"
FOREST_POINTCLOUD="${MESH_DIR}/forest/preview/pointcloud.ply"

if [ ! -f "${FOREST_POINTCLOUD}" ]; then

    echo "      Simulation environments not found."
    echo "      Downloading upstream environments..."

    if [ ! -f "${MESH_DIR}/download_environments.sh" ]; then
        echo "ERROR: Environment download script not found:"
        echo "  ${MESH_DIR}/download_environments.sh"
        exit 1
    fi

    (
        cd "${MESH_DIR}"
        bash download_environments.sh
    )

    if [ ! -f "${FOREST_POINTCLOUD}" ]; then
        echo "ERROR: Simulation environment download/extraction failed."
        echo "Expected file was not found:"
        echo "  ${FOREST_POINTCLOUD}"
        exit 1
    fi

    echo "      Simulation environments installed."

else
    echo "      Simulation environments already installed."
fi


# ============================================================
# 4. Clone Small City / Gazebo model collection
# ============================================================

if [ ! -d "${CITY_REPO}/.git" ]; then

    echo "[4/9] Cloning Gazebo models/worlds collection..."

    rm -rf "${CITY_REPO}"

    git clone \
        "${CITY_URL}" \
        "${CITY_REPO}"

else
    echo "[4/9] Gazebo models/worlds collection already exists."
fi


# ============================================================
# 5. Apply collision-sensor modification
# ============================================================

PATCH_FILE="${SCRIPT_DIR}/robot_collision.patch"

echo "[5/9] Checking collision patch..."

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
# 6. Install custom worlds and launch files
# ============================================================

echo "[6/9] Installing simulation additions..."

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
# 7. Create Dense Forest preview-map link
# ============================================================

echo "[7/9] Creating Dense Forest preview-map link..."

FOREST_PREVIEW="${MESH_DIR}/forest/preview"
FOREST_DENSE_DIR="${MESH_DIR}/forest_dense"
FOREST_DENSE_PREVIEW="${FOREST_DENSE_DIR}/preview"

if [ ! -f "${FOREST_PREVIEW}/pointcloud.ply" ]; then
    echo "ERROR: Forest preview pointcloud not found:"
    echo "  ${FOREST_PREVIEW}/pointcloud.ply"
    exit 1
fi

mkdir -p "${FOREST_DENSE_DIR}"

if [ -L "${FOREST_DENSE_PREVIEW}" ]; then

    rm -f "${FOREST_DENSE_PREVIEW}"

elif [ -e "${FOREST_DENSE_PREVIEW}" ]; then

    echo "ERROR: ${FOREST_DENSE_PREVIEW} already exists"
    echo "and is not a symbolic link."
    exit 1

fi

ln -s \
    ../forest/preview \
    "${FOREST_DENSE_PREVIEW}"

if [ ! -f "${FOREST_DENSE_PREVIEW}/pointcloud.ply" ]; then
    echo "ERROR: Dense Forest preview pointcloud could not be resolved."
    exit 1
fi

echo "      Dense Forest preview -> Forest preview"
echo "      pointcloud.ply found."


# ============================================================
# 8. Link upstream ROS packages into this catkin workspace
# ============================================================

echo "[8/9] Creating simulator package links..."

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
        echo "ERROR: Missing upstream package:"
        echo "  ${SOURCE}"
        exit 1
    fi

    # Do not overwrite VGN-owned packages.
    if [ -L "${TARGET}" ]; then

        rm "${TARGET}"

    elif [ -e "${TARGET}" ]; then

        echo "ERROR: ${TARGET} already exists and is not a symlink."
        exit 1

    fi

    ln -s \
        "../upstream_simulator/src/${pkg}" \
        "${TARGET}"

done


# ============================================================
# 9. Finish
# ============================================================

echo "[9/9] Setup complete."
echo
echo "Gazebo Small City models are located at:"
echo "  ${CITY_REPO}/models"
echo
echo "Before running Small City, source:"
echo
echo "  source ${SCRIPT_DIR}/setup_gazebo_env.sh"
echo
echo "Build the ROS1 workspace with:"
echo
echo "  source /opt/ros/noetic/setup.bash"
echo "  cd ${SIM_ROOT}"
echo "  catkin build"
echo "  source devel/setup.bash"
echo
echo "============================================================"
