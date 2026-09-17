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


# ============================================================
# Repositories
# ============================================================

UPSTREAM_URL="https://github.com/HongbiaoZ/autonomous_exploration_development_environment.git"
CITY_URL="https://github.com/leonhartyao/gazebo_models_worlds_collection.git"


# ============================================================
# Pinned versions for reproducibility
# ============================================================

# Original simulator base used for Forest experiments.
UPSTREAM_BRANCH="noetic-rgbd-camera"
UPSTREAM_COMMIT="77344cc9d81efa03d1025f811f50cf8adcf04d42"

# Small City assets.
CITY_COMMIT="cce115b82691b7c529a02f47e5efa391145a4ca1"


# ============================================================
# Simulation environment archive
# ============================================================

# Original environment archive referenced by the upstream
# autonomous exploration simulator.
ENV_GDRIVE_ID="1GMT8tptb3nAb87F8eFfmIgjma6Bu0reV"


mkdir -p "${SRC_DIR}"
mkdir -p "${EXTERNAL_DIR}"


# ============================================================
# Helper: safely apply a Git patch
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

    # Patch has not yet been applied.
    if git -C "${repo_dir}" apply \
        --check "${patch_file}" >/dev/null 2>&1; then

        echo "Applying $(basename "${patch_file}")..."

        git -C "${repo_dir}" apply \
            "${patch_file}"

    # Patch is already present.
    elif git -C "${repo_dir}" apply \
        --reverse \
        --check "${patch_file}" >/dev/null 2>&1; then

        echo "$(basename "${patch_file}") already applied/present. Skipping."

    else

        echo "[ERROR] Cannot apply patch:"
        echo "        ${patch_file}"
        echo
        echo "Patch check output:"

        git -C "${repo_dir}" apply \
            --check "${patch_file}" || true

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
    python3-pip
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
# 2. Clone and pin upstream simulator
# ============================================================

echo
echo "[2/11] Setting up upstream simulator..."

if [ -d "${UPSTREAM_DIR}/.git" ]; then

    echo "Upstream simulator repository already exists."

    CURRENT_COMMIT="$(
        git -C "${UPSTREAM_DIR}" rev-parse HEAD
    )"

    echo "Current upstream commit : ${CURRENT_COMMIT}"
    echo "Required upstream commit: ${UPSTREAM_COMMIT}"

    if [ "${CURRENT_COMMIT}" != "${UPSTREAM_COMMIT}" ]; then

        if [ -n "$(
            git -C "${UPSTREAM_DIR}" status --porcelain
        )" ]; then

            echo
            echo "[ERROR] Upstream simulator has local changes"
            echo "        and is not at the required base commit."
            echo
            echo "Current : ${CURRENT_COMMIT}"
            echo "Required: ${UPSTREAM_COMMIT}"
            echo
            echo "Remove:"
            echo "  ${UPSTREAM_DIR}"
            echo
            echo "and rerun this script."

            exit 1
        fi


        echo "Fetching upstream repository..."

        git -C "${UPSTREAM_DIR}" fetch \
            origin \
            "${UPSTREAM_BRANCH}"


        echo "Checking out pinned upstream commit..."

        git -C "${UPSTREAM_DIR}" checkout \
            --detach \
            "${UPSTREAM_COMMIT}"

    else

        echo "Correct upstream base commit already present."

    fi

else

    if [ -e "${UPSTREAM_DIR}" ]; then

        echo "[ERROR] ${UPSTREAM_DIR} exists"
        echo "        but is not a Git repository."
        exit 1

    fi


    echo "Cloning upstream simulator..."

    git clone \
        --branch "${UPSTREAM_BRANCH}" \
        "${UPSTREAM_URL}" \
        "${UPSTREAM_DIR}"


    echo "Checking out pinned upstream commit..."

    git -C "${UPSTREAM_DIR}" checkout \
        --detach \
        "${UPSTREAM_COMMIT}"

fi


# ============================================================
# 3. Download simulation environments
# ============================================================

echo
echo "[3/11] Checking simulation environments..."

MESH_DIR="${UPSTREAM_DIR}/src/vehicle_simulator/mesh"

FOREST_POINTCLOUD="${MESH_DIR}/forest/preview/pointcloud.ply"

ENV_ARCHIVE="${MESH_DIR}/simulation_environments.zip"


if [ -f "${FOREST_POINTCLOUD}" ]; then

    echo "Simulation environments already installed."

else

    echo "Simulation environments not found."
    echo "Downloading simulation environments..."

    # The download script in the pinned upstream commit uses
    # an outdated Google Drive filename-scraping method.
    # gdown is used here with the same original file ID.

    if ! python3 -c "import gdown" >/dev/null 2>&1; then

        echo "Installing gdown..."

        python3 -m pip install \
            --no-cache-dir \
            gdown

    fi


    rm -f "${ENV_ARCHIVE}"


    echo "Downloading environment archive..."

    python3 -m gdown \
        "${ENV_GDRIVE_ID}" \
        -O "${ENV_ARCHIVE}"


    if [ ! -s "${ENV_ARCHIVE}" ]; then

        echo "[ERROR] Simulation environment download failed:"
        echo "        ${ENV_ARCHIVE}"
        exit 1

    fi


    echo "Extracting simulation environments..."

    (
        cd "${MESH_DIR}"

        unzip -o \
            "${ENV_ARCHIVE}"

        rm -f \
            "${ENV_ARCHIVE}"
    )

fi


if [ ! -f "${FOREST_POINTCLOUD}" ]; then

    echo "[ERROR] Forest point cloud was not installed correctly:"
    echo "        ${FOREST_POINTCLOUD}"
    exit 1

fi

echo "Simulation environments ready."


# ============================================================
# 4. Clone and pin Small City assets
# ============================================================

echo
echo "[4/11] Setting up Small City assets..."

if [ -d "${CITY_REPO}/.git" ]; then

    echo "Small City repository already exists."

    CURRENT_CITY_COMMIT="$(
        git -C "${CITY_REPO}" rev-parse HEAD
    )"

    echo "Current Small City commit : ${CURRENT_CITY_COMMIT}"
    echo "Required Small City commit: ${CITY_COMMIT}"

    if [ "${CURRENT_CITY_COMMIT}" != "${CITY_COMMIT}" ]; then

        if [ -n "$(
            git -C "${CITY_REPO}" status --porcelain
        )" ]; then

            echo
            echo "[ERROR] Small City repository has local changes"
            echo "        and is not at the required commit."
            echo
            echo "Current : ${CURRENT_CITY_COMMIT}"
            echo "Required: ${CITY_COMMIT}"

            exit 1
        fi


        echo "Fetching Small City repository..."

        git -C "${CITY_REPO}" fetch origin


        echo "Checking out pinned Small City commit..."

        git -C "${CITY_REPO}" checkout \
            --detach \
            "${CITY_COMMIT}"

    else

        echo "Correct Small City commit already present."

    fi

else

    if [ -e "${CITY_REPO}" ]; then

        echo "[ERROR] ${CITY_REPO} exists"
        echo "        but is not a Git repository."
        exit 1

    fi


    echo "Cloning Small City repository..."

    git clone \
        "${CITY_URL}" \
        "${CITY_REPO}"


    echo "Checking out pinned Small City commit..."

    git -C "${CITY_REPO}" checkout \
        --detach \
        "${CITY_COMMIT}"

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
echo "[6/11] Checking RGB-D camera configuration..."

apply_patch_safe \
    "${SCRIPT_DIR}/rgbd_camera.patch" \
    "${UPSTREAM_DIR}"


# ============================================================
# 7. Vehicle pose reset patch
# ============================================================

echo
echo "[7/11] Applying vehicle pose reset patch..."

apply_patch_safe \
    "${SCRIPT_DIR}/vehicle_reset.patch" \
    "${UPSTREAM_DIR}"


# ============================================================
# 8. Install custom worlds and launch files
# ============================================================

echo
echo "[8/11] Installing custom worlds and launch files..."

VEHICLE_SIM_DIR="${UPSTREAM_DIR}/src/vehicle_simulator"

mkdir -p "${VEHICLE_SIM_DIR}/world"
mkdir -p "${VEHICLE_SIM_DIR}/launch"


# ------------------------------------------------------------
# Forest Dense world
# ------------------------------------------------------------

FOREST_WORLD_SOURCE="${SCRIPT_DIR}/forest_dense.world"

if [ ! -f "${FOREST_WORLD_SOURCE}" ]; then

    echo "[ERROR] forest_dense.world not found:"
    echo "        ${FOREST_WORLD_SOURCE}"
    exit 1

fi

cp -f \
    "${FOREST_WORLD_SOURCE}" \
    "${VEHICLE_SIM_DIR}/world/forest_dense.world"


# ------------------------------------------------------------
# Forest launch override
# ------------------------------------------------------------

FOREST_LAUNCH_SOURCE="${SCRIPT_DIR}/system_forest.launch"

if [ ! -f "${FOREST_LAUNCH_SOURCE}" ]; then

    echo "[ERROR] system_forest.launch not found:"
    echo "        ${FOREST_LAUNCH_SOURCE}"
    exit 1

fi

cp -f \
    "${FOREST_LAUNCH_SOURCE}" \
    "${VEHICLE_SIM_DIR}/launch/system_forest.launch"


# ------------------------------------------------------------
# Small City world
# ------------------------------------------------------------

CITY_WORLD_SOURCE="${CITY_REPO}/worlds/small_city.world"

if [ ! -f "${CITY_WORLD_SOURCE}" ]; then

    echo "[ERROR] Small City world not found:"
    echo "        ${CITY_WORLD_SOURCE}"
    exit 1

fi

cp -f \
    "${CITY_WORLD_SOURCE}" \
    "${VEHICLE_SIM_DIR}/world/small_city.world"


# ------------------------------------------------------------
# Small City launch override
# ------------------------------------------------------------

CITY_LAUNCH_SOURCE="${SCRIPT_DIR}/system_small_city.launch"

if [ ! -f "${CITY_LAUNCH_SOURCE}" ]; then

    echo "[ERROR] system_small_city.launch not found:"
    echo "        ${CITY_LAUNCH_SOURCE}"
    exit 1

fi

cp -f \
    "${CITY_LAUNCH_SOURCE}" \
    "${VEHICLE_SIM_DIR}/launch/system_small_city.launch"


# ============================================================
# 9. Forest Dense preview point cloud
# ============================================================

echo
echo "[9/11] Setting up forest_dense preview point cloud..."

FOREST_DENSE_MESH="${VEHICLE_SIM_DIR}/mesh/forest_dense"

mkdir -p "${FOREST_DENSE_MESH}"


# forest_dense uses the same terrain preview cloud
# as the downloaded forest environment.
rm -rf "${FOREST_DENSE_MESH}/preview"

ln -s \
    ../forest/preview \
    "${FOREST_DENSE_MESH}/preview"


if [ ! -f \
    "${FOREST_DENSE_MESH}/preview/pointcloud.ply" ]; then

    echo "[ERROR] forest_dense preview point cloud link failed."
    exit 1

fi

echo "forest_dense preview point cloud ready."


# ============================================================
# 10. Link upstream ROS packages into catkin workspace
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

        echo "[ERROR] Destination already exists"
        echo "        and is not a symlink:"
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
echo "============================================================"
echo "[11/11] Simulator setup complete."
echo "============================================================"
echo
echo "Pinned versions:"
echo
echo "  Upstream branch:"
echo "    ${UPSTREAM_BRANCH}"
echo
echo "  Upstream commit:"
echo "    ${UPSTREAM_COMMIT}"
echo
echo "  Small City commit:"
echo "    ${CITY_COMMIT}"
echo
echo "Simulator workspace:"
echo "  ${SIM_ROOT}"
echo
echo "Next:"
echo
echo "  cd ${SIM_ROOT}"
echo "  source /opt/ros/noetic/setup.bash"
echo "  catkin build"
echo "  source devel/setup.bash"
echo
