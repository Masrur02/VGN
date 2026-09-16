#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CITY_REPO="${SIM_ROOT}/external/gazebo_models_worlds_collection"

export GAZEBO_MODEL_PATH="${CITY_REPO}/models:${GAZEBO_MODEL_PATH:-}"
export GAZEBO_RESOURCE_PATH="${CITY_REPO}/worlds:${GAZEBO_RESOURCE_PATH:-}"

echo "Gazebo Small City environment configured."
echo "GAZEBO_MODEL_PATH=${GAZEBO_MODEL_PATH}"
