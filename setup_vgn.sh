#!/bin/bash

# Repository root
export VGN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# Current python interpreter
export VGN_PYTHON=$(which python)

# Python paths
export PYTHONPATH=$VGN_ROOT/training:$PYTHONPATH
export PYTHONPATH=$VGN_ROOT/third_party:$PYTHONPATH
export PYTHONPATH=$VGN_ROOT/third_party/loftup:$PYTHONPATH
export PYTHONPATH=$VGN_ROOT/third_party/Grounded-Segment-Anything/GroundingDINO:$PYTHONPATH

echo "VGN_ROOT=$VGN_ROOT"
echo "VGN_PYTHON=$VGN_PYTHON"
