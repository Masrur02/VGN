#!/bin/bash

export VGN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

export VGN_PYTHON=$(which python)

export PYTHONPATH=$VGN_ROOT/training:$PYTHONPATH
export PYTHONPATH=$VGN_ROOT/third_party:$PYTHONPATH
export PYTHONPATH=$VGN_ROOT/third_party/loftup:$PYTHONPATH
export PYTHONPATH=$VGN_ROOT/third_party/Grounded-Segment-Anything/GroundingDINO:$PYTHONPATH
