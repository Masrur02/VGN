export VGN_ROOT=$PWD

export PYTHONPATH=$VGN_ROOT/training:$PYTHONPATH
export PYTHONPATH=$VGN_ROOT/third_party:$PYTHONPATH
export PYTHONPATH=$VGN_ROOT/third_party/loftup:$PYTHONPATH

# GroundingDINO only
export PYTHONPATH=$VGN_ROOT/third_party/Grounded-Segment-Anything/GroundingDINO:$PYTHONPATH

export VGN_PYTHON=$(which python)
