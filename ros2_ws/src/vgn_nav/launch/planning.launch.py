from launch import LaunchDescription
from launch.actions import ExecuteProcess
import os


def generate_launch_description():

    return LaunchDescription([

        ExecuteProcess(
            cmd=[
                os.environ["VGN_PYTHON"],
                os.path.join(
                    os.environ["VGN_ROOT"],
                    "ros2_ws/src/vgn_nav/vgn_nav/planner_node.py"
                )
            ],
            output="screen"
        ),

    ])